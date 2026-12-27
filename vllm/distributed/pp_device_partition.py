# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Subset/order DP for representative measured layer costs and blocking PP.

The unfinished last stage stays in the state until its successor is chosen.
Only then is its outgoing transfer known, so sender occupancy is never lost.
Source device 0 is fixed; every selected device hosts one contiguous segment.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import replace
from functools import lru_cache

from vllm.distributed.pp_memory import resolve_memory_profile
from vllm.distributed.pp_partition import PPPartitionPlan, _compute_ms


def partition_devices(
    costs,
    links,
    *,
    objective="throughput",
    num_layers=None,
    min_pp_size=1,
    max_pp_size=None,
    memory_profile=None,
    allow_unchecked_memory=False,
    link_source="measured_serving_overlap",
    token_return_ms=None,
):
    if not costs or any(c.compute_model != "layer-measured" for c in costs):
        raise ValueError(
            "device selection requires layer-measured representative costs"
        )
    if objective not in ("latency", "throughput"):
        raise ValueError("unknown objective")
    size = len(costs)
    if token_return_ms is not None and (
        objective != "latency"
        or len(token_return_ms) != size
        or token_return_ms[0] != 0
        or any(
            type(t) not in (float, int) or not math.isfinite(t) or t < 0
            for t in token_return_ms
        )
    ):
        raise ValueError(
            "latency needs one valid token return cost per device, 0 at source"
        )
    n = sum(c.n_layers for c in costs) if num_layers is None else num_layers
    lo, hi = min_pp_size, min(size if max_pp_size is None else max_pp_size, size, n)
    if n < 1 or lo < 1 or lo > hi:
        raise ValueError("invalid layer count or PP size range")
    for rank, c in enumerate(costs):
        if c.pp_rank != rank:
            raise ValueError("costs must use contiguous profiling device IDs")
        values = [c.t_layer_ms, c.t_fixed_ms]
        values += [
            v
            for v in (c.t_embedding_ms, c.t_head_ms, c.t_final_norm_ms)
            if v is not None
        ]
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("device costs must be finite and nonnegative")
    for (a, b), value in links.items():
        if a not in range(size) or b not in range(size) or a == b:
            raise ValueError("invalid measured link endpoints")
        if not math.isfinite(value) or value < 0:
            raise ValueError("link costs must be finite and nonnegative")
    memory = resolve_memory_profile(
        memory_profile, None, allow_unchecked_memory=allow_unchecked_memory
    )
    if memory is not None:
        memory.validate_dimensions(n, size)
        if memory.tp_size != 1:
            raise ValueError("device selection currently requires TP=1")

    @lru_cache(None)
    def compute(device, start, end):
        c = costs[device]
        if end - start < c.min_layers or (
            c.max_layers is not None and end - start > c.max_layers
        ):
            return math.inf
        if memory is not None:
            role = 0 if start == 0 else 1
            # Endpoint memory follows the candidate segment, not original rank.
            pp = role + (1 if end == n else 2)
            if any(
                d.estimate(start, end, pp, stage_rank=role)["headroom_bytes"] < 0
                for d in memory.devices
                if d.pp_rank == device
            ):
                return math.inf
        return _compute_ms(costs, device, end - start, start, n)

    def solve(limit=None):
        additive = objective == "latency" or limit is not None

        @lru_cache(None)
        def visit(mask, previous, device, start, end):
            local = compute(device, start, end)
            if not math.isfinite(local):
                return math.inf, (), ()
            incoming = 0.0 if previous == -1 else links[previous, device]
            used = mask.bit_count()
            if end == n:
                occupancy = incoming + local
                if used < lo or (limit is not None and occupancy > limit):
                    return math.inf, (), ()
                if token_return_ms is not None:
                    local += token_return_ms[device]
                return (local if additive else occupancy), (device,), (end - start,)
            if used >= hi:
                return math.inf, (), ()
            best = (math.inf, (), ())
            for successor in range(size):
                if mask & (1 << successor) or (device, successor) not in links:
                    continue
                outgoing = links[device, successor]
                occupancy = incoming + local + outgoing
                if limit is not None and occupancy > limit:
                    continue
                for stop in range(end + 1, n + 1):
                    rest, order, parts = visit(
                        mask | (1 << successor), device, successor, end, stop
                    )
                    value = (
                        local + outgoing + rest if additive else max(occupancy, rest)
                    )
                    candidate = value, (device,) + order, (end - start,) + parts
                    if candidate < best:
                        best = candidate
            return best

        return min(visit(1, -1, 0, 0, end) for end in range(1, n + 1))

    primary, order, parts = solve()
    if not math.isfinite(primary):
        raise ValueError(
            "No feasible device selection with measured links, "
            "endpoint coverage and memory bounds"
        )
    if objective == "throughput":
        # A locally smaller max does not ensure the globally smallest sum.
        _, order, parts = solve(primary)
    selected = [
        replace(
            costs[d],
            pp_rank=r,
            t_comm_out_ms=links[d, order[r + 1]] if r + 1 < len(order) else None,
            comm_source=link_source if r + 1 < len(order) else "none",
        )
        for r, d in enumerate(order)
    ]
    return PPPartitionPlan(
        partitions=list(parts),
        objective=objective,
        cost_ms=primary,
        rank_costs=selected,
        device_order=order,
        memory_profile=memory.select_devices(order) if memory else None,
        token_return_ms=(
            token_return_ms[order[-1]] if token_return_ms is not None else None
        ),
    )


def select_profile_devices(
    fixed: PPPartitionPlan,
    stages: list[dict],
    *,
    extra_links_ms: dict[tuple[int, int], float] | None = None,
    token_return_ms: list[float] | None = None,
) -> tuple[PPPartitionPlan, dict]:
    """Compare device subsets against the full, original-order latency plan.

    A single run observes only the old last rank in the output role. Move
    its norm and head estimate with that role. When logits are included in
    the residual, keep ordinary runner overhead on the old device and move
    only the excess over the median nonterminal overhead. This preserves the
    exact cost of the original path. No reverse or bypass edge is inferred.
    """
    memory = fixed.memory_profile
    if (
        fixed.objective != "latency"
        or fixed.compute_model != "layer-measured"
        or memory is None
        or memory.tp_size != 1
        or len(stages) != fixed.pp_size
        or fixed.pp_size < 2
        or fixed.device_order not in ((), tuple(range(fixed.pp_size)))
    ):
        raise ValueError("expected a full, memory-checked TP1 latency profile")
    costs = list(fixed.rank_costs)
    last = costs[-1]
    head = last.t_head_ms
    if last.head_in_fixed_cost:
        overhead = statistics.median(c.t_fixed_ms for c in costs[:-1])
        head = max(0.0, last.t_fixed_ms - overhead)
        costs[-1] = replace(
            last, t_fixed_ms=last.t_fixed_ms - head, head_in_fixed_cost=False
        )
    if head is None or last.t_final_norm_ms is None:
        raise ValueError("missing output stage timing")
    costs = [
        replace(c, t_head_ms=head, t_final_norm_ms=last.t_final_norm_ms) for c in costs
    ]
    # Automatic captures record final weights only on the original last
    # device. Charge them on every candidate last device, including PP=1.
    tail_bytes = next(
        d.last_stage_bytes for d in memory.devices if d.pp_rank == fixed.pp_size - 1
    )
    memory = replace(
        memory,
        devices=tuple(
            replace(d, last_stage_bytes=max(tail_bytes, d.last_stage_bytes))
            for d in memory.devices
        ),
    )
    links = {(i, i + 1): c.t_comm_out_ms for i, c in enumerate(costs[:-1])}
    if any(t is None for t in links.values()):
        raise ValueError("missing measured handoff in the original profile")
    for edge, value in (extra_links_ms or {}).items():
        if edge in links or type(value) not in (int, float) or value <= 0:
            raise ValueError("supplemental links must be new positive directed costs")
        links[edge] = value
    chosen = partition_devices(
        costs,
        links,
        objective="latency",
        num_layers=sum(fixed.partitions),
        memory_profile=memory,
        token_return_ms=token_return_ms,
    )
    order = chosen.device_order
    selected = []
    for i, (a, b) in enumerate(zip(order, order[1:])):
        source = (
            "supplied_link"
            if (a, b) in (extra_links_ms or {})
            else (fixed.rank_costs[a].comm_source)
        )
        selected.append(replace(chosen.rank_costs[i], comm_source=source))
    chosen = replace(chosen, rank_costs=[*selected, chosen.rank_costs[-1]])
    details = {
        "selected_stages": [
            {**stages[d], "profile_rank": d, "layers": count}
            for d, count in zip(order, chosen.partitions)
        ],
        "unused_profile_ranks": sorted(set(range(fixed.pp_size)) - set(order)),
        "fixed_partitions": fixed.partitions,
        "fixed_cost_ms": fixed.cost_ms
        + (token_return_ms[-1] if token_return_ms else 0),
        "output_role_moved": order[-1] != fixed.pp_size - 1,
        "head_cost_basis": (
            "estimated_residual_excess" if last.head_in_fixed_cost else "original_head"
        ),
        "output_weight_bytes": tail_bytes,
        "token_return_costs_ms": token_return_ms,
        "available_directed_links_ms": [
            [a, b, t] for (a, b), t in sorted(links.items())
        ],
        "requires_redeployment": order != tuple(range(fixed.pp_size)),
        "measured_performance_improvement": False,
    }
    return chosen, details
