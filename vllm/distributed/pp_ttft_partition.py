# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline mean-TTFT layer partitioning for prescribed single-token prefill batches."""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from itertools import accumulate, cycle
from pathlib import Path


@dataclass(frozen=True)
class StageCost:
    fixed_ms: float
    layer_ms: float


@dataclass(frozen=True)
class Batch:
    requests: int
    tokens: int
    stages: tuple[StageCost, ...]
    links_ms: tuple[float, ...]


@dataclass(frozen=True)
class Event:
    # One FIFO resource per stage and one independent FIFO channel per hop.
    predecessors: tuple[int, ...]
    fixed_ms: float
    rank: int | None
    layer_ms: float


def _graph(batches, concurrency, inflight, max_active_requests):
    if not batches or min(concurrency, inflight) < 1:
        raise ValueError("positive concurrency, inflight and at least one batch needed")
    stages = len(batches[0].stages)
    width = 2 * stages - 1
    ends = list(accumulate(b.requests for b in batches))
    capacity = concurrency if max_active_requests is None else max_active_requests
    events: list[Event] = []
    for j, batch in enumerate(batches):
        if not 1 <= batch.requests <= concurrency or batch.tokens < batch.requests:
            raise ValueError("a complete batch must fit client concurrency and tokens")
        if (
            stages < 1
            or len(batch.stages) != stages
            or len(batch.links_ms) != stages - 1
        ):
            raise ValueError("inconsistent stage or link count")
        if batch.requests > capacity:
            raise ValueError("batch exceeds the server's active request capacity")
        # All batch members must have arrived and fit on the server. In FIFO
        # order both conditions are determined by an earlier completion.
        last_dependency = ends[j] - 1 - min(concurrency, capacity)
        for r in range(width):
            index = len(events)
            pred = []
            if j:
                pred.append(index - width)
            if r:
                pred.append(index - 1)
            else:
                if last_dependency >= 0:
                    owner = bisect_right(ends, last_dependency)
                    pred.append((owner + 1) * width - 1)
                if j >= inflight:
                    pred.append((j - inflight + 1) * width - 1)
            if r % 2:
                fixed, layer, rank = batch.links_ms[r // 2], 0.0, None
            else:
                rank = r // 2
                cost = batch.stages[rank]
                fixed, layer = cost.fixed_ms, cost.layer_ms
            if any(not math.isfinite(v) or v < 0 for v in (fixed, layer)):
                raise ValueError("stage and link costs must be finite and nonnegative")
            events.append(Event(tuple(sorted(set(pred))), fixed, rank, layer))
    return ends, events


def replay(
    batches: Sequence[Batch],
    layers: Sequence[int],
    concurrency: int,
    inflight: int,
    *,
    max_active_requests: int | None = None,
) -> dict:
    """Evaluate earliest completion times and independently sum per-request TTFT."""
    ends, events = _graph(batches, concurrency, inflight, max_active_requests)
    if len(layers) != len(batches[0].stages) or any(
        type(n) is not int or n < 1 for n in layers
    ):
        raise ValueError("one positive integer layer count per stage required")
    starts: list[float] = []
    finishes: list[float] = []
    for event in events:
        start = max((finishes[p] for p in event.predecessors), default=0.0)
        duration = event.fixed_ms
        if event.rank is not None:
            duration += event.layer_ms * layers[event.rank]
        starts.append(start)
        finishes.append(start + duration)

    width = 2 * len(layers) - 1
    completed: list[float] = []
    ttfts: list[float] = []
    rows = []
    for j, (batch, end) in enumerate(zip(batches, ends)):
        offset = j * width
        finish = finishes[offset + width - 1]
        arrivals = [
            completed[i - concurrency] if i >= concurrency else 0.0
            for i in range(end - batch.requests, end)
        ]
        ttfts.extend(finish - a for a in arrivals)
        completed.extend([finish] * batch.requests)
        rows.append(
            dict(
                requests=batch.requests,
                tokens=batch.tokens,
                ready_ms=arrivals[-1],
                start_ms=starts[offset],
                resource_finish_ms=finishes[offset : offset + width],
                finish_ms=finish,
            )
        )
    mean = math.fsum(ttfts) / len(ttfts)
    tail = math.fsum(completed[-concurrency:]) / len(ttfts)
    if not math.isclose(mean, tail, abs_tol=1e-8):
        raise ArithmeticError("closed-loop TTFT identity failed")
    return dict(
        partition=list(layers),
        mean_ttft_ms=mean,
        tail_identity_ms=tail,
        request_ttft_ms=ttfts,
        batches=rows,
    )


def solve(
    batches: Sequence[Batch],
    num_layers: int,
    concurrency: int,
    inflight: int,
    fits: Callable[[int, int, int], bool] | None = None,
    *,
    max_active_requests: int | None = None,
):
    """Minimize closed-loop mean TTFT over contiguous, nonempty, ordered shards."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    ends, events = _graph(batches, concurrency, inflight, max_active_requests)
    pp = len(batches[0].stages)
    if num_layers < pp:
        raise ValueError("need at least one layer per stage")
    # First pp variables are shard lengths; subsequent continuous variables
    # are event finish times. Optional binary variables encode memory limits.
    lower = [1] * pp + [0] * len(events)
    upper = [num_layers] * pp + [math.inf] * len(events)
    integral = [1] * pp + [0] * len(events)
    objective = [0.0] * len(lower)
    coefficients, rows, cols = [], [], []
    lo: list[float] = []
    hi: list[float] = []

    def constraint(terms, lb=-math.inf, ub=math.inf):
        for col, value in terms:
            rows.append(len(lo))
            cols.append(col)
            coefficients.append(value)
        lo.append(lb)
        hi.append(ub)

    constraint([(i, 1) for i in range(pp)], num_layers, num_layers)
    for i, event in enumerate(events):
        terms = [(pp + i, 1)]
        if event.rank is not None:
            terms.append((event.rank, -event.layer_ms))
        if not event.predecessors:
            constraint(terms, event.fixed_ms)
        for p in event.predecessors:
            constraint([*terms, (pp + p, -1)], event.fixed_ms)
    total = ends[-1]
    tail_start = max(0, total - concurrency)
    for j, end in enumerate(ends):
        weight = max(0, end - max(end - batches[j].requests, tail_start))
        objective[pp + (j + 1) * (2 * pp - 1) - 1] = weight / total

    if fits is not None:
        for rank in range(pp):
            # Nonnegative per-layer memory implies every shorter prefix of a
            # fitting segment fits too. Check the actual boundary-dependent cap.
            starts = range(rank, num_layers - (pp - rank) + 1) if rank else [0]
            caps = {}
            for start in starts:
                stop = start
                while stop < num_layers and fits(rank, start, stop + 1):
                    stop += 1
                caps[start] = stop
            bound = max(stop - start for start, stop in caps.items())
            if bound < 1:
                raise ValueError(f"no memory-feasible segment on rank {rank}")
            upper[rank] = bound
            if all(
                stop == min(start + bound, num_layers) for start, stop in caps.items()
            ):
                continue
            # Select exactly one feasible start for this stage. Earlier integer
            # lengths fix its start; the memory table bounds its end.
            choices = {}
            for start, stop in caps.items():
                if stop > start:
                    choices[start] = len(lower)
                    lower.append(0)
                    upper.append(1)
                    integral.append(1)
                    objective.append(0.0)
            constraint([(v, 1) for v in choices.values()], 1, 1)
            constraint(
                [(k, 1) for k in range(rank)] + [(v, -s) for s, v in choices.items()],
                0,
                0,
            )
            constraint(
                [(k, 1) for k in range(rank + 1)]
                + [(v, -caps[s]) for s, v in choices.items()],
                ub=0,
            )

    matrix = coo_matrix((coefficients, (rows, cols)), shape=(len(lo), len(lower)))
    result = milp(
        np.asarray(objective),
        integrality=integral,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix.tocsc(), lo, hi),
        options={"mip_rel_gap": 0},
    )
    if not result.success:
        raise ValueError(f"no certified optimal partition: {result.message}")
    parts = [int(round(v)) for v in result.x[:pp]]
    if sum(parts) != num_layers or (
        fits
        and any(
            not fits(r, end - parts[r], end) for r, end in enumerate(accumulate(parts))
        )
    ):
        raise ArithmeticError("solver returned invalid partition")
    mean = replay(
        batches, parts, concurrency, inflight, max_active_requests=max_active_requests
    )["mean_ttft_ms"]
    if not math.isclose(mean, result.fun, abs_tol=1e-6, rel_tol=1e-7):
        raise ArithmeticError("solver objective disagrees with earliest-time replay")
    return parts, mean


def batch_schedule(pattern: str, requests: int) -> list[tuple[int, int]]:
    """Repeat a prescribed list of (count, prompt length), clipping the last batch."""
    shapes = []
    for part in pattern.split(","):
        count, tokens = map(int, part.split("x"))
        if min(count, tokens) < 1:
            raise ValueError("batch count and prompt tokens must be positive")
        shapes.append((count, tokens))
    if requests < 1:
        raise ValueError("request count must be positive")
    result = []
    repeated = cycle(shapes)
    while requests:
        count, tokens = next(repeated)
        count = min(count, requests)
        result.append((count, tokens))
        requests -= count
    return result


def observed_schedule(records, requests, concurrency, settings, prompt_tokens=64):
    """Pack the assumed workload into the largest observed sizes that fit exactly."""
    from vllm.distributed.pp_partition import _keep_record
    from vllm.distributed.pp_shape_cost import batch_shape_key

    if requests < 1 or concurrency < 1:
        raise ValueError("requests and concurrency must be positive")
    sizes = set()
    for row in records[0]:
        if not _keep_record(row, "prefill", 0):
            continue
        shape = batch_shape_key(row)
        n = len(shape)
        if (
            n <= min(concurrency, settings["max_num_seqs"])
            and prompt_tokens <= settings["max_model_len"]
            and n * prompt_tokens <= settings["max_num_batched_tokens"]
            and shape == ((prompt_tokens, 0, prompt_tokens),) * n
        ):
            sizes.add(n)
    # A greedy choice alone can strand the tail (e.g. widths 2/3, four requests).
    widths = sorted(sizes, reverse=True)
    choice = [0] * (requests + 1)
    for total in range(1, requests + 1):
        choice[total] = next(
            (w for w in widths if w == total or (w < total and choice[total - w])),
            0,
        )
    if not choice[requests]:
        raise ValueError(
            f"measured batch sizes {widths} cannot cover {requests} requests"
        )
    schedule = []
    remaining = requests
    while remaining:
        width = choice[remaining]
        schedule.append((width, prompt_tokens))
        remaining -= width
    return schedule


def calibrate(records, shape):
    """Fit fixed + layers * marginal, conditioned on a measured pure-prefill shape."""
    from vllm.distributed.pp_layer_cost import measured_layer_rank_costs
    from vllm.distributed.pp_partition import _comm_ms, _compute_ms, _keep_record
    from vllm.distributed.pp_shape_cost import batch_shape_key

    count, length = shape
    target = ((length, 0, length),) * count
    selected = {}
    for rank, rows in records.items():
        selected[rank] = [
            row
            for row in rows
            if _keep_record(row, "prefill", 0) and batch_shape_key(row) == target
        ]
        if not selected[rank]:
            raise ValueError(
                f"no matched non-warmup prefill sample for {shape}, rank {rank}"
            )
        if any(row.get("profile_device_id", rank) != rank for row in selected[rank]):
            raise ValueError("expected profiling devices in their original stage order")

    def step_ids(rows):
        return Counter(
            (r.get("trace_session"), r["step"], r.get("batch_id")) for r in rows
        )

    reference = step_ids(selected[0])
    if any(n != 1 for n in reference.values()) or any(
        step_ids(rows) != reference for rows in selected.values()
    ):
        raise ValueError("shape observations are not paired across all stages")
    costs = measured_layer_rank_costs([selected], workload="prefill", warmup_steps=0)
    layers = sum(c.n_layers for c in costs)
    start = 0
    stages = []
    for r, c in enumerate(costs):
        # The existing cost model assigns embeddings and heads to their true roles.
        measured = _compute_ms(costs, r, c.n_layers, start, layers)
        fixed = measured - c.n_layers * c.t_layer_ms
        if fixed < -1e-8 or not math.isfinite(fixed):
            raise ValueError(f"missing or invalid endpoint timing for rank {r}")
        stages.append(StageCost(max(0.0, fixed), c.t_layer_ms))
        start += c.n_layers
    return (
        Batch(
            count,
            count * length,
            tuple(stages),
            tuple(_comm_ms(costs, rank) for rank in range(len(costs) - 1)),
        ),
        [c.n_steps for c in costs],
    )


def main(argv=None):
    from vllm.distributed.pp_memory import resolve_memory_profile
    from vllm.distributed.pp_partition import require_complete_traces

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument(
        "--hetero-plan", type=Path, help="Verify the bound live profile before planning"
    )
    parser.add_argument("--requests", type=int, default=150)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument(
        "--batch-pattern",
        required=True,
        help="Use e.g. 3x64,1x64, or auto to pack observed 64-token shapes",
    )
    parser.add_argument(
        "--inflight", type=int, help="max batches in flight (default: PP size)"
    )
    parser.add_argument("--compare", action="append", default=[], metavar="12,12,12,12")
    parser.add_argument("--memory-profile", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    expected_pp = None
    if args.hetero_plan:
        from vllm.distributed.pp_profile import _load_bound_manifest, _load_topology

        topology = _load_topology(args.hetero_plan)
        _load_bound_manifest(args.trace_dir, topology)
        expected_pp = len(topology["stages"])
    records = require_complete_traces(args.trace_dir, expected_pp)
    pp = len(records)
    inflight = pp if args.inflight is None else args.inflight
    memory = resolve_memory_profile(args.memory_profile, args.trace_dir)
    if memory is None:
        raise ValueError("TTFT planning requires a memory profile")
    profiled = [
        records[r][0]["end_layer"] - records[r][0]["start_layer"] for r in range(pp)
    ]
    total_layers = sum(profiled)
    memory.validate_dimensions(total_layers, pp)
    settings = memory.serving_config
    if args.batch_pattern == "auto":
        schedule = observed_schedule(records, args.requests, args.concurrency, settings)
    else:
        schedule = batch_schedule(args.batch_pattern, args.requests)
    for n, t in schedule:
        if (
            n * t > settings["max_num_batched_tokens"]
            or t > settings["max_model_len"]
            or n > settings["max_num_seqs"]
        ):
            raise ValueError("prescribed batch exceeds serving configuration")
    profile = {shape: calibrate(records, shape) for shape in dict.fromkeys(schedule)}
    batches = [profile[s][0] for s in schedule]
    limits = dict(
        concurrency=args.concurrency,
        inflight=inflight,
        max_active_requests=settings["max_num_seqs"],
    )

    def fits(rank, start, end):
        return memory.fits(rank, start, end, pp)

    best, mean = solve(batches, total_layers, fits=fits, **limits)
    report = dict(
        objective="minimum mean request TTFT under fixed batch membership",
        assumptions=dict(
            output_tokens=1,
            feedback_delay_ms=0,
            arrival_policy="immediate closed-loop refill; first C at zero",
            batch_policy="prescribed FIFO full prompts; no chunking",
            stage_cost="shape-specific mean residual + layers * mean layer time",
            transport="independent FIFO link per hop, overlaps compute",
            memory="supplied profile envelope",
            live_validation=False,
        ),
        trace_dir=str(args.trace_dir),
        memory_profile=str(
            args.memory_profile or args.trace_dir / "pp_memory_profile.json"
        ),
        **limits,
        requests=args.requests,
        batch_pattern=args.batch_pattern,
        schedule_policy=(
            "largest measured 64-token batch fitting limits and coverable remainder"
            if args.batch_pattern == "auto"
            else "repeat prescribed batch sizes; truncate final batch"
        ),
        solver="scipy.optimize.milp / HiGHS",
        calibration=[
            dict(**asdict(b), samples_per_rank=counts) for b, counts in profile.values()
        ],
        optimum=replay(batches, best, **limits),
        comparisons=[],
    )
    for parts in [profiled, *[list(map(int, s.split(","))) for s in args.compare]]:
        if len(parts) != pp or min(parts) < 1 or sum(parts) != total_layers:
            raise ValueError(f"invalid comparison split {parts}")
        if any(
            not fits(r, end - parts[r], end) for r, end in enumerate(accumulate(parts))
        ):
            raise ValueError(
                f"comparison split exceeds supplied memory bounds: {parts}"
            )
        report["comparisons"].append(replay(batches, parts, **limits))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for comparison in report["comparisons"]:
        print(
            f"comparison {comparison['partition']}: {comparison['mean_ttft_ms']:.4f} ms"
        )
    print(f"optimum {best}: {mean:.4f} ms")
    print("重新启动服务时使用 --layers " + ",".join(map(str, best)))


if __name__ == "__main__":
    main()
