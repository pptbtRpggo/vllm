# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline closed-loop TTFT ranking from an EdgeShard layer-and-link capture."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, astuple, dataclass, replace
from functools import cache, lru_cache
from pathlib import Path

from vllm.distributed.pp_closed_loop import (
    AdmissionTiming,
    Durations,
    HostTiming,
    Limits,
    RequestSize,
    Shape,
    simulate,
)
from vllm.distributed.pp_layer_cost import measured_layer_rank_costs
from vllm.distributed.pp_memory import resolve_memory_profile
from vllm.distributed.pp_partition import (
    _comm_ms,
    _compute_ms,
    _keep_record,
    require_complete_traces,
)
from vllm.distributed.pp_partition_search import rank_partitions
from vllm.distributed.pp_shape_cost import batch_shape_key, shape_features


@dataclass(frozen=True)
class TimingScenario:
    weight: float
    host: HostTiming
    admission: AdmissionTiming | None = None


def parse_timing_scenarios(config: dict) -> HostTiming | tuple[TimingScenario, ...]:
    """Accept a single legacy host clock or weighted empirical operating conditions."""

    def timing(kind, values):
        if not isinstance(values, dict):
            raise ValueError("timing fields must be an object")
        try:
            result = kind(**values)
        except TypeError as exc:
            raise ValueError("unknown timing field or missing coefficient") from exc
        if any(
            type(x) not in (int, float) or not math.isfinite(x) or x < 0
            for x in astuple(result)
        ):
            raise ValueError("timing durations must be finite and nonnegative")
        return result

    if not isinstance(config, dict):
        raise ValueError("expected a host timing object")
    if "scenarios" not in config:
        return timing(HostTiming, config)
    if (
        set(config) != {"scenarios"}
        or not isinstance(config["scenarios"], list)
        or not config["scenarios"]
    ):
        raise ValueError("expected a nonempty list of timing scenarios")
    scenarios = []
    for entry in config["scenarios"]:
        if (
            not isinstance(entry, dict)
            or "host" not in entry
            or set(entry) - {"weight", "host", "admission"}
        ):
            raise ValueError("invalid timing scenario fields")
        weight = entry.get("weight", 1)
        host = timing(HostTiming, entry["host"])
        admission = (
            timing(AdmissionTiming, entry["admission"])
            if entry.get("admission") is not None
            else None
        )
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("scenario weights must be finite and positive")
        scenarios.append(TimingScenario(weight, host, admission))
    scale = max(s.weight for s in scenarios)
    total = math.fsum(s.weight / scale for s in scenarios)
    return tuple(replace(s, weight=(s.weight / scale) / total) for s in scenarios)


def _phase(shape: Shape) -> str:
    prompt = sum(p for _, _, p in shape)
    queries = sum(q for q, _, _ in shape)
    return "prefill" if prompt == queries else "decode" if prompt == 0 else "mixed"


def _features(shape: Shape) -> tuple[float, ...]:
    return tuple(math.log1p(x) for x in shape_features(shape)[1:])


def measured_batch_widths(rows: list[dict]) -> dict[str, dict[int, int]]:
    """Count non-warmup dispatches by phase and request count on one rank."""
    widths: dict[str, Counter[int]] = defaultdict(Counter)
    for row in rows:
        if _keep_record(row, "all", 0):
            shape = batch_shape_key(row)
            widths[_phase(shape)][len(shape)] += 1
    return {phase: dict(sorted(counts.items())) for phase, counts in widths.items()}


def mean_ttft_resource_floor(workload, limits, host, ms_per_request, min_service):
    """Bound the sum of first-token times after subtracting client send times.

    A resource that needs at least s ms per completed prompt cannot deliver its
    j-th first token before j*s, in addition to the fixed host path. With one
    output token each refill cancels an earlier first-token time exactly.
    With decode, apply the order-statistic bound to the initial cohort only.
    """
    n = len(workload)
    c = min(n, limits.concurrency)
    fixed = host.ingress_ms + host.input_to_stage_ms + host.retire_ms + host.emit_ms
    initial_sends = host.initial_gap_ms * c * (c - 1) / 2
    if all(r.output == 1 for r in workload):
        order_sum = c * (2 * n - c + 1) / 2
        refill_lag = (n - c) * (host.client_done_ms + host.refill_ms)
        total = c * fixed + order_sum * ms_per_request - initial_sends - refill_lag
    else:
        order_sum = c * (c + 1) / 2
        first_cohort = c * fixed + order_sum * ms_per_request - initial_sends
        total = max(0, first_cohort) + (n - c) * (min_service + fixed)
    return max(0.0, total / n)


def paired_profile_batches(records):
    """Index the same non-warmup batch on each rank and check device order."""
    indexed: list[dict[tuple[str, int, str], dict]] = []
    stage_layers: list[int] = []
    for rank in range(len(records)):
        table = {}
        ranges = set()
        for row in records[rank]:
            if not _keep_record(row, "all", 0):
                continue
            if row.get("profile_device_id", rank) != rank:
                raise ValueError("closed-loop profile requires original device order")
            key = (row["trace_session"], row["step"], row["batch_id"])
            if key in table:
                raise ValueError("duplicate batch on a stage")
            table[key] = row
            ranges.add((row["start_layer"], row["end_layer"]))
        if len(ranges) != 1 or (indexed and table.keys() != indexed[0].keys()):
            raise ValueError("profile must pair all ranks for every batch")
        start, end = ranges.pop()
        if start != sum(stage_layers) or end <= start:
            raise ValueError("invalid profile layer range")
        stage_layers.append(end - start)
        indexed.append(table)

    for key, row in indexed[0].items():
        shape = batch_shape_key(row)
        for table in indexed[1:]:
            if batch_shape_key(table[key]) != shape:
                raise ValueError("batch shapes disagree across stages")
    return tuple(stage_layers), indexed


def profile_cost(records):
    """Pair the ranks by batch and train separate cost tables for each phase."""
    stage_layers, indexed = paired_profile_batches(records)
    samples: defaultdict[Shape, defaultdict[int, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for key, row in indexed[0].items():
        shape = batch_shape_key(row)
        for rank_id, table in enumerate(indexed):
            samples[shape][rank_id].append(table[key])

    curves = defaultdict(list)
    total_layers = sum(stage_layers)
    for shape, selected in samples.items():
        ranks = measured_layer_rank_costs([selected], workload="all", warmup_steps=0)
        fixed = []
        start = 0
        for i, rank in enumerate(ranks):
            ms = _compute_ms(ranks, i, rank.n_layers, start, total_layers)
            intercept = ms - rank.n_layers * rank.t_layer_ms
            if not math.isfinite(intercept) or intercept < -1e-8:
                raise ValueError("missing or invalid endpoint duration")
            fixed.append(max(0.0, intercept))
            start += rank.n_layers
        curves[_phase(shape)].append(
            (
                _features(shape),
                tuple(fixed),
                tuple(r.t_layer_ms for r in ranks),
                tuple(_comm_ms(ranks, i) for i in range(len(ranks) - 1)),
            )
        )

    @lru_cache(maxsize=2048)
    def interpolate(phase, features):
        if phase not in curves:
            raise ValueError(f"no measured {phase} batch in this capture")
        neighbors = sorted(
            (math.dist(features, row[0]), i) for i, row in enumerate(curves[phase])
        )[:3]
        if neighbors[0][0] == 0:
            return curves[phase][neighbors[0][1]][1:]
        weights = [1 / d**2 for d, _ in neighbors]
        denominator = sum(weights)
        return tuple(
            tuple(
                sum(w * x for w, x in zip(weights, col)) / denominator
                for col in zip(*(curves[phase][i][k] for _, i in neighbors))
            )
            for k in (1, 2, 3)
        )

    def cost(layers, shape):
        fixed, marginal, links = interpolate(_phase(shape), _features(shape))
        return Durations(
            tuple(f + n * m for f, n, m in zip(fixed, layers, marginal)), links
        )

    # Every first token requires one batch that processes the final prompt
    # chunk. That batch crosses all stages and links in order. Interpolation
    # uses convex weights, so the smallest anchor is a lower bound. Selecting
    # a different anchor per rank only weakens the bound.
    anchors = [*curves.get("prefill", ()), *curves.get("mixed", ())]
    if not anchors:
        raise ValueError("no measured prompt-bearing batch")

    @lru_cache(maxsize=4096)
    def service_floor(rank, layers):
        return min(
            fixed[rank]
            + layers * marginal[rank]
            + (links[rank] if rank < len(links) else 0)
            for _, fixed, marginal, links in anchors
        )

    def resource_floor_for(workload, limits, host):
        cap = min(len(workload), limits.concurrency, limits.max_seqs)
        shortest = min(r.prompt for r in workload)
        longest = max(r.prompt for r in workload)
        threshold = limits.long_prefill_token_threshold
        # When every prompt starts and finishes in one step, all possible batch
        # widths are known even though actual membership and arrival times vary.
        if (
            shortest == longest
            and all(r.output == 1 for r in workload)
            and limits.token_budget % shortest == 0
            and (not threshold or threshold >= shortest)
        ):
            costs = [
                (
                    1 / w,
                    *interpolate("prefill", _features(((shortest, 0, shortest),) * w)),
                )
                for w in range(1, min(cap, limits.token_budget // shortest) + 1)
            ]
        else:
            prompt_cap = min(
                limits.token_budget, cap * min(longest, threshold or longest)
            )
            share = max(1 / cap, shortest / prompt_cap)
            costs = [
                (share, fixed, marginal, links) for _, fixed, marginal, links in anchors
            ]
        path = sum(service_floor(r, 1) for r in range(len(stage_layers)))

        @cache
        def bound(rank, layers):
            compute = min(
                s * (fixed[rank] + layers * marginal[rank])
                for s, fixed, marginal, _ in costs
            )
            hop = (
                min(s * links[rank] for s, _, _, links in costs)
                if rank + 1 < len(stage_layers)
                else 0
            )
            # Different microbatches can occupy a stage and a link simultaneously.
            return mean_ttft_resource_floor(
                workload, limits, host, max(compute, hop), path
            )

        return bound

    return (
        tuple(stage_layers),
        cost,
        {p: len(v) for p, v in curves.items()},
        service_floor,
        resource_floor_for,
    )


def serving_limits(schedule, concurrency, pp):
    if schedule["policy"] != "fcfs" or schedule.get("scheduler_cls") not in (
        None,
        "vllm.v1.core.sched.scheduler.Scheduler",
    ):
        raise ValueError("closed-loop planner requires the FCFS vLLM scheduler")
    token_budget = schedule.get("max_num_scheduled_tokens")
    if token_budget is None:
        token_budget = schedule["max_num_batched_tokens"]
    return Limits(
        concurrency,
        token_budget,
        schedule["max_num_seqs"],
        pp,
        schedule["long_prefill_token_threshold"],
    )


def synchronized_cohort_cost(initial, workload, limits, host, cost):
    """Exact separable TTFT when a whole closed-loop cohort stays in one batch.

    profile_cost supplies separable stage costs and shape-dependent link costs.
    With simultaneous initial sends and refills, every member of a homogeneous
    cohort receives its first token together and completes its decode together.
    Requests waiting behind a full cohort also pay its entire service time.
    """
    c = min(len(workload), limits.concurrency)
    width = min(c, limits.max_seqs)
    prompt = workload[0].prompt
    if (
        host != HostTiming()
        or any(w != workload[0] for w in workload)
        or limits.token_budget < width * prompt
        or 0 < limits.long_prefill_token_threshold < prompt
    ):
        return None
    n = len(workload)
    full, tail = divmod(n, width)
    samples = [
        (count * size / n, ((prompt, 0, prompt),) * size)
        for size, count in ((width, full), (tail, 1))
        if size and count
    ]
    # Cohort h starts with request h*width. A later request i waits for
    # this cohort if it was already sent when the cohort began. Because
    # completion i triggers send i+c, these are exactly the request indices
    # in [(h+1)*width, min(n, h*width+c)).
    waiting_share = sum(min(n - (h + 1) * width, c - width) for h in range(full)) / n
    if waiting_share:
        samples.append((waiting_share, ((prompt, 0, prompt),) * width))
        samples.extend(
            (waiting_share, ((1, prompt + step, 0),) * width)
            for step in range(workload[0].output - 1)
        )

    @cache
    def contribution(rank, n_layers):
        layers = (*initial[:rank], n_layers, *initial[rank + 1 :])
        total = 0.0
        for share, shape in samples:
            span = cost(layers, shape)
            link = span.links[rank] if rank < len(span.links) else 0.0
            total += share * (span.stages[rank] + link)
        return total

    return contribution


def plan_from_profile(
    trace: Path,
    manifest: dict,
    workload: list[RequestSize],
    concurrency: int,
    host: HostTiming | tuple[TimingScenario, ...],
    budget: int | None = None,
    *,
    explain_batches: bool = False,
    exact: bool = False,
) -> dict:
    cfg = manifest["engine_config"]
    if not workload or any(min(r.prompt, r.output) < 1 for r in workload):
        raise ValueError("closed-loop planning requires positive request lengths")
    if (
        cfg["async_scheduling"]
        or cfg["enable_prefix_caching"]
        or not cfg["enable_chunked_prefill"]
        or cfg["tensor_parallel_size"] != 1
    ):
        raise ValueError("expected synchronous, chunked TP1 PP with prefix cache off")
    if any(r.prompt + r.output > cfg["max_model_len"] for r in workload):
        raise ValueError("request exceeds profiled maximum context length")
    pp = cfg["pipeline_parallel_size"]
    config_bytes = (trace / "engine_config.json").read_bytes()
    if (
        hashlib.sha256(config_bytes).hexdigest()
        != manifest["engine_config_full_sha256"]
    ):
        raise ValueError("captured full engine config SHA mismatch")
    full = json.loads(config_bytes)
    if full.get("speculative_config") is not None:
        raise ValueError("speculative decoding is outside the closed-loop cost model")
    limits = serving_limits(full["scheduler_config"], concurrency, pp)
    memory = resolve_memory_profile(None, trace)
    if memory is None:
        raise ValueError("missing profile memory evidence")
    records = require_complete_traces(trace, pp)
    initial, cost, coverage, floor, resource_floor_for = profile_cost(records)
    total = sum(initial)
    memory.validate_dimensions(total, pp)
    scenarios = (TimingScenario(1, host),) if isinstance(host, HostTiming) else host
    if (
        not scenarios
        or not math.isclose(math.fsum(s.weight for s in scenarios), 1.0)
        or any(not math.isfinite(s.weight) or s.weight <= 0 for s in scenarios)
    ):
        raise ValueError("expected normalized positive scenario weights")
    # Only the earliest possible arrival overhead may contribute to a lower bound.
    # Within a scenario each refill is triggered by that partition's own completion.
    floor_clocks = [
        replace(s.host, ingress_ms=min(s.admission.initial_ms, s.admission.refill_ms))
        if s.admission
        else s.host
        for s in scenarios
    ]
    resource_floors = [resource_floor_for(workload, limits, h) for h in floor_clocks]
    cohort_cost = (
        synchronized_cohort_cost(initial, workload, limits, scenarios[0].host, cost)
        if exact and len(scenarios) == 1 and scenarios[0].admission is None
        else None
    )
    if cohort_cost and workload[0].output > 1 and "decode" not in coverage:
        raise ValueError("no measured decode batch in this capture")

    def score(parts):
        if cohort_cost:
            return math.fsum(cohort_cost(r, n) for r, n in enumerate(parts))
        return math.fsum(
            s.weight
            * simulate(
                parts, workload, limits, s.host, cost, admission=s.admission
            ).mean_ttft_ms
            for s in scenarios
        )

    def segment_floor(rank, start, end):
        if cohort_cost is not None:
            value = cohort_cost(rank, end - start)
            # Leave room for rounding when summing the positive terms in a
            # different order in the prefix and suffix lower bounds.
            return max(0.0, value - math.ulp(value) * 8 * pp)
        ms = floor(rank, end - start)
        if rank == 0:
            ms += math.fsum(
                s.weight
                * (h.ingress_ms + h.input_to_stage_ms + h.retire_ms + h.emit_ms)
                for s, h in zip(scenarios, floor_clocks)
            )
        return ms

    result = dict(
        **rank_partitions(
            total,
            pp,
            lambda r, s, e: memory.fits(r, s, e, pp),
            score,
            seed=initial,
            budget=budget,
            exact_limit=min(
                8192, max(128, 8_000_000 // sum(r.output for r in workload))
            ),
            segment_floor=segment_floor,
            bottleneck_floor=lambda r, start, end: math.fsum(
                s.weight * bound(r, end - start)
                for s, bound in zip(scenarios, resource_floors)
            ),
            exact=exact,
        ),
        metric="mean client TTFT (ms)",
        measured_optimal=False,
        phase_shape_counts=coverage,
        measured_batch_widths=measured_batch_widths(records[0]),
        limits=asdict(limits),
        requests=len(workload),
        profile_partition=initial,
        used_synchronized_cohort_cost=cohort_cost is not None,
        assumptions=[
            "FCFS, no KV preemption",
            "available native PP slots can dispatch ready requests",
            "FIFO stage and hop resources",
            "homogeneous decoder layer cost on each rank",
            "within-phase interpolation; nearest profiles at domain edges",
        ],
    )
    if isinstance(host, HostTiming):
        result["host_timing_ms"] = asdict(host)
    else:
        result["timing_scenarios"] = [asdict(s) for s in scenarios]
    if explain_batches:
        for i, s in enumerate(scenarios):
            detail = (
                result
                if isinstance(host, HostTiming)
                else result["timing_scenarios"][i]
            )
            replay = simulate(
                result["partition"],
                workload,
                limits,
                s.host,
                cost,
                admission=s.admission,
                explain_batches=True,
            )
            detail["predicted_batches"] = replay.batches
            detail["predicted_requests"] = [
                dict(send_ms=start, first_token_ms=f, complete_ms=d)
                for start, f, d in zip(replay.sent_ms, replay.first_ms, replay.done_ms)
            ]
            detail["predicted_mean_ttft_ms"] = replay.mean_ttft_ms
    return result
