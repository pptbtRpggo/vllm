# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrate closed-loop PP service times on ordinary serving event records."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import accumulate
from statistics import fmean

from vllm.distributed.pp_closed_loop import (
    DispatchLags,
    Durations,
    HostTiming,
    IngressPattern,
    Limits,
    RequestSize,
    parse_workload,
    simulate,
)
from vllm.distributed.pp_closed_loop_plan import (
    TimingScenario,
    _phase,
    measured_batch_widths,
    profile_cost,
    serving_limits,
)
from vllm.distributed.pp_dispatch_clock import fit_dispatch_lags
from vllm.distributed.pp_memory import resolve_memory_profile
from vllm.distributed.pp_partition import require_complete_traces
from vllm.distributed.pp_partition_search import rank_partitions


def _time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def ingress_from_wave(clocks, reference_c, concurrency, count):
    """Keep relative inlet delays. Simulated completions trigger future sends."""
    if not clocks or min(reference_c, concurrency, count) < 1:
        raise ValueError("expected positive concurrency, request count and clock rows")
    if any(
        len(row) != 4
        or not all(_time(x) for x in row)
        or not row[0] <= row[1] <= row[2] <= row[3]
        for row in clocks
    ) or any(a[0] > b[0] for a, b in zip(clocks, clocks[1:])):
        raise ValueError("invalid client send, ready, first, or completion times")
    source = min(reference_c, len(clocks))
    completions = sorted(row[3] for row in clocks)
    if any(row[0] + 1e-6 < done for row, done in zip(clocks[source:], completions)):
        raise ValueError("client sends exceed the stated reference concurrency")
    initial = min(concurrency, count)
    offsets = [row[0] - clocks[0][0] for row in clocks[:source]]
    mean_gap = offsets[-1] / (source - 1) if source > 1 else 0.0
    sends = offsets[:initial] + [
        offsets[-1] + j * mean_gap for j in range(1, initial - source + 1)
    ]
    delays = [row[1] - row[0] for row in clocks]
    if count > initial and len(delays) == source:
        raise ValueError("reference wave contains no refill delay for this workload")
    refill = delays[source:]
    return IngressPattern(
        tuple(sends),
        tuple(delays[min(i, source - 1)] for i in range(initial))
        + tuple(refill[j % len(refill)] for j in range(count - initial)),
    )


@dataclass(frozen=True)
class ServiceSample:
    phase: str
    start: float
    returned: float
    times: Durations


def wave_samples(wave, layers, sizes: list[RequestSize], limits: Limits, cost):
    """Reconstruct query and context lengths, including partial prompt chunks."""
    clocks = wave["client_send_ready_first_done_ms"]
    if len(clocks) != len(sizes):
        raise ValueError("calibration requires client times for every request")
    ingress_from_wave(clocks, limits.concurrency, limits.concurrency, len(sizes))
    consumed = [0] * len(sizes)
    generated = [0] * len(sizes)
    last_token_returned = [0.0] * len(sizes)
    samples: list[ServiceSample] = []
    for batch in wave["batches"]:
        start, returned = batch["dispatch_ms"], batch["return_ms"]
        if (
            not _time(start)
            or not _time(returned)
            or start > returned
            or (
                samples
                and (start < samples[-1].start or returned < samples[-1].returned)
            )
        ):
            raise ValueError("expected ordered dispatches and FIFO result returns")
        if (
            len(samples) >= limits.inflight
            and samples[-limits.inflight].returned > start + 1e-6
        ):
            raise ValueError("observed batch exceeds the configured in-flight limit")
        shape = []
        members = set()
        for i, q in batch["scheduled"]:
            if type(i) is not int or not 0 <= i < len(sizes) or i in members:
                raise ValueError("invalid or duplicate scheduled request")
            if type(q) is not int or q < 1 or generated[i] >= sizes[i].output:
                raise ValueError("invalid token count or dispatch after completion")
            remaining = max(0, sizes[i].prompt - consumed[i])
            if not remaining and start + 1e-6 < last_token_returned[i]:
                raise ValueError("decode dispatched before its previous token returned")
            if q > (remaining or 1) or (
                remaining
                and limits.long_prefill_token_threshold
                and q > limits.long_prefill_token_threshold
            ):
                raise ValueError("query exceeds remaining prompt, chunk or decode step")
            if clocks[i][1] > start + 1e-6:
                raise ValueError("request dispatched before arrival at engine")
            members.add(i)
            shape.append((q, consumed[i], min(q, remaining)))
            consumed[i] += q
            if consumed[i] >= sizes[i].prompt:
                generated[i] += 1
                last_token_returned[i] = returned
                if generated[i] == 1 and returned > clocks[i][2] + 1e-6:
                    raise ValueError("first token received before its batch returned")
                if generated[i] == sizes[i].output and returned > clocks[i][3] + 1e-6:
                    raise ValueError(
                        "request completed before its final batch returned"
                    )
        if (
            not shape
            or len(shape) > limits.max_seqs
            or sum(s[0] for s in shape) > limits.token_budget
        ):
            raise ValueError("calibration batch violates serving limits")
        batch_shape = tuple(shape)
        samples.append(
            ServiceSample(
                _phase(batch_shape), start, returned, cost(layers, batch_shape)
            )
        )
    if generated != [r.output for r in sizes]:
        raise ValueError("incomplete calibration token history")
    return samples


def scaled_cost(cost, scales):
    def effective(layers, shape):
        t = cost(layers, shape)
        factor = scales.get(_phase(shape), 1.0)
        return Durations(tuple(factor * v for v in t.stages), t.links)

    return effective


def _ends(start, durations, free):
    times = []
    for cost, available in zip(durations, free, strict=True):
        start = max(start, available) + cost
        times.append(start)
    return times


def fit_scales(samples, host):
    """Fit positive compute scales. Keep link service and host timing separate."""
    if not samples:
        raise ValueError("empty service calibration")
    resources = 2 * len(samples[0].times.stages) - 1
    phases = [
        p for p in ("prefill", "mixed", "decode") if any(s.phase == p for s in samples)
    ]

    def loss(scales):
        # A retired batch has released every resource. Keep a compact prefix
        # of already retired work and replay only the usually short live suffix.
        retired = [0.0] * resources
        pending: deque[tuple[float, list[float], float]] = deque()
        errors = []
        for s in samples:
            while pending and pending[0][2] <= s.start:
                start, durations, returned = pending.popleft()
                retired = [min(t, returned) for t in _ends(start, durations, retired)]
            free = retired
            for start, durations, _ in pending:
                free = _ends(start, durations, free)
            durations = [t * scales[s.phase] for t in s.times.stages]
            intervals = [0.0] * resources
            intervals[::2], intervals[1::2] = durations, s.times.links
            start = s.start + host.input_to_stage_ms
            last = _ends(start, intervals, free)[-1]
            est = last + host.retire_ms + getattr(host, f"{s.phase}_result_ms")
            errors.append(abs(est - s.returned))
            pending.append((start, intervals, s.returned))
        return fmean(errors)

    scales = dict.fromkeys(phases, 1.0)
    for step in (1.0, 0.25, 0.0625):
        for ph in phases:
            trials = [scales | {ph: scales[ph] * 2 ** (j * step)} for j in range(-3, 4)]
            scales = min(trials, key=lambda v: (loss(v), abs(math.log(v[ph]))))
    return scales


@dataclass(frozen=True)
class CalibrationWave:
    partition: tuple[int, ...]
    label: str
    weight: float
    clocks: list
    host: HostTiming
    scales: dict[str, float]
    dispatch_lags: DispatchLags | None = None
    dispatch_samples: dict[str, int] | None = None


def _nonnegative_line(xs, ys):
    mx, my = fmean(xs), fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum(
        (x - mx) ** 2 for x in xs
    )
    if slope <= 0:
        return max(0.0, my), 0.0
    if my - mx * slope < 0:
        return 0.0, max(
            0.0, sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
        )
    return my - mx * slope, slope


def _width_cost(base, floor, records, pp):
    from collections import defaultdict

    from vllm.distributed.pp_partition import _keep_record
    from vllm.distributed.pp_shape_cost import batch_shape_key

    def uniform(shape):
        first = shape[0]
        if first[0] == first[2] and all(t == first for t in shape):
            return first
        return None

    widths = defaultdict(set)
    for row in records[0]:
        if _keep_record(row, "all", 0):
            shape = batch_shape_key(row)
            key = uniform(shape)
            if key is not None:
                widths[key].add(len(shape))
    curves = {}
    for key, observed in widths.items():
        if len(observed) < 2:
            continue
        xs = sorted(observed)
        one = [base((1,) * pp, (key,) * w).stages for w in xs]
        two = [base((2,) * pp, (key,) * w).stages for w in xs]
        curves[key] = [
            (
                _nonnegative_line(xs, [2 * a[r] - b[r] for a, b in zip(one, two)]),
                _nonnegative_line(xs, [b[r] - a[r] for a, b in zip(one, two)]),
            )
            for r in range(pp)
        ]

    @lru_cache(maxsize=2048)
    def estimate(layers, shape):
        t = base(layers, shape)
        key, w = uniform(shape), len(shape)
        if key not in curves or w in widths[key]:
            return t
        stages = tuple(
            a + b * w + n * (c + d * w)
            for n, ((a, b), (c, d)) in zip(layers, curves[key], strict=True)
        )
        return Durations(stages, t.links)

    @lru_cache(maxsize=4096)
    def lower(rank, n):
        # The width lines and outgoing links are nonnegative. Their smallest
        # reachable width is at least one. Keep the original bound for all
        # interpolated prefill and mixed shapes.
        value = floor(rank, n)
        for rows in curves.values():
            (a, b), (c, d) = rows[rank]
            value = min(value, a + b + n * (c + d))
        return value

    return estimate, lower


class ServingCalibration:
    """Fit once and rank contiguous cuts for multiple target workloads offline."""

    def __init__(self, trace, manifest, table, host, *, fit_dispatch=False):
        cfg = manifest["engine_config"]
        full_bytes = (trace / "engine_config.json").read_bytes()
        if (
            hashlib.sha256(full_bytes).hexdigest()
            != manifest["engine_config_full_sha256"]
            or hashlib.sha256(
                (trace / "profile_manifest.json").read_bytes()
            ).hexdigest()
            != table["profile_manifest_sha256"]
        ):
            raise ValueError("calibration and device profile identity mismatch")
        full = json.loads(full_bytes)
        if (
            cfg["async_scheduling"]
            or cfg["enable_prefix_caching"]
            or not cfg["enable_chunked_prefill"]
            or cfg["tensor_parallel_size"] != 1
            or full.get("speculative_config") is not None
        ):
            raise ValueError("expected synchronous chunked PP, TP1, prefix caching off")
        self.schedule = full["scheduler_config"]
        self.max_context = cfg["max_model_len"]
        self.source_c = table["concurrency"]
        self.pp = cfg["pipeline_parallel_size"]
        self.sizes = parse_workload(table["workload"], len(table["workload"]))
        if type(self.source_c) is not int or self.source_c < 1:
            raise ValueError("invalid calibration concurrency")
        if any(r.prompt + r.output > self.max_context for r in self.sizes):
            raise ValueError("calibration workload exceeds model context")
        limits = serving_limits(self.schedule, self.source_c, self.pp)
        records = require_complete_traces(trace, self.pp)
        self.initial, base, self.coverage, floor, _ = profile_cost(records)
        self.cost, self.floor = _width_cost(base, floor, records, self.pp)
        self.widths = measured_batch_widths(records[0])
        memory = resolve_memory_profile(None, trace)
        if memory is None:
            raise ValueError("missing profile memory evidence")
        self.memory = memory
        self.total = sum(self.initial)
        self.memory.validate_dimensions(self.total, self.pp)
        hosts = (TimingScenario(1, host),) if isinstance(host, HostTiming) else host
        self.waves = []
        refs = table["references"]
        seen = set()
        for ref in refs:
            layout = tuple(ref["partition"])
            if (
                layout in seen
                or len(layout) != self.pp
                or any(type(k) is not int or k < 1 for k in layout)
                or sum(layout) != self.total
                or not ref["waves"]
                or not all(
                    self.memory.fits(i, e - k, e, self.pp)
                    for i, (e, k) in enumerate(zip(accumulate(layout), layout))
                )
            ):
                raise ValueError(
                    "invalid, duplicate or infeasible calibration partition"
                )
            seen.add(layout)
            for wave in ref["waves"]:
                samples = wave_samples(wave, layout, self.sizes, limits, self.cost)
                lags, counts = (
                    fit_dispatch_lags(wave, self.sizes, limits)
                    if fit_dispatch
                    else (None, None)
                )
                for h in hosts:
                    self.waves.append(
                        CalibrationWave(
                            layout,
                            wave["label"],
                            h.weight / (len(refs) * len(ref["waves"])),
                            wave["client_send_ready_first_done_ms"],
                            h.host,
                            fit_scales(samples, h.host),
                            lags,
                            counts,
                        )
                    )
        if not self.waves or not math.isclose(sum(w.weight for w in self.waves), 1.0):
            raise ValueError("missing waves or invalid timing weights")

    def predict(
        self, workload, concurrency, budget=None, *, exact=False, explain_batches=False
    ):
        if type(concurrency) is not int or concurrency < 1 or not workload:
            raise ValueError(
                "expected positive target concurrency and nonempty workload"
            )
        if any(
            min(r.prompt, r.output) < 1 or r.prompt + r.output > self.max_context
            for r in workload
        ):
            raise ValueError("invalid target request lengths for model context")
        limits = serving_limits(self.schedule, concurrency, self.pp)
        models = [
            (
                w,
                ingress_from_wave(w.clocks, self.source_c, concurrency, len(workload)),
                scaled_cost(self.cost, w.scales),
            )
            for w in self.waves
        ]

        def score(layout):
            return math.fsum(
                w.weight
                * simulate(
                    layout,
                    workload,
                    limits,
                    w.host,
                    cost,
                    ingress_pattern=p,
                    dispatch_lags=w.dispatch_lags,
                ).mean_ttft_ms
                for w, p, cost in models
            )

        # Each first token goes through a prompt-bearing batch on every stage and
        # hop. Scaling the whole base floor by at most one preserves the link bound.
        factor = math.fsum(
            w.weight
            * min(1.0, w.scales.get("prefill", 1.0), w.scales.get("mixed", 1.0))
            for w in self.waves
        )
        result = rank_partitions(
            self.total,
            self.pp,
            lambda r, s, e: self.memory.fits(r, s, e, self.pp),
            score,
            seed=self.initial,
            budget=budget,
            exact=exact,
            exact_limit=min(
                8192,
                max(128, 8_000_000 // (sum(r.output for r in workload) * len(models))),
            ),
            segment_floor=lambda r, s, e: max(
                0.0, self.floor(r, e - s) * factor * (1 - 1e-12)
            ),
        )
        scenarios = []
        for w, p, cost in models:
            row = dict(
                reference_partition=w.partition,
                reference_wave=w.label,
                weight=w.weight,
                compute_scales=w.scales,
                unfitted_phases=sorted(
                    {"prefill", "mixed", "decode"} - w.scales.keys()
                ),
            )
            if w.dispatch_lags is not None:
                row.update(
                    dispatch_lags_ms=asdict(w.dispatch_lags),
                    dispatch_gate_samples=w.dispatch_samples,
                )
            if explain_batches:
                replay = simulate(
                    result["partition"],
                    workload,
                    limits,
                    w.host,
                    cost,
                    ingress_pattern=p,
                    dispatch_lags=w.dispatch_lags,
                    explain_batches=True,
                )
                row.update(
                    predicted_batches=replay.batches,
                    predicted_requests=[
                        dict(send_ms=a, first_token_ms=f, complete_ms=d)
                        for a, f, d in zip(
                            replay.sent_ms, replay.first_ms, replay.done_ms, strict=True
                        )
                    ],
                )
            scenarios.append(row)
        return dict(
            **result,
            metric="mean client TTFT (ms)",
            measured_optimal=False,
            requests=len(workload),
            limits=asdict(limits),
            profile_partition=self.initial,
            reference_concurrency=self.source_c,
            reference_requests=len(self.sizes),
            ingress_extrapolated=concurrency != self.source_c
            or len(workload) != len(self.sizes),
            phase_shape_counts=self.coverage,
            measured_batch_widths=self.widths,
            timing_scenarios=scenarios,
        )
