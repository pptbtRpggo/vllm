# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Discrete event model of synchronous, chunked, closed-loop pipeline serving.

One request depends on its preceding sample. Distinct batches can occupy
different stages concurrently. All times are relative to client wave start.
The cost function supplies stage compute and per-hop transfer, in milliseconds.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass
from itertools import combinations
from statistics import fmean, median


@dataclass(frozen=True)
class RequestSize:
    prompt: int
    output: int


def parse_workload(rows: list[dict], expected_count: int) -> list[RequestSize]:
    """Read one pair of token lengths per request in client send order."""
    if not isinstance(rows, list) or not rows or len(rows) != expected_count:
        raise ValueError("request length list must match the number of requests")
    sizes = []
    for i, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or row.keys() != {"prompt", "output"}
            or any(type(n) is not int or n < 1 for n in row.values())
        ):
            raise ValueError(
                f"request {i} requires positive integer prompt and output lengths"
            )
        sizes.append(RequestSize(row["prompt"], row["output"]))
    return sizes


@dataclass(frozen=True)
class Limits:
    concurrency: int
    token_budget: int
    max_seqs: int
    inflight: int
    long_prefill_token_threshold: int = 0


@dataclass(frozen=True)
class HostTiming:
    initial_gap_ms: float = 0
    ingress_ms: float = 0
    admit_gap_ms: float = 0
    dispatch_ms: float = 0
    input_to_stage_ms: float = 0
    retire_ms: float = 0
    emit_ms: float = 0
    emit_gap_ms: float = 0
    client_done_ms: float = 0
    refill_ms: float = 0
    after_result_ms: float = 0
    poll_ms: float = 0
    prefill_result_ms: float = 0
    mixed_result_ms: float = 0
    decode_result_ms: float = 0


@dataclass(frozen=True)
class IngressPattern:
    """Client offsets for the initial cohort and send-to-inbox delays for all.

    Delays can come from a different partition. Each refill's send time still
    depends on the simulated HTTP completion of the partition being scored.
    """

    initial_send_ms: tuple[float, ...]
    ready_delay_ms: tuple[float, ...]


@dataclass(frozen=True)
class AdmissionTiming:
    """Send-to-inbox milliseconds within an initial or completion-triggered burst."""

    initial_ms: float
    initial_per_position_ms: float
    refill_ms: float
    refill_per_other_completion_ms: float
    refill_per_position_ms: float


@dataclass(frozen=True)
class DispatchLags:
    """Delay from the last prerequisite for a nonempty dispatch, in ms."""

    input: float = 0
    sampled_token: float = 0
    prior_dispatch: float = 0
    free_pipeline_slot: float = 0


@dataclass(frozen=True)
class PipelineFillWindow:
    """One interval between scheduler calls before any result has returned.

    Width refers to the previous dispatch. Arrivals and their prompt tokens
    count newly registered requests, including ones still waiting for budget.
    """

    width: int
    elapsed_ms: float
    arrivals: int
    prompt_tokens: int
    burst_ended: bool = False


@dataclass(frozen=True)
class PipelineFillTiming:
    """Host clock for an initial burst before the first pipeline retirement.

    Approximate arrivals in the engine inbox by a rate. The scheduler drains
    that inbox at the next dispatch, so several requests can become visible
    together. The CPU gap depends on the width of the batch just submitted.
    """

    initial_admit_gap_ms: float
    single_dispatch_ms: float
    extra_request_ms: float
    initial_prompt_token_ms: float = 0.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(v) or v < 0 for v in astuple(self)):
            raise ValueError("pipeline fill timings must be finite and nonnegative")

    @classmethod
    def fit(cls, windows: Sequence[PipelineFillWindow]) -> PipelineFillTiming:
        """Estimate shared timing coefficients without using a TTFT label.

        A blocked host can introduce a large gap even for a small batch.
        Use median pair slopes and a median intercept to limit its impact.
        Only fit the admission rate where the incoming burst has not ended.
        """
        ingress = []
        dispatch = []
        for window in windows:
            count = window.arrivals
            if (
                type(window.width) is not int
                or window.width < 1
                or not math.isfinite(window.elapsed_ms)
                or window.elapsed_ms <= 0
                or type(count) is not int
                or count < 0
                or type(window.prompt_tokens) is not int
                or window.prompt_tokens < count
                or (not count and window.prompt_tokens)
            ):
                raise ValueError("invalid pipeline fill window")
            dispatch.append((window.width - 1, window.elapsed_ms))
            if count and not window.burst_ended:
                ingress.append(
                    (window.prompt_tokens / count, window.elapsed_ms / count)
                )
        if not ingress:
            raise ValueError("need uncensored inbox arrivals during pipeline fill")

        def robust_line(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
            slopes = [
                (b - a) / (v - u)
                for (u, a), (v, b) in combinations(points, 2)
                if u != v
            ]
            slope = max(0.0, median(slopes)) if slopes else 0.0
            intercept = max(0.0, median(y - slope * x for x, y in points))
            return intercept, slope

        gap, per_token = robust_line(ingress)
        single, extra = robust_line(dispatch)
        return cls(gap, single, extra, per_token)


Shape = tuple[tuple[int, int, int], ...]  # scheduled, preceding, prefill tokens


@dataclass(frozen=True)
class Durations:
    stages: tuple[float, ...]
    links: tuple[float, ...]
    # For blocking Gloo, measured through work.wait(), excluding the DONE ACK.
    # None preserves the independent-link model for other transports.
    sender_ms: tuple[float, ...] | None = None


@dataclass
class Simulation:
    sent_ms: list[float]
    first_ms: list[float]
    done_ms: list[float]
    widths: list[int]
    batches: list[dict] | None = None

    @property
    def ttft_ms(self) -> list[float]:
        return [f - a for f, a in zip(self.first_ms, self.sent_ms)]

    @property
    def mean_ttft_ms(self) -> float:
        return fmean(self.ttft_ms)


def simulate(
    layers: tuple[int, ...],
    workload: Sequence[RequestSize],
    limits: Limits,
    host: HostTiming,
    cost: Callable[[tuple[int, ...], Shape], Durations],
    *,
    admission: AdmissionTiming | None = None,
    ingress_pattern: IngressPattern | None = None,
    observed_arrivals: Sequence[tuple[float, float]] | None = None,
    dispatch_ticks: Sequence[float] | None = None,
    dispatch_lags: DispatchLags | None = None,
    fill_timing: PipelineFillTiming | None = None,
    explain_batches: bool = False,
) -> Simulation:
    """Replay a workload with FIFO links and optional blocking Gloo workers.

    Observed (client send, scheduler admit) times and dispatch starts are
    optional diagnostic inputs. Predictions for unseen cuts must omit them.
    The scheduler models FIFO, chunked prompts, and ready running requests
    ahead of new prompts. No prefix sharing, speculation, or preemption.
    """
    if (
        not workload
        or not layers
        or any(
            type(v) is not int or v < 1
            for v in (
                *layers,
                limits.concurrency,
                limits.token_budget,
                limits.max_seqs,
                limits.inflight,
                *(v for r in workload for v in astuple(r)),
            )
        )
    ):
        raise ValueError("positive layer counts, limits and request sizes required")
    if (
        type(limits.long_prefill_token_threshold) is not int
        or limits.long_prefill_token_threshold < 0
    ):
        raise ValueError("long_prefill_token_threshold must be a nonnegative integer")
    if any(not math.isfinite(v) or v < 0 for v in astuple(host)):
        raise ValueError("host delays must be finite and nonnegative")
    n = len(workload)
    cohort = min(n, limits.concurrency)
    if fill_timing is not None and any(
        option is not None
        for option in (
            admission,
            ingress_pattern,
            observed_arrivals,
            dispatch_ticks,
            dispatch_lags,
        )
    ):
        raise ValueError("pipeline fill timing requires the default event clock")
    if dispatch_lags is not None and (
        dispatch_ticks is not None
        or limits.max_seqs < cohort
        or any(not math.isfinite(v) or v < 0 for v in astuple(dispatch_lags))
    ):
        raise ValueError(
            "invalid dispatch lags, observed ticks, or active-sequence cap"
        )
    if admission is not None and (
        observed_arrivals is not None
        or ingress_pattern is not None
        or any(not math.isfinite(v) or v < 0 for v in astuple(admission))
    ):
        raise ValueError("invalid or conflicting admission timing")
    if ingress_pattern is not None and (
        observed_arrivals is not None
        or len(ingress_pattern.initial_send_ms) != cohort
        or len(ingress_pattern.ready_delay_ms) != n
        or any(
            not math.isfinite(v) or v < 0
            for times in (
                ingress_pattern.initial_send_ms,
                ingress_pattern.ready_delay_ms,
            )
            for v in times
        )
        or any(
            a > b
            for a, b in zip(
                ingress_pattern.initial_send_ms, ingress_pattern.initial_send_ms[1:]
            )
        )
    ):
        raise ValueError("invalid or conflicting client-to-inbox timing pattern")
    sent = [math.nan] * n
    first = [math.nan] * n
    done = [math.nan] * n
    consumed = [0] * n
    generated = [0] * n
    # Arrival events sort by time, then by request index for simultaneous arrivals.
    arrivals: list[tuple[float, int]] = []
    inflight: deque[tuple[float, list[int]]] = deque()
    waiting: deque[int] = deque()
    running: list[tuple[int, int]] = []
    admission_order = [0] * n
    admitted = 0
    free = [0.0] * (2 * len(layers) - 1)
    widths: list[int] = []
    batches: list[dict] | None = [] if explain_batches else None
    retired_batches = 0
    ready_since = [0.0] * n if dispatch_lags is not None else None
    last_dispatch = -math.inf
    released_slots: deque[float] = deque()
    dispatch_pending = False
    now = dispatch_ready = admit_ready = emit_ready = 0.0
    active = issued = complete = 0

    def issue(when: float, completions: int = 0, position: int = 0) -> None:
        nonlocal issued, admit_ready
        sent[issued] = when
        if admission is not None:
            if completions:
                delay = (
                    admission.refill_ms
                    + admission.refill_per_other_completion_ms * (completions - 1)
                    + admission.refill_per_position_ms * position
                )
            else:
                delay = (
                    admission.initial_ms + admission.initial_per_position_ms * issued
                )
            admit = when + delay
        elif ingress_pattern is None:
            admit = max(when + host.ingress_ms, admit_ready)
            gap = host.admit_gap_ms
            if fill_timing is not None and issued < cohort:
                # The serial front end must finish processing this prompt
                # before it becomes visible at a subsequent queue drain.
                admit += workload[issued].prompt * fill_timing.initial_prompt_token_ms
                if issued + 1 < cohort:
                    gap = fill_timing.initial_admit_gap_ms
            admit_ready = admit + gap
        else:
            admit = when + ingress_pattern.ready_delay_ms[issued]
        heapq.heappush(arrivals, (admit, issued))
        issued += 1

    if observed_arrivals is None:
        for i in range(cohort):
            issue(
                ingress_pattern.initial_send_ms[i]
                if ingress_pattern is not None
                else i * host.initial_gap_ms
            )
    else:
        if len(observed_arrivals) != n:
            raise ValueError("one observed arrival per request required")
        for i, (start, admit) in enumerate(observed_arrivals):
            if not (math.isfinite(admit) and 0 <= start <= admit):
                raise ValueError("invalid client send / engine admit")
            sent[i] = start
            heapq.heappush(arrivals, (admit, i))
        issued = n

    ticks = iter(dispatch_ticks or ())
    tick = next(ticks, math.inf)
    if dispatch_ticks is not None and (
        not dispatch_ticks
        or any(not math.isfinite(t) or t < 0 for t in dispatch_ticks)
        or any(a > b for a, b in zip(dispatch_ticks, dispatch_ticks[1:]))
    ):
        raise ValueError("expected ordered, finite observed dispatch times")

    while complete < n:
        while inflight and inflight[0][0] <= now:
            if dispatch_lags is not None:
                released_slots.append(now)
            _, sampled = inflight.popleft()
            if batches is not None:
                batches[retired_batches]["engine_return_ms"] = now
                retired_batches += 1
            # Model the time the core observes the ready result. Polling may
            # wake after device completion. Emission and the next CPU decision
            # proceed separately.
            if dispatch_lags is None:
                dispatch_ready = max(dispatch_ready, now + host.after_result_ms)
            completions = (
                sum(generated[i] + 1 == workload[i].output for i in sampled)
                if admission is not None
                else 0
            )
            position = 0
            for i in sampled:
                generated[i] += 1
                visible = max(now + host.emit_ms, emit_ready)
                emit_ready = visible + host.emit_gap_ms
                if generated[i] == 1:
                    first[i] = visible
                if generated[i] == workload[i].output:
                    done[i] = visible + host.client_done_ms
                    active -= 1
                    complete += 1
                    if issued < n:
                        issue(done[i] + host.refill_ms, completions, position)
                        position += 1
                else:
                    if ready_since is not None:
                        ready_since[i] = now
                    heapq.heappush(running, (admission_order[i], i))
        while arrivals and arrivals[0][0] <= now:
            arrival, i = heapq.heappop(arrivals)
            waiting.append(i)
            if ready_since is not None:
                ready_since[i] = arrival
        eligible = bool(running or (waiting and active < limits.max_seqs))
        slot = len(inflight) < limits.inflight
        if dispatch_lags is not None and eligible and slot and not dispatch_pending:
            assert ready_since is not None
            ids = [i for _, i in running]
            if waiting:
                ids.append(waiting[0])
            i = min(ids, key=lambda i: (ready_since[i], i))
            slot_released = (
                released_slots[0] if len(widths) >= limits.inflight else -math.inf
            )
            # A pipeline slot or the preceding dispatch can be the last gate,
            # even if some requests were ready much earlier. New arrivals may
            # join during the fitted delay; they do not restart that delay.
            t, lag = max(
                (
                    (slot_released, dispatch_lags.free_pipeline_slot),
                    (last_dispatch, dispatch_lags.prior_dispatch),
                    (
                        ready_since[i],
                        dispatch_lags.sampled_token
                        if generated[i]
                        else dispatch_lags.input,
                    ),
                ),
                key=lambda item: item[0],
            )
            dispatch_ready = max(now, t + lag)
            dispatch_pending = True
        at_dispatch = now >= dispatch_ready
        if dispatch_ticks is not None:
            while tick < now:
                tick = next(ticks, math.inf)
            at_dispatch = tick == now
        if eligible and slot and at_dispatch:
            budget = limits.token_budget
            sampled = []
            partial = []
            shape = []
            members: list[int] | None = [] if explain_batches else None
            while budget and (running or (waiting and active < limits.max_seqs)):
                if running:
                    _, i = heapq.heappop(running)
                else:
                    i = waiting.popleft()
                    active += 1
                    admission_order[i] = admitted
                    admitted += 1
                prompt = min(budget, max(0, workload[i].prompt - consumed[i]))
                if limits.long_prefill_token_threshold:
                    prompt = min(prompt, limits.long_prefill_token_threshold)
                q = prompt or 1
                budget -= q
                shape.append((q, consumed[i], prompt))
                if members is not None:
                    members.append(i)
                consumed[i] += q
                if consumed[i] < workload[i].prompt:
                    partial.append(i)
                else:
                    sampled.append(i)
            # Like Scheduler._update_after_schedule, advance prompt positions
            # at dispatch. A continuation needs earlier KV at each stage, which
            # that stage's FIFO ensures. Decode also needs the sampled token.
            for i in partial:
                if ready_since is not None:
                    ready_since[i] = now
                heapq.heappush(running, (admission_order[i], i))
            spans = cost(layers, tuple(shape))
            if len(spans.stages) != len(layers) or len(spans.links) != len(layers) - 1:
                raise ValueError("one compute duration per stage and one per hop")
            if spans.sender_ms is not None and len(spans.sender_ms) != len(spans.links):
                raise ValueError("one sender duration per Gloo hop")
            finish = now + host.input_to_stage_ms
            intervals: list[tuple[float, float]] | None = (
                [] if explain_batches else None
            )
            for j in range(len(free)):
                ms = spans.stages[j // 2] if j % 2 == 0 else spans.links[j // 2]
                if not math.isfinite(ms) or ms < 0:
                    raise ValueError("resource cost must be finite and nonnegative")
                start = max(finish, free[j])
                if j % 2 and spans.sender_ms is not None:
                    # recv -> execute -> send -> wait on the same worker. The
                    # receive cannot start until the preceding send has drained.
                    busy = spans.sender_ms[j // 2]
                    if not math.isfinite(busy) or not 0 <= busy <= ms:
                        raise ValueError("invalid Gloo sender duration")
                    start = max(start, free[j + 1])
                    free[j - 1] = start + busy
                finish = start + ms
                free[j] = finish
                if intervals is not None:
                    intervals.append((start, finish))
            prompt_tokens = sum(p for _, _, p in shape)
            if prompt_tokens == 0:
                phase_delay = host.decode_result_ms
            elif prompt_tokens == limits.token_budget - budget:
                phase_delay = host.prefill_result_ms
            else:
                phase_delay = host.mixed_result_ms
            # This is a delay in result availability. The stage and link can
            # already serve another batch; dependent tokens wait for retirement.
            result_ready = finish + host.retire_ms + phase_delay
            if batches is not None and intervals is not None:
                batches.append(
                    dict(
                        dispatch_ms=now,
                        request_indices=members,
                        query_tokens=[q for q, _, _ in shape],
                        context_tokens=[k for _, k, _ in shape],
                        prefill_tokens=[p for _, _, p in shape],
                        stage_intervals_ms=intervals[::2],
                        handoff_intervals_ms=intervals[1::2],
                        result_ready_ms=result_ready,
                    )
                )
            inflight.append((result_ready, sampled))
            if dispatch_lags is not None:
                if len(widths) >= limits.inflight:
                    released_slots.popleft()
                last_dispatch = now
                dispatch_pending = False
            widths.append(len(shape))
            dispatch_ready = now + host.dispatch_ms
            if (
                fill_timing is not None
                and len(widths) == len(inflight)
                and len(inflight) < limits.inflight
            ):
                # Before the first retirement the host can submit multiple
                # independent batches. Drain all accumulated arrivals on the
                # next scheduler call, subject to token and sequence limits.
                dispatch_ready = now + (
                    fill_timing.single_dispatch_ms
                    + fill_timing.extra_request_ms * (len(shape) - 1)
                )
            if dispatch_ticks is not None:
                tick = next(ticks, math.inf)
            continue
        if complete == n:
            break
        if dispatch_ticks is not None and tick == now:
            tick = next(ticks, math.inf)
        wake = [math.inf]
        if arrivals:
            wake.append(arrivals[0][0])
        if inflight:
            wake.append(inflight[0][0])
        if eligible and slot:
            wake.append(dispatch_ready if dispatch_ticks is None else tick)
        next_event = min(wake)
        if (
            host.poll_ms
            and dispatch_lags is None
            and dispatch_ticks is None
            and inflight
            and slot
            and not eligible
            and at_dispatch
        ):
            # Early admission yields the CPU while the pipeline is running
            # without a schedulable request. An idle engine can wake on input,
            # and a full pipeline can wake on its oldest completion directly.
            polls = math.ceil((next_event - now) / host.poll_ms)
            next_event = max(next_event, now + polls * host.poll_ms)
        now = next_event
        if not math.isfinite(now):
            raise ValueError("no future dispatch for remaining requests")
    return Simulation(sent, first, done, widths, batches)
