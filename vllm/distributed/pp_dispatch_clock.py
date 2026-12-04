# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fit the time from the last PP scheduling prerequisite to batch dispatch."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import fields
from math import inf
from statistics import median

from vllm.distributed.pp_closed_loop import DispatchLags


def _lag(intervals):
    # A delay in [low, high) puts the same requests in this batch. Pick the
    # delay matching the most training batches, breaking ties by observed timing.
    lows = sorted(lo for lo, _, _ in intervals)
    highs = sorted(hi for _, hi, _ in intervals)
    center = median(dt for _, _, dt in intervals)

    def score(t):
        matches = bisect_right(lows, t) - bisect_right(highs, t)
        return matches, -abs(t - center), -t

    return max({0.0, center, *lows}, key=score)


def fit_dispatch_lags(wave, sizes, limits):
    """Fit on a validated serving wave where each eligible request was dispatched.

    Partial prompt chunks and observed deferrals due to token or sequence limits
    require additional eligibility rules. Reject such reference waves.
    """
    ready = [c[1] for c in wave["client_send_ready_first_done_ms"]]
    generated = [0] * len(sizes)
    by_gate = defaultdict(list)
    batches = wave["batches"]
    for j, batch in enumerate(batches):
        first = min(range(len(ready)), key=ready.__getitem__)
        gates = [(ready[first], "sampled_token" if generated[first] else "input")]
        if j:
            gates.append((batches[j - 1]["dispatch_ms"], "prior_dispatch"))
        if j >= limits.inflight:
            gates.append(
                (batches[j - limits.inflight]["return_ms"], "free_pipeline_slot")
            )
        earliest, cause = max(reversed(gates), key=lambda pair: pair[0])
        tick = batch["dispatch_ms"]
        observed = dict(batch["scheduled"])
        eligible = {
            i: 1 if generated[i] else sizes[i].prompt
            for i, t in enumerate(ready)
            if t <= tick
        }
        if observed != eligible or tick < earliest:
            raise ValueError(
                "dispatch fit requires whole prompts and all eligible requests "
                "in each reference batch"
            )
        low = max(0.0, max(ready[i] for i in observed) - earliest)
        high = min(
            (t - earliest for i, t in enumerate(ready) if i not in observed),
            default=inf,
        )
        by_gate[cause].append((low, high, tick - earliest))
        for i in observed:
            generated[i] += 1
            ready[i] = batch["return_ms"] if generated[i] < sizes[i].output else inf
    if generated != [s.output for s in sizes] or not by_gate:
        raise ValueError("incomplete dispatch calibration")
    pooled = _lag([row for group in by_gate.values() for row in group])
    return DispatchLags(
        **{
            f.name: _lag(by_gate[f.name]) if len(by_gate[f.name]) >= 3 else pooled
            for f in fields(DispatchLags)
        }
    ), {f.name: len(by_gate[f.name]) for f in fields(DispatchLags)}
