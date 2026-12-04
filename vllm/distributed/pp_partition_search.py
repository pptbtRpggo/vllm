# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Search feasible contiguous PP partitions for an expensive black-box objective."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterator
from functools import cache
from itertools import accumulate


def layer_exchanges(p: tuple[int, ...], stride: int = 1) -> Iterator[tuple[int, ...]]:
    """Move layers between two stage counts while retaining contiguous segments."""
    if stride <= 0:
        raise ValueError("positive stride required")
    for donor, n in enumerate(p):
        if n <= stride:
            continue
        for receiver in range(len(p)):
            if donor != receiver:
                trial = list(p)
                trial[donor] -= stride
                trial[receiver] += stride
                yield tuple(trial)


def rank_partitions(
    total_layers: int,
    stages: int,
    fits: Callable[[int, int, int], bool],
    score: Callable[[tuple[int, ...]], float],
    *,
    seed: tuple[int, ...],
    budget: int | None = None,
    exact_limit: int = 8192,
    segment_floor: Callable[[int, int, int], float] | None = None,
    bottleneck_floor: Callable[[int, int, int], float] | None = None,
    exact: bool = False,
) -> dict:
    """Rank all feasible cuts if affordable; otherwise explore and refine locally.

    The suffix count DP supports uniform coverage by index even when most
    partitions violate memory limits. No unimodality of the objective is assumed.
    """
    if not (1 <= stages <= total_layers and exact_limit >= 1) or (
        budget is not None and budget < 1
    ):
        raise ValueError("invalid layer count, stage count or evaluation budget")
    if exact and budget is not None:
        raise ValueError("choose exact search or a fixed evaluation budget")

    @cache
    def ends(rank: int, start: int) -> tuple[int, ...]:
        options = (
            [total_layers]
            if rank == stages - 1
            else range(start + 1, total_layers - (stages - rank - 1) + 1)
        )
        return tuple(e for e in options if fits(rank, start, e))

    @cache
    def count(rank: int, start: int) -> int:
        if rank == stages:
            return int(start == total_layers)
        return sum(count(rank + 1, end) for end in ends(rank, start))

    def partition(index: int) -> tuple[int, ...]:
        result = []
        start = 0
        for rank in range(stages):
            for end in ends(rank, start):
                n = count(rank + 1, end)
                if index < n:
                    result.append(end - start)
                    start = end
                    break
                index -= n
        return tuple(result)

    def feasible(p: tuple[int, ...]) -> bool:
        return (
            len(p) == stages
            and all(type(x) is int and x >= 1 for x in p)
            and sum(p) == total_layers
            and all(fits(r, e - p[r], e) for r, e in enumerate(accumulate(p)))
        )

    n = count(0, 0)
    if not n or not feasible(seed):
        raise ValueError("a feasible initial partition is required")
    if budget is None:
        budget = n if exact or n <= exact_limit else min(n, 128)
    values: dict[tuple[int, ...], float] = {}
    bounded = segment_floor is not None or bottleneck_floor is not None

    @cache
    def segment(rank: int, start: int, end: int) -> tuple[float, float]:
        return (
            segment_floor(rank, start, end) if segment_floor else 0.0,
            bottleneck_floor(rank, start, end) if bottleneck_floor else 0.0,
        )

    @cache
    def suffix_floor(rank: int, start: int) -> tuple[float, float]:
        if rank == stages:
            return 0.0, 0.0
        path = bottleneck = math.inf
        for e in ends(rank, start):
            if count(rank + 1, e):
                service, resource = segment(rank, start, e)
                rest, peak = suffix_floor(rank + 1, e)
                path = min(path, service + rest)
                bottleneck = min(bottleneck, max(resource, peak))
        return path, bottleneck

    def branches(prefix, accumulated, peak):
        rank, start = len(prefix), sum(prefix)
        for e in ends(rank, start):
            if count(rank + 1, e):
                service, resource = segment(rank, start, e)
                partial, maximum = accumulated + service, max(peak, resource)
                rest, suffix_peak = suffix_floor(rank + 1, e)
                bound = max(partial + rest, maximum, suffix_peak)
                yield bound, -rank - 1, (*prefix, e - start), partial, maximum

    def evaluate(p: tuple[int, ...]) -> None:
        if len(values) < budget and p not in values and feasible(p):
            value = score(p)
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid predicted TTFT")
            values[p] = value

    frontier_floor = 0.0
    if exact and bounded:
        # Depth-first traversal bounds the frontier size even with a weak floor.
        # Each unvisited subtree is skipped only after we have a feasible incumbent.
        evaluate(seed)
        incumbent = values[seed]

        def certify(prefix, accumulated, peak):
            nonlocal incumbent
            if len(prefix) == stages:
                evaluate(prefix)
                incumbent = min(incumbent, values[prefix])
                return
            for bound, _, child, partial, maximum in sorted(
                branches(prefix, accumulated, peak)
            ):
                if bound >= incumbent:
                    break
                certify(child, partial, maximum)

        if max(suffix_floor(0, 0)) < incumbent:
            certify((), 0.0, 0.0)
        frontier_floor = incumbent
    elif n <= budget:
        for i in range(n):
            evaluate(partition(i))
    else:
        evaluate(seed)
        anchors = min(budget, max(2, budget // 4))
        for i in range(anchors):
            evaluate(partition(i * (n - 1) // max(1, anchors - 1)))
        stride = max(1, total_layers // (2 * stages))
        local_limit = (3 * budget // 4) if bounded else budget
        while len(values) < local_limit:
            before = len(values)
            leaders = sorted(values, key=lambda p: (values[p], p))[:3]
            for p in leaders:
                for trial in layer_exchanges(p, stride):
                    evaluate(trial)
                    if len(values) >= local_limit:
                        break
                if len(values) >= local_limit:
                    break
            if stride > 1:
                stride = max(1, stride // 2)
            elif len(values) == before:
                break
        # Deterministic, widely spaced fallback when local moves hit memory caps.
        if bounded:
            # This frontier covers every still unseen feasible cut. Its smallest
            # key bounds the model optimum even when the search budget runs out.
            queue = [(max(suffix_floor(0, 0)), 0, (), 0.0, 0.0)]
            incumbent = min(values.values())
            expanded = 0
            while queue:
                bound, neg_rank, prefix, accumulated, peak = heapq.heappop(queue)
                frontier_floor = bound
                if (
                    len(values) == budget
                    or bound > incumbent
                    or expanded >= 4 * budget * stages
                ):
                    break
                expanded += 1
                rank = -neg_rank
                if rank == stages:
                    evaluate(prefix)
                    if values[prefix] + 1e-7 < bound:
                        raise ValueError(
                            "service-time floor exceeds measured model score"
                        )
                    incumbent = min(incumbent, values[prefix])
                    continue
                for branch in branches(prefix, accumulated, peak):
                    heapq.heappush(queue, branch)
            else:
                frontier_floor = incumbent
        elif len(values) < budget:
            for i in range(budget):
                evaluate(partition(i * n // budget))
    ordered = sorted(values, key=lambda p: (values[p], p))
    upper = values[ordered[0]]
    lower = upper if len(values) == n else min(upper, frontier_floor)
    return dict(
        partition=ordered[0],
        feasible_count=n,
        evaluation_budget=budget,
        evaluated_count=len(values),
        exhaustive_model_search=len(values) == n,
        model_optimum_lower_ms=lower,
        model_optimum_upper_ms=upper,
        model_optimality_gap_ms=upper - lower,
        model_optimality_certified=upper == lower,
        ranking=[dict(partition=p, mean_ttft_ms=values[p]) for p in ordered],
    )
