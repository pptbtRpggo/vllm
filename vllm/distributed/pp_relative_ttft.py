# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare PP partitions under bounded errors in pairwise mean TTFT ratios."""

import math
from collections.abc import Mapping

Partition = tuple[int, ...]
Table = Mapping[Partition, float]


def compare_layouts(
    scenarios: Mapping[str, Table],
    measurements: Table,
    *,
    model_factor: float,
    repeat_factor: float,
) -> dict:
    """Minimize the worst ratio to the fastest partition in the supplied tables.

    At least one scenario must predict *every pairwise time ratio* within
    model_factor of the true ratio. The same condition with repeat_factor
    applies to ratios among measured layouts on a future workload realization.
    A common multiplicative bias in either table is unrestricted.

    Returns the tight worst ratio for each layout across this uncertainty set.
    The next measurement is an acquisition heuristic, not an optimal test tree.
    """
    if not scenarios or any(
        not math.isfinite(f) or f < 1 for f in (model_factor, repeat_factor)
    ):
        raise ValueError("positive scenario count and finite factors >= 1 required")
    layouts = sorted(next(iter(scenarios.values())))
    if not layouts or any(
        len(p) != len(layouts[0])
        or sum(p) != sum(layouts[0])
        or not p
        or any(type(n) is not int or n < 1 for n in p)
        for p in layouts
    ):
        raise ValueError("layouts must share stage count and total layers")
    domain = set(layouts)
    if not measurements.keys() <= domain:
        raise ValueError("measurement for unknown partition")
    if any(not math.isfinite(v) or v <= 0 for v in measurements.values()):
        raise ValueError("measurements must be positive and finite")
    model, repeat = math.log(model_factor), math.log(repeat_factor)
    m = {p: math.log(v) for p, v in measurements.items()}
    known = sorted(m)
    worst = [0.0] * len(layouts)
    untested_challengers: list[tuple[float, Partition | None]] = [
        (-math.inf, None) for _ in layouts
    ]
    compatible = []
    for name, scenario in scenarios.items():
        if scenario.keys() != domain:
            raise ValueError("each scenario must score the same candidate layouts")
        if any(not math.isfinite(v) or v <= 0 for v in scenario.values()):
            raise ValueError("predicted times must be positive and finite")
        h = {p: math.log(v) for p, v in scenario.items()}
        offsets = [m[p] - h[p] for p in known]
        low, high = min(offsets, default=0.0), max(offsets, default=0.0)
        if high - low > model + repeat + 1e-12:
            continue
        compatible.append(name)
        unseen = sorted(domain - m.keys(), key=lambda p: (h[p], p))[:2]
        for i, p in enumerate(layouts):
            # Shortest paths through the scenario and measurement scale nodes.
            # y[p] <= h[p]+b+model; for anchors also y[p] <= m[p]+a+repeat.
            via_h = h[p] + model
            if p in m:
                via_h = min(via_h, model - high + m[p] + repeat)
            via_m = repeat + low + h[p] + model
            if p in m:
                via_m = min(via_m, m[p] + repeat)
            # Among unmeasured q != p only the smallest h[q] can maximize
            # y[p]-y[q]. For K anchors this avoids an all-layout-pairs matrix.
            for q in unseen:
                if p != q:
                    bound = via_h - h[q]
                    worst[i] = max(worst[i], bound)
                    previous, candidate = untested_challengers[i]
                    if (
                        candidate is None
                        or bound > previous
                        or (bound == previous and q < candidate)
                    ):
                        untested_challengers[i] = bound, q
                    break
            for q in known:
                if p != q:
                    worst[i] = max(worst[i], min(via_h - h[q], via_m - m[q]))

    result = dict(
        layouts=[list(p) for p in layouts],
        compatible=len(compatible),
        compatible_scenarios=compatible,
        model_factor=model_factor,
        repeat_factor=repeat_factor,
        measured_layouts=len(m),
    )
    if not compatible:
        return dict(
            result,
            partition=None,
            worst_ratio=None,
            worst_log_ratios=None,
            next_partition=None,
            action="incompatible_observations",
        )
    i = min(range(len(layouts)), key=lambda j: (worst[j], j))
    p = layouts[i]
    bound, challenger = untested_challengers[i]
    next_p = None
    if worst[i] <= 1e-12:
        action = "conditional_optimum"
    elif p not in m:
        action, next_p = "measure", p
    elif bound > 1e-12:
        action, next_p = "measure", challenger
    else:
        action = "compare_measured_repeats"
    return dict(
        result,
        partition=list(p),
        worst_ratio=math.exp(worst[i]),
        worst_log_ratios=worst,
        next_partition=list(next_p) if next_p else None,
        action=action,
    )
