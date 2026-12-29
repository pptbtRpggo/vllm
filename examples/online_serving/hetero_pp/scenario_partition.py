# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Find PP placements minimizing a mixture of two workload means."""

import argparse
import json
import math
from bisect import bisect_left
from fractions import Fraction
from pathlib import Path

from examples.online_serving.hetero_pp.cohort_partition import (
    calibrate,
    minimize_weighted,
    scenario_costs,
)


def _number(value):
    # Preserve integer request-clock sums and decimal measurements exactly.
    return Fraction(str(value))


def lower_envelope(costs):
    """Return one optimal placement on each positive-length weight interval.

    Endpoints are included. For weight w the loss is w*A + (1-w)*B.
    Placements tied only at an interval boundary need no separate deployment.
    """
    if not costs:
        raise ValueError("no placements")
    lines = []
    for layout, pair in costs.items():
        if len(pair) != 2:
            raise ValueError("two comparable scenario means required per placement")
        a, b = map(_number, pair)
        if min(a, b) < 0:
            raise ValueError("nonnegative costs required")
        lines.append((a - b, b, layout))

    hull = []
    for slope, offset, layout in sorted(lines, key=lambda r: (-r[0], r[1], r[2])):
        if hull and slope == hull[-1][0]:
            continue
        start = None
        while hull:
            last_slope, last_offset, _, last_start = hull[-1]
            start = (offset - last_offset) / (last_slope - slope)
            if last_start is None or start > last_start:
                break
            hull.pop()
        hull.append((slope, offset, layout, start if hull else None))

    intervals = []
    for i, (_, _, layout, start) in enumerate(hull):
        lo = max(0, start) if start is not None else 0
        hi = min(1, hull[i + 1][3]) if i + 1 < len(hull) else 1
        if lo < hi:
            intervals.append((Fraction(lo), Fraction(hi), layout))
    return intervals


def _interval_rows(intervals):
    return [
        dict(weight_from=str(lo), weight_to=str(hi), layers=list(p))
        for lo, hi, p in intervals
    ]


def pilot_layouts(costs):
    """Select two measured layouts that separate the two scenarios the most."""
    if len(lower_envelope(costs)) == 1:
        return ()
    slopes = {p: _number(a) - _number(b) for p, (a, b) in costs.items()}
    return (
        min(costs, key=lambda p: (slopes[p], p)),
        min(costs, key=lambda p: (-slopes[p], p)),
    )


def select_from_pilots(costs, readings):
    """Infer a common mixture from two pilot means allowing a shared offset."""
    pair = pilot_layouts(costs)
    if set(readings) != set(pair):
        raise ValueError(f"expected pilot measurements for {pair}")
    if not pair:
        return dict(
            weight=None,
            unconstrained_weight=None,
            layers=list(lower_envelope(costs)[0][2]),
        )
    left, right = pair
    x, y = (_number(readings[p]) for p in pair)
    if min(x, y) < 0:
        raise ValueError("negative TTFT measurement")
    a, b = map(_number, costs[left])
    c, d = map(_number, costs[right])
    raw = (x - y - (b - d)) / ((a - b) - (c - d))
    w = min(Fraction(1), max(Fraction(0), raw))
    best = min(
        costs,
        key=lambda p: (w * _number(costs[p][0]) + (1 - w) * _number(costs[p][1]), p),
    )
    return dict(weight=float(w), unconstrained_weight=float(raw), layers=list(best))


def fitted_candidates(model, *, tolerance_ms=0.001, max_queries=64):
    """Bound loss over all feasible integer layouts and all mixture weights.

    The minimum of affine losses is concave in the weight. Interpolating
    previously solved dual lower bounds gives a lower bound everywhere.
    A feasible shortlist supplies an upper bound. Both bounds are piecewise
    linear, so their largest difference occurs at a breakpoint of either one.
    """
    if len(model.planes) != 2:
        raise ValueError("two fitted scenarios required")
    if (
        not math.isfinite(tolerance_ms)
        or tolerance_ms < 0
        or type(max_queries) is not int
        or max_queries < 2
    ):
        raise ValueError("nonnegative tolerance and at least two queries required")
    costs = {}
    lower = {}

    def query(weight):
        result = minimize_weighted(model, [float(weight), float(1 - weight)])
        layout = tuple(result["partition"])
        costs[layout] = scenario_costs(model, layout)
        dual = result["model_dual_bound_ms"]
        # Account for floating point MILP feasibility and rounding a rational
        # weight to double. Such a bound is numerical, not an exact LP proof.
        margin = 1e-7 * max(1.0, abs(dual))
        lower[weight] = max(0, dual - margin)

    query(Fraction(0))
    query(Fraction(1))
    while True:
        intervals = lower_envelope(costs)
        sampled = sorted(lower)
        vertices = set(sampled) | {hi for _, hi, _ in intervals}
        gaps = {}
        for w in vertices:
            if w in lower:
                low = lower[w]
            else:
                i = bisect_left(sampled, w)
                left, right = sampled[i - 1], sampled[i]
                fraction = float((w - left) / (right - left))
                low = (1 - fraction) * lower[left] + fraction * lower[right]
            high = min(float(w) * a + float(1 - w) * b for a, b in costs.values())
            gaps[w] = max(0.0, high - low)
        gap = max(gaps.values())
        candidates = [
            w for w in sorted(vertices) if w not in lower and gaps[w] > tolerance_ms
        ]
        if gap <= tolerance_ms or len(lower) >= max_queries or not candidates:
            break
        query(max(candidates, key=gaps.__getitem__))
    return dict(
        scope="fitted_model",
        within_tolerance=gap <= tolerance_ms,
        max_model_gap_ms=gap,
        weighted_queries=len(lower),
        intervals=_interval_rows(intervals),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--fit",
        action="store_true",
        help="fit pilots and solve over all bounded layouts",
    )
    parser.add_argument("--tolerance-ms", type=float, default=0.001)
    parser.add_argument("--max-queries", type=int, default=64)
    args = parser.parse_args()
    # Preserve decimals for the table version; convert explicitly for SciPy.
    cfg = json.loads(args.config.read_bytes(), parse_float=str)
    data = {}
    layout_shape = None
    for row in cfg["placements"]:
        p = tuple(row["layers"])
        if not p or any(type(n) is not int or n <= 0 for n in p):
            raise ValueError("expected positive integer layer counts")
        shape = len(p), sum(p)
        if p in data or (layout_shape is not None and shape != layout_shape):
            raise ValueError("inconsistent or duplicate placement")
        layout_shape = shape
        data[p] = row["means_ms"]
    if args.fit:
        if "pilot_means" in cfg:
            raise ValueError("pilot_means applies to the supplied-table mode")
        model = calibrate(
            {p: tuple(map(float, ab)) for p, ab in data.items()},
            cfg["bounds"],
            cfg["total_layers"],
        )
        result = fitted_candidates(
            model, tolerance_ms=args.tolerance_ms, max_queries=args.max_queries
        )
    else:
        result = dict(
            scope="supplied_table",
            intervals=_interval_rows(lower_envelope(data)),
            pilot_layers=[list(p) for p in pilot_layouts(data)],
        )
        if "pilot_means" in cfg:
            readings = {}
            for row in cfg["pilot_means"]:
                p = tuple(row["layers"])
                if p in readings:
                    raise ValueError("duplicate pilot measurement")
                readings[p] = row["mean_ms"]
            result["selection"] = select_from_pilots(data, readings)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
