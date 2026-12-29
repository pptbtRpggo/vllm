# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Search feasible PP cuts using bounds on changes in log timing error."""

import math
from dataclasses import dataclass
from itertools import accumulate, combinations


def _valid_partition(p):
    return isinstance(p, tuple) and p and all(type(n) is int and n > 0 for n in p)


def _distance(x, y):
    return sum(abs(a - b) for a, b in zip(x, y, strict=True))


@dataclass(slots=True)
class _Node:
    low: tuple[int, ...]
    high: tuple[int, ...]
    minimum_prior: float
    children: tuple
    points: tuple


class CutSearch:
    """Index timing forecasts once, then update the search after each deployment.

    Layout distance is the sum of absolute differences in cumulative layer cuts.
    Assume the residual log(TTFT / forecast) changes by at most slope * distance.
    Anchor log measurements can differ from their target log times by at most
    error after applying a common offset. That offset cancels in all rankings.
    """

    def __init__(self, forecasts):
        if not forecasts or not all(_valid_partition(p) for p in forecasts):
            raise ValueError("positive layer counts required")
        if len({(len(p), sum(p)) for p in forecasts}) != 1:
            raise ValueError("all layouts must have the same stages and total layers")
        if not all(math.isfinite(v) and v > 0 for v in forecasts.values()):
            raise ValueError("positive finite TTFT forecasts required")
        self._prior = {p: math.log(v) for p, v in forecasts.items()}
        self._coords = {p: tuple(accumulate(p))[:-1] for p in forecasts}
        self._root = self._build(list(forecasts))

    def _build(self, points):
        axes = list(zip(*(self._coords[p] for p in points), strict=True))
        low, high = tuple(map(min, axes)), tuple(map(max, axes))
        minimum = min(self._prior[p] for p in points)
        if len(points) <= 12:
            return _Node(low, high, minimum, (), tuple(sorted(points)))
        axis = max(range(len(axes)), key=lambda i: high[i] - low[i])
        points.sort(key=lambda p: self._coords[p][axis])
        middle = len(points) // 2
        children = (self._build(points[:middle]), self._build(points[middle:]))
        return _Node(low, high, minimum, children, ())

    def propose(self, measured, *, slope, error):
        """Return the lowest upper bound and the most optimistic untested layout.

        Millisecond bounds use the scale of the calibration waves. Their ratio
        bounds relative deployment performance only if the two assumptions hold.
        """
        if any(not math.isfinite(x) or x < 0 for x in (slope, error)):
            raise ValueError("finite nonnegative slope and error required")
        if not all(
            _valid_partition(p) and p in self._prior and math.isfinite(t) and t > 0
            for p, t in measured.items()
        ):
            raise ValueError("invalid measured layout or timing")
        if not measured:
            best = min(self._prior, key=lambda p: (self._prior[p], p))
            return dict(
                compatible=True,
                certified=False,
                partition=list(best),
                next_partition=list(best),
                lower_ms=None,
                upper_ms=None,
                worst_ratio=None,
                point_visits=0,
            )
        anchors = [
            (self._coords[p], math.log(t) - self._prior[p]) for p, t in measured.items()
        ]
        for (x, u), (y, v) in combinations(anchors, 2):
            if abs(u - v) > slope * _distance(x, y) + 2 * error + 1e-12:
                return dict(
                    compatible=False,
                    certified=False,
                    partition=None,
                    next_partition=None,
                    worst_ratio=None,
                    point_visits=0,
                )

        visits = 0

        def smallest(upper, skip):
            # Compute lower bounds on the minimum of either envelope over a box.
            def box_bound(node):
                offsets = []
                for anchor, bias in anchors:
                    axes = zip(anchor, node.low, node.high, strict=True)
                    if upper:
                        near = sum(max(lo - x, x - hi, 0) for x, lo, hi in axes)
                        offsets.append(bias + error + slope * near)
                    else:
                        far = sum(max(abs(x - lo), abs(x - hi)) for x, lo, hi in axes)
                        offsets.append(bias - error - slope * far)
                return node.minimum_prior + (min(offsets) if upper else max(offsets))

            best = (math.inf, ())

            def visit(node, bound):
                nonlocal best, visits
                if bound > best[0] + 1e-12:
                    return
                for p in node.points:
                    if p in skip:
                        continue
                    visits += 1
                    at = self._coords[p]
                    if upper:
                        shift = min(b + slope * _distance(at, x) for x, b in anchors)
                        signed = shift + error
                    else:
                        shift = max(b - slope * _distance(at, x) for x, b in anchors)
                        signed = shift - error
                    best = min(best, (self._prior[p] + signed, p))
                children = [(box_bound(child), child) for child in node.children]
                for sub_bound, child in sorted(children, key=lambda item: item[0]):
                    visit(child, sub_bound)

            visit(self._root, box_bound(self._root))
            return best

        high, best = smallest(True, ())
        low, low_layout = smallest(False, ())
        alt = smallest(False, {best})[0] if low_layout == best else low
        certified = high <= alt
        challenger = None
        if not certified and len(measured) < len(self._prior):
            challenger = (
                smallest(False, measured)[1] if low_layout in measured else low_layout
            )
        return dict(
            compatible=True,
            certified=certified,
            partition=list(best),
            next_partition=list(challenger) if challenger else None,
            lower_ms=math.exp(low),
            upper_ms=math.exp(high),
            worst_ratio=math.exp(max(0.0, high - alt)),
            point_visits=visits,
        )
