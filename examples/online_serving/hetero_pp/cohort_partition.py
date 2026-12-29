# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Estimate initial and refill TTFT separately and solve for integer PP layers.

Assumes contiguous homogeneous decoder layers, per-stage memory limits expressed
as inclusive layer-count ranges, and comparable workload/concurrency at the pilot
and target placements. The fitted surfaces are convex; measured serving times
need not be convex. Each refill request is assigned the pilot refill mean, so
predicting a different total request count assumes a stable refill distribution.
"""

import argparse
import heapq
import json
import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


def _domain(bounds, total):
    if type(total) is not int or total <= 0 or not bounds:
        raise ValueError("positive total and stage bounds required")
    if any(
        type(a) is not int or type(b) is not int or not 1 <= a <= b for a, b in bounds
    ):
        raise ValueError("invalid inclusive stage bounds")
    if not sum(a for a, _ in bounds) <= total <= sum(b for _, b in bounds):
        raise ValueError("no memory-feasible partition")


def _layout(p, bounds, total):
    if (
        len(p) != len(bounds)
        or sum(p) != total
        or any(
            type(k) is not int or not a <= k <= b
            for k, (a, b) in zip(p, bounds, strict=True)
        )
    ):
        raise ValueError(f"infeasible partition {p}")


def design(bounds, total, budget):
    """Choose well-separated feasible pilot placements without listing all cuts."""
    _domain(bounds, total)
    if type(budget) is not int or budget < 1:
        raise ValueError("positive deployment budget required")
    d = len(bounds)
    low, high = zip(*bounds)
    even = list(low)
    slots = [(n, i) for i, n in enumerate(low) if n < high[i]]
    heapq.heapify(slots)
    for _ in range(total - sum(low)):
        n, i = heapq.heappop(slots)
        even[i] = n + 1
        if even[i] < high[i]:
            heapq.heappush(slots, (even[i], i))
    center = tuple(even)
    if budget == 1:
        return [center]
    pool = {center}
    order = list(range(d))
    rng = random.Random(0)
    for j in range(6 * d):
        if j < 2 * d:
            i = j // 2
            order = [(i + h * (1 if j % 2 == 0 else -1)) % d for h in range(d)]
        else:
            rng.shuffle(order)
        p = list(low)
        remaining = total - sum(low)
        for i in order:
            move = min(remaining, high[i] - p[i])
            p[i] += move
            remaining -= move
        for step in range(1, budget + 1):
            numerators = [a * (budget - step) + b * step for a, b in zip(center, p)]
            point = [v // budget for v in numerators]
            for i in sorted(range(d), key=lambda i: -(numerators[i] % budget))[
                : total - sum(point)
            ]:
                point[i] += 1
            pool.add(tuple(point))
    # Near saturated bounds the interpolated vertices can coincide. Single-layer
    # exchanges connect this bounded integer simplex; expand only as necessary.
    frontier = deque(sorted(pool))
    while len(pool) < budget and frontier:
        p = frontier.popleft()
        for i in range(d):
            for j in range(d):
                if i == j or p[i] <= low[i] or p[j] >= high[j]:
                    continue
                q = list(p)
                q[i] -= 1
                q[j] += 1
                key = tuple(q)
                if key not in pool:
                    pool.add(key)
                    frontier.append(key)
    chosen = [center]
    pool.remove(center)
    distances = dict.fromkeys(pool, math.inf)
    while distances and len(chosen) < budget:
        for p in distances:
            gap = sum((a - b) ** 2 for a, b in zip(p, chosen[-1]))
            distances[p] = min(distances[p], gap)
        nxt = min(distances, key=lambda p: (-distances[p], p))
        chosen.append(nxt)
        del distances[nxt]
    return chosen


@dataclass
class CohortModel:
    total: int
    bounds: tuple
    observations: dict
    planes: tuple


def _fit(x, times, total):
    # Convex least-absolute-deviation regression. A supporting plane at each
    # pilot cannot exceed the fitted value at any other pilot.
    count, dims = x.shape
    scale = float(np.median(times))
    y = np.array(times) / scale
    x = x / total
    size = 2 * count + 2 * count * dims
    A, b = [], []
    for i in range(count):
        up = slice(2 * count + i * dims, 2 * count + (i + 1) * dims)
        down = slice(up.start + count * dims, up.stop + count * dims)
        for j in range(count):
            if i == j:
                continue
            row = np.zeros(size)
            row[i], row[j] = 1, -1
            row[up] = x[j] - x[i]
            row[down] = -row[up]
            A.append(row)
            b.append(0)
        for sign in (1, -1):
            row = np.zeros(size)
            row[i], row[count + i] = sign, -1
            A.append(row)
            b.append(sign * y[i])
    loss = np.zeros(size)
    loss[count : 2 * count] = 1
    first = linprog(loss, A_ub=A, b_ub=b, method="highs")
    if not first.success:
        raise RuntimeError(first.message)
    A.append(loss)
    b.append(first.fun + 1e-9)
    smooth = np.zeros(size)
    smooth[2 * count :] = 1
    fit = linprog(smooth, A_ub=A, b_ub=b, method="highs")
    if not fit.success:
        raise RuntimeError(fit.message)
    positive, negative = fit.x[2 * count :].reshape(2, count, dims)
    g = positive - negative
    intercept = (fit.x[:count] - (g * x).sum(axis=1)) * scale
    return intercept, g * (scale / total)


def calibrate(observations, bounds, total):
    """Fit one TTFT surface per cohort from measured means in milliseconds."""
    _domain(bounds, total)
    if not observations:
        raise ValueError("at least one pilot measurement required")
    parts = sorted(observations)
    cohorts = {}
    for p in parts:
        _layout(p, bounds, total)
        if len(observations[p]) != 2:
            raise ValueError("each observation needs initial and refill fields")
        initial, refill = observations[p]
        times = (initial,) if refill is None else (initial, refill)
        if any(t is None or not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError("positive initial and refill mean TTFT required")
        cohorts[p] = times
    groups = len(cohorts[parts[0]])
    if any(len(t) != groups for t in cohorts.values()):
        raise ValueError("inconsistent refill coverage across pilot placements")
    x = np.array(parts, dtype=float)
    planes = tuple(
        _fit(x, [cohorts[p][i] for p in parts], total) for i in range(groups)
    )
    return CohortModel(total, tuple(bounds), cohorts, planes)


def _weights(model, concurrency, count):
    if any(type(v) is not int or v <= 0 for v in (concurrency, count)):
        raise ValueError("positive concurrency and request count required")
    a = min(concurrency, count) / count
    if len(model.planes) == 1:
        if count > concurrency:
            raise ValueError(
                "target has refill requests but pilots have no refill data"
            )
        return np.ones(1)
    return np.array([a, 1 - a])


def predict(model, p, concurrency, count):
    w = _weights(model, concurrency, count)
    return float(w @ scenario_costs(model, p))


def scenario_costs(model, p):
    _layout(p, model.bounds, model.total)
    return tuple(float(max(0.0, (b + g @ p).max())) for b, g in model.planes)


def minimize(model, concurrency, count):
    """Minimize weighted cohort TTFT, favouring a measured pilot on score ties."""
    return minimize_weighted(model, _weights(model, concurrency, count))


def minimize_weighted(model, weights):
    """Solve a nonnegative mixture of the fitted mean TTFT surfaces."""
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (len(model.planes),)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not math.isclose(sum(weights), 1)
    ):
        raise ValueError("weights must be scenario probabilities")
    d = len(model.bounds)
    size = 2 * d + 2
    low, high = zip(*model.bounds)
    bounds = Bounds([*low, 0, 0, *([0] * d)], [*high, *([np.inf] * (d + 2))])
    integer = [1] * d + [0] * (d + 2)
    score = np.zeros(size)
    score[d : d + len(weights)] = weights
    rows, ceilings = [], []
    for i, (intercepts, slopes) in enumerate(model.planes):
        for base, slope in zip(intercepts, slopes, strict=True):
            row = np.zeros(size)
            row[:d] = slope
            row[d + i] = -1
            rows.append(row)
            ceilings.append(-base)
    layers = np.zeros(size)
    layers[:d] = 1
    conserved = LinearConstraint(layers, model.total, model.total)

    def solve(objective):
        result = milp(
            objective,
            integrality=integer,
            bounds=bounds,
            constraints=[conserved, LinearConstraint(rows, -np.inf, ceilings)],
            options={"mip_rel_gap": 0},
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result

    optimum = solve(score)
    pilot = min(
        model.observations,
        key=lambda p: (weights @ model.observations[p], p),
    )
    rows.append(score)
    tolerance = 1e-7 * max(1.0, abs(optimum.fun))
    ceilings.append(optimum.fun + tolerance)
    for i, k in enumerate(pilot):
        for sign in (-1, 1):
            row = np.zeros(size)
            row[i], row[d + 2 + i] = sign, -1
            rows.append(row)
            ceilings.append(sign * k)
    distance = np.zeros(size)
    distance[d + 2 :] = 1
    layout = tuple(int(round(v)) for v in solve(distance).x[:d])
    value = float(weights @ scenario_costs(model, layout))
    if abs(value - optimum.fun) > tolerance + 1e-6:
        raise ArithmeticError("integer placement disagrees with fitted optimum")
    return dict(
        partition=list(layout),
        mean_ttft_ms=value,
        model_min_ms=optimum.fun,
        model_dual_bound_ms=float(optimum.mip_dual_bound),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON with total_layers and bounds")
    parser.add_argument("--design", type=int, metavar="PILOTS")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    bounds, total = cfg["bounds"], cfg["total_layers"]
    if args.design is not None:
        result = design(bounds, total, args.design)
    else:
        obs = {}
        for row in cfg["pilots"]:
            p = tuple(row["layers"])
            if p in obs:
                raise ValueError("duplicate pilot, pool matching request cohorts first")
            obs[p] = (row["initial_ms"], row["refill_ms"])
        fitted = calibrate(obs, bounds, total)
        result = minimize(fitted, cfg["concurrency"], cfg["requests"])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
