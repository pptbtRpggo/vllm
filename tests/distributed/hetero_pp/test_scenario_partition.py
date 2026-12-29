# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from fractions import Fraction
from itertools import product

import pytest

from examples.online_serving.hetero_pp.cohort_partition import calibrate, design
from examples.online_serving.hetero_pp.scenario_partition import (
    fitted_candidates,
    lower_envelope,
    scenario_costs,
)


def test_interior_compromise_and_exact_decimal_breakpoints():
    costs = {(3, 1): (4, 12), (2, 2): (7, 7), (1, 3): (12, 4), (0, 4): (10, 10)}
    assert lower_envelope(costs) == [
        (0, Fraction(3, 8), (1, 3)),
        (Fraction(3, 8), Fraction(5, 8), (2, 2)),
        (Fraction(5, 8), 1, (3, 1)),
    ]
    k = 10**20
    assert lower_envelope({(1,): (k + 1, k), (2,): (k, k + 2)})[0][1] == Fraction(2, 3)


def test_ties_and_dominated_parallel_lines_do_not_leave_holes():
    costs = {(3,): (4, 1), (4,): (4, 1), (1,): (1, 4), (6,): (5, 2), (2,): (2.5, 2.5)}
    assert lower_envelope(costs) == [
        (0, Fraction(1, 2), (3,)),
        (Fraction(1, 2), 1, (1,)),
    ]
    for bad in ({}, {(1,): (1,)}, {(1,): (2, float("nan"))}, {(1,): (-2, 1)}):
        with pytest.raises(ValueError):
            lower_envelope(bad)


def test_fitted_envelope_certifies_every_weight_against_exhaustion():
    bounds = [(1, 5)] * 4
    pilots = design(bounds, 12, 14)
    model = calibrate(
        {
            p: (20 + max(3 * p[0], 2 * p[2]), 25 + max(3 * p[1], 4 * p[3]))
            for p in pilots
        },
        bounds,
        12,
    )
    result = fitted_candidates(model, tolerance_ms=0.001, max_queries=30)
    assert result["within_tolerance"]
    assert result["max_model_gap_ms"] <= 0.001
    feasible = [p for p in product(range(1, 6), repeat=4) if sum(p) == 12]
    full = {p: scenario_costs(model, p) for p in feasible}
    for lo, hi, p in lower_envelope(full):
        for w in (lo, (lo + hi) / 2, hi):

            def value(pair, w=w):
                return float(w) * pair[0] + (1 - float(w)) * pair[1]

            best = min(value(full[tuple(row["layers"])]) for row in result["intervals"])
            assert best - value(full[p]) <= result["max_model_gap_ms"] + 1e-7


def test_budget_limit_reports_remaining_gap():
    model = calibrate(
        {(1, 5): (4, 12), (3, 3): (7, 7), (5, 1): (12, 4)}, [(1, 5)] * 2, 6
    )
    limited = fitted_candidates(model, tolerance_ms=0.001, max_queries=2)
    assert not limited["within_tolerance"] and limited["max_model_gap_ms"] >= 0.999
    solved = fitted_candidates(model, tolerance_ms=0.001, max_queries=20)
    assert solved["within_tolerance"]
    assert [3, 3] in [r["layers"] for r in solved["intervals"]]


def test_eight_stages_without_enumerating_all_cuts():
    bounds = [(1, 55)] * 7 + [(1, 15)]
    pilots = design(bounds, 240, 17)
    model = calibrate({p: (100 + p[0], 100 + 2 * p[0]) for p in pilots}, bounds, 240)
    result = fitted_candidates(model, tolerance_ms=0.001, max_queries=5)
    assert result["within_tolerance"] and result["weighted_queries"] == 2
    assert all(
        r["layers"][0] == 1 and sum(r["layers"]) == 240 for r in result["intervals"]
    )


def test_two_pilots_identify_weight_with_shared_additive_offset():
    from examples.online_serving.hetero_pp.scenario_partition import (
        pilot_layouts,
        select_from_pilots,
    )

    scores = {(1, 3): (16, 4), (2, 2): (8, 8), (3, 1): (4, 16)}
    pair = pilot_layouts(scores)
    assert set(pair) == {(1, 3), (3, 1)}
    readings = {p: 500 + 0.6 * a + 0.4 * b for p, (a, b) in scores.items() if p in pair}
    pick = select_from_pilots(scores, readings)
    assert pick["weight"] == pytest.approx(0.6)
    assert pick["layers"] == [2, 2]
    assert pick["unconstrained_weight"] == pytest.approx(0.6)
    outside = select_from_pilots(scores, {(1, 3): 200, (3, 1): 20})
    assert outside["weight"] == 1 and outside["unconstrained_weight"] > 1
    with pytest.raises(ValueError):
        select_from_pilots(scores, {(1, 3): 5})


def test_identical_scenario_differences_need_no_pilot_measurements():
    from examples.online_serving.hetero_pp.scenario_partition import (
        pilot_layouts,
        select_from_pilots,
    )

    scores = {(1, 3): (12, 10), (2, 2): (14, 12), (3, 1): (15, 13)}
    assert pilot_layouts(scores) == ()
    assert select_from_pilots(scores, {})["layers"] == [1, 3]
