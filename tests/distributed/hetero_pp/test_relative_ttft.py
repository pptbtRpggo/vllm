# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
import random

import pytest

from vllm.distributed.pp_relative_ttft import compare_layouts


def floyd_warshall(layouts, scores, observed, model, repeat):
    """Independent all-pairs difference-constraint oracle, including latent scales."""
    count = len(layouts)
    h, a = count, count + 1
    d = [
        [0 if i == j else math.inf for j in range(count + 2)] for i in range(count + 2)
    ]
    for i, layout in enumerate(layouts):
        cost = math.log(scores[layout])
        d[h][i], d[i][h] = cost + math.log(model), -cost
        if layout in observed:
            cost = math.log(observed[layout])
            d[a][i], d[i][a] = cost + math.log(repeat), -cost
    for k in range(count + 2):
        for i in range(count + 2):
            for j in range(count + 2):
                d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    return None if min(d[i][i] for i in range(count + 2)) < -1e-10 else d


@pytest.mark.parametrize("stages", [2, 4, 8])
def test_tight_regret_matches_independent_shortest_paths(stages):
    rng = random.Random(395)
    layouts = [(i, 9 - i) + (1,) * (stages - 2) for i in range(1, 9)]
    for n in range(9):
        truth = {p: rng.uniform(15, 22) for p in layouts}
        scenarios = {
            "close": {p: t * rng.uniform(0.95, 1.05) for p, t in truth.items()},
            "far": {p: rng.uniform(2, 80) for p in layouts},
        }
        anchors = {p: truth[p] * rng.uniform(0.97, 1.03) for p in layouts[:n]}
        actual = compare_layouts(
            scenarios, anchors, model_factor=1.3, repeat_factor=1.2
        )
        ds = [floyd_warshall(layouts, s, anchors, 1.3, 1.2) for s in scenarios.values()]
        valid = [d for d in ds if d is not None]
        assert actual["compatible"] == sum(d is not None for d in ds)
        expected = [
            max(d[j][i] for d in valid for j in range(len(layouts)))
            for i in range(len(layouts))
        ]
        assert actual["worst_log_ratios"] == pytest.approx(expected, abs=1e-11)
        assert tuple(actual["partition"]) in layouts
        assert actual["worst_ratio"] == pytest.approx(math.exp(min(expected)))


def test_budget_free_case_and_incompatible_observations():
    p, q = (1, 2), (2, 1)
    forecasts = {"fast": {p: 8, q: 12}}
    r = compare_layouts(forecasts, {}, model_factor=1.4, repeat_factor=1.1)
    assert r["partition"] == list(p) and r["worst_ratio"] == 1
    assert r["next_partition"] is None
    bad = compare_layouts(forecasts, {p: 1, q: 100}, model_factor=2, repeat_factor=1)
    assert bad["compatible"] == 0 and bad["worst_ratio"] is None


def test_arbitrary_units_do_not_change_choice():
    p, q, r = (1, 3), (2, 2), (3, 1)
    cases = {"a": {p: 10, q: 11, r: 15}, "b": {p: 13, q: 12, r: 11}}

    def result(x, y):
        return compare_layouts(
            {s: {k: x * v for k, v in row.items()} for s, row in cases.items()},
            {p: 109 * y, q: 115 * y},
            model_factor=1.3,
            repeat_factor=1.02,
        )

    a, b = result(1, 1), result(10, 0.3)
    assert a["partition"] == b["partition"]
    assert a["worst_ratio"] == pytest.approx(b["worst_ratio"])


@pytest.mark.parametrize("factor", [0.5, float("inf"), float("nan")])
def test_reject_bad_factor(factor):
    with pytest.raises(ValueError):
        compare_layouts({"x": {(1,): 1}}, {}, model_factor=factor, repeat_factor=1)
