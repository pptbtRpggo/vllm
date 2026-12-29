# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import math
import random

import pytest

from vllm.distributed.pp_cut_search import CutSearch


def layouts(n, k):
    for bounds in itertools.combinations(range(1, n), k - 1):
        yield tuple(b - a for a, b in zip((0,) + bounds, bounds + (n,)))


def distance(x, y):
    return sum(abs(sum(x[:i]) - sum(y[:i])) for i in range(1, len(x)))


@pytest.mark.parametrize("n,k", [(12, 2), (13, 4), (12, 8)])
def test_tree_finds_same_bounds_and_probe_as_an_all_layout_scan(n, k):
    rng = random.Random(35)
    parts = list(layouts(n, k))[::2]  # Feasible set can have holes.
    prior = {p: rng.uniform(70, 110) for p in parts}
    anchor = parts[len(parts) // 3]
    true = {p: prior[p] * math.exp(0.019 * distance(p, anchor)) for p in parts}
    measured = {p: true[p] * math.exp(rng.uniform(-0.01, 0.01)) for p in parts[::31]}
    search = CutSearch(prior)
    got = search.propose(measured, slope=0.02, error=0.01)
    lower = {
        p: max(
            math.log(prior[p] * t / prior[a]) - 0.01 - 0.02 * distance(p, a)
            for a, t in measured.items()
        )
        for p in parts
    }
    upper = {
        p: min(
            math.log(prior[p] * t / prior[a]) + 0.01 + 0.02 * distance(p, a)
            for a, t in measured.items()
        )
        for p in parts
    }
    assert got["compatible"]
    assert got["lower_ms"] == pytest.approx(math.exp(min(lower.values())))
    chosen = tuple(got["partition"])
    assert upper[chosen] == pytest.approx(min(upper.values()))
    assert got["upper_ms"] == pytest.approx(math.exp(upper[chosen]))
    challenger = got["next_partition"]
    if challenger:
        remaining = [p for p in parts if p not in measured]
        assert tuple(challenger) in remaining
        assert lower[tuple(challenger)] == pytest.approx(
            min(lower[p] for p in remaining)
        )
    assert got["worst_ratio"] >= true[chosen] / min(true.values()) - 1.0e-12


def test_constant_residual_can_certify_one_trial_and_bounds_can_be_inconsistent():
    forecast = {(1, 3): 100, (2, 2): 80, (3, 1): 70}
    tool = CutSearch(forecast)
    assert tool.propose({}, slope=0, error=0)["next_partition"] == [3, 1]
    r = tool.propose({(3, 1): 140}, slope=0, error=0)
    assert r["certified"] and r["partition"] == [3, 1] and r["next_partition"] is None
    assert not tool.propose({(1, 3): 50, (3, 1): 190}, slope=0, error=0.01)[
        "compatible"
    ]
    for invalid in ({(1, 3): 0}, {(1, 4): 70}, {(True, 3): 80}):
        with pytest.raises(ValueError):
            tool.propose(invalid, slope=0.1, error=0)
    with pytest.raises(ValueError):
        CutSearch({(1, 3): 50, (3, 2): 90})


def test_search_skips_candidate_groups():
    ps = list(layouts(26, 4))
    table = {p: (20 if i == 0 else 200 + i) for i, p in enumerate(ps)}
    s = CutSearch(table).propose({ps[0]: 20}, slope=0.0001, error=0.0)
    assert s["certified"]
    assert s["point_visits"] < len(table)
