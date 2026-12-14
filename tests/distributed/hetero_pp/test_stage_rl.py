# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest

from vllm.distributed.hetero_pp.lookahead import RollingPlanner
from vllm.distributed.hetero_pp.rebatch import Work


def test_intact_batches_can_overtake_but_not_mix_members():
    from vllm.distributed.hetero_pp.stage_rl import FEATURES, BatchActor

    planner = RollingPlanner([4, 4], 16, 16, 2, 0.1)
    weights = dict.fromkeys(FEATURES, 0.0)
    weights.update(batch_width=1.0, exposed_read_s=-10.0)
    planner.actor = BatchActor(list(weights.values()))
    a, b, c = (Work(r, 0, 2, 1) for r in "abc")
    planner.models[1].disk = {("b", 0)}
    planner.models[1].read_s = 1.0
    ready = [{}, {a: (0, 0.0, 1.0), b: (0, 0.0, 1.0), c: (1, 0.02, 1.0)}]
    args = (1, ready, dict.fromkeys((a, b, c), 1.0), [0.04, 0.04], [{}, {}], 0.04)
    assert set(planner.choose(*args, announced={})) == {a, c}
    groups = ((a, b), (c,))
    assert planner.choose(*args, announced={}, intact_groups=groups) == (c,)
    del ready[1][c]
    assert set(planner.choose(*args, announced={}, intact_groups=groups[:1])) == {a, b}


def test_actor_selects_hot_page_and_respects_oldest(tmp_path):
    from vllm.distributed.hetero_pp.stage_rl import FEATURES, BatchActor

    model = tmp_path / "actor.json"
    weights = dict.fromkeys(FEATURES, 0)
    weights["exposed_read_s"] = -10
    model.write_text(json.dumps({"version": 1, "weights": weights}))
    planner = RollingPlanner([2], 16, 16, 1, 0.1)
    planner.actor = BatchActor.load(model)
    a, b = (Work(r, 0, 2, 1) for r in ("a", "b"))
    m = planner.models[0]
    m.read_s = 0.3
    m.disk = {("a", 0)}
    m.resident = (("b", 0),)
    q = [{a: (0, 0.0, 1.0), b: (0, 0.01, 1.0)}]

    def pick(now):
        return planner.choose(0, q, {a: 1.0, b: 1.0}, [now], [{}], now)

    assert pick(0.05) == (b,)
    assert pick(0.20) == (a,)
    weights["exposed_read_s"] = float("nan")
    model.write_text(json.dumps({"version": 1, "weights": weights}))
    with pytest.raises(ValueError):
        BatchActor.load(model)


def test_defer_cold_prefill_only_while_live_decode_can_return():
    from vllm.distributed.hetero_pp.stage_rl import FEATURES, BatchActor

    planner = RollingPlanner([1, 2], 16, 16, 1, 0.1)
    planner.actor = BatchActor([0.0] * len(FEATURES), reuse_horizon=2)
    hot, cold = Work("hot", 0, 5, 1), Work("cold", 1, 0, 4)
    planner.models[0].resident = (("hot", 0),)
    planner.models[1].read_s = 0.3
    ready = [{cold: (0, 0.0, 1.0)}, {hot: (0, 0.0, 1.0)}]
    due = {k: 1.0 for k in (hot, cold)}

    def pick(now):
        return planner.choose(0, ready, due, [now, now], [{}, {}], now)

    assert pick(0.01) == ()
    assert pick(1.1) == (cold,)
    del due[hot]
    ready[1].clear()
    assert pick(0.01) == (cold,)


def test_return_hint_survives_sampling_gap_and_releases_at_cleanup():
    from vllm.distributed.hetero_pp.stage_rl import FEATURES, BatchActor

    planner = RollingPlanner([1, 2], 16, 16, 1, 0.1)
    planner.actor = BatchActor([0] * len(FEATURES), reuse_horizon=12)
    planner.models[0].resident = (("hot", 0),)
    planner.models[1].read_s = 0.3
    cold = Work("cold", 1, 0, 4)
    ready = [{cold: (0, 0.0, 0.5)}, {}]

    def pick(now):
        return planner.choose(0, ready, {cold: 0.5}, [now, now], [{}, {}], now)

    planner.started_requests.add("hot")
    assert pick(0.01) == ()
    # A waiting request with a still-reachable SLO gets a bounded delay.
    assert pick(0.5) == (cold,)
    planner.started_requests.clear()
    assert pick(0.01) == (cold,)
