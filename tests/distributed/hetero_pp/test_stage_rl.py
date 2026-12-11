# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest

from vllm.distributed.hetero_pp.lookahead import RollingPlanner
from vllm.distributed.hetero_pp.rebatch import Work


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
