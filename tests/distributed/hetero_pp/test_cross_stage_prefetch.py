# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from concurrent.futures import Future

from vllm.distributed.hetero_pp.lookahead import RollingPlanner
from vllm.distributed.hetero_pp.rebatch import Work
from vllm.distributed.hetero_pp.rebatch_engine import StageController
from vllm.distributed.hetero_pp.stage_exchange import StageRPC


def test_far_read_sent_in_first_turn_without_receiving_or_reserving_at_target():
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    sent = []

    class ExchangeReply(Future):
        def poll(self):
            return self.done()

    def exchange(method, rank, commands):
        sent.extend((rank, op, args) for _, op, args in commands)
        return ExchangeReply()

    controller = StageController(
        (2, 2, 2),
        16,
        16,
        1,
        StageRPC(exchange, 3, timeout=30),
        hold_s=0,
        policy="lookahead",
        prefetch="cross-stage",
    )
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs.append(
        NewRequestData("C", [1] * 4, [], None, None, ([1],), 3, None)
    )
    out.num_scheduled_tokens["C"] = 1
    controller.admit(out, {"C": 1}, now=0)
    (c,) = controller.ready[0]
    controller.planner.models[1].resident = (("C", 0),)
    target = controller.planner.models[2]
    target.disk = {("C", 0)}
    target.read_s = 0.1
    controller.advance(now=0)
    assert (0, "rebatch_forward") in [(r, op) for r, op, _ in sent]
    assert controller.reserved[1] == (c,)
    assert not controller.reserved[2] and not controller.ready[2]
    assert [op for r, op, _ in sent if r == 2] == ["rebatch_read_ahead"]
    assert not any(r == 1 and op == "rebatch_read_ahead" for r, op, _ in sent)
    controller.advance(now=0.001)
    assert sum(op == "rebatch_read_ahead" for _, op, _ in sent) == 1
    retired = SchedulerOutput.make_empty()
    retired.finished_req_ids = {"C"}
    controller.admit(retired, {}, now=0.002)
    assert all(c not in notices for notices in controller.read_ahead.notices)


def test_read_decision_uses_lead_time_deadline_budget_and_current_demand():
    from vllm.distributed.hetero_pp.read_ahead import ReadAhead

    planner = RollingPlanner((4, 4, 4), 16, 16, 2, 0)
    a, c, d = (Work(name, 0, 3, 1) for name in "ACD")
    target = planner.models[2]
    target.disk = {(name, 0) for name in "ACD"}
    target.read_s = 0.050
    planner.models[1].observe((2, 2, 6), 0.030)
    ahead = ReadAhead(planner)
    due = {a: 0.05, c: 0.5, d: 1}
    ahead.announce(0, 4, (c, d), 0.040, [0, 0, 0])
    assert ahead.choose(2, (a,), due, 0, 0) is None
    assert ahead.choose(2, (), due, 0.150, 0) is None
    target.pending = {("a", i): 0 for i in range(4)}
    assert ahead.choose(2, (), due, 0, 0) is None
    target.pending = {}
    target.read_s = 0.010
    assert ahead.choose(2, (), due, 0, 0) is None
    target.read_s = 0.050
    selected, notice = ahead.choose(2, (), due, 0, 0)
    assert selected == c and notice.origin == 0 and notice.sequence == 4
    target.resident = (("D", 0),)
    assert ahead.choose(2, (), due, 0, 0) is None


def test_old_actor_defaults_and_learned_read_threshold(tmp_path):
    import json

    import pytest

    from vllm.distributed.hetero_pp.read_ahead import ReadAhead
    from vllm.distributed.hetero_pp.stage_rl import FEATURES, BatchActor

    path = tmp_path / "actor.json"
    data = dict(version=1, weights=dict.fromkeys(FEATURES, 0))
    path.write_text(json.dumps(data))
    assert BatchActor.load(path).read_ahead_min_gain == 0
    planner = RollingPlanner((2, 2, 2), 16, 16, 2, 0)
    c = Work("C", 1, 3, 1)
    planner.models[1].observe((1, 1, 3), 0.03)
    planner.models[2].disk = {("C", 0)}
    planner.models[2].read_s = 0.05
    ahead = ReadAhead(planner)
    ahead.announce(0, 1, (c,), 0.04, [0, 0, 0])
    for threshold in (0.8, 0.2):
        data["read_ahead_min_gain"] = threshold
        path.write_text(json.dumps(data))
        planner.actor = BatchActor.load(path)
        choice = ahead.choose(2, (), {c: 1}, 0, 0)
        assert (choice is not None) == (threshold == 0.2)
    data["read_ahead_min_gain"] = 1.1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        BatchActor.load(path)


def test_worker_reads_historical_page_once_without_activation_or_hbm_eviction(tmp_path):
    import io
    import json

    import torch

    from vllm.distributed.hetero_pp.native_worker import NativeWorkerMixin
    from vllm.distributed.hetero_pp.stage_exchange import StageJobs
    from vllm.distributed.hetero_pp.stage_ssd import PageStore, StagePager

    c = Work("C", 2, 3, 1)
    trace = io.StringIO()
    with (
        PageStore(tmp_path, 4, 0, direct=False, trace=trace) as store,
        StageJobs() as jobs,
    ):
        t = torch.zeros((2, 1), dtype=torch.int32)
        pager = StagePager([t], 1, store)
        t[pager.prepare({"C": (0, 3)}, 4).finish()["C"][0]].fill_(7)
        t[pager.prepare({"A": (0, 3)}, 4).finish()["A"][0]].fill_(9)
        worker = NativeWorkerMixin()
        worker.rank, worker._stage_jobs = 2, jobs
        worker._ssd_pager, worker._ssd_block_size = pager, 4
        for ticket in (1, 2):
            worker.rebatch_exchange(
                2, [(ticket, "rebatch_read_ahead", (ticket, (c,), 0, 11))]
            )
        future = pager.prefetched["C", 0]
        future.result(timeout=2)
        assert list(pager.resident) == [("A", 0)]
        events = [json.loads(s) for s in trace.getvalue().splitlines()]
        assert len(events) == 1 and events[0]["source_rank"] == 0
        assert events[0]["upstream_sequence"] == 11 and events[0]["generation"] == 2
        batch = pager.prepare({"C": (3, 1)}, 4)
        assert batch.reads["C", 0] is future
        assert t[batch.finish()["C"][0]].item() == 7
        used = [
            json.loads(s)
            for s in trace.getvalue().splitlines()
            if json.loads(s)["op"] == "read_ahead_used"
        ]
        assert len(used) == 1 and used[0]["ready"]
        assert used[0]["request_id"] == "C" and used[0]["decision"] == 1


def test_trainer_replays_cross_stage_read_decisions():
    from examples.online_serving.hetero_pp.train_rebatch_rl import episode
    from vllm.distributed.hetero_pp.stage_rl import FEATURES, BatchActor

    metrics = {}
    actor = BatchActor([0] * len(FEATURES))
    assert episode(actor, 21, 30, cross_stage=True, metrics=metrics) > 0
    assert metrics["early_reads"] > 0
    actor.read_ahead_min_gain = 1
    episode(actor, 21, 30, cross_stage=True, metrics=metrics)
    assert metrics["early_reads"] == 0
