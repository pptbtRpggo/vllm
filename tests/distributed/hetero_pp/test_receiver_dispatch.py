# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from concurrent.futures import Future
from threading import Event

from vllm.distributed.hetero_pp.lookahead import RollingPlanner
from vllm.distributed.hetero_pp.rebatch import Work


def test_downstream_can_commit_only_c_before_either_activation_arrives():
    b, c = (Work(x, 0, 8, 1) for x in "BC")
    planner = RollingPlanner((2, 2), 16, 16, 1, 0.1)
    # Same producer, both on SSD, only C can still meet its tight deadline.
    planner.models[1].disk = {("C", 0), ("B", 0)}
    planner.models[1].read_s = 0.08
    planner.models[1].observe((1, 1, 8), 0.01)
    choice = planner.choose(
        1,
        [{}, {}],
        {b: 1.0, c: 0.11},
        (0, 0),
        [{}, {b: (0.01, 0), c: (0.01, 0)}],
        0,
        prefetch="selected",
        announced={b: 0, c: 0},
    )
    assert choice == (c,)


def test_late_b_receive_does_not_block_ready_c_and_read_of_d():
    from vllm.distributed.hetero_pp.stage_exchange import StageJobs

    b_arrives = Event()
    c_started = Event()
    finish_c = Event()

    def run_c():
        c_started.set()
        assert finish_c.wait(5)
        return "C"

    with StageJobs() as jobs:
        try:
            jobs.submit(10, "receive", b_arrives.wait, (5,))
            jobs.submit(11, "compute", run_c, ())
            assert c_started.wait(1)
            jobs.submit(12, "control", lambda: "read D", ())
            assert jobs.collect() == [(12, "read D")]
            finish_c.set()
            jobs.futures[11].result(timeout=1)
            assert jobs.collect() == [(11, "C")]
        finally:
            b_arrives.set()
            finish_c.set()


def test_engine_delivers_fast_result_while_an_earlier_receive_is_pending():
    from vllm.distributed.hetero_pp.stage_exchange import StageRPC

    replies = []

    def rpc(method, rank, commands):
        f = Future()
        replies.append((commands, f))
        return f

    relay = StageRPC(rpc, 2, timeout=10)
    late = relay("rebatch_receive", 1, 8)
    fast = relay("rebatch_forward", 1, 9)
    relay.advance(1)
    commands, f = replies.pop()
    f.set_result([(commands[1][0], "done C")])
    relay.advance(1.01)
    assert fast.result(timeout=0) == "done C" and not late.done()


def test_receiver_only_reads_committed_member_while_receive_is_blocked(
    tmp_path, monkeypatch
):
    import torch

    from vllm.distributed.hetero_pp.native_worker import NativeWorkerMixin
    from vllm.distributed.hetero_pp.rebatch import ActivationInbox
    from vllm.distributed.hetero_pp.stage_exchange import StageJobs
    from vllm.distributed.hetero_pp.stage_ssd import PageStore, StagePager

    b, c = (Work(x, 0, 1, 1) for x in "BC")
    started, arrived = Event(), Event()
    monkeypatch.setenv("HETERO_PP_REBATCH_PREFETCH", "selected")
    with PageStore(tmp_path, 4, 0, direct=False) as store, StageJobs() as jobs:
        t = torch.zeros((3, 1), dtype=torch.int32)
        pager = StagePager([t], 2, store)
        pager.prepare({"B": (0, 1), "C": (0, 1)}, 4).finish()
        pager.prepare({"X": (0, 1), "Y": (0, 1)}, 4).finish()
        worker = NativeWorkerMixin()
        worker.rank, worker._stage_jobs = 1, jobs
        worker._ssd_pager, worker._ssd_block_size = pager, 4
        worker._rebatch_inbox = ActivationInbox(2, 8, 4)

        def wait_for_wire(sequence):
            started.set()
            assert arrived.wait(5)
            return None, None

        monkeypatch.setattr(worker, "_finish_receive", wait_for_wire)
        try:
            worker.rebatch_exchange(1, [(1, "rebatch_receive", (0, (b, c)))])
            assert started.wait(1) and not pager.prefetched
            worker.rebatch_exchange(1, [(2, "rebatch_prefetch", (0, (c,)))])
            assert set(pager.prefetched) == {("C", 0)}
            assert len(pager.prefetched[("C", 0)].result(timeout=1)) == 4
        finally:
            arrived.set()


def test_input_storage_is_retained_on_the_consumer_stream(monkeypatch):
    import torch

    from vllm.distributed.hetero_pp.rebatch import ActivationInbox

    a, b = (Work(x, 0, 0, 1) for x in "AB")
    inbox = ActivationInbox(2, 8, 4)
    inbox.reserve(0, (a, b))
    inbox.deliver(0, (a, b), {"hidden": torch.tensor([[1], [2]], dtype=torch.int32)})
    received = {inbox.ready[k]["hidden"].data_ptr() for k in (a, b)}
    uses = []
    stream = object()
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda t, s: uses.append((t.data_ptr(), s))
    )
    assert inbox.take((b, a), consumer_stream=stream)["hidden"].flatten().tolist() == [
        2,
        1,
    ]
    assert set(uses) == {(ptr, stream) for ptr in received}
