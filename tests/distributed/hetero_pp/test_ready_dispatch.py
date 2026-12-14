# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from concurrent.futures import Future
from pathlib import Path

from vllm.distributed.hetero_pp.rebatch import Work
from vllm.distributed.hetero_pp.rebatch_engine import StageController
from vllm.distributed.hetero_pp.stage_rl import FEATURES, BatchActor

ACTOR = Path("examples/online_serving/hetero_pp/rl_actor.json")


def scenario():
    ctl = StageController(
        (4, 4),
        128,
        256,
        2,
        lambda *args: Future(),
        hold_s=0.1,
        policy="rl",
        rl_model=ACTOR,
        prefetch="cross-stage",
        dispatch_policy="ready-rl",
    )
    # The same upstream forward delivers 21 and 23. 19 and 21 were preselected
    # for reads before that activation was received.
    a, b, c = (Work("19", 1, 151, 1), Work("21", 2, 65, 1), Work("23", 3, 0, 49))
    ctl.reserved[1] = (a, b)
    ctl.ready[1] = {a: (304, 1.0, 2), b: (305, 1.1, 2), c: (305, 1.1, 2)}
    ctl.deadlines = dict.fromkeys((a, b, c), 2)
    model = ctl.planner.models[1]
    model.disk = {("19", 0), ("19", 1), ("21", 0)}
    model.pending = dict.fromkeys(model.disk, 1.35)
    model.buffered = set()
    actor = dict.fromkeys(FEATURES, 0)
    actor["batch_width"] = 1
    actor["decode_fraction"] = 0.1
    ctl.planner.actor = BatchActor(actor.values())
    return ctl, a, b, c


def test_two_ready_activations_do_not_lock_cold_batch():
    ctl, a, b, c = scenario()
    assert not ctl._receiver_batch(1, True, 1.2)
    assert ctl._receiver_batch(1, False, 1.2) == (c,)
    assert ctl.reserved[1] == (a, b)
    del ctl.ready[1][c]
    # The forecast has elapsed but the worker has not confirmed completion.
    assert not ctl._receiver_batch(1, False, 1.36)
    ctl.planner.models[1].buffered.update(ctl.planner.models[1].disk)
    assert set(ctl._receiver_batch(1, False, 1.37)) == {a, b}
    assert not ctl.reserved[1]


def test_actor_can_choose_a_short_wait_but_cannot_run_unreceived_work():
    ctl, a, b, c = scenario()
    model = ctl.planner.models[1]
    model.pending = dict.fromkeys(model.disk, 1.201)
    assert not ctl._receiver_batch(1, False, 1.2)
    model.buffered.update(model.disk)
    del ctl.ready[1][b]
    chosen = ctl._receiver_batch(1, False, 1.202)
    assert b not in chosen and set(chosen) == {a, c}


def test_full_host_staging_buffer_cannot_deadlock():
    ctl, a, b, c = scenario()
    del ctl.ready[1][c]
    model = ctl.planner.models[1]
    model.pending = {("other", i): 2 for i in range(4)}
    assert set(ctl._receiver_batch(1, False, 1.2)) == {a, b}


def test_worker_reports_completion_separately_from_expired_eta(tmp_path):
    import time

    import torch

    from vllm.distributed.hetero_pp.lookahead import StageModel
    from vllm.distributed.hetero_pp.native_worker import NativeWorkerMixin
    from vllm.distributed.hetero_pp.stage_exchange import StageJobs
    from vllm.distributed.hetero_pp.stage_ssd import PageStore, StagePager

    with PageStore(tmp_path, 4, 0, direct=False) as store, StageJobs() as jobs:
        page = ("21", 0)
        pager = StagePager([torch.zeros((2, 1), dtype=torch.int32)], 1, store)
        worker = NativeWorkerMixin()
        worker.rank, worker._stage_jobs, worker._ssd_pager = 1, jobs, pager
        worker._rolling_policy = worker._ready_dispatch = True
        f = Future()
        f.estimated_ready = time.monotonic() - 1
        pager.prefetched[page] = f

        def poll(i):
            [(ticket, (state, _))] = worker.rebatch_exchange(
                1, [(i, "rebatch_kv_status", ())]
            )
            assert ticket == i
            return state

        first = poll(1)
        assert first["pending"][page] == 0 and page not in first["buffered"]
        f.set_result(b"page")
        second = poll(2)
        model = StageModel()
        model.update(second, 1.0)
        model.update(first, 1.1)
        assert model.buffered == {page}
