# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch


def api():
    from vllm.distributed.hetero_pp import rebatch

    return rebatch


def frame(*values):
    t = torch.tensor(values, dtype=torch.int32).reshape(-1, 1)
    return {"hidden_states": t, "residual": -t}


def test_cross_forward_pack_uses_actual_layout_and_retains_unselected_rows():
    rb = api()
    a, b, c, d = [rb.Work(k, 1, 0, n) for k, n in zip("ABCD", [2, 1, 3, 1])]
    inbox = rb.ActivationInbox(max_items=4, max_bytes=56, bytes_per_token=8)
    inbox.reserve(0, (a, b))
    inbox.deliver(0, (b, a), frame(30, 10, 11, 999))
    inbox.reserve(1, (c, d))
    inbox.deliver(1, (c, d), frame(40, 41, 42, 50, 999))
    with pytest.raises((KeyError, ValueError)):
        inbox.take((a, a))
    packed = inbox.take((c, a), padded_rows=6)
    assert packed["hidden_states"].flatten().tolist() == [40, 41, 42, 10, 11, 0]
    assert packed["residual"].flatten().tolist() == [-40, -41, -42, -10, -11, 0]
    assert inbox.take((d, b))["hidden_states"].flatten().tolist() == [50, 30]
    with pytest.raises(KeyError):
        inbox.take((c,))


def test_inflight_credit_cancellation_and_invalid_delivery_are_atomic():
    rb = api()
    inbox = rb.ActivationInbox(max_items=2, max_bytes=16, bytes_per_token=8)
    a, b = (rb.Work(k, 1, 0, 1) for k in "AB")
    a2 = rb.Work("A", 2, 0, 1)
    inbox.reserve(0, (a, b))
    inbox.cancel(a)
    with pytest.raises(BufferError):
        inbox.reserve(1, (a2,))
    with pytest.raises(ValueError):
        inbox.deliver(0, (a, b), frame(9))
    inbox.deliver(0, (a, b), frame(9, 10))
    inbox.reserve(1, (a2,))
    with pytest.raises(ValueError):
        inbox.deliver(0, (a, b), frame(9, 10))
    inbox.deliver(1, (a2,), frame(20))
    with pytest.raises(KeyError):
        inbox.take((a,))
    assert inbox.take((a2, b))["hidden_states"].flatten().tolist() == [20, 10]


def test_prefetch_is_read_only_until_selected_and_reuses_read(tmp_path):
    from vllm.distributed.hetero_pp.stage_ssd import PageStore, StagePager

    t = torch.zeros((2, 4), dtype=torch.int32)
    with PageStore(tmp_path, 16, 0, direct=False) as store:
        pager = StagePager([t], 1, store)
        slot = pager.prepare({"A": (0, 1)}, 4).finish()["A"][0]
        t[slot].fill_(19)
        slot = pager.prepare({"B": (0, 1)}, 4).finish()["B"][0]
        t[slot].fill_(31)
        assert pager.cold_pages({"A": (1, 1)}, 4) == (("A", 0),)
        pager.prefetch({"A": (1, 1)}, 4)
        future = pager.prefetched["A", 0]
        assert list(future.result())
        pager.prefetch({"A": (1, 1)}, 4)
        assert pager.prefetched["A", 0] is future
        assert t[slot].tolist() == [31] * 4
        batch = pager.prepare({"A": (1, 1)}, 4)
        assert batch.reads["A", 0] is future
        assert t[batch.finish()["A"][0]].tolist() == [19] * 4
        pager.prefetch({"B": (1, 1)}, 4)
        pager.forget({"B"})
        assert not pager.prefetched


def test_rank_batch_rebuilds_cached_deltas_for_each_selected_request():
    from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

    rb = api()
    first = SchedulerOutput.make_empty()
    first.num_scheduled_tokens = {"A": 1, "B": 2}
    first.scheduled_cached_reqs = CachedRequestData(
        ["A", "B"], set(), [[71], [81, 82]], {}, [None, ([9],)], [8, 12], [1, 2]
    )
    second = SchedulerOutput.make_empty()
    second.num_scheduled_tokens = {"C": 1}
    second.scheduled_cached_reqs = CachedRequestData(
        ["C"], {"C"}, [[41]], {"C": [7, 41]}, [([3],)], [1], [1]
    )
    batch = rb.stage_batch([("C", second), ("A", first)])
    assert batch.num_scheduled_tokens == {"C": 1, "A": 1}
    assert batch.total_num_scheduled_tokens == 2
    cached = batch.scheduled_cached_reqs
    assert cached.req_ids == ["C", "A"]
    assert cached.new_token_ids == [[41], [71]]
    assert cached.new_block_ids == [([3],), None]
    assert cached.num_computed_tokens == [1, 8]
    assert cached.all_token_ids == {"C": [7, 41]}
    assert cached.resumed_req_ids == {"C"}


def test_stage_decision_interleaves_upstream_batches_and_obeys_deadlines():
    rb = api()
    a, b, c, d = [rb.Work(k, 1, 0, 1) for k in "ABCD"]
    # (upstream forward, ready time, deadline)
    ready = {a: (0, 1, 10.0), b: (0, 1, 100), c: (1, 2, 100), d: (1, 2, 100)}
    assert rb.select_work(ready, set(), 2, 4, 2, 1, now=3) == (a, c)
    assert rb.select_work(ready, {("C", 0)}, 2, 4, 2, 1, now=3) == (a, d)
    ready[d] = (1, 2, 2.5)
    assert rb.select_work(ready, {("D", 0)}, 1, 4, 2, 1, now=3) == (d,)
    long = rb.Work("E", 1, 2, 1)
    assert rb.select_work({long: (0, 0, 5), **ready}, set(), 4, 4, 2, 1, now=3) == (
        d,
        a,
    )


def test_online_controller_commits_a_before_b_and_accepts_late_arrival():
    from collections import deque
    from types import SimpleNamespace

    from vllm.distributed.hetero_pp.rebatch_engine import StageController
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    pending: deque = deque()

    def rpc(method, rank, *args):
        from concurrent.futures import Future

        future: Future = Future()
        pending.append((method, rank, args, future))
        return future

    control = StageController((2, 2), 4, 4, 2, rpc, hold_s=10)

    def submit(ids):
        out = SchedulerOutput.make_empty()
        for rid in ids:
            out.num_scheduled_tokens[rid] = 1
            out.scheduled_new_reqs.append(
                NewRequestData(rid, [1], [], None, None, ([1],), 0, None)
            )
        control.admit(out, {rid: 50 for rid in ids}, now=1)

    submit("AB")

    def complete_commands():
        events = []
        while pending:
            method, rank, args, future = pending.popleft()
            seq, keys = args[:2]
            ids = "".join(k.request_id for k in keys)
            events.append((method, rank, ids))
            future.set_result(
                (
                    set(),
                    SimpleNamespace(req_ids=list(ids))
                    if rank == 1 and method == "rebatch_forward"
                    else None,
                )
            )
        return events

    control.advance(now=1)
    assert ("rebatch_forward", 0, "AB") in complete_commands()
    submit("CD")
    control.advance(now=2)
    assert ("rebatch_forward", 0, "CD") in complete_commands()
    control.advance(now=3)
    assert ("rebatch_forward", 1, "AC") in complete_commands()
    done = control.advance(now=4)
    assert set(done[0].num_scheduled_tokens) == {"A", "C"}
    assert "A" not in control.inflight and "B" in control.inflight
    assert ("rebatch_forward", 1, "BD") in complete_commands()
    assert set(control.advance(now=5)[0].num_scheduled_tokens) == {"B", "D"}
    assert not control.has_work


def test_native_receive_prefetches_and_demultiplexes_wire_layout(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm.distributed import parallel_state
    from vllm.distributed.hetero_pp.native_worker import NativeWorkerMixin
    from vllm.distributed.hetero_pp.stage_ssd import PageStore, StagePager

    rb = api()
    a, b = (rb.Work(k, 1, 1, 1) for k in "AB")
    t = torch.zeros((2, 4), dtype=torch.int32)
    with PageStore(tmp_path, 16, 0, direct=False) as store:
        pager = StagePager([t], 1, store)
        pager.prepare({"A": (0, 1)}, 4).finish()
        pager.prepare({"B": (0, 1)}, 4).finish()

        def receive():
            assert ("A", 0) in pager.prefetched
            return dict(frame(13, 71), rebatch_layout=(0, (b, a)))

        monkeypatch.setattr(
            parallel_state,
            "get_pp_group",
            lambda: SimpleNamespace(recv_tensor_dict=receive),
        )
        worker = NativeWorkerMixin()
        worker._rebatch_inbox = rb.ActivationInbox(2, 32, 8)
        worker.rank = 1
        worker._ssd_pager = pager
        worker._ssd_block_size = 4
        worker.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=4),
            parallel_config=SimpleNamespace(pipeline_parallel_size=4),
        )
        worker.rebatch_receive(1, 0, (a, b))
        assert worker._rebatch_inbox.take((a, b))[
            "hidden_states"
        ].flatten().tolist() == [71, 13]


def test_trace_verifier_checks_producer_identity_and_postponed_sibling():
    from examples.online_serving.hetero_pp.verify_stage_rebatch import inspect_edges

    def event(rank, seq, ids, sources):
        return dict(
            rank=rank,
            sequence=seq,
            op="stage_batch",
            members=[[rid, 0, 0, 1, src] for rid, src in zip(ids, sources)],
        )

    rows = [
        event(0, 0, "AB", [0, 0]),
        event(0, 1, "CD", [1, 1]),
        event(1, 0, "AC", [0, 1]),
        event(1, 1, "BD", [0, 1]),
    ]
    result = inspect_edges(rows, 2)
    assert result[0]["mixed_forwards"] == 2
    assert result[0]["example"]["deferred_request"] in "BD"
    rows[-1]["members"][0][-1] = 1
    with pytest.raises(ValueError, match="producer"):
        inspect_edges(rows, 2)


def test_final_stage_reply_can_pass_unrelated_slow_rank():
    from collections import deque
    from types import SimpleNamespace

    from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc

    class Replies:
        def __init__(self):
            self.values: deque = deque()

        def is_readable(self):
            return bool(self.values)

        def dequeue(self, timeout):
            return WorkerProc.ResponseStatus.SUCCESS, self.values.popleft()

    executor = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.is_failed = False
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda item: None)
    executor.response_mqs = [Replies(), Replies()]
    executor.futures_queue = deque()
    executor.stage_reply_queues = {}
    submit = executor.collective_rpc
    slow = submit(
        "rebatch_forward", non_block=True, unique_reply_rank=0, stage_reply=True
    )
    fast = submit(
        "rebatch_forward", non_block=True, unique_reply_rank=1, stage_reply=True
    )
    executor.response_mqs[1].values.append("sampled A")
    assert fast.poll() and fast.result() == "sampled A"
    assert not slow.poll()
    executor.response_mqs[0].values.append("computed B")
    # A normal collective health call must never consume a pending stage response.
    executor.response_mqs[0].values.append("healthy")
    executor.response_mqs[1].values.append("healthy")
    assert submit("check_health") == ["healthy", "healthy"]
    assert slow.result() == "computed B"


def test_direct_read_trace_identifies_upstream_forward_and_request(tmp_path):
    import io
    import json

    from vllm.distributed.hetero_pp.stage_ssd import PageStore, StagePager

    trace = io.StringIO()
    with PageStore(tmp_path, 16, 0, direct=False, trace=trace) as store:
        pager = StagePager([torch.zeros(2, 4, dtype=torch.int32)], 1, store)
        pager.prepare({"A": (0, 1)}, 4).finish()
        pager.prepare({"B": (0, 1)}, 4).finish()
        pager.prefetch({"A": (1, 1)}, 4, producer_sequence=17)
        pager.prepare({"A": (1, 1)}, 4).finish()
    ev = json.loads(trace.getvalue())
    assert (ev["upstream_sequence"], ev["request_id"], ev["logical_page"]) == (
        17,
        "A",
        0,
    )


@pytest.mark.parametrize("budget", ["soon", -3, float("nan"), float("inf")])
def test_invalid_deadline_is_rejected_before_model_execution(monkeypatch, budget):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine.input_processor import InputProcessor

    monkeypatch.setenv("HETERO_PP_STAGE_REBATCH", "1")
    processor = InputProcessor.__new__(InputProcessor)
    with pytest.raises(ValueError, match="pp_ttft_ms"):
        processor._validate_params(
            SamplingParams(extra_args={"pp_ttft_ms": budget}), ("generate",)
        )
