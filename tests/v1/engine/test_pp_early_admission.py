# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.multiproc_executor import FutureWrapper


def test_idle_slot_survives_until_new_prefill():
    # The first batch already has all its tokens scheduled. An empty worker
    # RPC here would occupy the second slot and block admission of batch B.
    sched = object.__new__(Scheduler)
    sched.running = [
        SimpleNamespace(
            num_computed_tokens=64, num_tokens_with_spec=64, num_output_placeholders=0
        )
    ]
    sched.waiting = deque()
    sched.skipped_waiting = deque()
    sched.connector = sched.ec_connector = None
    sched.finished_req_ids = {"already-finished"}
    sched.has_requests = lambda: True
    sched.schedule = Mock(side_effect=AssertionError("submitted an empty step"))
    pending: Future[str] = Future()
    core = object.__new__(EngineCore)
    core.batch_queue_size = 2
    core.batch_queue = deque([(pending, object(), pending)])
    core.pp_early_admission = True
    core.scheduler = sched
    core.is_pooling_model = False
    core.is_ec_consumer = True
    core.log_error_detail = core.log_iteration_details = lambda _: nullcontext()
    core._process_aborts_queue = lambda: None
    core.model_executor = Mock()

    assert core.step_with_batch_queue() == (None, False)
    assert len(core.batch_queue) == 1

    sched.waiting.append("B")
    next_batch = SimpleNamespace(
        total_num_scheduled_tokens=64, pending_structured_output_tokens=False
    )
    sched.schedule = lambda: next_batch
    sched.get_grammar_bitmask = lambda _: None
    events = []

    def submit(output, non_block):
        assert non_block and not pending.done()
        events.append("submit B")
        pending.set_result("A")
        return Future()

    def update(_, result):
        events.append(result)
        return {}

    core.model_executor.execute_model.side_effect = submit
    sched.update_from_output = update
    assert core.step_with_batch_queue() == ({}, True)
    assert events == ["submit B", "A"]


def test_mp_poll_keeps_rpc_order_and_propagates_errors():
    queue: deque[FutureWrapper] = deque()
    available = set()
    calls = []

    def receive(i):
        calls.append(i)
        if i == 2:
            raise RuntimeError("worker failed")
        return i

    first, second = [
        FutureWrapper(
            queue, lambda i=i: receive(i), response_ready=lambda i=i: i in available
        )
        for i in (1, 2)
    ]
    assert not second.poll() and not calls
    available.add(1)
    assert not second.poll() and calls == [1] and first.result() == 1
    available.add(2)
    assert second.poll() and isinstance(second.exception(), RuntimeError)
    assert not queue


def test_ring_marker_before_overflow_payload():
    # The writer publishes the ring marker before it sends the multipart data.
    # Receiving a marker alone must never block the core thread in recv().
    import zmq

    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    reader = object.__new__(MessageQueue)
    reader.shutting_down = reader._is_remote_reader = False
    reader._is_local_reader = True
    reader.current_idx = reader.local_reader_rank = 0
    reader.buffer = SimpleNamespace(
        get_metadata=lambda _: nullcontext(bytes([1, 0])),
        get_data=lambda _: nullcontext(bytes([1])),
    )
    with zmq.Context() as ctx, ctx.socket(zmq.PAIR) as tx, ctx.socket(zmq.PAIR) as rx:
        rx.bind("inproc://pp-ready")
        tx.connect("inproc://pp-ready")
        reader.local_socket = rx
        assert not reader.is_readable()
        tx.send(b"payload")
        assert rx.poll(timeout=1000)
        assert reader.is_readable() and reader.is_readable()
        assert rx.recv() == b"payload"


def test_chunks_and_connector_work_keep_scheduling():
    sched = object.__new__(Scheduler)
    req = SimpleNamespace(
        num_computed_tokens=64, num_tokens_with_spec=128, num_output_placeholders=0
    )
    sched.running = [req]
    sched.waiting = deque()
    sched.skipped_waiting = deque()
    sched.connector = sched.ec_connector = None
    assert not sched.waiting_for_pipeline_output()
    req.num_computed_tokens = 128
    assert sched.waiting_for_pipeline_output()
    req.num_output_placeholders = 1
    assert not sched.waiting_for_pipeline_output()
    req.num_output_placeholders = 0
    sched.connector = object()
    assert not sched.waiting_for_pipeline_output()
    sched.connector = None
    sched.ec_connector = object()
    assert not sched.waiting_for_pipeline_output()
    sched.ec_connector = None
    sched.skipped_waiting.append(req)
    assert not sched.waiting_for_pipeline_output()
    sched.skipped_waiting.clear()
    sched.running.clear()
    sched.finished_req_ids = {"finished"}
    assert not sched.waiting_for_pipeline_output()


def test_old_future_without_readiness_still_uses_result():
    queue: deque[FutureWrapper] = deque()
    future = FutureWrapper(queue, lambda: 7)
    assert future.poll() is None
    assert future.result() == 7
    assert future.poll()


def test_completed_batch_is_drained_without_another_arrival():
    # A closed-loop client cannot send the replacement before it gets A's
    # output. Progress must also be driven by the worker response alone.
    ready: Future[str] = Future()
    ready.set_result("token A")
    core = object.__new__(EngineCore)
    core.pp_early_admission = True
    core.batch_queue_size = 2
    core.batch_queue = deque([(ready, "batch A", ready)])
    core.scheduler = Mock()
    core.scheduler.waiting_for_pipeline_output.return_value = True
    core.scheduler.schedule.side_effect = AssertionError("redundant worker step")
    core.scheduler.update_from_output.side_effect = lambda batch, token: {batch: token}
    core.log_error_detail = core.log_iteration_details = lambda _: nullcontext()
    core._process_aborts_queue = lambda: None
    assert core.step_with_batch_queue() == ({"batch A": "token A"}, False)
    assert not core.batch_queue
