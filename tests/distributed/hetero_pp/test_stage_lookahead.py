# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import io
import json


def test_stage_meter_reports_model_span_and_inter_forward_gap_without_sync():
    from vllm.distributed.hetero_pp.stage_meter import StageMeter

    times = iter([2.0, 8.0, 20.0, 24.0])

    class Event:
        def record(self):
            self.t = next(times)

        def query(self):
            return True

        def elapsed_time(self, later):
            return later.t - self.t

    trace = io.StringIO()
    meter = StageMeter(2, trace, Event)
    with meter.forward(("A",), 127):
        pass
    with meter.forward(("B",), 33):
        pass
    meter.drain()
    a, b = map(json.loads, trace.getvalue().splitlines())
    assert a["model_ms"] == 6 and a["gap_ms"] is None
    assert b["model_ms"] == 4 and b["gap_ms"] == 12
    assert b["previous"] == "A" and b["read_wait_ns"] == 33


def test_wait_for_early_upstream_batch_but_dispatch_when_it_will_be_late():
    from vllm.distributed.hetero_pp.lookahead import RollingPlanner
    from vllm.distributed.hetero_pp.rebatch import Work

    a, b = (Work(x, 0, 8, 1) for x in "AB")
    p = RollingPlanner((4, 4), 16, 16, 2, 0.020)
    for n in (1, 2):
        p.models[1].observe((n, n, 8 * n), 0.008)
    queues = [{}, {a: (0, 0.0, 1.0)}]
    deadlines = {a: 1.0, b: 1.0}
    assert p.choose(1, queues, deadlines, (0, 0), [{}, {b: (0.002, 0)}], 0) == ()
    assert p.choose(1, queues, deadlines, (0, 0), [{}, {b: (0.100, 0)}], 0) == (a,)
    deadlines[a] = 0.009
    assert p.choose(1, queues, deadlines, (0, 0), [{}, {b: (0.002, 0)}], 0) == (a,)


def test_upstream_selection_changes_with_the_downstream_kv_state():
    from vllm.distributed.hetero_pp.lookahead import RollingPlanner
    from vllm.distributed.hetero_pp.rebatch import Work

    a, b = (Work(x, 0, 8, 1) for x in "AB")
    p = RollingPlanner((2, 2), 16, 16, 1, 0.0)
    queues = [{a: (0, 0, 1), b: (0, 0, 1)}, {}]
    for m in p.models:
        m.observe((1, 1, 8), 0.01)
    for cold in (b, a):
        p.models[1].read_s = 0.080
        p.models[1].disk = {(cold.request_id, 0)}
        assert p.choose(0, queues, {a: 1, b: 1}, (0, 0), [{}, {}], 0) == (cold,)


def test_forecast_serial_reads_and_prepared_pages():
    from vllm.distributed.hetero_pp.lookahead import RollingPlanner
    from vllm.distributed.hetero_pp.rebatch import Work

    planner = RollingPlanner((2,), 16, 16, 2, 0.1)
    a, b = (Work(r, 0, 8, 1) for r in "AB")
    model = planner.models[0]
    model.disk = {("A", 0), ("B", 0)}
    model.read_s = 0.125
    model.observe((2, 2, 16), 0.25)
    assert planner.finish_time(0, (a, b), 1) == 1.5
    model.pending = {("A", 0): 1.0}
    assert planner.finish_time(0, (a, b), 1) == 1.375


def test_read_wait_excludes_completed_future(monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace

    import torch

    from vllm.distributed.hetero_pp import stage_ssd

    t = torch.zeros((2, 1), dtype=torch.uint8)
    from threading import RLock

    p = SimpleNamespace(
        lock=RLock(),
        tensors=[t],
        sizes=[1],
        resident={"a": 1},
        store=SimpleNamespace(check_writes=lambda: None, free=[]),
        disk={"a": 0},
    )
    ready = Future()
    ready.set_result(bytearray([3]))
    batch = stage_ssd.PageBatch(p, ["a"], {"a": ready}, {})
    batch.finish()
    assert batch.read_wait_ns == 0 and t[1].item() == 3
    p.disk["a"] = 0
    pending = SimpleNamespace(done=lambda: False, result=lambda: bytearray([4]))
    ticks = iter([100, 1100])
    monkeypatch.setattr(stage_ssd.time, "monotonic_ns", lambda: next(ticks))
    batch = stage_ssd.PageBatch(p, ["a"], {"a": pending}, {})
    batch.finish()
    assert batch.read_wait_ns == 1000 and t[1].item() == 4
