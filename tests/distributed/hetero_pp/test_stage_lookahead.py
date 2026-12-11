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

