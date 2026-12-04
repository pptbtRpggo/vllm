# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-memory timing of one isolated PP calibration on the EngineCore clock."""

from time import monotonic_ns

from vllm.distributed.pp_batch_shape import scheduled_batch_id


class ProfileClock:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.admitted = {}
        self.batches = []
        self.pending = {}
        self.add = scheduler.add_request
        self.schedule = scheduler.schedule
        self.update = scheduler.update_from_output
        scheduler.add_request = self.record_add
        scheduler.schedule = self.record_schedule
        scheduler.update_from_output = self.record_update

    def record_add(self, request):
        self.admitted[request.request_id] = monotonic_ns()
        return self.add(request)

    def record_schedule(self):
        start = monotonic_ns()
        out = self.schedule()
        if out.num_scheduled_tokens:
            row = dict(
                schedule_start_ns=start,
                dispatch_ns=monotonic_ns(),
                batch_id=scheduled_batch_id(out),
                scheduled=dict(out.num_scheduled_tokens),
            )
            self.batches.append(row)
            self.pending[id(out)] = row
        return out

    def record_update(self, scheduler_output, model_runner_output):
        row = self.pending.pop(id(scheduler_output), None)
        if row is not None:
            row["return_ns"] = monotonic_ns()
        return self.update(scheduler_output, model_runner_output)

    def finish(self):
        self.scheduler.add_request = self.add
        self.scheduler.schedule = self.schedule
        self.scheduler.update_from_output = self.update
        if self.pending:
            raise ValueError("TTFT capture stopped with unfinished batches")
        return dict(admitted=self.admitted, batches=self.batches)
