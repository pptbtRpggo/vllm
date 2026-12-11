# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nonblocking device-stream timing for the experimental paged PP worker."""
import json
from collections import deque
from contextlib import contextmanager


class StageMeter:
    def __init__(self, rank, trace, event_factory):
        self.rank = rank
        self.trace = trace
        self.event_factory = event_factory
        self.previous = None
        self.pending = deque()

    @contextmanager
    def forward(self, requests, read_wait_ns):
        self.drain()
        start, end = self.event_factory(), self.event_factory()
        start.record()
        yield
        end.record()
        self.pending.append((start, end, self.previous, requests, read_wait_ns))
        self.previous = end, requests[0]

    def drain(self):
        while self.pending and self.pending[0][1].query():
            start, end, prev, requests, wait = self.pending.popleft()
            row = dict(
                op="stage_meter",
                rank=self.rank,
                requests=requests,
                previous=prev[1] if prev else None,
                model_ms=start.elapsed_time(end),
                gap_ms=prev[0].elapsed_time(start) if prev else None,
                read_wait_ns=wait,
            )
            self.trace.write(json.dumps(row) + "\n")

