# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-stage work and completion queues for online PP scheduling."""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import count


class StageJobs:
    """Ordered model and receive lanes, with independently identifiable replies."""

    def __init__(self, compute_init=None, receive_init=None):
        self.compute = ThreadPoolExecutor(1, "pp-model", initializer=compute_init)
        self.receive = ThreadPoolExecutor(1, "pp-recv", initializer=receive_init)
        self.futures = {}

    def submit(self, ticket, lane, fn, args):
        if lane == "control":
            future = Future()
            future.set_result(fn(*args))
        else:
            pool = self.receive if lane == "receive" else self.compute
            future = pool.submit(fn, *args)
        self.futures[ticket] = future

    def collect(self):
        done = []
        for ticket, future in list(self.futures.items()):
            if future.done():
                done.append((ticket, future.result()))
                del self.futures[ticket]
        return done

    def close(self):
        self.receive.shutdown(cancel_futures=True)
        self.compute.shutdown(cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class StageRPC:
    """One short exchange RPC per rank in flight; jobs need not finish in FIFO order."""

    def __init__(self, rpc, ranks, timeout):
        self.rpc = rpc
        self.timeout = timeout
        self.queue = [[] for _ in range(ranks)]
        self.jobs = [{} for _ in range(ranks)]
        self.exchange = [None] * ranks
        self.retry = [0.0] * ranks
        self.tickets = count()

    def __call__(self, method, rank, *args):
        ticket = next(self.tickets)
        future = Future()
        self.jobs[rank][ticket] = future, time.monotonic() + self.timeout
        self.queue[rank].append((ticket, method, args))
        return future

    def flush(self, rank, now):
        if self.queue[rank] and self.exchange[rank] is None:
            self._send(rank, now)

    def _send(self, rank, now):
        commands, self.queue[rank] = self.queue[rank], []
        self.exchange[rank] = self.rpc("rebatch_exchange", rank, commands)
        self.retry[rank] = now + 0.003

    def advance(self, now, *, poll_idle=True):
        for rank, pending in enumerate(self.jobs):
            for _, deadline in pending.values():
                if now > deadline:
                    raise TimeoutError(
                        f"stage {rank} failed to finish a dispatched job"
                    )
            active = self.exchange[rank]
            if active is not None:
                if not active.done() and not active.poll():
                    continue
                for ticket, result in active.result():
                    future, _ = pending.pop(ticket)
                    future.set_result(result)
                self.exchange[rank] = None
            if pending and (
                self.queue[rank] or (poll_idle and now >= self.retry[rank])
            ):
                self._send(rank, now)
