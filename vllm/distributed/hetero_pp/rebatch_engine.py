# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-owned controller for request-addressable native PP."""

from dataclasses import dataclass
from itertools import count

from .rebatch import Work, select_work, stage_batch


@dataclass
class Operation:
    method: str
    rank: int
    sequence: int
    keys: tuple
    future: object


class StageController:
    def __init__(self, capacities, block_size, max_tokens, max_items, rpc, *, hold_s):
        self.capacities = capacities
        self.block_size = block_size
        self.max_tokens = max_tokens
        self.max_items = max_items
        self.rpc = rpc
        self.hold_s = hold_s
        self.ready: list[dict[Work, tuple[int, float, float]]] = [
            {} for _ in capacities
        ]
        self.cold: list[set[tuple[str, int]]] = [set() for _ in capacities]
        self.sequences = [count() for _ in capacities]
        self.admissions = count()
        self.generations = count()
        self.generation = {}
        self.inflight = set()
        self.sources = {}
        self.deadlines = {}
        self.ops = []

    @property
    def has_work(self):
        return bool(self.ops or self.sources)

    def admit(self, out, deadlines, *, now):
        finished = out.finished_req_ids
        preempted = out.preempted_req_ids or set()
        retired = finished | preempted
        if retired:
            stale = tuple(k for k in self.sources if k.request_id in retired)
            for key in stale:
                self._release(key)
                for queue in self.ready:
                    queue.pop(key, None)
            for rid in retired:
                self.generation.pop(rid, None)
            for rank in range(len(self.ready)):
                f = self.rpc("rebatch_cleanup", rank, finished, preempted, stale)
                self.ops.append(Operation("cleanup", rank, -1, (), f))

        starts = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs}
        cached = out.scheduled_cached_reqs
        starts.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        seq = next(self.admissions)
        for rid, n in out.num_scheduled_tokens.items():
            if rid in self.inflight:
                raise RuntimeError("two pipeline intervals outstanding for one request")
            if rid not in self.generation:
                self.generation[rid] = next(self.generations)
            key = Work(rid, self.generation[rid], starts[rid], n)
            self.sources[key] = out
            self.deadlines[key] = deadlines[rid]
            self.inflight.add(rid)
            self.ready[0][key] = (seq, now, deadlines[rid])

    def _release(self, key):
        del self.sources[key]
        del self.deadlines[key]
        self.inflight.remove(key.request_id)

    def _batch(self, keys):
        return stage_batch([(k.request_id, self.sources[k]) for k in keys])

    def advance(self, *, now):
        completed = None
        for op in self.ops.copy():
            f = op.future
            if not f.done() and not (hasattr(f, "poll") and f.poll()):
                continue
            cold, result = f.result()
            self.cold[op.rank] = cold
            self.ops.remove(op)
            active = tuple(k for k in op.keys if k in self.sources)
            if op.method == "receive":
                for k in active:
                    self.ready[op.rank][k] = (op.sequence, now, self.deadlines[k])
            elif result is not None and active:
                completed = self._batch(active), result
                for key in active:
                    self._release(key)

        for rank in reversed(range(len(self.ready))):
            ready = self.ready[rank]
            if not ready or any(
                op.method == "forward" and op.rank == rank for op in self.ops
            ):
                continue
            # A bounded wait can expose a second upstream forward. Never wait
            # on an empty upstream or beyond the oldest item's local deadline.
            if rank and len({v[0] for v in ready.values()}) == 1:
                upstream = bool(self.ready[rank - 1]) or any(
                    op.rank == rank and op.method == "receive" for op in self.ops
                )
                if upstream and all(
                    now < min(t + self.hold_s, d) for _, t, d in ready.values()
                ):
                    continue
            keys = select_work(
                ready,
                self.cold[rank],
                self.max_items,
                self.max_tokens,
                self.capacities[rank],
                self.block_size,
                now=now,
            )
            if not keys:
                raise RuntimeError("no queued request fits local stage budgets")
            origins = tuple(ready.pop(k)[0] for k in keys)
            seq = next(self.sequences[rank])
            batch = self._batch(keys)
            f = self.rpc("rebatch_forward", rank, seq, keys, batch, origins)
            self.ops.append(Operation("forward", rank, seq, keys, f))
            if rank + 1 < len(self.ready):
                recv = self.rpc("rebatch_receive", rank + 1, seq, keys)
                self.ops.append(Operation("receive", rank + 1, seq, keys, recv))
        return completed
