# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-owned controller for request-addressable native PP."""

import json
import os
import time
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
    dispatch: float = 0.0
    expected: float = 0.0


class StageController:
    def __init__(
        self,
        capacities,
        block_size,
        max_tokens,
        max_items,
        rpc,
        *,
        hold_s,
        policy="greedy",
        rl_model=None,
        planning_trace=None,
        prefetch=None,
        dispatch_policy="reserved",
    ):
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
        self.planner = None
        self.revision = 0
        self.deferred = {}
        self.planning_trace = planning_trace
        if prefetch not in (None, "upstream", "selected", "cross-stage"):
            raise ValueError("unknown KV prefetch trigger")
        self.prefetch = prefetch
        self.intact = os.environ.get("HETERO_PP_INTACT_BATCHES") == "1"
        if self.intact and (
            policy != "rl"
            or prefetch not in ("selected", "cross-stage")
            or min(capacities) != capacities[0]
        ):
            raise ValueError(
                "intact replay requires selected RL and stage 0 to fit all stages"
            )
        if dispatch_policy not in ("reserved", "ready-rl") or (
            dispatch_policy == "ready-rl"
            and (policy != "rl" or prefetch != "cross-stage" or self.intact)
        ):
            raise ValueError(
                "ready-rl dispatch requires cross-stage RL with free batch membership"
            )
        self.dispatch_policy = dispatch_policy
        self.wait_since = [None for _ in capacities]
        self.next_probe = [0.0 for _ in capacities]
        self.reserved = [() for _ in capacities]
        self.decisions = [count() for _ in capacities]
        if policy in ("lookahead", "rl"):
            from .lookahead import RollingPlanner

            self.planner = RollingPlanner(
                capacities, block_size, max_tokens, max_items, hold_s
            )
            if policy == "rl":
                from .stage_rl import BatchActor

                if not rl_model:
                    raise ValueError("rl policy requires a checkpoint")
                self.planner.actor = BatchActor.load(rl_model)
        elif policy != "greedy":
            raise ValueError(f"unknown stage rebatch policy: {policy}")
        self.read_ahead = None
        if prefetch == "cross-stage":
            from .read_ahead import ReadAhead

            if self.planner is None:
                raise ValueError("cross-stage prefetch requires lookahead or rl")
            self.read_ahead = ReadAhead(self.planner)

    @property
    def has_work(self):
        return bool(self.ops or self.sources)

    def admit(self, out, deadlines, *, now):
        finished = out.finished_req_ids
        preempted = out.preempted_req_ids or set()
        retired = finished | preempted
        if retired or out.num_scheduled_tokens:
            self.revision += 1
        if retired:
            if self.planner and self.planner.actor is not None:
                self.planner.started_requests.difference_update(retired)
            stale = tuple(k for k in self.sources if k.request_id in retired)
            for key in stale:
                self._release(key)
                for queue in self.ready:
                    queue.pop(key, None)
            for rank, keys in enumerate(self.reserved):
                self.reserved[rank] = tuple(k for k in keys if k not in stale)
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
        if self.read_ahead is not None:
            self.read_ahead.forget(key)
        del self.sources[key]
        del self.deadlines[key]
        self.inflight.remove(key.request_id)

    def _batch(self, keys):
        return stage_batch([(k.request_id, self.sources[k]) for k in keys])

    def _plan(self, rank, now, *, preparing=False):
        revision, retry = self.deferred.get(rank, (-1, 0))
        if revision == self.revision and now < retry:
            return ()
        start = time.perf_counter_ns()
        busy = [now] * len(self.ready)
        transfers = [{} for _ in self.ready]
        for op in self.ops:
            if op.method == "forward":
                busy[op.rank] = max(now, op.expected)
            elif op.method == "receive":
                for key in op.keys:
                    if key in self.sources:
                        transfers[op.rank][key] = (max(now, op.expected), op.dispatch)
        announced = None
        groups = None
        if preparing:
            announced = {
                k: dispatched for k, (_, dispatched) in transfers[rank].items()
            }
            if self.intact:
                by_origin = {}
                for key, (sequence, _, _) in self.ready[rank].items():
                    by_origin.setdefault(sequence, []).append(key)
                for op in self.ops:
                    if op.method == "receive" and op.rank == rank:
                        by_origin[op.sequence] = [
                            k for k in op.keys if k in self.sources
                        ]
                groups = tuple(tuple(g) for g in by_origin.values() if g)
        keys = self.planner.choose(
            rank,
            self.ready,
            self.deadlines,
            busy,
            transfers,
            now,
            prefetch="selected" if self.read_ahead is not None else self.prefetch,
            announced=announced,
            intact_groups=groups,
        )
        elapsed = time.perf_counter_ns() - start
        if not keys and self.ready[rank]:
            retry = min(
                min(t + self.hold_s, d) for _, t, d in self.ready[rank].values()
            )
            self.deferred[rank] = self.revision, retry
        if self.planning_trace:
            self.planning_trace.write(
                json.dumps(
                    dict(
                        op="planning",
                        rank=rank,
                        requests=[k.request_id for k in self.ready[rank]],
                        elapsed_ns=elapsed,
                        selected=[k.request_id for k in keys],
                    )
                )
                + "\n"
            )
        return keys

    def _selected_prefetch(self, rank, keys, now):
        decision = next(self.decisions[rank])
        if self.planning_trace:
            self.planning_trace.write(
                json.dumps(
                    dict(
                        op="commit_batch",
                        rank=rank,
                        decision=decision,
                        mono_ns=round(now * 1e9),
                        members=[
                            [k.request_id, k.generation, k.start, k.count] for k in keys
                        ],
                        activation_ready=[k in self.ready[rank] for k in keys],
                        incoming=[
                            [op.sequence, [k.request_id for k in op.keys]]
                            for op in self.ops
                            if op.method == "receive" and op.rank == rank
                        ],
                    )
                )
                + "\n"
            )
        if self.prefetch in ("selected", "cross-stage"):
            f = self.rpc("rebatch_prefetch", rank, decision, keys)
            self.ops.append(Operation("prefetch", rank, decision, keys, f, now))

    def _receiver_batch(self, rank, busy, now):
        ready = self.ready[rank]
        reserved = self.reserved[rank]
        if not reserved:
            if not ready and not any(
                op.rank == rank and op.method == "receive" for op in self.ops
            ):
                return ()
            reserved = self._plan(rank, now, preparing=True)
            if reserved:
                self.reserved[rank] = reserved
                if self.read_ahead is not None:
                    self.revision += 1
                self._selected_prefetch(rank, reserved, now)
        if self.dispatch_policy == "ready-rl":
            if (
                busy
                or not ready
                or any(op.rank == rank and op.method == "cleanup" for op in self.ops)
            ):
                self.wait_since[rank] = None
                return ()
            return self._dispatch_received(rank, now)
        if busy or not reserved:
            return ()
        if all(k in ready for k in reserved):
            self.reserved[rank] = ()
            return reserved
        # Work already in HBM can use the lane during a late activation.
        model = self.planner.models[rank]
        others = [k for k in ready if k not in reserved]
        pages = self.planner.pages(others)
        hot = {
            k: ready[k] for k in others if not any(p in model.disk for p in pages[k])
        }
        if self.intact:
            blocked = {v[0] for k, v in ready.items() if k not in hot}
            hot = {k: v for k, v in hot.items() if v[0] not in blocked}
        if hot:
            keys = select_work(
                hot,
                set(),
                1 if self.intact else self.max_items,
                self.max_tokens,
                self.capacities[rank],
                self.block_size,
                now=now,
            )
            if self.intact:
                origin = hot[keys[0]][0]
                keys = tuple(k for k, v in hot.items() if v[0] == origin)
            self._selected_prefetch(rank, keys, now)
            return keys
        return ()

    def _dispatch_received(self, rank, now):
        from .ready_dispatch import dispatch_choice

        ready = self.ready[rank]
        prepared = self.reserved[rank]
        model = self.planner.models[rank]
        keys, missing, reason = dispatch_choice(
            self.planner, rank, ready, self.deadlines, now
        )
        # A bounded host staging buffer can leave part of a prepared batch
        # unissued. Demand paging must still make progress under this pressure.
        if prepared and all(k in ready for k in prepared):
            unissued = any(missing[k].difference(model.pending) for k in prepared)
            pending_submit = any(
                op.rank == rank and op.method in ("prefetch", "read_ahead", "cleanup")
                for op in self.ops
            )
            oldest = min(ready[k][1] for k in prepared)
            if (
                unissued
                and not pending_submit
                and (not keys or now - oldest >= max(0.1, self.hold_s))
            ):
                keys, reason = prepared, "demand"

        if not keys:
            if self.wait_since[rank] is None:
                self.wait_since[rank] = now
            # ETA is only a hint to poll the actual future. Limit to one probe
            # in flight, and back off if a read exceeds its predicted duration.
            if (
                now >= self.next_probe[rank]
                and any(
                    model.pending.get(p, float("inf")) <= now
                    for row in missing.values()
                    for p in row
                )
                and not any(
                    op.rank == rank and op.method == "kv_status" for op in self.ops
                )
            ):
                f = self.rpc("rebatch_kv_status", rank)
                self.ops.append(Operation("kv_status", rank, -1, (), f, now))
                self.next_probe[rank] = now + 0.003
            return ()

        if self.planning_trace:

            def member(k):
                return (k.request_id, k.generation, k.start, k.count)

            self.planning_trace.write(
                json.dumps(
                    dict(
                        op="dispatch_choice",
                        rank=rank,
                        mono_ns=round(now * 1e9),
                        reason=reason,
                        prepared=list(map(member, prepared)),
                        chosen=list(map(member, keys)),
                        received=[(member(k), len(row)) for k, row in missing.items()],
                        controller_wait_ns=(
                            round((now - self.wait_since[rank]) * 1e9)
                            if self.wait_since[rank] is not None
                            else 0
                        ),
                    )
                )
                + "\n"
            )
        self.wait_since[rank] = None
        self.reserved[rank] = tuple(k for k in prepared if k not in keys)
        return keys

    def _issue_read_ahead(self, rank, busy_until, now):
        notices = self.read_ahead.notices[rank]
        if not notices:
            return
        demand = set(self.ready[rank])
        for op in self.ops:
            if op.rank != rank:
                continue
            if op.method in ("read_ahead", "cleanup"):
                return
            demand.update(op.keys)
        choice = self.read_ahead.choose(rank, demand, self.deadlines, busy_until, now)
        if choice is None:
            return
        key, notice = choice
        decision = next(self.decisions[rank])
        keys = (key,)
        f = self.rpc(
            "rebatch_read_ahead", rank, decision, keys, notice.origin, notice.sequence
        )
        self.ops.append(Operation("read_ahead", rank, decision, keys, f, now))
        self.revision += 1
        if self.planning_trace:
            self.planning_trace.write(
                json.dumps(
                    dict(
                        op="read_ahead",
                        rank=rank,
                        decision=decision,
                        source_rank=notice.origin,
                        source_sequence=notice.sequence,
                        member=[key.request_id, key.generation, key.start, key.count],
                        mono_ns=round(now * 1e9),
                        activation_eta=notice.activation_eta,
                        predecessor_start=notice.predecessor_start,
                    )
                )
                + "\n"
            )

    def advance(self, *, now):
        if self.read_ahead is not None:
            self.rpc.advance(now, poll_idle=False)
        elif self.prefetch is not None:
            self.rpc.advance(now)
        completed = None
        for op in self.ops.copy():
            f = op.future
            if not f.done() and not (hasattr(f, "poll") and f.poll()):
                continue
            cold, result = f.result()
            self.revision += 1
            if self.planner and cold is not None:
                model = self.planner.models[op.rank]
                model.update(cold, now)
                if op.method == "forward":
                    residual = max(0.0, now - op.expected + model.overhead_s)
                    model.overhead_s = 0.9 * model.overhead_s + 0.1 * residual
            elif not self.planner:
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

        ranks = range(len(self.ready))
        if self.read_ahead is not None:
            busy_until = [now] * len(self.ready)
            for op in self.ops:
                if op.method == "forward":
                    busy_until[op.rank] = max(now, op.expected)
        for rank in ranks if self.read_ahead is not None else reversed(ranks):
            ready = self.ready[rank]
            busy = any(op.method == "forward" and op.rank == rank for op in self.ops)
            receiver = self.prefetch is not None and rank > 0
            if not receiver and (not ready or busy):
                continue
            # A bounded wait can expose a second upstream forward. Never wait
            # on an empty upstream or beyond the oldest item's local deadline.
            if not self.planner and rank and len({v[0] for v in ready.values()}) == 1:
                upstream = bool(self.ready[rank - 1]) or any(
                    op.rank == rank and op.method == "receive" for op in self.ops
                )
                if upstream and all(
                    now < min(t + self.hold_s, d) for _, t, d in ready.values()
                ):
                    continue
            keys = (
                self._receiver_batch(rank, busy, now)
                if receiver
                else self._plan(rank, now)
                if self.planner
                else select_work(
                    ready,
                    self.cold[rank],
                    self.max_items,
                    self.max_tokens,
                    self.capacities[rank],
                    self.block_size,
                    now=now,
                )
            )
            if not keys:
                if self.planner:
                    continue
                raise RuntimeError("no queued request fits local stage budgets")
            if rank == 0 and self.planner and self.planner.actor is not None:
                self.planner.started_requests.update(k.request_id for k in keys)
            origins = tuple(ready.pop(k)[0] for k in keys)
            seq = next(self.sequences[rank])
            batch = self._batch(keys)
            f = self.rpc("rebatch_forward", rank, seq, keys, batch, origins)
            self.revision += 1
            expected = (
                self.planner.finish_time(rank, keys, now) if self.planner else 0.0
            )
            self.ops.append(Operation("forward", rank, seq, keys, f, now, expected))
            if self.read_ahead is not None:
                self.rpc.flush(rank, now)
                busy_until[rank] = expected
                self.read_ahead.announce(rank, seq, keys, expected, busy_until)
            if rank + 1 < len(self.ready):
                recv = self.rpc("rebatch_receive", rank + 1, seq, keys)
                self.ops.append(
                    Operation("receive", rank + 1, seq, keys, recv, now, expected)
                )
        if self.read_ahead is not None:
            for rank in ranks:
                self._issue_read_ahead(rank, busy_until[rank], now)
            self.rpc.advance(now)
        return completed
