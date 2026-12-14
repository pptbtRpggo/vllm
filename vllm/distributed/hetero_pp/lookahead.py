# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded receding-horizon scheduling for request-addressable PP."""

from collections import OrderedDict
from itertools import combinations


def batch_shape(keys):
    return len(keys), sum(k.count for k in keys), sum(k.start for k in keys)


def shape_bucket(shape):
    n, tokens, context = shape
    return n, tokens.bit_length(), context.bit_length()


class StageModel:
    def __init__(self):
        self.times = {}
        self.resident = ()
        self.disk = set()
        self.pending = {}
        self.buffered = set()
        self.snapshot_ns = -1
        self.read_s = self.copy_s = 0.0
        self.queue_free = 0.0
        self.overhead_s = 0.0

    def observe(self, shape, seconds):
        if seconds > 0:
            key = shape_bucket(shape)
            self.times[key] = 0.8 * self.times.get(key, seconds) + 0.2 * seconds

    def compute(self, keys):
        key = shape_bucket(batch_shape(keys))
        if key in self.times:
            return self.times[key]
        if not self.times:
            # Bootstrap only until a worker reports a completed device event.
            return 0.004 + 0.0001 * sum(k.count for k in keys)
        nearest = min(self.times, key=lambda k: sum(abs(a - b) for a, b in zip(k, key)))
        return self.times[nearest]

    def update(self, feedback, now):
        for shape, seconds in feedback["samples"]:
            self.observe(shape, seconds)
        snapshot = feedback.get("snapshot_ns", self.snapshot_ns)
        if snapshot < self.snapshot_ns:
            return
        self.snapshot_ns = snapshot
        self.buffered = feedback.get("buffered", set())
        self.resident = feedback["resident"]
        self.disk = feedback["disk"]
        self.read_s = feedback["read_s"]
        self.copy_s = feedback["copy_s"]
        self.pending = {key: now + left for key, left in feedback["pending"].items()}
        self.queue_free = now + feedback["queue_s"]


class StageForecast:
    """One serial stage compute lane and one serial SSD service lane."""

    def __init__(
        self, model, capacity, pages, incoming, free, *, selected=False, now=0.0
    ):
        self.selected = selected
        self.next_selection = now
        self.model = model
        self.capacity = capacity
        self.pages = pages
        self.free = free
        self.io_free = model.queue_free
        self.pending = model.pending.copy()
        self.resident = OrderedDict.fromkeys(model.resident)
        self.disk = model.disk.copy()
        self.issues = sorted(
            ((issue, key) for key, (_, issue) in incoming.items() if issue is not None),
            key=lambda x: x[0],
        )
        self.cursor = 0

    def read(self, page, issue):
        self.io_free = max(self.io_free, issue) + self.model.read_s
        self.pending[page] = self.io_free

    def take(self, keys, arrivals):
        dispatch = max(self.free, *(arrivals[k][0] for k in keys))
        if self.selected:
            # A stage can prepare one batch ahead of the compute lane. It must
            # have heard about every member before committing this selection.
            issue = max(self.next_selection, *(arrivals[k][1] or 0.0 for k in keys))
            for k in keys:
                for page in self.pages[k]:
                    if (
                        page in self.disk
                        and page not in self.resident
                        and page not in self.pending
                        and len(self.pending) < self.capacity
                    ):
                        self.read(page, issue)
            self.next_selection = dispatch
        while (
            not self.selected
            and self.cursor < len(self.issues)
            and self.issues[self.cursor][0] <= dispatch
        ):
            issue, key = self.issues[self.cursor]
            self.cursor += 1
            for page in self.pages[key]:
                if (
                    page in self.disk
                    and page not in self.pending
                    and len(self.pending) < self.capacity
                ):
                    self.read(page, issue)
        begin = dispatch
        needed = [p for k in keys for p in self.pages[k]]
        restored = 0
        # Touch resident members before evicting victims for this batch.
        for page in needed:
            if page in self.resident:
                self.resident.move_to_end(page)
        for page in needed:
            if page in self.resident:
                continue
            if page in self.disk:
                if page not in self.pending:
                    self.read(page, dispatch)
                begin = max(begin, self.pending.pop(page))
                self.disk.discard(page)
                restored += 1
            if len(self.resident) == self.capacity:
                victim, _ = self.resident.popitem(last=False)
                self.disk.add(victim)
            self.resident[page] = None
        self.free = (
            begin
            + restored * self.model.copy_s
            + self.model.compute(keys)
            + self.model.overhead_s
        )
        return self.free, dispatch


class RollingPlanner:
    """Compare first dispatches on the same finite set of token intervals."""

    horizon = 6

    def __init__(self, capacities, block_size, max_tokens, max_items, hold_s):
        self.capacities = capacities
        self.block_size = block_size
        self.max_tokens = max_tokens
        self.max_items = max_items
        self.hold_s = hold_s
        self.models = [StageModel() for _ in capacities]
        self.actor = None
        self.started_requests = set()

    def feasible(self, batch, rank, pages):
        return (
            sum(k.count for k in batch) <= self.max_tokens
            and sum(len(pages[k]) for k in batch) <= self.capacities[rank]
        )

    def pages(self, keys):
        return {
            k: tuple(
                (k.request_id, i)
                for i in range(
                    (k.start + k.count + self.block_size - 1) // self.block_size
                )
            )
            for k in keys
        }

    def finish_time(self, rank, keys, now):
        arrivals = dict.fromkeys(keys, (now, None))
        state = StageForecast(
            self.models[rank], self.capacities[rank], self.pages(keys), arrivals, now
        )
        return state.take(keys, arrivals)[0]

    def rollout(
        self, rank, arrivals, busy, pages, first=(), *, selected=False, now=0.0
    ):
        model = self.models[rank]
        state = StageForecast(
            model,
            self.capacities[rank],
            pages,
            arrivals,
            busy,
            selected=selected and rank > 0,
            now=now,
        )
        remaining = dict(arrivals)
        departed = {}
        while remaining:
            if first:
                batch, first = first, ()
            else:
                # In the continuation, serve the earliest estimated runnable item,
                # then pack other items ready at that time. It may mix producers.
                def ready(key):
                    activation, issue = remaining[key]
                    t = max(state.free, activation)
                    missing = [p for p in pages[key] if p in state.disk]
                    reads = [p for p in missing if p not in state.pending]
                    if reads:
                        issue_at = t if issue is None else issue
                        if state.selected:
                            issue_at = max(state.next_selection, issue or 0.0)
                        io = max(state.io_free, issue_at)
                        t = max(t, io + len(reads) * model.read_s)
                    return max(
                        [t] + [state.pending[p] for p in missing if p in state.pending]
                    )

                times = {k: ready(k) for k in remaining}
                ordered = sorted(remaining, key=times.get)
                batch = (ordered[0],)
                for k in ordered[1:]:
                    if len(batch) >= self.max_items or times[k] > times[batch[0]]:
                        break
                    if self.feasible((*batch, k), rank, pages):
                        batch = (*batch, k)
            finish, dispatch = state.take(batch, remaining)
            for k in batch:
                departed[k] = (finish, dispatch)
                del remaining[k]
        return departed

    def choose(
        self,
        rank,
        queues,
        deadlines,
        busy,
        transfers,
        now,
        *,
        prefetch=None,
        announced=None,
        intact_groups=None,
    ):
        # Always include the oldest locally ready item, even under overload.
        since = {k: v[1] for k, v in queues[rank].items()}
        if announced is not None:
            since.update(announced)
        local = sorted(since, key=lambda k: (since[k], deadlines[k]))
        timing = dict(selected=prefetch == "selected", now=now)
        if not local:
            return ()
        frontier = [local[0]] + sorted(
            (k for k in deadlines if k != local[0]), key=deadlines.get
        )[: self.horizon - 1]
        if intact_groups is not None:
            visible = set(frontier)
            frontier.extend(
                k for group in intact_groups if visible.intersection(group)
                for k in group if k not in visible
            )
            admissible = {frozenset(group) for group in intact_groups}
        horizon = set(frontier)
        pages = self.pages(frontier)
        base = []
        for r, q in enumerate(queues):
            a = {k: transfers[r][k] for k in transfers[r] if k in horizon}
            a.update((k, (now, None)) for k in q if k in horizon)
            base.append(a)
        arrivals = {}
        for r in range(rank):
            arrivals.update(base[r])
            arrivals = self.rollout(r, arrivals, busy[r], pages, **timing)
        arrivals.update(base[rank])
        must_serve = now - since[local[0]] >= max(0.100, self.hold_s)
        wait_end = min(since[local[0]] + self.hold_s, min(deadlines[k] for k in local))
        candidates = [
            k
            for k in frontier
            if k in arrivals
            and (
                k in since
                or (announced is None and now < wait_end and arrivals[k][0] <= wait_end)
            )
        ]
        protected = (
            self.actor.protect_returning(self, rank, local, deadlines, since, now)
            if self.actor
            else ()
        )
        if protected:
            fits = [
                k
                for k in candidates
                if len(set(protected).union(pages[k])) <= self.capacities[rank]
            ]
            if fits:
                candidates = fits
                must_serve = must_serve and local[0] in fits
            elif {p[0] for p in protected} & (
                self.started_requests | {k.request_id for k in deadlines}
            ) - {k.request_id for k in since}:
                return ()
            else:
                protected = ()
        if (len(candidates) == 1 and self.feasible(candidates, rank, pages)
                and (intact_groups is None or frozenset(candidates) in admissible)):
            return tuple(candidates)
        best = None
        choice = ()
        for size in range(1, min(self.max_items, len(candidates)) + 1):
            for batch in combinations(candidates, size):
                if intact_groups is not None and frozenset(batch) not in admissible:
                    continue
                if not any(k in since for k in batch):
                    continue
                if must_serve and local[0] not in batch:
                    continue
                if not self.feasible(batch, rank, pages):
                    continue
                if (
                    protected
                    and len(set(protected).union(*(pages[k] for k in batch)))
                    > self.capacities[rank]
                ):
                    continue
                if self.actor is not None:
                    value = self.actor.score(
                        self, rank, batch, arrivals, busy, pages, since, deadlines, now
                    )
                    if best is None or -value < best:
                        best, choice = -value, batch
                    continue
                departed = self.rollout(
                    rank, arrivals, busy[rank], pages, batch, **timing
                )
                for r in range(rank + 1, len(self.models)):
                    departed.update(base[r])
                    departed = self.rollout(r, departed, busy[r], pages, **timing)
                finish = {k: v[0] for k, v in departed.items()}
                score = (
                    sum(t > deadlines[k] for k, t in finish.items()),
                    max(finish.values()),
                    sum(finish.values()),
                    -len(batch),
                )
                if best is None or score < best:
                    best, choice = score, batch
        if best is None:
            raise RuntimeError("no feasible first stage batch")
        return choice if all(k in since for k in choice) else ()
