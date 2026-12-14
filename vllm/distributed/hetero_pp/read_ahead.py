# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Forecast SSD demand from committed forwards without reserving compute."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReadNotice:
    origin: int
    sequence: int
    predecessor_start: float
    activation_eta: float


class ReadAhead:
    def __init__(self, planner):
        self.planner = planner
        # None means a read was issued for this interval. The adjacent stage's
        # dispatch retires the notice; normal demand paging is always available.
        self.notices = [{} for _ in planner.models]

    def forget(self, key):
        for notices in self.notices:
            notices.pop(key, None)

    def announce(self, origin, sequence, keys, finish, busy):
        if origin + 1 >= len(self.notices):
            return
        for key in keys:
            self.notices[origin + 1].pop(key, None)
            arrival = finish
            for rank in range(origin + 2, len(self.notices)):
                previous = rank - 1
                start = max(busy[previous], arrival)
                arrival = self.planner.finish_time(previous, (key,), start)
                notices = self.notices[rank]
                if key not in notices or notices[key] is not None:
                    notices[key] = ReadNotice(origin, sequence, start, arrival)

    def choose(self, rank, local_demand, deadlines, busy_until, now):
        """Return one useful remote-origin read on a free SSD lane, or defer."""
        notices = self.notices[rank]
        model = self.planner.models[rank]
        room = self.planner.capacities[rank] - len(model.pending)
        if not notices or room <= 0 or model.queue_free > now or model.read_s <= 0:
            return None
        missing = model.disk.difference(model.resident, model.pending)
        if not missing:
            return None
        pages = self.planner.pages
        if any(missing.intersection(row) for row in pages(local_demand).values()):
            return None
        actor = self.planner.actor
        min_gain = actor.read_ahead_min_gain if actor is not None else 0.0
        best = None
        chosen = None
        for key, notice in notices.items():
            if notice is None:
                continue
            count = len(missing.intersection(pages((key,))[key]))
            if not count or count > room:
                continue
            cost = count * model.read_s
            needed = max(busy_until, notice.activation_eta, now)
            early = max(needed, now + cost)
            adjacent = max(needed, max(now, notice.predecessor_start) + cost)
            saved = min(cost, adjacent - early)
            if saved <= cost * min_gain:
                continue
            priority = (min(deadlines[key], needed) - cost, deadlines[key], -saved)
            if best is None or priority < best:
                best, chosen = priority, key
        if chosen is None:
            return None
        notice = notices[chosen]
        notices[chosen] = None
        return chosen, notice
