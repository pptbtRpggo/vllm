# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Train a PP batch actor by antithetic episodic policy gradients in a PP simulator."""

import argparse
import heapq
import json
import math
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from vllm.distributed.hetero_pp.lookahead import RollingPlanner, StageForecast
from vllm.distributed.hetero_pp.read_ahead import ReadAhead
from vllm.distributed.hetero_pp.stage_rl import FEATURES, BatchActor


@dataclass(frozen=True)
class Interval:
    request_id: str
    start: int
    count: int


def episode(actor, seed, count, *, cross_stage=False, speed=1, metrics=None):
    # Synthetic workload. The agent only observes issued intervals and deadlines.
    rng = random.Random(seed)
    prompts = ([13, 23, 37, 49, 65, 89, 109, 124, 127, 148] * count)[:count]
    lengths = ([3, 4, 5, 6, 7] * count)[:count]
    rng.shuffle(prompts)
    rng.shuffle(lengths)
    planner = RollingPlanner((2, 5, 3, 4), 128, 256, 2, 0.1)
    planner.actor = actor
    ahead = ReadAhead(planner) if cross_stage else None
    early_reads = 0
    first = [0.0] * count
    attained = 0
    ready = [{} for _ in planner.models]
    arrivals = [{} for _ in planner.models]
    reserved = [() for _ in planner.models]
    active = set()
    waiting = deque()
    deadlines = {}
    events = []
    serial = 0
    offered = {}
    emitted = [0] * count
    for i in range(count):
        at = 0.750 * (i // 5) + (0, 0.020, 0.055, 0.145, 0.300)[i % 5]
        offered[str(i)] = at
        heapq.heappush(events, (at, serial, -1, (i,)))
        serial += 1
    busy = [0.0] * 4
    for rank, model in enumerate(planner.models):
        model.read_s = 16 / ((128, 64, 96, 48)[rank] * speed)
        model.copy_s = 0.006
        model.overhead_s = 0.012
        for n in (1, 2):
            for tokens in (1, 2, 8, 16, 32, 64, 128, 256):
                for ctx in (0, 32, 128, 256):
                    model.observe(
                        (n, tokens, ctx),
                        (0.006 + tokens * 0.00014) / (0.5, 1.0, 0.25, 0.75)[rank],
                    )
    now = 0.0
    while events:
        now = events[0][0]
        while events and events[0][0] == now:
            _, _, rank, keys = heapq.heappop(events)
            if rank == -2:
                continue
            if rank == -1:
                waiting.extend(keys)
                continue
            for k in keys:
                if rank < 3:
                    arrivals[rank + 1].pop(k)
                    ready[rank + 1][k] = (0, now, deadlines[k])
                    continue
                del deadlines[k]
                if ahead is not None:
                    ahead.forget(k)
                i = int(k.request_id)
                emitted[i] += 1
                if emitted[i] == 1:
                    first[i] = now
                if emitted[i] == lengths[i]:
                    attained += (
                        first[i] - offered[k.request_id] <= 1.0
                        and (now - first[i]) / (lengths[i] - 1) <= 0.250
                    )
                    active.remove(i)
                    planner.started_requests.discard(k.request_id)
                    for model in planner.models:
                        model.resident = tuple(
                            p for p in model.resident if p[0] != k.request_id
                        )
                        model.disk = {p for p in model.disk if p[0] != k.request_id}
                    continue
                nxt = Interval(k.request_id, k.start + k.count, 1)
                deadlines[nxt] = now + 0.250
                ready[0][nxt] = (0, now, deadlines[nxt])
        while len(active) < 6 and waiting:
            i = waiting.popleft()
            active.add(i)
            k = Interval(str(i), 0, prompts[i])
            deadlines[k] = offered[str(i)] + 1.0
            ready[0][k] = (0, now, deadlines[k])
        # Revisit downstream after new upstream dispatch announcements.
        for rank in range(4):
            if not reserved[rank]:
                choices = ready[rank] or arrivals[rank]
                if not choices or (rank == 0 and busy[rank] > now):
                    continue
                announced = {k: t[1] for k, t in arrivals[rank].items()}
                batch = planner.choose(
                    rank,
                    ready,
                    deadlines,
                    busy,
                    arrivals,
                    now,
                    prefetch="selected",
                    announced=announced,
                )
                if not batch:
                    if not rank and actor is not None:
                        since = {k: v[1] for k, v in ready[rank].items()}
                        oldest = min(since, key=lambda k: (since[k], deadlines[k]))
                        wake = actor.protection_end(planner, oldest, deadlines, since)
                        if wake > now and (not events or events[0][0] > wake):
                            heapq.heappush(events, (wake, serial, -2, ()))
                            serial += 1
                    continue
                reserved[rank] = batch
                model = planner.models[rank]
                for row in planner.pages(batch).values():
                    for page in row:
                        if (
                            page in model.disk
                            and page not in model.pending
                            and (
                                not cross_stage
                                or (
                                    page not in model.resident
                                    and len(model.pending) < planner.capacities[rank]
                                )
                            )
                        ):
                            model.queue_free = max(model.queue_free, now) + model.read_s
                            model.pending[page] = model.queue_free
            batch = reserved[rank]
            if busy[rank] > now or any(k not in ready[rank] for k in batch):
                continue
            reserved[rank] = ()
            if rank == 0:
                planner.started_requests.update(k.request_id for k in batch)
            for k in batch:
                del ready[rank][k]
            model = planner.models[rank]
            pages = planner.pages(batch)
            times = dict.fromkeys(batch, (now, now))
            forecast = StageForecast(model, planner.capacities[rank], pages, times, now)
            finish, _ = forecast.take(batch, times)
            model.resident = tuple(forecast.resident)
            model.disk = forecast.disk
            model.pending = forecast.pending
            model.queue_free = forecast.io_free
            busy[rank] = finish
            heapq.heappush(events, (finish, serial, rank, batch))
            serial += 1
            if rank < 3:
                arrivals[rank + 1].update(dict.fromkeys(batch, (finish, now)))
            if ahead is not None:
                ahead.announce(rank, serial, batch, finish, busy)
        if ahead is not None:
            for rank, model in enumerate(planner.models):
                local = ready[rank].keys() | arrivals[rank].keys()
                choice = ahead.choose(rank, local, deadlines, busy[rank], now)
                if choice:
                    key, _ = choice
                    pages = planner.pages((key,))[key]
                    for page in pages:
                        if (
                            page in model.disk
                            and page not in model.pending
                            and page not in model.resident
                        ):
                            model.queue_free = max(model.queue_free, now) + model.read_s
                            model.pending[page] = model.queue_free
                            early_reads += 1
    if emitted != lengths or active or waiting:
        raise RuntimeError("simulator did not drain")
    if metrics is not None:
        metrics.update(early_reads=early_reads, goodput=attained / now)
    return sum(emitted) / now


def tune_read_ahead(path, checkpoint, count, speed):
    """Choose a read-versus-defer threshold with the batch policy frozen."""
    actor = BatchActor.load(checkpoint)
    data = json.loads(checkpoint.read_text())

    def evaluate(threshold, seeds):
        actor.read_ahead_min_gain = threshold
        goodput = tps = 0.0
        pages = 0
        for seed in seeds:
            metrics = {}
            tps += episode(
                actor, seed, count, cross_stage=True, speed=speed, metrics=metrics
            )
            goodput += metrics["goodput"]
            pages += metrics["early_reads"]
        return dict(
            threshold=threshold,
            goodput=goodput / len(seeds),
            tps=tps / len(seeds),
            early_pages=pages,
        )

    def objective(row):
        return row["goodput"], row["tps"], -row["early_pages"]

    training_seeds = (51001, 51002, 51003)
    validation_seeds = (52001, 52002, 52003)
    rows = [evaluate(t, training_seeds) for t in (0, 0.25, 0.5, 0.75, 1)]
    # Validate the two best training candidates plus the no-early-read control.
    finalists = {row["threshold"] for row in sorted(rows, key=objective)[-2:]}
    valid = [evaluate(t, validation_seeds) for t in sorted(finalists | {1})]
    data["read_ahead_min_gain"] = max(valid, key=objective)["threshold"]
    data["read_ahead_training"] = dict(
        training=rows,
        validation=valid,
        training_seeds=training_seeds,
        validation_seeds=validation_seeds,
        count=count,
        read_speed_factor=speed,
    )
    path.write_text(json.dumps(data, indent=2) + "\n")
    return data["read_ahead_min_gain"]


def train(path, rounds, pairs, count):
    rng = random.Random(23011)
    weights = [0.0] * (len(FEATURES) + 1)
    history = []
    val_seeds = [42001, 42002, 42003]

    def evaluate(params, seeds):
        actor = BatchActor(params[:-1], reuse_horizon=max(0.0, 12 * params[-1]))
        return sum(episode(actor, s, count) for s in seeds) / len(seeds)

    best = list(weights)
    best_score = evaluate(weights, val_seeds)
    initial = best_score
    for step in range(rounds):
        sigma = max(0.25, 1 - step / max(1, rounds))
        directions = [[rng.gauss(0, 1) for _ in weights] for _ in range(pairs)]
        gradient = [0.0] * len(weights)
        training_seeds = [30000 + step * pairs + i for i in range(pairs)]
        rewards = []
        for delta, seed in zip(directions, training_seeds):
            positive = evaluate([w + sigma * e for w, e in zip(weights, delta)], [seed])
            negative = evaluate([w - sigma * e for w, e in zip(weights, delta)], [seed])
            rewards.extend([positive, negative])
            for j, e in enumerate(delta):
                gradient[j] += (positive - negative) * e / (2 * pairs * sigma)
        scale = max(1.0, math.sqrt(sum(g * g for g in gradient)))
        weights = [w + 0.8 * g / scale for w, g in zip(weights, gradient)]
        val = evaluate(weights, val_seeds)
        if val > best_score:
            best, best_score = list(weights), val
        history.append(
            dict(
                round=step,
                train_min=min(rewards),
                train_max=max(rewards),
                validation_tps=val,
            )
        )
    path.write_text(
        json.dumps(
            dict(
                version=1,
                weights=dict(zip(FEATURES, best[:-1], strict=True)),
                reuse_horizon=max(0.0, 12 * best[-1]),
                training=dict(
                    environment="synthetic PP4",
                    initial_validation=initial,
                    best_validation=best_score,
                    count=count,
                    pairs=pairs,
                    validation_seeds=val_seeds,
                    history=history,
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    return initial, best_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--tune-read-ahead", type=Path, metavar="BATCH_ACTOR")
    parser.add_argument("--read-speed-factor", type=float, default=1)
    args = parser.parse_args()
    if min(args.count, args.pairs, args.rounds) <= 0:
        parser.error("positive training sizes required")
    if not math.isfinite(args.read_speed_factor) or args.read_speed_factor <= 0:
        parser.error("read speed factor must be positive and finite")
    if args.tune_read_ahead:
        print(
            tune_read_ahead(
                args.output, args.tune_read_ahead, args.count, args.read_speed_factor
            )
        )
    else:
        if args.read_speed_factor != 1:
            parser.error("--read-speed-factor requires --tune-read-ahead")
        print(train(args.output, args.rounds, args.pairs, args.count))
