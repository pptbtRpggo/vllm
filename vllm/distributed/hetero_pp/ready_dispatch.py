# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose a downstream forward independently of the outstanding SSD reads."""

from itertools import combinations


def dispatch_choice(planner, rank, ready, deadlines, now):
    """Score received intervals; a nearly staged candidate represents a wait action."""
    model = planner.models[rank]
    pages = planner.pages(ready)
    cold = model.disk.difference(model.resident, model.buffered)
    missing = {k: cold.intersection(row) for k, row in pages.items()}
    runnable = [k for k in ready if not missing[k]]
    if not runnable:
        return (), missing, "kv"
    since = {k: v[1] for k, v in ready.items()}
    # Only wait for an already-issued read if it can beat the shortest currently
    # executable forward and there is still slack in that forward's deadline.
    window = min(
        min(model.compute((k,)) for k in runnable),
        min(deadlines[k] - now - model.compute((k,)) for k in runnable),
    )
    near = [
        k
        for k, row in missing.items()
        if row
        and row.issubset(model.pending)
        and now < max(model.pending[p] for p in row) <= now + window
    ]
    oldest = min(runnable, key=lambda k: (since[k], deadlines[k]))
    pool = [oldest] + sorted(
        (k for k in runnable + near if k != oldest),
        key=lambda k: (deadlines[k], since[k]),
    )[: planner.horizon - 1]
    must_serve = now - since[oldest] >= max(planner.hold_s, 0.1)
    arrivals = dict.fromkeys(pool, (now, now))
    busy = [now] * len(planner.models)
    best, best_score = (), float("-inf")
    for size in range(1, min(planner.max_items, len(pool)) + 1):
        for batch in combinations(pool, size):
            if (must_serve and oldest not in batch) or not planner.feasible(
                batch, rank, pages
            ):
                continue
            if must_serve and any(missing[k] for k in batch):
                continue
            score = planner.actor.score(
                planner, rank, batch, arrivals, busy, pages, since, deadlines, now
            )
            if score > best_score:
                best, best_score = batch, score
    if any(missing[k] for k in best):
        return (), missing, "short_wait"
    return best, missing, "ready"
