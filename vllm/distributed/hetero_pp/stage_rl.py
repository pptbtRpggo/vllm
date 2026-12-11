# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A linear policy over feasible PP batches, optimized by episodic policy search."""

import json
import math
from pathlib import Path

FEATURES = (
    "batch_width",
    "decode_fraction",
    "age_s",
    "deadline_slack_s",
    "exposed_read_s",
    "evictions",
    "downstream_read_s",
    "compute_s",
)


class BatchActor:
    def __init__(self, weights):
        if len(weights) != len(FEATURES) or not all(math.isfinite(v) for v in weights):
            raise ValueError("invalid PP batch actor weights")
        self.weights = tuple(weights)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["version"] != 1 or set(data["weights"]) != set(FEATURES):
            raise ValueError("invalid PP batch actor schema")
        return cls([float(data["weights"][k]) for k in FEATURES])

    def score(self, planner, rank, batch, arrivals, busy, pages, since, deadlines, now):
        model = planner.models[rank]
        needed = tuple(p for k in batch for p in pages[k])
        activation = max(arrivals[k][0] for k in batch)
        dispatch = max(busy[rank], activation, now)
        cold = [p for p in needed if p in model.disk and p not in model.resident]
        unissued = sum(p not in model.pending for p in cold)
        ready = max((model.pending[p] for p in cold if p in model.pending), default=now)
        if unissued:
            ready = max(ready, max(now, model.queue_free) + unissued * model.read_s)
        evictions = max(
            0,
            len(model.resident)
            + sum(p not in model.resident for p in needed)
            - planner.capacities[rank],
        )
        downstream = 0.0
        for other in planner.models[rank + 1 :]:
            missing = sum(p in other.disk and p not in other.pending for p in needed)
            if missing:
                downstream = max(
                    downstream,
                    max(0.0, other.queue_free - now) + missing * other.read_s,
                )
        features = (
            len(batch) / planner.max_items,
            sum(k.start > 0 and k.count == 1 for k in batch) / len(batch),
            min(2.0, max(now - since.get(k, now) for k in batch)),
            max(-2.0, min(2.0, min(deadlines[k] for k in batch) - dispatch)),
            max(0.0, ready - dispatch),
            evictions,
            downstream,
            model.compute(batch),
        )
        return sum(w * v for w, v in zip(self.weights, features, strict=True))
