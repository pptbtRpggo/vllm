# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Refine a model-selected partition using closed-loop serving measurements."""

import argparse
import heapq
import json
import math
import sys
from functools import cache
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from vllm.distributed.pp_partition_search import layer_exchanges


def refine(bounds, start, budget, fetch, prior=None):
    """Search one-layer exchanges with integer TTFT sums on a common workload.

    Bounds are inclusive per-rank layer-count ranges. Each proposal preserves
    the total and stage order. fetch may return None to request a measurement.
    The optional scalar prior orders neighbors only. If no exchange out of the
    measured set remains, every feasible layout has been measured: one can
    transform any layout into any other by moving a layer from a surplus stage
    to a deficit stage without crossing a count bound.
    """
    start = tuple(start)
    if type(budget) is not int or budget < 1:
        raise ValueError("positive deployment budget required")
    if (
        not start
        or len(start) != len(bounds)
        or any(
            type(n) is not int
            or type(lo) is not int
            or type(hi) is not int
            or not 1 <= lo <= n <= hi
            for n, (lo, hi) in zip(start, bounds, strict=True)
        )
    ):
        raise ValueError("start must lie within each stage's inclusive bounds")

    def neighbors(p):
        return (
            q
            for q in layer_exchanges(p)
            if all(lo <= v <= hi for v, (lo, hi) in zip(q, bounds, strict=True))
        )

    @cache
    def priority(p):
        v = 0 if prior is None else prior(p)
        if not math.isfinite(v):
            raise ValueError("non-finite predicted cost")
        return v

    values = {}
    frontier = []
    remaining = {}
    proposal = start
    while proposal is not None and len(values) < budget:
        value = fetch(proposal)
        if value is None:
            break
        if type(value) is not int or value <= 0:
            raise ValueError("positive integer TTFT sum in nanoseconds required")
        values[proposal] = value
        heapq.heappush(frontier, (value, proposal))
        proposal = None
        while frontier:
            _, parent = frontier[0]
            if parent not in remaining:
                remaining[parent] = sorted(
                    (q for q in neighbors(parent) if q not in values),
                    key=lambda q: (priority(q), q),
                    reverse=True,
                )
            todo = remaining[parent]
            while todo and todo[-1] in values:
                todo.pop()
            if todo:
                proposal = todo.pop()
                break
            heapq.heappop(frontier)
            del remaining[parent]

    best = min(values, key=lambda p: (values[p], p)) if values else None
    scope = "measured_only"
    if proposal is None:
        scope = "all_feasible"
    elif best is not None and all(q in values for q in neighbors(best)):
        scope = "one_layer_neighbors"
    return dict(
        partition=list(best) if best is not None else None,
        objective_sum_ns=values.get(best),
        scope=scope,
        next_partition=list(proposal) if proposal and len(values) < budget else None,
        measurements=[dict(partition=list(p), sum_ns=ns) for p, ns in values.items()],
    )


def from_manifest(config_path):
    """Read verified per-rank ranges and completed benchmark waves as requested."""
    from examples.online_serving.hetero_pp.race_ttft_client import (
        full_sum,
        workload_key,
    )

    cfg = json.loads(config_path.read_bytes())
    base = config_path.parent
    c = cfg["concurrency"]
    inputs = json.loads((base / cfg["inputs"]).read_bytes())
    names = cfg["folds"]
    if not names or len(set(names)) != len(names):
        raise ValueError("distinct workload folds required")
    work = {f: workload_key(cfg["model"], inputs[f], c) for f in names}
    reference = {}
    priors = cfg.get("prior_ms")

    def key(p):
        return ",".join(map(str, p))

    def fetch(p):
        name = cfg["benchmarks"].get(key(p))
        if name is None:
            return None
        folder = base / name
        complete = json.loads((folder / "complete.json").read_bytes())
        launch = json.loads((folder / "launch.json").read_bytes())
        cmd = launch["cmd"]
        model = cmd[cmd.index("--served-model-name") + 1]
        if (
            complete["passed"] is not True
            or list(p) != launch["partition"]
            or launch["traced"] is not False
            or not set(names) <= set(complete["folds"])
            or model != cfg["model"]
        ):
            raise ValueError(f"incomplete or incompatible deployment: {folder}")
        offset = 0
        for i, count in enumerate(p):
            rank = json.loads((folder / f"rank{i}.json").read_bytes())
            if rank.pop("layer_range") != [offset, offset + count] or rank["rank"] != i:
                raise ValueError(f"unexpected active layers on rank {i}")
            required = ("checkpoint", "backend", "effective", "budget", "max_seqs")
            if not all(k in rank for k in required):
                raise ValueError(f"incomplete worker identity on rank {i}")
            if reference.setdefault(i, rank) != rank:
                raise ValueError(f"different worker configuration on rank {i}")
            offset += count
        return sum(
            full_sum(json.loads((folder / f"{f}.json").read_bytes()), inputs[f], c)
            for f in names
        )

    result = refine(
        cfg["bounds"],
        cfg["start"],
        cfg["budget"],
        fetch,
        prior=(lambda p: priors[key(p)]) if priors is not None else None,
    )
    result["workload_sha256"] = work
    n = sum(len(inputs[f]) for f in names)
    if result["objective_sum_ns"] is not None:
        result["mean_ttft_ms"] = result["objective_sum_ns"] / (n * 1e6)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(from_manifest(parser.parse_args().manifest), indent=2))
