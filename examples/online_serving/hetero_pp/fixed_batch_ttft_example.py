# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproducible 150-request worked example with constructed four-stage costs."""

import argparse
import json
from pathlib import Path

from vllm.distributed.pp_ttft_partition import (
    Batch,
    StageCost,
    batch_schedule,
    replay,
    solve,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Synthetic coefficients in milliseconds, and assumed per-device layer limits.
    base = (0.45, 0.50, 0.95, 1.05)
    limits = (20, 20, 16, 16)
    batches = []
    for n, length in batch_schedule("30x64,18x64", 150):
        q = n * length
        costs = tuple(
            StageCost((3 if rank == 3 else 1) + 0.06 * n, beta * (1 + q / 512))
            for rank, beta in enumerate(base)
        )
        batches.append(Batch(n, q, costs, (0.15 + q / 1024,) * 3))
    parts, _ = solve(batches, 48, 48, 4, lambda r, a, b: b - a <= limits[r])
    result = dict(
        basis="constructed compute costs, link costs and layer limits; no measurements",
        layer_limits=limits,
        concurrency=48,
        requests=150,
        output_tokens=1,
        prompt_tokens_per_request=64,
        max_batches_in_flight=4,
        batch_sizes=[b.requests for b in batches],
        optimum=replay(batches, parts, 48, 4),
        equal=replay(batches, [12] * 4, 48, 4),
        fastest_first_batch=replay(batches, [20, 20, 7, 1], 48, 4),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name in ("equal", "fastest_first_batch", "optimum"):
        row = result[name]
        print(f"{name}: {row['partition']} {row['mean_ttft_ms']:.4f} ms")


if __name__ == "__main__":
    main()
