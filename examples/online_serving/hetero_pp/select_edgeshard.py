# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the two EdgeShard candidates for one workload and deployment."""

import argparse
import json
import math
from collections.abc import Sequence


def choose_objective(
    *,
    p90: Sequence[tuple[float, float, float]] = (),
    p99: Sequence[tuple[float, float, float]] = (),
) -> dict:
    """Choose one split for all required percentiles of a workload.

    Each row contains baseline PP TTFT at the base load, followed by the
    Latency and Throughput candidates' TTFT at the same target load. Repeated
    rows represent alternative estimates for the same workload. Normalize each
    estimate by its own baseline before taking the worst case.
    """
    ratios = {"latency": {}, "throughput": {}}
    if not p90 and not p99:
        raise ValueError("at least one TTFT percentile is required")
    for metric, rows in (("p90", p90), ("p99", p99)):
        for base, latency, throughput in rows:
            if not all(math.isfinite(t) and t > 0 for t in (base, latency, throughput)):
                raise ValueError("TTFT values must be finite and positive")
            for objective, value in (("latency", latency), ("throughput", throughput)):
                ratio = value / base
                if not math.isfinite(ratio):
                    raise ValueError("TTFT ratio must be finite")
                scores = ratios[objective]
                scores[metric] = max(scores.get(metric, 0.0), ratio)

    # A tie keeps Latency, the first candidate in the original comparison.
    selected = min(ratios, key=lambda name: max(ratios[name].values()))
    return {
        "objective": selected,
        "reduction_pct": {
            name: {metric: 100 * (1 - ratio) for metric, ratio in scores.items()}
            for name, scores in ratios.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--p90", "--p99"):
        parser.add_argument(
            option,
            nargs=3,
            type=float,
            action="append",
            default=[],
            metavar=("BASE_MS", "LATENCY_MS", "THROUGHPUT_MS"),
            help="TTFT for one comparison, repeat for alternative estimates",
        )
    args = parser.parse_args(argv)
    try:
        result = choose_objective(p90=args.p90, p99=args.p99)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
