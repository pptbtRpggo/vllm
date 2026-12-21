# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate a local or paired PP2 experiment. No network access or job submission."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", choices=("local", "pair"))
    parser.add_argument("--cards", type=int, nargs=2, metavar=("FIRST", "SECOND"))
    parser.add_argument("--fixed-output-tokens", type=int, metavar="N")
    parser.add_argument(
        "--split",
        nargs="+",
        action="append",
        type=int,
        required=True,
        help="Layers on the first card, then parallel levels. Repeat per split.",
    )
    args = parser.parse_args()
    runs = []
    for first, *widths in args.split:
        if not 1 <= first < 28 or not widths or not all(1 <= n <= 100 for n in widths):
            parser.error("Use --split FIRST_LAYER_COUNT PARALLEL [PARALLEL ...]")
        runs.append({"layers": [first, 28 - first], "parallel": widths})
    params = {
        "action": "vlm_edgeshard",
        "stage": "matrix",
        "topology": args.topology,
        "eval_count": 150,
        "runs": runs,
    }
    if args.fixed_output_tokens is not None:
        if not 1 <= args.fixed_output_tokens <= 1024:
            parser.error("Expected a fixed output length in [1, 1024]")
        params["fixed_output_tokens"] = args.fixed_output_tokens
    if args.cards:
        a, b = args.cards
        params["devices"] = (
            {"53": [a, b]} if args.topology == "local" else {"53": [a], "55": [b]}
        )
    print(json.dumps(params, indent=2))


if __name__ == "__main__":
    main()
