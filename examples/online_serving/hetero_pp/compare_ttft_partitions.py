# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose a PP partition and request at most K distinct calibration deployments."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean, median

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.online_serving.hetero_pp.select_measured_ttft import total_ns
from examples.online_serving.hetero_pp.select_ttft_portfolio import load_plans
from vllm.distributed.pp_closed_loop import parse_workload
from vllm.distributed.pp_cut_search import CutSearch
from vllm.distributed.pp_relative_ttft import compare_layouts


def propose(
    plans,
    manifest_path,
    budget,
    *,
    repeat_factor,
    model_factor=None,
    cut_slope=None,
    grade_holdout=False,
):
    if type(budget) is not int or budget < 0:
        raise ValueError("nonnegative deployment budget required")
    if (model_factor is None) == (cut_slope is None):
        raise ValueError("choose either a global model factor or a cut slope")
    if not math.isfinite(repeat_factor) or repeat_factor < 1:
        raise ValueError("repeat factor must be finite and at least one")
    scenarios, meta = load_plans(plans)
    configs = [item["input"] for item in meta.values()]
    config = configs[0]
    if any(c != config for c in configs):
        raise ValueError("scenarios must describe the same workload and limits")
    search = None
    if cut_slope is not None:
        common = set.intersection(*(set(row) for row in scenarios.values()))
        offsets = []
        for row in scenarios.values():
            if not all(math.isfinite(v) and v > 0 for v in row.values()):
                raise ValueError("positive finite TTFT forecasts required")
            offsets.append(math.log(min(row.values())))
        prior = {
            p: math.exp(
                median(
                    math.log(row[p]) - offset
                    for row, offset in zip(scenarios.values(), offsets, strict=True)
                )
            )
            for p in common
        }
        search = CutSearch(prior)
    raw_manifest = manifest_path.read_bytes()
    data = json.loads(raw_manifest)
    n, c = config["requests"], config["limits"]["concurrency"]
    if type(n) is not int or n < 1 or data["concurrency"] != c:
        raise ValueError("incompatible request settings")
    if "request_lengths" in config or "request_lengths" in data:
        lengths = parse_workload(config.get("request_lengths"), n)
        if lengths != parse_workload(data.get("request_lengths"), n):
            raise ValueError("per-request lengths differ")
    else:
        if any(data[k] != config[k] for k in ("output_tokens", "input_tokens")):
            raise ValueError("request lengths differ")
        lengths = config["output_tokens"]
    train, test = data["train_folds"], data["holdout_fold"]
    waves = data["source_ids_by_fold"]
    if (
        not train
        or test in train
        or len(train) != len(set(train))
        or {*train, test} != set(waves)
        or any(len(ids) != n for ids in waves.values())
    ):
        raise ValueError("invalid training and holdout fold declarations")
    identities = {
        json.dumps(x, sort_keys=True, allow_nan=False)
        for ids in waves.values()
        for x in ids
    }
    if len(identities) != n * len(waves):
        raise ValueError("input identifiers must be disjoint across folds")
    runs = {tuple(r["partition"]): r["waves"] for r in data["runs"]}
    if len(runs) != len(data["runs"]):
        raise ValueError("duplicate measurement for layout")
    hashes = {}

    def fetch(layout, fold):
        source = runs.get(layout, {}).get(fold)
        if source is None:
            return None
        path = manifest_path.parent / source["path"]
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != source["sha256"]:
            raise ValueError(f"measurement SHA mismatch: {path}")
        rows = sorted(json.loads(raw), key=lambda r: r["i"])
        if [r["source"] for r in rows] != waves[fold]:
            raise ValueError("measured request IDs or order differ")
        hashes[str(path)] = digest
        return total_ns(rows, lengths, n, concurrency=c) / (n * 1e6)

    measured = {}
    history = []
    evidence = dict(
        plans=meta,
        manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
        raw_sha256=hashes,
        history=history,
        scope="layouts present in every scenario",
    )
    while True:
        if search is None:
            step = compare_layouts(
                scenarios,
                measured,
                model_factor=model_factor,
                repeat_factor=repeat_factor,
            )
            step.pop("worst_log_ratios")
            step["scored_layouts"] = len(step.pop("layouts"))
        else:
            step = search.propose(
                measured, slope=cut_slope, error=math.log(repeat_factor) / 2
            )
            step.update(
                cut_slope=cut_slope,
                repeat_factor=repeat_factor,
                scored_layouts=len(common),
                certificate_scope="conditional on bounds",
            )
        next_layout = step.pop("next_partition")
        history.append(
            dict(
                step,
                observations=[
                    {"partition": list(k), "mean_ttft_ms": v}
                    for k, v in measured.items()
                ],
            )
        )
        if not step["compatible"]:
            return dict(evidence, **step, status="incompatible_observations")
        if next_layout is None or len(measured) >= budget:
            break
        layout = tuple(next_layout)
        means = []
        for fold in train:
            value = fetch(layout, fold)
            if value is None:
                return dict(
                    evidence,
                    **step,
                    status="measurement_needed",
                    role="calibration",
                    next_partition=next_layout,
                    next_fold=fold,
                )
            means.append(value)
        measured[layout] = fmean(means)
    result = dict(evidence, **step, status="selected")
    if grade_holdout:
        value = fetch(tuple(step["partition"]), test)
        if value is None:
            result.update(
                status="measurement_needed",
                role="holdout",
                next_partition=step["partition"],
                next_fold=test,
            )
        else:
            result.update(holdout_fold=test, holdout_mean_ttft_ms=value)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path, nargs="+")
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--max-deployments", type=int, required=True)
    bound = parser.add_mutually_exclusive_group(required=True)
    bound.add_argument("--model-factor", type=float)
    bound.add_argument(
        "--cut-slope",
        type=float,
        help="Limit on change of log timing residual per layer-boundary move",
    )
    parser.add_argument("--repeat-factor", type=float, required=True)
    parser.add_argument("--grade-holdout", action="store_true")
    args = parser.parse_args()
    result = propose(
        args.plans,
        args.measurements,
        args.max_deployments,
        model_factor=args.model_factor,
        cut_slope=args.cut_slope,
        repeat_factor=args.repeat_factor,
        grade_holdout=args.grade_holdout,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
