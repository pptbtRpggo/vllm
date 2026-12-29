# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select the empirical minimum of closed-loop mean TTFT and certify every other cut.

The initial model only orders candidates. A partial TTFT sum is a lower bound
on the final sum for that cut, including when decode changes future arrivals.
The workload is two 192-request waves at concurrency 48 by default.
"""

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).absolute().parent
FOLDS = ("A", "B")
WAVE_SIZE = 192


def read(path):
    return json.loads(Path(path).read_bytes())


def total_ns(rows, length, expected_size=WAVE_SIZE, *, concurrency=None):
    if len(rows) != expected_size or {r["i"] for r in rows} != set(
        range(expected_size)
    ):
        raise ValueError("incomplete wave, duplicate or missing request indices")
    total = 0
    events = []
    for row in rows:
        a, f, d = [round(row[k] * 1_000_000) for k in ("a", "f", "d")]
        expected = length if isinstance(length, int) else length[row["i"]].output
        if (
            not isinstance(length, int)
            and row.get("input_tokens") != length[row["i"]].prompt
        ):
            raise ValueError("measured prompt length differs from target request")
        if not 0 <= a <= f <= d or len(row["tokens"]) != expected:
            raise ValueError("invalid timing or generated length")
        events.extend(((a, 1), (d, -1)))
        total += f - a
    if concurrency is None and expected_size >= 48:
        concurrency = 48
    if concurrency is not None:
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("positive target concurrency required")
        active = peak = 0
        for _, delta in sorted(events):
            active += delta
            peak = max(peak, active)
        if active or peak != min(concurrency, expected_size):
            raise ValueError(
                f"measured request concurrency differs from target {concurrency}"
            )
    return total


@dataclass(frozen=True)
class Measurement:
    sum_ns: int
    folds: tuple[str, ...]


def measure_until_dominated(order, fetch_wave, incumbent):
    observed = []
    summed = 0
    for fold in order:
        value = fetch_wave(fold)
        if type(value) is not int or value < 0:
            raise ValueError("wave TTFT sum must be nonnegative integer nanoseconds")
        summed += value
        observed.append(fold)
        if incumbent is not None and summed > incumbent:
            break
    return Measurement(summed, tuple(observed))


def minimize(order, candidates, folds, measure: Callable, wave_size=WAVE_SIZE):
    """Return a minimum for all specified candidates or fail if evidence is missing."""
    if (
        not candidates
        or len(order) != len(set(order))
        or set(order) != set(candidates)
        or len(set(folds)) != len(folds)
        or not folds
        or wave_size <= 0
    ):
        raise ValueError("invalid candidate coverage, waves or size")
    records = {}
    best = None
    for cut in order:
        incumbent = None if best is None else best[0]
        result = measure(cut, incumbent)
        if type(result.sum_ns) is not int or result.sum_ns < 0:
            raise ValueError("invalid observed TTFT sum")
        if (
            not result.folds
            or not set(result.folds) <= set(folds)
            or len(set(result.folds)) != len(result.folds)
        ):
            raise ValueError("invalid measured fold identifiers")
        complete = set(result.folds) == set(folds)
        if not complete and (incumbent is None or result.sum_ns <= incumbent):
            raise ValueError("missing measurement without a dominance certificate")
        records[cut] = {
            "state": "complete" if complete else "dominated",
            **asdict(result),
        }
        if complete and (best is None or (result.sum_ns, cut) < best):
            best = result.sum_ns, cut
    assert best is not None
    total, cut = best
    assert all(
        r["sum_ns"] >= total if r["state"] == "complete" else r["sum_ns"] > total
        for r in records.values()
    )
    return dict(
        cut=cut,
        partition=list(cut) if isinstance(cut, tuple) else [cut, 32 - cut],
        sum_ns=total,
        mean_ttft_ms=total / (wave_size * len(folds) * 1e6),
        feasible_cuts=len(candidates),
        measured_waves=sum(len(r["folds"]) for r in records.values()),
        full_sweep_waves=len(candidates) * len(folds),
        evidence=records,
    )


def confirm_ranked(ranking, top, train_folds, holdout, wave_size, fetch):
    """Choose from the model shortlist using training waves; open holdout last."""
    candidates = [tuple(p) for p in ranking]
    if not candidates or not 1 <= top <= len(candidates):
        raise ValueError("invalid candidate count")
    dims = len(candidates[0]), sum(candidates[0])
    if (
        not dims[0]
        or len(set(candidates)) != len(candidates)
        or any(
            (len(p), sum(p)) != dims or any(type(n) is not int or n <= 0 for n in p)
            for p in candidates
        )
        or not holdout
        or holdout in train_folds
    ):
        raise ValueError("invalid partitions or overlapping holdout")
    shortlist = candidates[:top]

    def measure(cut, incumbent):
        return measure_until_dominated(train_folds, lambda f: fetch(cut, f), incumbent)

    selected = minimize(shortlist, shortlist, train_folds, measure, wave_size)
    cut = selected["cut"]
    test_ns = fetch(cut, holdout)
    if type(test_ns) is not int or test_ns < 0:
        raise ValueError("invalid measured holdout")
    return dict(
        selected_partition=list(cut),
        shortlist=[list(p) for p in shortlist],
        training_mean_ms=selected["mean_ttft_ms"],
        measured_training_waves=selected["measured_waves"],
        holdout_mean_ms=test_ns / (wave_size * 1e6),
        scope="minimum of the shortlisted partitions on the specified training folds",
    )


def confirm_adaptive(prior, budget, train_folds, holdout, wave_size, fetch):
    """Sample partitions using prediction errors at nearby layer boundaries."""
    import numpy as np

    parts = sorted(prior)
    if (
        not parts
        or not 1 <= budget <= len(parts)
        or not train_folds
        or len(set(train_folds)) != len(train_folds)
        or not holdout
        or holdout in train_folds
        or wave_size <= 0
    ):
        raise ValueError("invalid calibration budget, wave size or folds")
    stages, layers = len(parts[0]), sum(parts[0])
    if stages < 2 or any(
        len(p) != stages
        or sum(p) != layers
        or any(type(n) is not int or n < 1 for n in p)
        or not math.isfinite(prior[p])
        or prior[p] <= 0
        for p in parts
    ):
        raise ValueError("invalid layer partition or predicted mean")

    def wave_ms(part, fold):
        total = fetch(part, fold)
        if type(total) is not int or total <= 0:
            raise ValueError("positive measured TTFT sum required")
        return total / (wave_size * 1e6)

    # Model residuals are relative. Two cuts are near when their stage
    # boundaries fall at similar layers, including for asymmetric devices.
    boundaries = np.cumsum(parts, axis=1)[:, :-1] / math.sqrt(layers * (stages - 1))
    baseline = np.log([prior[p] for p in parts])
    amplitude = max(0.1, float(np.median(np.abs(baseline - np.median(baseline)))))
    means = baseline.copy()
    deviations = np.full(len(parts), amplitude)
    indices, residuals, variances, samples = [], [], [], {}
    for i in range(budget):
        if budget == len(parts):
            index = i
        else:
            acquisition = means - 1.96 * deviations
            acquisition[indices] = np.inf
            index = int(np.argmin(acquisition))
        waves = [wave_ms(parts[index], fold) for fold in train_folds]
        samples[index] = waves
        indices.append(index)
        if budget == len(parts):
            continue
        observed = fmean(waves)
        residuals.append(math.log(observed) - baseline[index])
        relative_error = (
            stdev(waves) / math.sqrt(len(waves)) / observed if len(waves) > 1 else 0
        )
        variances.append(max(0.03, relative_error) ** 2)
        delta = boundaries[:, None, :] - boundaries[indices][None, :, :]
        distance = np.sqrt(3 * np.sum(delta**2, axis=2))
        kernel = amplitude**2 * (1 + distance) * np.exp(-distance)
        factor = np.linalg.cholesky(kernel[indices] + np.diag(variances))
        projected = np.linalg.solve(factor, kernel.T)
        means = baseline + projected.T @ np.linalg.solve(factor, residuals)
        deviations = np.sqrt(np.maximum(0, amplitude**2 - (projected**2).sum(axis=0)))
    if budget == len(parts):
        best = min(indices, key=lambda j: (fmean(samples[j]), parts[j]))
    else:
        best = min(indices, key=lambda j: (means[j], parts[j]))
    return dict(
        selected_partition=list(parts[best]),
        shortlist=[list(parts[j]) for j in indices],
        training_mean_ms=fmean(samples[best]),
        calibration=[
            dict(partition=list(parts[j]), wave_means_ms=samples[j]) for j in indices
        ],
        measured_training_waves=budget * len(train_folds),
        holdout_mean_ms=wave_ms(parts[best], holdout),
        scope="measured training minimum across supplied candidates"
        if budget == len(parts)
        else "model-assisted choice among measured candidates",
    )


class _MissingWave(Exception):
    """The next wave needed to continue the prespecified selection."""


def confirm_files(
    plan_path, manifest_path, top, *, adaptive=False, next_measurement=False
):
    plan = read(plan_path)
    data = read(manifest_path)
    waves = data["source_ids_by_fold"]
    folds = data["train_folds"]
    test = data["holdout_fold"]
    n, c = plan["requests"], plan["limits"]["concurrency"]
    if c != data["concurrency"]:
        raise ValueError("request settings differ between plan and measurements")
    if "request_lengths" in plan or "request_lengths" in data:
        from vllm.distributed.pp_closed_loop import parse_workload

        length = parse_workload(plan.get("request_lengths"), n)
        if length != parse_workload(data.get("request_lengths"), n):
            raise ValueError("per-request lengths differ between plan and measurements")
    else:
        length = plan["output_tokens"]
        if (length, plan["input_tokens"]) != (
            data["output_tokens"],
            data["input_tokens"],
        ):
            raise ValueError("request settings differ between plan and measurements")
    if set(waves) != {*folds, test} or any(len(w) != n for w in waves.values()):
        raise ValueError("missing fold or incorrect request count")
    ids = [
        json.dumps(i, sort_keys=True, allow_nan=False)
        for cohort in waves.values()
        for i in cohort
    ]
    if len(set(ids)) != len(ids):
        raise ValueError("folds require disjoint, unique input identities")
    files = {tuple(r["partition"]): r["waves"] for r in data["runs"]}
    if len(files) != len(data["runs"]):
        raise ValueError("duplicate measured partition")
    hashes = {}

    def fetch(p, fold):
        if fold not in files.get(p, {}):
            if next_measurement:
                raise _MissingWave(p, fold)
            raise ValueError(f"missing measurement for partition {p}, fold {fold}")
        spec = files[p][fold]
        raw = (manifest_path.parent / spec["path"]).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError("raw measurement SHA mismatch")
        rows = sorted(json.loads(raw), key=lambda r: r["i"])
        if [r["source"] for r in rows] != waves[fold]:
            raise ValueError("different request inputs or order")
        hashes[spec["path"]] = digest
        return total_ns(rows, length, n, concurrency=c)

    try:
        if adaptive:
            prior = {tuple(r["partition"]): r["mean_ttft_ms"] for r in plan["ranking"]}
            if len(prior) != len(plan["ranking"]):
                raise ValueError("duplicate partition in model ranking")
            result = confirm_adaptive(prior, top, folds, test, n, fetch)
        else:
            result = confirm_ranked(
                [r["partition"] for r in plan["ranking"]], top, folds, test, n, fetch
            )
    except _MissingWave as missing:
        p, fold = missing.args
        result = dict(
            status="measurement_needed",
            next_partition=list(p),
            next_fold=fold,
            role="holdout" if fold == test else "calibration",
            requests=n,
            concurrency=c,
        )
    else:
        result["status"] = "complete"
    result.update(
        raw_sha256=hashes,
        plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        measurements_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    )
    return result


def validate_length(length):
    if not 1 <= length <= 4096 - 64:
        raise ValueError(
            "output length must fit within context 4096 after 64 input tokens"
        )


def cached(directory, length, folds, order, verify):
    validate_length(length)
    cfg = read(directory / "protocol.json")
    if not read(directory / "terminal.json")["passed"]:
        raise ValueError("incomplete experiment")
    if length not in cfg["output"] or (cfg["C"], cfg["N_per_fold"]) != (48, 192):
        raise ValueError("requested load has no matching measurement")
    specs = {s["cut"]: s for s in cfg["schedule"]}
    candidates = set(range(1, 32))
    if len(cfg["schedule"]) != len(candidates) or set(specs) != candidates:
        raise ValueError("incomplete candidate coverage")
    inputs = read(directory / "inputs.json")
    if (
        len(inputs) != 432
        or len({tuple(row["ids"]) for row in inputs}) != 432
        or any(len(row["ids"]) != 64 for row in inputs)
    ):
        raise ValueError("invalid or duplicated inputs")
    cohort = {"A": inputs[48:240], "B": inputs[240:]}

    def wave(cut, fold):
        block = directory / f"cut{cut:02d}"
        if read(block / "complete.json") != {"passed": True, "cut": cut}:
            raise ValueError(f"incomplete deployment at {cut}")
        rows = read(block / f"{fold}_{length}.json")
        if [r["source"] for r in sorted(rows, key=lambda x: x["i"])] != [
            p["source_index"] for p in cohort[fold]
        ]:
            raise ValueError("different request population or order")
        return total_ns(rows, length)

    def observe(cut, incumbent):
        actual_order = [tag for tag in specs[cut]["folds"] if tag in folds]
        return measure_until_dominated(
            actual_order, lambda tag: wave(cut, tag), incumbent
        )

    result = minimize(order, candidates, folds, observe)
    if verify:
        oracle = min((sum(wave(c, f) for f in folds), c) for c in candidates)
        if (result["sum_ns"], result["cut"]) != oracle:
            raise AssertionError("exhaustive check failed")
        result["exhaustive_check"] = True
    result.update(
        output_tokens=length,
        folds=list(folds),
        protocol_sha256=hashlib.sha256(
            (directory / "protocol.json").read_bytes()
        ).hexdigest(),
        scope="measured finite workload only",
    )
    return result


def model_order(prediction, length):
    scenario = prediction.get("outcomes", {}).get(str(length))
    if scenario is None:
        # Ordering affects measurement cost only. Every valid cut still competes.
        return list(range(31, 0, -1))
    scores = scenario["scores_ms"]
    return sorted(range(1, 32), key=lambda cut: (scores[str(cut)], cut))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["confirm"]:
        parser.add_argument("--plan", required=True, type=Path)
        parser.add_argument("--measurements", required=True, type=Path)
        parser.add_argument("--top", required=True, type=int)
        parser.add_argument("--adaptive", action="store_true")
        parser.add_argument(
            "--next",
            action="store_true",
            help="print the next missing partition and fold",
        )
        parser.add_argument("--save", type=Path)
        args = parser.parse_args(sys.argv[2:])
        summary = json.dumps(
            confirm_files(
                args.plan,
                args.measurements,
                args.top,
                adaptive=args.adaptive,
                next_measurement=args.next,
            ),
            indent=2,
        )
        if args.save:
            args.save.write_text(summary)
        print(summary)
        sys.exit(0)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "hw")
    parser.add_argument("--folds", nargs="+", choices=FOLDS, default=list(FOLDS))
    parser.add_argument("--verify-exhaustive", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    validate_length(args.output_tokens)
    if not (args.data / "protocol.json").is_file():
        parser.error(f"missing experimental data in {args.data}")
    if args.output_tokens not in read(args.data / "protocol.json").get("output", []):
        parser.error(
            "no measurements for this output length; run the live calibration for it"
        )
    prediction_path = args.data / "frozen_prediction.json"
    prediction = read(prediction_path) if prediction_path.is_file() else {}
    result = cached(
        args.data,
        args.output_tokens,
        args.folds,
        model_order(prediction, args.output_tokens),
        args.verify_exhaustive,
    )
    if args.save:
        args.save.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "evidence"}, indent=2))
