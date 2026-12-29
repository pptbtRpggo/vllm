# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-check a closed-loop PP planner against ordinary serving traces."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

from examples.online_serving.hetero_pp.replan_ttft import check_inputs
from vllm.distributed.pp_calibrated_partition import (
    ServingCalibration,
    ingress_from_wave,
    scaled_cost,
    wave_samples,
)
from vllm.distributed.pp_closed_loop import HostTiming, simulate
from vllm.distributed.pp_closed_loop_plan import parse_timing_scenarios, serving_limits


def first_service(batches, sizes):
    """Find the batch that completes each prompt, including chunked prompts."""
    used = [0] * len(sizes)
    result = [None] * len(sizes)
    for ordinal, (start, end, members) in enumerate(batches):
        for i, n in members:
            if (
                type(i) is not int
                or not 0 <= i < len(sizes)
                or type(n) is not int
                or n < 1
            ):
                raise ValueError("invalid scheduled request or query length")
            used[i] += n
            if result[i] is None and used[i] >= sizes[i].prompt:
                result[i] = (ordinal, start, end)
    if any(r is None for r in result):
        raise ValueError("incomplete first-token coverage")
    return result


COMPONENTS = (
    "send_to_engine_queue",
    "engine_queue_to_final_prompt_dispatch",
    "final_prompt_dispatch_to_engine_return",
    "engine_return_to_client_first",
)


def _intervals(clock, service):
    send, ready, first = clock
    _, dispatch, returned = service
    events = [send, ready, dispatch, returned, first]
    if not all(math.isfinite(t) for t in events) or any(
        b + 1e-6 < a for a, b in pairwise(events)
    ):
        raise ValueError("invalid first-token clock ordering")
    return [b - a for a, b in pairwise(events)]


def _count_pairs(labels):
    return sum(n * (n - 1) // 2 for n in Counter(labels).values())


def first_shapes(batches, sizes):
    """For each request, describe all the work in its first-token batch."""
    consumed = [0] * len(sizes)
    first = [None] * len(sizes)
    for members in batches:
        complete = []
        shape = []
        for i, n in members:
            old = consumed[i]
            shape.append((n, old, min(n, max(0, sizes[i].prompt - old))))
            consumed[i] += n
            if old < sizes[i].prompt <= consumed[i]:
                complete.append(i)
        signature = tuple(sorted(shape))
        for i in complete:
            first[i] = signature
    if any(s is None for s in first):
        raise ValueError("incomplete prompt in batch shapes")
    return first


def shape_score(observed, predicted):
    def totals(s):
        return (
            len(s),
            sum(p for _, _, p in s),
            sum(p == 0 for _, _, p in s),
            sum(ctx for _, ctx, p in s if p == 0),
        )

    pairs = list(zip(observed, predicted, strict=True))
    diffs = [
        [abs(x - y) for x, y in zip(totals(a), totals(b), strict=True)]
        for a, b in pairs
    ]
    return dict(
        exact_shape_matches=sum(a == b for a, b in pairs),
        requests=len(pairs),
        mean_abs_differences={
            k: fmean(row[j] for row in diffs)
            for j, k in enumerate(
                (
                    "requests",
                    "prefill_tokens",
                    "decode_requests",
                    "decode_context_tokens",
                )
            )
        },
    )


def compare_requests(actual, observed_service, predicted, estimated_service):
    """Compare under the same client TTFT definition and align by request ID."""
    ref = [_intervals(c, b) for c, b in zip(actual, observed_service, strict=True)]
    est = [_intervals(c, b) for c, b in zip(predicted, estimated_service, strict=True)]
    errors = [
        [y - x for x, y in zip(a, b, strict=True)]
        for a, b in zip(ref, est, strict=True)
    ]
    actual_groups = [r[0] for r in observed_service]
    pred_groups = [r[0] for r in estimated_service]
    return dict(
        requests=len(ref),
        actual_mean_client_ttft_ms=fmean(map(sum, ref)),
        predicted_mean_client_ttft_ms=fmean(map(sum, est)),
        request_ttft_mae_ms=fmean(abs(sum(row)) for row in errors),
        components={
            key: dict(
                actual_ms=fmean(row[j] for row in ref),
                predicted_ms=fmean(row[j] for row in est),
                bias_ms=fmean(row[j] for row in errors),
                mae_ms=fmean(abs(row[j]) for row in errors),
            )
            for j, key in enumerate(COMPONENTS)
        },
        first_batch_ordinal_matches=sum(
            a == b for a, b in zip(actual_groups, pred_groups, strict=True)
        ),
        first_token_pairs={
            "actual": _count_pairs(actual_groups),
            "predicted": _count_pairs(pred_groups),
            "shared": _count_pairs(zip(actual_groups, pred_groups, strict=True)),
        },
    )


def score_wave(model, layout, wave):
    sizes = model.sizes
    limits = serving_limits(model.schedule, model.source_c, model.pp)
    wave_samples(wave, layout, sizes, limits, model.cost)
    measured = wave["batches"]
    actual_shapes = first_shapes((b["scheduled"] for b in measured), sizes)
    actual = first_service(
        ((b["dispatch_ms"], b["return_ms"], b["scheduled"]) for b in measured), sizes
    )
    scenario_scores = []
    for source in model.waves:
        ingress = ingress_from_wave(
            source.clocks, model.source_c, model.source_c, len(sizes)
        )
        run = simulate(
            layout,
            sizes,
            limits,
            source.host,
            scaled_cost(model.cost, source.scales),
            ingress_pattern=ingress,
            dispatch_lags=source.dispatch_lags,
            explain_batches=True,
        )
        predicted = first_service(
            (
                (
                    b["dispatch_ms"],
                    b["engine_return_ms"],
                    zip(b["request_indices"], b["query_tokens"], strict=True),
                )
                for b in run.batches
            ),
            sizes,
        )
        clocks = [
            (send, send + delay, first)
            for send, delay, first in zip(
                run.sent_ms, ingress.ready_delay_ms, run.first_ms, strict=True
            )
        ]
        score = compare_requests(
            [r[:3] for r in wave["client_send_ready_first_done_ms"]],
            actual,
            clocks,
            predicted,
        )
        score["first_token_batch_shapes"] = shape_score(
            actual_shapes,
            first_shapes(
                (
                    zip(b["request_indices"], b["query_tokens"], strict=True)
                    for b in run.batches
                ),
                sizes,
            ),
        )
        scenario_scores.append(
            dict(
                source_partition=source.partition,
                source_wave=source.label,
                weight=source.weight,
                predicted_batches=len(run.batches),
                **score,
            )
        )
    return dict(
        partition=layout,
        label=wave["label"],
        actual_batches=len(measured),
        scenarios=scenario_scores,
    )


def diagnose(trace, table, host, *, fit_dispatch=False):
    check_inputs(trace)
    manifest = json.loads((trace / "profile_manifest.json").read_bytes())
    refs = table["references"]
    layouts = [tuple(r["partition"]) for r in refs]
    if len(layouts) < 2 or len(set(layouts)) != len(layouts):
        raise ValueError("at least two distinct reference partitions required")
    rows = []
    for target in refs:
        labels = [w["label"] for w in target["waves"]]
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("each deployment must have unique, nonempty wave records")
        layout = tuple(target["partition"])
        for wave in target["waves"]:
            train = []
            for ref in refs:
                if tuple(ref["partition"]) == layout:
                    continue
                other = [w for w in ref["waves"] if w["label"] != wave["label"]]
                if other:
                    train.append(dict(partition=ref["partition"], waves=other))
            if not train:
                raise ValueError(
                    "need a different partition and a different wave label"
                )
            model = ServingCalibration(
                trace,
                manifest,
                table | {"references": train},
                host,
                fit_dispatch=fit_dispatch,
            )
            rows.append(score_wave(model, layout, wave))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--host-timing", type=Path)
    parser.add_argument("--fit-dispatch", action="store_true")
    args = parser.parse_args()
    raw = args.table.read_bytes()
    host_raw = args.host_timing.read_bytes() if args.host_timing else None
    host = parse_timing_scenarios(json.loads(host_raw)) if host_raw else HostTiming()
    rows = diagnose(args.trace, json.loads(raw), host, fit_dispatch=args.fit_dispatch)
    report = dict(
        metric="mean client TTFT in ms",
        method="Free-running predictions. Exclude the target partition and wave label "
        "from all serving-clock training. Real target events are for scoring only. "
        "For chunked prompts the second interval includes earlier prompt chunks.",
        calibration_table_sha256=hashlib.sha256(raw).hexdigest(),
        profile_manifest_sha256=json.loads(raw)["profile_manifest_sha256"],
        host_timing_sha256=hashlib.sha256(host_raw).hexdigest() if host_raw else None,
        waves=rows,
    )
    if args.fit_dispatch:
        report["fit_dispatch"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.output.parent) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        try:
            os.link(f.name, args.output)
        except FileExistsError:
            if args.output.read_bytes() != Path(f.name).read_bytes():
                raise ValueError("output exists with different results") from None
    for wave in rows:
        scores = wave["scenarios"]
        actual = scores[0]["actual_mean_client_ttft_ms"]
        est = sum(s["weight"] * s["predicted_mean_client_ttft_ms"] for s in scores)
        print(
            f"{wave['partition']} {wave['label']}  actual {actual:.2f} ms  "
            f"predicted {est:.2f} ms  difference {est - actual:+.2f} ms"
        )


if __name__ == "__main__":
    main()
