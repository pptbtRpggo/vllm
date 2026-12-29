# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank memory-feasible PP cuts by replaying the workload for each candidate."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median
from tempfile import NamedTemporaryFile
from time import monotonic

from examples.online_serving.hetero_pp.ttft_shape_replay import (
    FEATURES,
    fast_scorer,
    fit_shape_cost,
)
from vllm.distributed.pp_calibrated_partition import _nonnegative_line
from vllm.distributed.pp_closed_loop import Durations, HostTiming, RequestSize, simulate
from vllm.distributed.pp_closed_loop_plan import (
    _phase,
    paired_profile_batches,
    serving_limits,
)
from vllm.distributed.pp_layer_cost import measured_layer_rank_costs
from vllm.distributed.pp_link_profile import measured_transfer_ms
from vllm.distributed.pp_memory import resolve_memory_profile
from vllm.distributed.pp_partition import require_complete_traces
from vllm.distributed.pp_partition_search import rank_partitions
from vllm.distributed.pp_shape_cost import batch_shape_key


def fit_terminal_cost(rows):
    """Fit last-stage logits plus sampling against verified, unpadded batch width."""
    widths, elapsed, remaining = [], [], []
    for row in rows:
        logits = row.get("logits_compute_ms")
        sampler = row.get("sampler_compute_ms")
        if logits is None or sampler is None:
            return dict(mode="fixed_residual", reason="missing_terminal_timing")
        width = row["num_reqs"]
        if row.get("logits_rows") != width or row.get("sampler_rows") != width:
            return dict(mode="fixed_residual", reason="row_counts_differ_from_width")
        residual = row["non_layer_compute_ms"]
        if (
            not all(math.isfinite(t) and t >= 0 for t in (logits, sampler, residual))
            or logits + sampler > residual + 0.01
        ):
            raise ValueError("invalid terminal timing within the stage residual")
        widths.append(width)
        elapsed.append(logits + sampler)
        remaining.append(max(0.0, residual - logits - sampler))
    if len(set(widths)) < 2:
        return dict(mode="fixed_residual", reason="single_observed_width")
    intercept, slope = _nonnegative_line(widths, elapsed)
    return dict(
        mode="linear_logits_and_sampler",
        samples=len(widths),
        measured_rows=[min(widths), max(widths)],
        intercept_ms=intercept,
        ms_per_row=slope,
        other_fixed_ms=median(remaining),
    )


def fit_cost(records, *, paired=None):
    layers, indexed = paired if paired is not None else paired_profile_batches(records)
    measured_layer_rank_costs([records], workload="all", warmup_steps=0)
    samples = defaultdict(list)
    for key, row in indexed[0].items():
        shape = batch_shape_key(row)
        samples[_phase(shape)].append(
            (sum(q for q, _, _ in shape), len(shape), [r[key] for r in indexed])
        )

    fits = {}
    for phase, batches in samples.items():
        xs = [x for x, _, _ in batches]
        stages = []
        for rank in range(len(layers)):
            rows = [rows[rank] for _, _, rows in batches]
            ys = [fmean(row["layer_compute_ms"].values()) for row in rows]
            # With only one token count the slope cannot be identified.
            intercept, slope = (
                _nonnegative_line(xs, ys) if min(xs) < max(xs) else (fmean(ys), 0.0)
            )
            fixed = median(row["non_layer_compute_ms"] for row in rows)
            stages.append(
                dict(
                    layer_intercept_ms=intercept,
                    layer_ms_per_query_token=slope,
                    fixed_ms=fixed,
                    stage_fit_mae_ms=fmean(
                        abs(
                            fixed
                            + layers[rank] * (intercept + slope * x)
                            - row["compute_wall_ms"]
                        )
                        for x, row in zip(xs, rows, strict=True)
                    ),
                )
            )
            if rank < len(layers) - 1:
                hops = [measured_transfer_ms(row) for row in rows]
                if all(row.get("transport") == "cpu_gloo" for row in rows):
                    # The transmitter returns after the payload send. Do not
                    # charge pre-READY stalls or waiting for DONE a second time.
                    # Older traces only recorded the full handoff.
                    busy = [
                        row["send_ms"] if row.get("send_ms") is not None else hop
                        for row, hop in zip(rows, hops, strict=True)
                    ]
                    stages[-1]["sender_ms"] = (
                        _nonnegative_line(xs, busy)
                        if min(xs) < max(xs)
                        else (fmean(busy), 0.0)
                    )
                stages[-1]["handoff_ms"] = (
                    _nonnegative_line(xs, hops)
                    if min(xs) < max(xs)
                    else (fmean(hops), 0.0)
                )
            else:
                stages[-1]["terminal_cost"] = fit_terminal_cost(rows)
        fits[phase] = dict(
            samples=len(xs),
            query_token_counts=dict(sorted(Counter(xs).items())),
            widths=dict(sorted(Counter(w for _, w, _ in batches).items())),
            token_range=[min(xs), max(xs)],
            stages=stages,
        )

    @lru_cache(maxsize=2048)
    def rates(phase, tokens):
        if phase not in fits:
            raise ValueError(f"no measured {phase} batches for this workload")
        stages = fits[phase]["stages"]
        return (
            tuple(
                (
                    s["fixed_ms"],
                    s["layer_intercept_ms"] + tokens * s["layer_ms_per_query_token"],
                )
                for s in stages
            ),
            tuple(
                s["handoff_ms"][0] + tokens * s["handoff_ms"][1] for s in stages[:-1]
            ),
        )

    def cost(parts, shape):
        prices, links = rates(_phase(shape), sum(q for q, _, _ in shape))
        return Durations(
            tuple(f + n * m for n, (f, m) in zip(parts, prices, strict=True)), links
        )

    measured_batches = {}
    for phase, batches in samples.items():
        for _, _, rows in batches:
            spans = []
            for j, row in enumerate(rows):
                spans.append(row["compute_wall_ms"])
                if j + 1 < len(rows):
                    spans.append(measured_transfer_ms(row))
            key = rows[0]["batch_id"]
            if key in measured_batches:
                raise ValueError("duplicate measured batch identity")
            measured_batches[key] = (phase, spans, batch_shape_key(rows[0]))
    return layers, fits, cost, measured_batches


def fit_clock(client, scheduler, measured, output_tokens):
    """Join head-clock events by request and batch ID; use worker durations only."""
    by_id = {r["engine_id"]: r for r in client.values()}
    admits = scheduler["admitted"]
    if len(by_id) != len(client) or by_id.keys() != admits.keys():
        raise ValueError("scheduler admission IDs differ from client IDs")
    batches = scheduler["batches"]
    if (
        len(batches) != len(measured)
        or {b["batch_id"] for b in batches} != measured.keys()
    ):
        raise ValueError("scheduler batches differ from measured device batches")
    ingress = [(admits[k] - r["submit_ns"]) / 1e6 for k, r in by_id.items()]
    gaps = [(r["submitted_ns"] - r["submit_ns"]) / 1e6 for r in by_id.values()]
    schedules, emits = [], []
    processed = Counter()
    residuals = defaultdict(list)
    free = [0.0] * len(next(iter(measured.values()))[1])
    origin = batches[0]["schedule_start_ns"]
    for b in batches:
        phase, spans, shape = measured[b["batch_id"]]
        if not origin <= b["schedule_start_ns"] <= b["dispatch_ns"] <= b["return_ns"]:
            raise ValueError("invalid scheduler clock")
        schedules.append((b["dispatch_ns"] - b["schedule_start_ns"]) / 1e6)
        t = (b["dispatch_ns"] - origin) / 1e6
        for j, span in enumerate(spans):
            free[j] = t = max(t, free[j]) + span
        residuals[phase].append((b["return_ns"] - origin) / 1e6 - t)
        actual_shape = []
        for k, q in b["scheduled"].items():
            r = by_id[k]
            before = processed[k]
            actual_shape.append(
                (q, before, min(q, max(0, r["prompt_tokens"] - before)))
            )
            processed[k] += q
            if before < r["prompt_tokens"] <= processed[k]:
                emits.append((r["first_observed_ns"] - b["return_ns"]) / 1e6)
        if tuple(sorted(actual_shape)) != shape:
            raise ValueError("client token positions differ from worker batch shape")
    if (
        len(emits) != len(client)
        or min(ingress + emits) < 0
        or any(
            processed[k]
            != r["prompt_tokens"] + r.get("output_tokens", output_tokens) - 1
            for k, r in by_id.items()
        )
    ):
        raise ValueError("incomplete first-token or completion timing")
    return HostTiming(
        ingress_ms=median(ingress),
        admit_gap_ms=median(gaps),
        dispatch_ms=median(schedules),
        emit_ms=median(emits),
        **{f"{ph}_result_ms": max(0.0, median(v)) for ph, v in residuals.items()},
    )


def metrics(ttfts):
    ordered = sorted(ttfts)
    return dict(
        mean=fmean(ordered),
        p90=ordered[math.ceil(0.9 * len(ordered)) - 1],
        p99=ordered[math.ceil(0.99 * len(ordered)) - 1],
    )


@dataclass
class Calibration:
    manifest: dict
    digest: str
    scheduler: dict
    tables: list
    layers: tuple
    fits: dict
    measured: dict
    prompt_lengths: list
    host: HostTiming
    output_lengths: list[int]


def _capture(trace):
    from examples.online_serving.hetero_pp.replan_ttft import check_inputs

    check_inputs(trace)
    manifest_raw = (trace / "profile_manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    cfg = manifest["engine_config"]
    workload = manifest["workload"]
    if not workload.get("ttft_calibration"):
        raise ValueError("需要用 --profile-ttft 重新采集多长度样本")
    if (
        cfg["async_scheduling"]
        or cfg["enable_prefix_caching"]
        or not cfg["enable_chunked_prefill"]
        or cfg["tensor_parallel_size"] != 1
    ):
        raise ValueError("expected synchronous chunked TP1 PP with prefix cache off")
    raw = (trace / "engine_config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["engine_config_full_sha256"]:
        raise ValueError("engine config digest mismatch")
    full = json.loads(raw)
    if full.get("speculative_config") is not None:
        raise ValueError("speculative decoding is outside the TTFT model")
    rows = require_complete_traces(trace, cfg["pipeline_parallel_size"])
    layers, tables = paired_profile_batches(rows)
    _, fits, _, measured = fit_cost(rows, paired=(layers, tables))
    lengths = [
        len(p["prompt_token_ids"])
        for group in workload["iteration_prompts"]
        for p in group
    ]
    raw = (trace / "ttft_calibration_clients.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["ttft_calibration_clients_sha256"]:
        raise ValueError("calibration client digest mismatch")
    clocks = json.loads(raw)
    client = clocks["requests"]
    groups = workload["iteration_prompts"]
    warmups = workload["num_iters_warmup"]
    expected = {
        f"pp-cal-{warmups + i}-{j}": len(p["prompt_token_ids"])
        for i, group in enumerate(groups)
        for j, p in enumerate(group)
    }
    if (
        not lengths
        or expected.keys() != client.keys()
        or any(
            r["prompt_tokens"] != expected[k]
            or not (
                0
                <= r["submit_ns"]
                <= r["submitted_ns"]
                <= r["first_observed_ns"]
                <= r["finished_ns"]
            )
            for k, r in client.items()
        )
    ):
        raise ValueError("incomplete calibration client receipts")
    cap = workload["max_tokens"]
    outputs = []
    for key in expected:
        row = client[key]
        natural = not workload.get("ignore_eos", True)
        size = row.get("output_tokens", None if natural else cap)
        if type(size) is not int or not 1 <= size <= cap:
            raise ValueError("missing or invalid measured output length")
        reason = row.get("finish_reason", None if natural else "length")
        if not ((reason == "length" and size == cap) or (natural and reason == "stop")):
            raise ValueError("invalid calibration finish reason")
        outputs.append(size)
    host = fit_clock(client, clocks["scheduler"], measured, cap)
    return Calibration(
        manifest,
        hashlib.sha256(manifest_raw).hexdigest(),
        full["scheduler_config"],
        tables,
        layers,
        fits,
        measured,
        lengths,
        host,
        outputs,
    )


def _wire_factors(trace):
    receipt = trace.parent / "wire_verified.json"
    if receipt.is_file():
        return {
            edge: value["factor"]
            for edge, value in json.loads(receipt.read_bytes()).items()
        }
    return None


def plan(
    trace,
    output,
    concurrency,
    count,
    objective,
    *,
    request_sizes=None,
    mixed_trace=None,
):
    if min(concurrency, count) < 1 or objective not in ("mean", "p90", "p99"):
        raise ValueError("invalid TTFT objective or scenario")
    calibration = _capture(trace)
    manifest, layers = calibration.manifest, calibration.layers
    fits, tables, host = calibration.fits, calibration.tables, calibration.host
    batches = list(calibration.measured.items())
    workload = manifest["workload"]
    cfg = manifest["engine_config"]
    pp = len(layers)
    limits = serving_limits(calibration.scheduler, concurrency, pp)
    memory = resolve_memory_profile(None, trace)
    if memory is None:
        raise ValueError("missing memory evidence")
    memory.validate_dimensions(sum(layers), pp)
    supplemental_digest = None
    if mixed_trace is not None:
        if "mixed" in fits:
            raise ValueError("primary calibration already includes mixed batches")
        extra = _capture(mixed_trace)
        supplemental_digest = extra.digest
        compat = (
            "engine_config",
            "model_config_sha256",
            "hetero_plan",
            "transport",
            "compute_timing",
            "comm_timing",
            "source_hashes",
        )
        if (
            any(extra.manifest[key] != manifest[key] for key in compat)
            or extra.manifest["workload"]["max_tokens"] != workload["max_tokens"]
            or extra.manifest["workload"].get("ignore_eos", True)
            != workload.get("ignore_eos", True)
            or _wire_factors(trace) != _wire_factors(mixed_trace)
        ):
            raise ValueError("incompatible supplemental mixed calibration")
        if "mixed" not in extra.fits:
            raise ValueError("supplemental calibration has no measured mixed batches")
        fits["mixed"] = extra.fits["mixed"]
        host = replace(host, mixed_result_ms=extra.host.mixed_result_ms)
        for table, extra_table in zip(tables, extra.tables, strict=True):
            table.update(
                {
                    k: row
                    for k, row in extra_table.items()
                    if _phase(batch_shape_key(row)) == "mixed"
                }
            )
        batches.extend(
            (key, batch) for key, batch in extra.measured.items() if batch[0] == "mixed"
        )
    cost = fit_shape_cost(tables, manifest["hetero_plan"]["stages"], fits)
    measured_shapes = Counter(shape for _, (_, _, shape) in batches)
    errors_by_phase = defaultdict(list)
    fit_errors = []
    for batch_id, (phase, spans, shape) in batches:
        predicted = cost(layers, shape)
        errors = [a - b for a, b in zip(predicted.stages, spans[::2], strict=True)]
        errors_by_phase[phase].append(errors)
        fit_errors.append(
            dict(
                batch_id=batch_id,
                phase=phase,
                requests=len(shape),
                query_tokens=sum(q for q, _, _ in shape),
                samples_with_same_shape=measured_shapes[shape],
                measured_stage_ms=spans[::2],
                predicted_stage_ms=predicted.stages,
                stage_error_predicted_minus_measured_ms=errors,
            )
        )

    for phase, phase_errors in errors_by_phase.items():
        for stage, errors in zip(
            fits[phase]["stages"], zip(*phase_errors), strict=True
        ):
            stage["token_only_mae_ms"] = stage["stage_fit_mae_ms"]
            stage["stage_fit_mae_ms"] = fmean(map(abs, errors))

    lengths = calibration.prompt_lengths
    work = [
        RequestSize(
            lengths[i % len(lengths)], calibration.output_lengths[i % len(lengths)]
        )
        for i in range(count)
    ]
    if request_sizes is not None:
        if len(request_sizes) != count or any(
            type(w.output) is not int
            or type(w.prompt) is not int
            or not 1 <= w.output <= workload["max_tokens"]
            or w.prompt < 1
            for w in request_sizes
        ):
            raise ValueError(
                "request lengths must match count and respect the captured output cap"
            )
        work = request_sizes
    if any(w.prompt + w.output > cfg["max_model_len"] for w in work):
        raise ValueError("request exceeds captured context")
    print(
        f"并发 {concurrency}，请求 {count}，目标 {objective.upper()} TTFT；"
        f"采样分层 {layers}",
        flush=True,
    )
    for phase, fit in fits.items():
        tail = fit["stages"][-1]["terminal_cost"]
        if tail["mode"] == "linear_logits_and_sampler":
            terminal_info = (
                f"末级 logits 与采样每行 {tail['ms_per_row']:.3f} ms，"
                f"实测行数范围 {tail['measured_rows']}"
            )
        else:
            terminal_info = f"末级沿用固定开销（{tail['reason']}）"
        print(
            f"{phase} 实测 {fit['samples']} 批，批宽及次数 {fit['widths']}，"
            f"总 query token 范围 {fit['token_range']}，{terminal_info}",
            flush=True,
        )
    scores = {}
    accelerated = fast_scorer(cost, work, limits, host)
    backend = "cpp" if accelerated is not None else "python"
    print(f"batch-shape ridge; {backend} replay", flush=True)
    last_progress = monotonic()

    def score(parts):
        nonlocal last_progress
        ttfts = (
            accelerated(parts)
            if accelerated is not None
            else simulate(parts, work, limits, host, cost).ttft_ms
        )
        scores[parts] = metrics(ttfts)
        now = monotonic()
        if now - last_progress >= 30:
            print(f"已模拟 {len(scores)} 个显存可行切分，当前切分 {parts}", flush=True)
            last_progress = now
        return scores[parts][objective]

    search = rank_partitions(
        sum(layers),
        pp,
        lambda r, s, e: memory.fits(r, s, e, pp),
        score,
        seed=layers,
        exact=True,
    )
    best = search["partition"]
    ranking = [
        dict(partition=p, **scores[p])
        for p in sorted(scores, key=lambda p: (scores[p][objective], p))
    ]

    def detail(parts):
        replay = simulate(parts, work, limits, host, cost, explain_batches=True)
        ttfts = replay.ttft_ms
        if accelerated is not None and any(
            abs(a - b) > 0.01 for a, b in zip(accelerated(parts), ttfts, strict=True)
        ):
            raise ValueError(
                "C++ and reference TTFT replay differ by more than 0.01 ms"
            )
        ranks = sorted(range(count), key=ttfts.__getitem__)
        outside = Counter()
        for batch in replay.batches:
            shape = tuple(
                sorted(
                    zip(
                        batch["query_tokens"],
                        batch["context_tokens"],
                        batch["prefill_tokens"],
                        strict=True,
                    )
                )
            )
            q, phase = sum(batch["query_tokens"]), _phase(shape)
            batch["phase"] = phase
            batch["samples_with_same_shape"] = measured_shapes[shape]
            lo, hi = fits[phase]["token_range"]
            if not lo <= q <= hi:
                outside[phase] += 1
        return dict(
            partition=parts,
            **{f"{k}_ttft_ms": v for k, v in scores[parts].items()},
            batches=replay.batches,
            request_ttft_ms=ttfts,
            request_send_ms=replay.sent_ms,
            request_first_ms=replay.first_ms,
            request_done_ms=replay.done_ms,
            tail_request_index={
                f"p{q}": ranks[math.ceil(q * count / 100) - 1] for q in (90, 99)
            },
            batches_outside_measured_token_range=outside,
        )

    winner = detail(best)
    report = dict(
        strategy=(
            "batch_shape_ridge_terminal_closed_loop_v3"
            if any(
                f["stages"][-1]["terminal_cost"]["mode"] == "linear_logits_and_sampler"
                for f in fits.values()
            )
            else "batch_shape_ridge_closed_loop_v2"
        ),
        replay_backend=backend,
        layer_model=dict(
            features=FEATURES,
            weights=cost.weights.tolist(),
            ridge_alpha=1.0,
            min_layer_ms=0.01,
        ),
        supplemental_mixed_manifest_sha256=supplemental_digest,
        objective=objective,
        quantile="nearest rank",
        measured_optimal=False,
        requests=count,
        concurrency=concurrency,
        profile_partition=layers,
        limits=asdict(limits),
        model_optimality_certified=search["model_optimality_certified"],
        evaluated_count=search["evaluated_count"],
        feasible_count=search["feasible_count"],
        assumptions=[
            (
                "user-supplied prompt/output pairs in send order"
                if request_sizes is not None
                else "measured training prompt/output pairs cycled in file order"
                if workload.get("dataset_sha256")
                else "synthetic prompt lengths in measured order, fixed output length"
            ),
            "FCFS, closed-loop refill, FIFO stages and links, no preemption",
            "per-rank homogeneous decoder layers; batch-shape ridge cost",
            "unmeasured host delays set to zero",
        ],
        target_prompt_lengths=[w.prompt for w in work],
        output_tokens=work[0].output if len({w.output for w in work}) == 1 else None,
        output_cap=workload["max_tokens"],
        dataset_sha256=workload.get("dataset_sha256"),
        target_output_lengths=[w.output for w in work],
        fit=fits,
        calibration_batch_errors=fit_errors,
        host_timing_ms=asdict(host),
        host_timing_source=(
            "local engine client and scheduler; median per-phase result residual "
            "after measured stages and hops; HTTP omitted"
        ),
        manifest_sha256=calibration.digest,
        ranking_ms=ranking,
        optimum=winner,
        comparisons=[detail(layers) if layers != best else winner],
    )
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        pending = Path(f.name)
    pending.chmod(0o644)
    pending.replace(output)
    print(
        f"已比较 {len(ranking)} 个满足显存条件的分层；预测 {objective.upper()} TTFT "
        f"{scores[layers][objective]:.2f} → {scores[best][objective]:.2f} ms"
    )
    print("推荐 --layers " + ",".join(map(str, best)) + f"；详细结果 {output}")
    matched = sum(b["samples_with_same_shape"] > 0 for b in winner["batches"])
    print(
        f"推荐切分的 {len(winner['batches'])} 个预测批中，"
        f"{matched} 个批的 token 组成在采样中出现过。"
    )
    print(
        "推荐切分超出采样 token 范围的批数（按阶段）："
        f"{dict(winner['batches_outside_measured_token_range'])}"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--requests", type=int, default=150)
    parser.add_argument("--objective", choices=("p90", "p99", "mean"), default="p90")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan(args.trace, args.output, args.concurrency, args.requests, args.objective)
