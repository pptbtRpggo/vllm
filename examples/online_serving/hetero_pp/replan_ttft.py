# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run multiple offline TTFT plans against one completed capture."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from vllm.distributed.pp_closed_loop import HostTiming, RequestSize, parse_workload
from vllm.distributed.pp_ttft_partition import main as plan


def check_inputs(trace: Path) -> None:
    manifest = json.loads((trace / "profile_manifest.json").read_text())
    if manifest.get("version") != 1 or manifest.get("complete") is not True:
        raise ValueError("需要已完成的 profile，请检查 profile_manifest.json")
    ranks = len(manifest["hetero_plan"]["stages"])
    names = {f"pp_stage_pp{r}_tp0.jsonl" for r in range(ranks)}
    hashes = dict(manifest["raw_files"])
    if names != hashes.keys() or names != {
        p.name for p in trace.glob("pp_stage_pp*_tp*.jsonl")
    }:
        raise ValueError("采样目录的 rank 文件与 manifest 不一致")
    hashes["pp_memory_profile.json"] = manifest["memory_profile_sha256"]
    for name, expected in hashes.items():
        if hashlib.sha256((trace / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"采样文件 SHA256 与 manifest 不一致：{name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("scenarios", nargs="+", metavar="并发数:总请求数")
    parser.add_argument("--closed-loop", action="store_true")
    parser.add_argument("--ttft-metric", choices=("mean", "p90", "p99"))
    parser.add_argument("--explain-batches", action="store_true")
    parser.add_argument(
        "--fit-dispatch",
        action="store_true",
        help="从参考记录中估计批满足调度条件到实际派发之间的延迟",
    )
    parser.add_argument("--host-timing", type=Path)
    parser.add_argument("--calibration-table", type=Path)
    parser.add_argument("--prompt-tokens", type=int)
    parser.add_argument("--output-tokens", type=int)
    parser.add_argument("--request-lengths", type=Path)
    parser.add_argument(
        "--mixed-trace",
        type=Path,
        help="同配置的补充 TTFT 采样目录，供缺失混合批时使用",
    )
    solver = parser.add_mutually_exclusive_group()
    solver.add_argument("--search-budget", type=int)
    solver.add_argument("--exact-model", action="store_true")
    args = parser.parse_args(argv)
    if args.closed_loop and args.ttft_metric:
        parser.error(
            "--ttft-metric 使用 --profile-ttft 的采样，不能与 --closed-loop 同用"
        )
    if args.fit_dispatch and not (args.closed_loop and args.calibration_table):
        parser.error("--fit-dispatch 需要 --closed-loop 和 --calibration-table")
    options = (
        args.host_timing,
        args.prompt_tokens,
        args.output_tokens,
        args.search_budget,
    )
    if not args.closed_loop and (
        args.explain_batches
        or args.exact_model
        or args.calibration_table
        or any(x is not None for x in options)
    ):
        parser.error("闭环参数需要 --closed-loop")
    if any(x is not None and x < 1 for x in options[1:]):
        parser.error("token 数及搜索预算须为正整数")
    if args.request_lengths and (args.prompt_tokens or args.output_tokens):
        parser.error("--request-lengths 与固定输入、输出长度互斥")
    variable = None
    ordered_workload = None
    if args.request_lengths:
        raw = args.request_lengths.read_bytes()
        variable = json.loads(raw)
        if not isinstance(variable, list):
            parser.error("--request-lengths 需要按发送顺序排列的 JSON 列表")
        ordered_workload = parse_workload(variable, len(variable))
        if any(
            int(spec.split(":")[1]) != len(ordered_workload) for spec in args.scenarios
        ):
            parser.error("--request-lengths 的条数必须等于每组并发的总请求数")
        sizes_sha = hashlib.sha256(raw).hexdigest()
    check_inputs(args.trace)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    capture = json.loads((args.trace / "profile_manifest.json").read_text())
    new_ttft = capture.get("workload", {}).get("ttft_calibration", False)
    if args.ttft_metric and not new_ttft:
        parser.error("--ttft-metric 需要新版 --profile-ttft 的采样")
    if args.request_lengths and not (new_ttft or args.closed_loop):
        parser.error("--request-lengths 需要 TTFT 或闭环采样")
    if args.mixed_trace and (not new_ttft or args.closed_loop):
        parser.error("--mixed-trace 仅用于新版 TTFT 采样")
    calibration = None
    if args.closed_loop:
        from vllm.distributed.pp_closed_loop_plan import (
            parse_timing_scenarios,
            plan_from_profile,
        )

        host_bytes = args.host_timing.read_bytes() if args.host_timing else None
        host = (
            parse_timing_scenarios(json.loads(host_bytes))
            if host_bytes is not None
            else HostTiming()
        )
        manifest_bytes = (args.trace / "profile_manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        if args.calibration_table:
            from vllm.distributed.pp_calibrated_partition import ServingCalibration

            table_bytes = args.calibration_table.read_bytes()
            table_sha = hashlib.sha256(table_bytes).hexdigest()
            calibration = ServingCalibration(
                args.trace,
                manifest,
                json.loads(table_bytes),
                host,
                fit_dispatch=args.fit_dispatch,
            )
    for spec in dict.fromkeys(args.scenarios):
        concurrency, requests = spec.split(":")
        if min(int(concurrency), int(requests)) < 1:
            parser.error("并发和总请求数须为正整数")
        if args.closed_loop:
            size = RequestSize(args.prompt_tokens or 64, args.output_tokens or 1)
            work = (
                ordered_workload
                if ordered_workload is not None
                else [size] * int(requests)
            )
            observed_lengths = (
                calibration is not None
                and ordered_workload is None
                and args.prompt_tokens is None
                and args.output_tokens is None
            )
            if observed_lengths:
                work = [
                    calibration.sizes[i % len(calibration.sizes)]
                    for i in range(int(requests))
                ]
            if calibration is not None:
                report = calibration.predict(
                    work,
                    int(concurrency),
                    args.search_budget,
                    explain_batches=args.explain_batches,
                    exact=args.exact_model,
                )
                report.update(
                    calibration_table=str(args.calibration_table),
                    calibration_sha256=table_sha,
                )
            else:
                report = plan_from_profile(
                    args.trace,
                    manifest,
                    work,
                    int(concurrency),
                    host,
                    args.search_budget,
                    explain_batches=args.explain_batches,
                    exact=args.exact_model,
                )
            report.update(
                host_delay_source=str(args.host_timing or "zero_assumption"),
                manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
            )
            if args.request_lengths:
                report.update(
                    request_lengths=variable, request_lengths_sha256=sizes_sha
                )
                label = f"lengths_{sizes_sha[:16]}"
            elif observed_lengths:
                report["request_lengths"] = [
                    {"prompt": r.prompt, "output": r.output} for r in work
                ]
                report["request_lengths_source"] = (
                    "reference lengths in cyclic send order"
                )
                label = "reference_lengths"
            else:
                report.update(input_tokens=size.prompt, output_tokens=size.output)
                label = f"i{size.prompt}_o{size.output}"
            if calibration is not None:
                clock_sha = (
                    hashlib.sha256(host_bytes).hexdigest() if host_bytes else "zero"
                )
                report["host_timing_sha256"] = clock_sha
                label += f"_cal_{table_sha[:12]}_{clock_sha[:12]}"
                if args.fit_dispatch:
                    label += "_fit_dispatch"
            name = f"closed_loop_c{int(concurrency)}_n{int(requests)}_{label}.json"
            output = args.output_dir / name
            with NamedTemporaryFile(mode="w", dir=args.output_dir, delete=False) as f:
                json.dump(report, f, indent=2, allow_nan=False)
                pending = Path(f.name)
            pending.chmod(0o644)
            pending.replace(output)
            print(f"预测平均 TTFT 最低的分层 {report['partition']}，结果 {output}")
            continue
        if new_ttft:
            from examples.online_serving.hetero_pp.profile_ttft import plan as rank_ttft

            metric = args.ttft_metric or "p90"
            label = f"_lengths_{sizes_sha[:16]}" if ordered_workload else ""
            output = (
                args.output_dir
                / f"ttft_c{int(concurrency)}_n{int(requests)}_{metric}{label}.json"
            )
            rank_ttft(
                args.trace,
                output,
                int(concurrency),
                int(requests),
                metric,
                request_sizes=ordered_workload,
                mixed_trace=args.mixed_trace,
            )
            continue
        output = args.output_dir / f"ttft_c{int(concurrency)}_n{int(requests)}.json"
        pending = output.with_suffix(".tmp")
        print(f"并发 {concurrency}，总请求数 {requests}", flush=True)
        plan(
            [
                str(args.trace),
                "--batch-pattern",
                "auto",
                "--concurrency",
                concurrency,
                "--requests",
                requests,
                "--output",
                str(pending),
            ]
        )
        report = json.loads(pending.read_text())
        widths = sorted(b["requests"] for b in report["calibration"])
        pending.chmod(0o644)  # Readable by the host user in their private output dir.
        pending.replace(output)
        print(f"本组使用的实测批大小：{widths}；结果文件：{output.name}", flush=True)


if __name__ == "__main__":
    main()
