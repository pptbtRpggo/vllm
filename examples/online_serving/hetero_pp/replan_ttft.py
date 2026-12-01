# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run multiple offline TTFT plans against one completed capture."""

import argparse
import hashlib
import json
from pathlib import Path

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
    args = parser.parse_args(argv)
    check_inputs(args.trace)
    for spec in dict.fromkeys(args.scenarios):
        concurrency, requests = spec.split(":")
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
