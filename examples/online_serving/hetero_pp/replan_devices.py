# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recompute a latency device recommendation from archived profiling data."""

import argparse
import json
from pathlib import Path

from examples.online_serving.hetero_pp.replan_ttft import check_inputs
from vllm.distributed.pp_partition import plan_from_trace_dir
from vllm.distributed.pp_profile import _digest, write_device_selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--link-ms", action="append", default=[], metavar="SRC,DST,MS")
    parser.add_argument("--return-ms", help="Token return costs in profile rank order")
    args = parser.parse_args(argv)
    links = {}
    for link in args.link_ms:
        source, target, ms = link.split(",")
        edge = int(source), int(target)
        if edge in links:
            raise ValueError(f"duplicate link {edge}")
        links[edge] = float(ms)
    returns = None
    if args.return_ms is not None:
        returns = [float(value) for value in args.return_ms.split(",")]

    check_inputs(args.trace)
    manifest = json.loads((args.trace / "profile_manifest.json").read_text())
    topology = manifest["hetero_plan"]
    scope = manifest["engine_config"]
    stages = topology["stages"]
    size = len(stages)
    if (
        _digest(topology) != manifest["topology_sha256"]
        or _digest(scope) != manifest["engine_config_sha256"]
        or scope["pipeline_parallel_size"] != size
        or sum(s["layers"] for s in stages) != scope["num_layers"]
    ):
        raise ValueError("profile topology or engine configuration mismatch")
    fixed = plan_from_trace_dir(
        args.trace,
        objective="latency",
        workload="prefill",
        compute_model="layer-measured",
        warmup_steps=0,
        num_layers=scope["num_layers"],
        min_pp_size=size,
        max_pp_size=size,
        expected_pp_size=size,
    )
    if [c.n_layers for c in fixed.rank_costs] != [s["layers"] for s in stages]:
        raise ValueError("profile layers do not match trace")
    plan = write_device_selection(
        fixed,
        stages,
        args.trace,
        args.output_dir / "device_selection.json",
        extra_links_ms=links,
        token_return_ms=returns,
    )
    print(f"选卡后预测 prefill latency {plan.cost_ms:.4f} ms，需另行部署验证。")


if __name__ == "__main__":
    main()
