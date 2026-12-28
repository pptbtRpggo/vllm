# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch-free, fail-closed admission for the first heterogeneous PP backend."""

import math
import os
from dataclasses import dataclass
from fractions import Fraction
from ipaddress import IPv4Address
from pathlib import Path


def adjacent_data_peers(links, rank):
    """Yield (global peer rank, local IPv4, peer IPv4) in pipeline order."""
    if rank > 0:
        yield rank - 1, links[2 * rank - 1], links[2 * rank - 2]
    if rank < 2:
        yield rank + 1, links[2 * rank], links[2 * rank + 1]


@dataclass(frozen=True)
class Stage:
    node_ip: str
    soc: str
    layers: int
    npu_core_fraction: str = "1"
    vnpu_fraction: str = "1"
    hbm_gbps: tuple[float, float] | None = None


@dataclass(frozen=True)
class PipelinePlan:
    stages: tuple[Stage, ...]
    timeout_s: float = 120.0
    validation_mode: str = "mixed"
    gloo_links: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value, total_layers):
        if set(value) - {"stages", "timeout_s", "validation_mode", "gloo_links"}:
            raise ValueError("unknown pipeline plan fields")
        raw = value.get("stages", [])
        mode = value.get("validation_mode", "mixed")
        small_modes = (
            "gloo_pp2",
            "910b_pp1",
            "910b_pp2",
            "gloo_pp3",
            "gloo_two_plus_one",
        )
        if mode not in ("mixed", "910b_only", "explicit", *small_modes):
            raise ValueError("unknown validation_mode")
        if mode == "910b_pp1" and len(raw) != 1:
            raise ValueError("910B PP1 requires one stage")
        if mode in ("910b_pp2", "gloo_pp2") and len(raw) != 2:
            raise ValueError("910B PP2 requires two stages")
        if mode in ("gloo_pp3", "gloo_two_plus_one") and len(raw) != 3:
            raise ValueError("Gloo PP3 requires three stages")
        if mode not in small_modes and len(raw) != 4:
            raise ValueError("first backend requires four stages")
        stages = []
        for item in raw:
            if set(item) - {"npu_core_fraction", "vnpu_fraction", "hbm_gbps"} != {
                "node_ip",
                "soc",
                "layers",
            }:
                raise ValueError(
                    "stage requires node_ip, soc, layers and optional npu_core_fraction"
                )
            if not isinstance(item["node_ip"], str) or not item["node_ip"].strip():
                raise ValueError("node_ip must be nonempty")
            if item["soc"] not in ("910B", "310P"):
                raise ValueError("only 910B and 310P are admitted")
            if type(item["layers"]) is not int or item["layers"] <= 0:
                raise ValueError("each stage must have positive integer layers")
            ratio = item.get("npu_core_fraction", "1")
            try:
                fraction = Fraction(ratio) if isinstance(ratio, str) else 0
            except (ValueError, ZeroDivisionError):
                fraction = 0
            if not 0 < fraction <= 1:
                raise ValueError("npu_core_fraction must be a string in (0, 1]")
            template = item.get("vnpu_fraction", "1")
            if template not in ("1", "1/2", "1/4"):
                raise ValueError("invalid vNPU fraction")
            speeds = item.get("hbm_gbps")
            if speeds is not None and (
                (
                    template == "1"
                    and not (
                        mode in ("910b_only", "gloo_pp2", "gloo_pp3")
                        and item["soc"] == "910B"
                        and str(fraction) in ("1/2", "1/4")
                    )
                )
                or not isinstance(speeds, (tuple, list))
                or len(speeds) != 2
                or not all(
                    type(x) in (float, int) and math.isfinite(x) and x > 0
                    for x in speeds
                )
            ):
                raise ValueError("HBM delay needs a valid quota and positive GB/s values")
            stages.append(
                Stage(
                    item["node_ip"],
                    item["soc"],
                    item["layers"],
                    str(fraction),
                    template,
                    tuple(speeds) if speeds else None,
                )
            )
        virtual = any(s.vnpu_fraction != "1" for s in stages)
        half_middle = (
            mode == "gloo_pp3"
            and [s.soc for s in stages] == ["910B", "910B", "310P"]
            and [s.vnpu_fraction for s in stages] == ["1", "1/2", "1"]
        )
        hybrid = (
            mode == "910b_only"
            and [s.vnpu_fraction for s in stages] == ["1", "1", "1/2", "1"]
            and [s.npu_core_fraction for s in stages] == ["1", "1", "1", "1/4"]
            and [bool(s.hbm_gbps) for s in stages] == [False, False, True, True]
        )
        if virtual and (
            (not hybrid and any(s.npu_core_fraction != "1" for s in stages))
            or not (
                half_middle
                or (
                    mode in ("gloo_pp2", "910b_only")
                    and all(s.soc == "910B" for s in stages)
                )
            )
        ):
            raise ValueError("vNPU requires Gloo on 910B and a separate stage for CANN")
        if not virtual and any(s.hbm_gbps for s in stages):
            if any((s.npu_core_fraction != "1") != bool(s.hbm_gbps) for s in stages):
                raise ValueError("each limited stage requires its own HBM rates")
            if mode == "gloo_pp3" and (
                [s.soc for s in stages] != ["910B", "910B", "310P"]
                or [s.npu_core_fraction for s in stages] != ["1", "1/2", "1"]
            ):
                raise ValueError("expected a half-core middle stage")
        if mode == "gloo_pp2" and not virtual and (
            not any(s.hbm_gbps for s in stages) or any(s.soc != "910B" for s in stages)
        ):
            raise ValueError("Gloo PP2 requires 910B vNPU or paced CANN stages")
        if sum(s.layers for s in stages) != total_layers:
            raise ValueError("stage layers must sum to model hidden layers")
        if mode == "910b_pp1" and stages[0].soc != "910B":
            raise ValueError("Single-card deployment requires a 910B")
        if mode == "gloo_two_plus_one" and not (
            stages[0].node_ip == stages[1].node_ip != stages[2].node_ip
            and stages[0].soc == stages[1].soc
        ):
            raise ValueError("Gloo 2+1 requires two local stages and one remote stage")
        if mode == "910b_pp2" and any(s.soc != "910B" for s in stages):
            raise ValueError("910B PP2 requires two 910B devices")
        expected = ["910B", "910B", "310P", "310P"] if mode == "mixed" else ["910B"] * 4
        if mode == "gloo_pp3" and len({s.node_ip for s in stages}) != 3:
            raise ValueError("Gloo PP3 requires one stage per node")
        links: tuple[str, ...] = ()
        if "gloo_links" in value:
            raw_links = value["gloo_links"]
            if (
                mode != "gloo_pp3"
                or not isinstance(raw_links, list)
                or (
                    len(raw_links) != 4
                    or not all(isinstance(a, str) for a in raw_links)
                )
            ):
                raise ValueError("gloo_links requires four data IPv4 addresses for PP3")
            addresses = [IPv4Address(a) for a in raw_links]
            if any(
                a.is_multicast
                or a.is_unspecified
                or a.is_loopback
                or a == IPv4Address("255.255.255.255")
                for a in addresses
            ):
                raise ValueError("gloo_links requires unicast host addresses")
            links = tuple(map(str, addresses))
            a, b_in, b_out, c = links
            if {a, c} & {b_in, b_out} or a == c:
                raise ValueError(
                    "data IP addresses on different hosts must be distinct"
                )
        if mode not in small_modes and not (
            stages[0].node_ip == stages[1].node_ip
            and stages[2].node_ip == stages[3].node_ip
            and stages[0].node_ip != stages[2].node_ip
            and (mode == "explicit" or [s.soc for s in stages] == expected)
        ):
            raise ValueError(
                "two stages per node and SoC layout must match validation_mode"
            )
        timeout = value.get("timeout_s", 120.0)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or not 0 < timeout <= 1800
        ):
            raise ValueError("timeout_s must be in (0, 1800]")
        return cls(tuple(stages), float(timeout), mode, links)

    @property
    def has_vnpu(self):
        return any(s.vnpu_fraction != "1" for s in self.stages)

    @property
    def allows_qwen_vl_text(self):
        return self.has_vnpu or any(s.hbm_gbps for s in self.stages)

    @property
    def layer_ranges(self):
        end = 0
        result = []
        for s in self.stages:
            result.append((end, end + s.layers))
            end += s.layers
        return tuple(result)

    @property
    def partition(self):
        return ",".join(str(s.layers) for s in self.stages)

    @property
    def nodes(self):
        return tuple(dict.fromkeys(s.node_ip for s in self.stages))


def select_worker(expected_soc, local_worker):
    supported = {
        "910B": "vllm_ascend.worker.worker.NPUWorker",
        "310P": "vllm_ascend._310p.worker_310p.NPUWorker310",
    }
    if expected_soc not in supported or local_worker != supported[expected_soc]:
        raise ValueError(
            f"local hardware worker {local_worker} does not match {expected_soc}"
        )
    return "vllm.distributed.hetero_pp.worker.Staged" + expected_soc + "Worker"


def worker_for_soc_name(name):
    """Legacy plugin compatibility, selected from the local ACL SoC name."""
    import regex as re

    if re.fullmatch(r"Ascend910B(?:[0-9]+(?:-[0-9]+)?)?", name, re.IGNORECASE):
        return "vllm_ascend.worker.worker.NPUWorker"
    if re.fullmatch(r"Ascend310P(?:[0-9]+(?:-[0-9]+)?)?", name, re.IGNORECASE):
        return "vllm_ascend._310p.worker_310p.NPUWorker310"
    raise ValueError(f"unsupported local ACL SoC: {name!r}")


def validate_runtime(cfg, size, *, allow_qwen_vl_text=False):
    p, m = cfg.parallel_config, cfg.model_config
    # The platform populates additional_config before constructing Executor.
    # Admit only the exact observed defaults, not arbitrary enabled fusions.
    native_defaults = {
        "ascend_compilation_config": {
            "fuse_norm_quant": True,
            "fuse_qknorm_rope": True,
            "fuse_allreduce_rms": False,
            "enable_npugraph_ex": False,
            "enable_static_kernel": False,
            "fuse_muls_add": True,
        },
        "ascend_fusion_config": {"fusion_ops_gmmswigluquant": True},
    }
    checks = {
        "PP size": p.pipeline_parallel_size == size,
        "TP=1": p.tensor_parallel_size == 1,
        "DP=1": p.data_parallel_size == 1,
        "PCP=1": getattr(p, "prefill_context_parallel_size", 1) == 1,
        "DCP=1": getattr(p, "decode_context_parallel_size", 1) == 1,
        "no expert parallel": not getattr(p, "enable_expert_parallel", False),
        "no DBO": not getattr(p, "enable_dbo", False),
        "Ray manages nodes, nnodes=1": p.nnodes == 1,
        "no worker extension": not p.worker_extension_cls,
        "FP16": str(m.dtype) in ("torch.float16", "float16"),
        "eager": m.enforce_eager,
        "no quantization": m.quantization is None,
        "generate": m.runner_type == "generate",
        "text only": not m.is_multimodal_model
        or (
            allow_qwen_vl_text
            and m.multimodal_config.language_model_only
            and m.hf_config.architectures == ["Qwen2VLForConditionalGeneration"]
        ),
        "no sleep": not m.enable_sleep_mode,
        "synchronous scheduling": cfg.scheduler_config.async_scheduling is False,
        "MRv1": not cfg.use_v2_model_runner,
        "no speculation": cfg.speculative_config is None,
        "no KV connector": cfg.kv_transfer_config is None,
        "no LoRA": cfg.lora_config is None,
        "no custom Ascend optimizations": getattr(cfg, "additional_config", {})
        in ({}, native_defaults),
    }
    if failed := [name for name, ok in checks.items() if not ok]:
        raise ValueError("heterogeneous PP unsupported config: " + ", ".join(failed))


def profile_actor_environment(environment=None):
    """Forward only explicit profile settings and clear stale daemon values."""
    source = os.environ if environment is None else environment
    keys = (
        "VLLM_PP_STAGE_TRACE",
        "VLLM_PP_TRACE_SESSION",
        "VLLM_PP_COMPUTE_MODEL",
        "VLLM_PP_COMM_TIMING",
        "VLLM_PP_COMPUTE_TIMING",
    )
    if not source.get(keys[0]):
        return dict.fromkeys(keys, "")
    values = {key: source.get(key, "") for key in keys}
    values["VLLM_PP_COMM_TIMING"] = source.get("VLLM_PP_COMM_TIMING") or "shared-clock"
    values["VLLM_PP_COMPUTE_TIMING"] = source.get("VLLM_PP_COMPUTE_TIMING") or "event"
    if (
        not all(isinstance(v, str) for v in values.values())
        or not Path(values[keys[0]]).is_absolute()
        or not values[keys[1]]
        or values[keys[2]] != "layer-measured"
        or values[keys[3]] not in ("shared-clock", "ack")
        or values[keys[4]] not in ("event", "host-sync")
    ):
        raise ValueError(
            "profiling needs an absolute trace path, session and layer-measured mode"
        )
    return values
