# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Agreement across native HCCL workers before model loading."""

import os
from pathlib import Path
from typing import Any

import regex as re


def _first_difference(expected, actual, prefix=""):
    for key in sorted(expected.keys() | actual.keys()):
        name = prefix + key
        first, second = expected.get(key), actual.get(key)
        if key not in expected or key not in actual:
            return name, first, second
        if isinstance(first, dict) and isinstance(second, dict):
            difference = _first_difference(first, second, name + ".")
            if difference is not None:
                return difference
        elif first != second:
            return name, first, second
    return None


def validate_native_reports(reports, *, pp_size=4, local_size=2):
    """Reject mismatched effective options before any rank loads weights."""
    if [r.get("rank") for r in reports] != list(range(pp_size)):
        raise ValueError("HCCL startup agreement requires reports from all PP ranks")
    reference = reports[0]
    for rank, report in enumerate(reports):
        difference = _first_difference(reference["settings"], report["settings"])
        if difference is not None:
            field, head, worker = difference
            raise ValueError(
                f"HCCL startup mismatch at {field}: "
                f"rank 0={head!r}, rank {rank}={worker!r}"
            )
    head_checkpoint = reference.get("checkpoint")
    for rank, report in enumerate(reports):
        digest = report.get("checkpoint")
        # Direct Python users hash once on the first rank of each node.
        if (
            digest is None
            and rank % local_size != 0
            and reference["settings"]["mode"] == "direct"
        ):
            continue
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"rank {rank} lacks a valid HCCL checkpoint digest")
        if digest != head_checkpoint:
            raise ValueError(f"HCCL checkpoint content differs on rank {rank}")


def check_native_startup(worker, plan):
    """Use the existing CPU control group to compare the PP startup reports."""
    import torch.distributed as dist

    from vllm.distributed.hetero_pp.profiling import serving_config_observation
    from vllm.distributed.parallel_state import get_pp_group

    cfg = worker.vllm_config
    group = get_pp_group()
    pp_size = len(plan.stages)
    local_size = pp_size // len(plan.nodes)
    if group.ranks != list(range(pp_size)) or group.rank_in_group != worker.rank:
        raise ValueError("HCCL startup agreement requires all configured PP ranks")
    settings = serving_config_observation(worker)
    settings["model"].pop("model")
    settings["cache"].pop("num_gpu_blocks")
    mode = os.environ.get("HETERO_PP_RUN_MODE", "direct")
    if mode not in ("profile", "serve", "direct"):
        raise ValueError(f"invalid HCCL startup mode: {mode!r}")
    settings.update(
        mode=mode,
        use_v2_model_runner=cfg.use_v2_model_runner,
        ssd_blocks=os.environ.get("HETERO_PP_SSD_BLOCKS"),
        ssd_read_mib_s=os.environ.get("HETERO_PP_SSD_MIB_S"),
        ssd_write_mib_s=os.environ.get("HETERO_PP_SSD_WRITE_MIB_S"),
        ssd_quota_bytes=os.environ.get("HETERO_PP_SSD_QUOTA_BYTES"),
        seed=cfg.model_config.seed,
        stages={
            str(i): dict(
                node_ip=stage.node_ip,
                soc=stage.soc,
                layers=stage.layers,
                npu_core_fraction=stage.npu_core_fraction,
            )
            for i, stage in enumerate(plan.stages)
        },
    )
    if mode == "profile":
        settings["profile_compute_timing"] = os.environ.get(
            "HETERO_PP_PROFILE_COMPUTE_TIMING"
        )
    digest = os.environ.get("HETERO_PP_CHECKPOINT_SHA256")
    if digest is None and mode == "direct" and worker.rank % local_size == 0:
        from vllm.distributed.hetero_pp.checkpoint_identity import checkpoint_identity

        digest = checkpoint_identity(Path(cfg.model_config.model))
    reports: list[dict[str, Any]] = [{} for _ in range(pp_size)]
    dist.all_gather_object(
        reports,
        dict(rank=worker.rank, settings=settings, checkpoint=digest),
        group=group.cpu_group,
    )
    validate_native_reports(reports, pp_size=pp_size, local_size=local_size)
    return reports[0]["checkpoint"]
