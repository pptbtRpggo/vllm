# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the runtime slice and optionally model a lower weight-read bandwidth."""

import math
import time
from dataclasses import dataclass
from fractions import Fraction


def check_capacity(fraction: str, total_bytes: int) -> None:
    """Reject swapped or unsliced mappings before allocating weights."""
    # The 10-core template has two memory variants. Always verify the
    # Cube quota separately, since a 5-core slice can also expose 16 GiB.
    sizes = {"1/2": (32, 16), "1/4": (16,)}[fraction]
    if not any(gib * 0.75 <= total_bytes / 2**30 <= gib for gib in sizes):
        raise RuntimeError(
            f"vNPU {fraction} expects one of {sizes} GiB, "
            f"runtime reports {total_bytes} bytes"
        )


def current_cube_cores() -> int:
    """Read the bound device's Cube quota without writing any CANN limit."""
    import acl

    device, rc = acl.rt.get_device()
    if rc:
        raise RuntimeError(f"cannot read current vNPU, ACL error {rc}")
    cores, rc = acl.rt.get_device_res_limit(device, 0)
    if rc:
        raise RuntimeError(f"cannot read current Cube quota, ACL error {rc}")
    return cores


def hybrid_order(capacities: list[tuple[int, int]]) -> tuple[int, int]:
    """Identify the 32 GiB half slice and the full 910B before CANN limiting."""
    if len(capacities) == 2:
        for half, full in ((0, 1), (1, 0)):
            half_bytes, half_cores = capacities[half]
            full_bytes, full_cores = capacities[full]
            if (
                half_cores == 10
                and 24 * 2**30 <= half_bytes <= 32 * 2**30
                and full_cores == 20
                and 48 * 2**30 <= full_bytes <= 64 * 2**30
            ):
                return half, full
    raise RuntimeError(f"expected one 32 GiB half slice and one full NPU: {capacities}")


def read_cores(fraction: str) -> int:
    cores = current_cube_cores()
    expected = {"1/2": 10, "1/4": 5}[fraction]
    if cores != expected:
        raise RuntimeError(
            f"expected {expected} vNPU Cube cores, got {cores}"
        )
    return cores


@dataclass(frozen=True)
class HBMDelay:
    """One extra host wait per small step, assuming one read of decoder weights.

    Bandwidth is decimal GB/s. No change to the driver or physical bandwidth.
    At larger token counts the weight-read-only model is disabled.
    """

    decoder_bytes: int
    target_gbps: float
    measured_gbps: float
    token_cutoff: int = 187

    @classmethod
    def for_decoder(cls, model, layer_range, stage):
        blocks = getattr(model, "model", model).layers
        size = sum(
            p.numel() * p.element_size()
            for i in range(*layer_range)
            for p in blocks[i].parameters()
        )
        if size <= 0:
            raise ValueError("no local decoder weights for HBM simulation")
        full, measured = stage.hbm_gbps
        ratio = stage.vnpu_fraction
        if ratio == "1":
            ratio = stage.npu_core_fraction
        if ratio not in ("1/2", "1/4"):
            raise ValueError("HBM delay requires a half or quarter stage")
        return cls(size, full * float(Fraction(ratio)), measured)

    def target_seconds(self, tokens: int) -> float:
        if not 0 < tokens < self.token_cutoff:
            return 0.0
        seconds = (self.decoder_bytes / 1e9) * (
            1 / self.target_gbps - 1 / self.measured_gbps
        )
        if not math.isfinite(seconds) or seconds > 60:
            raise ValueError("implausible HBM delay, check measured GB/s")
        return max(0.0, seconds)

    def apply(self, tokens: int) -> dict[str, float]:
        target = self.target_seconds(tokens)
        elapsed = 0.0
        if target:
            import torch

            torch.npu.synchronize()
            start = time.perf_counter()
            time.sleep(target)
            elapsed = time.perf_counter() - start
        return {"hbm_target_ms": target * 1000, "hbm_wait_ms": elapsed * 1000}
