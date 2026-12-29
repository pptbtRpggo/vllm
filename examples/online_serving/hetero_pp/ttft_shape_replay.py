# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-shape ridge model and optional CPU accelerator for PP planning."""

import ctypes
import shutil
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np

from vllm.distributed.pp_closed_loop import Durations
from vllm.distributed.pp_closed_loop_plan import _phase
from vllm.distributed.pp_shape_cost import batch_shape_key

PHASES = ("prefill", "mixed", "decode")
FEATURES = (
    "bias",
    "requests",
    "prefill_requests",
    "decode_requests",
    "prefill_tokens",
    "decode_tokens",
    "decode_context",
    "prefill_context",
    "causal_pairs",
    "max_query",
    "max_context",
    "mixed",
    "decode_only",
)


def _missing_phase(phase: int) -> ValueError:
    message = f"no measured {PHASES[phase]} batches for this workload"
    if PHASES[phase] == "mixed":
        message += (
            "。回放需要同批处理 prefill 和 decode，采样未记录这种混合批。"
            "请保留原采样，用 --replan-ttft 原目录 并发:请求数 "
            "--mixed-trace 同版本同配置且含混合批的采样目录 重算。"
        )
    return ValueError(message)


def features(shape):
    prompt = sum(p for _, _, p in shape)
    decode = sum(q - p for q, _, p in shape)
    decoders = sum(q > p for q, _, p in shape)
    return (
        1,
        len(shape),
        len(shape) - decoders,
        decoders,
        prompt,
        decode,
        sum(k for q, k, p in shape if q > p),
        sum(k for _, k, p in shape if p),
        sum(q * k + q * (q + 1) / 2 for q, k, _ in shape),
        max(q for q, _, _ in shape),
        max(k for _, k, _ in shape),
        int(bool(prompt and decode)),
        int(not prompt),
    )


@dataclass
class ShapeCost:
    weights: np.ndarray
    fixed: np.ndarray
    links: np.ndarray
    sender: np.ndarray | None = None
    tail_slopes: np.ndarray | None = None

    def __post_init__(self):
        # The C ABI receives flat buffers without dimension metadata.
        self.weights = np.ascontiguousarray(self.weights, dtype=np.float64)
        self.fixed = np.ascontiguousarray(self.fixed, dtype=np.float64)
        self.links = np.ascontiguousarray(self.links, dtype=np.float64)
        self.tail_slopes = np.ascontiguousarray(
            np.zeros(len(PHASES)) if self.tail_slopes is None else self.tail_slopes,
            dtype=np.float64,
        )
        if self.sender is not None:
            self.sender = np.ascontiguousarray(self.sender, dtype=np.float64)
            if self.sender.shape != self.links.shape:
                raise ValueError("Gloo sender costs must match handoff dimensions")
            active = np.isfinite(self.fixed[:, 0])
            if not np.all(
                np.isfinite(self.sender[active]) & (self.sender[active] >= 0)
            ):
                raise ValueError("invalid Gloo sender costs")
        ranks = len(self.weights)
        if (
            not ranks
            or self.weights.shape != (ranks, len(FEATURES))
            or self.fixed.shape != (len(PHASES), ranks)
            or self.links.shape != (len(PHASES), ranks - 1, 2)
            or self.tail_slopes.shape != (len(PHASES),)
            or not np.isfinite(self.tail_slopes).all()
            or np.any(self.tail_slopes < 0)
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError("invalid shape model coefficients")

    def __call__(self, parts, shape):
        phase = PHASES.index(_phase(shape))
        if np.isnan(self.fixed[phase, 0]):
            raise _missing_phase(phase)
        x = features(shape)
        layer = np.maximum(0.01, self.weights @ x)
        link = self.links[phase]
        total = x[4] + x[5]
        hops = link[:, 0] + link[:, 1] * total
        busy = None
        if self.sender is not None:
            sender = self.sender[phase]
            busy = tuple(np.minimum(hops, sender[:, 0] + sender[:, 1] * total))
        stages = self.fixed[phase] + parts * layer
        stages[-1] += self.tail_slopes[phase] * len(shape)
        return Durations(
            tuple(stages),
            tuple(hops),
            busy,
        )


def fit_shape_cost(tables, stages, fits):
    """Fit standardized ridge (alpha=1), then undo scaling for fast scoring."""
    x, y = [], []
    inverse = [float(1 / Fraction(s.get("npu_core_fraction", "1"))) for s in stages]
    for rank, table in enumerate(tables):
        inv = inverse[rank]
        for row in table.values():
            f = features(batch_shape_key(row))
            x.append([rank, inv, *f[1:], inv * f[4], inv * f[5], inv * f[8]])
            y.append(fmean(row["layer_compute_ms"].values()))
    design = np.asarray(x)
    center = design.mean(axis=0)
    scale = design.std(axis=0)
    scale[np.ptp(design, axis=0) == 0] = 1
    z = (design - center) / scale
    centered_y = y - np.mean(y)
    coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ centered_y) / scale
    intercept = np.mean(y) - center @ coef
    weights = []
    for rank, inv in enumerate(inverse):
        w = np.r_[intercept + rank * coef[0] + inv * coef[1], coef[2:14]]
        w[[4, 5, 8]] += inv * coef[14:]
        weights.append(w)
    count = len(stages)
    fixed = np.full((3, count), np.nan)
    links = np.full((3, count - 1, 2), np.nan)
    sender = None
    if any("sender_ms" in fit["stages"][0] for fit in fits.values()):
        sender = np.full_like(links, np.nan)
    tail_slopes = np.zeros(len(PHASES))
    for idx, phase in enumerate(PHASES):
        if phase in fits:
            for rank, stage in enumerate(fits[phase]["stages"]):
                fixed[idx, rank] = stage["fixed_ms"]
                if rank + 1 < count:
                    links[idx, rank] = stage["handoff_ms"]
                    if sender is not None:
                        sender[idx, rank] = stage["sender_ms"]
                else:
                    tail = stage.get("terminal_cost", {})
                    if tail.get("mode") == "linear_logits_and_sampler":
                        fixed[idx, rank] = tail["other_fixed_ms"] + tail["intercept_ms"]
                        tail_slopes[idx] = tail["ms_per_row"]
    return ShapeCost(
        np.array(weights), fixed, links, sender=sender, tail_slopes=tail_slopes
    )


@cache
def _native_library():
    """Build once per planner process in a private directory. No SDK required."""
    compiler = shutil.which("c++")
    if not compiler or sys.platform not in ("darwin", "linux"):
        return None
    with TemporaryDirectory(prefix="pp_replay_") as tmp:
        library = Path(tmp) / "replay.so"
        source = Path(__file__).with_name("fast_replay.cpp")
        try:
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O2",
                    "-fPIC",
                    "-shared",
                    str(source),
                    "-o",
                    str(library),
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )
            func = ctypes.CDLL(str(library)).simulate_split_with_sender
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"C++ replay unavailable ({exc}); using Python replay", flush=True)
            return None
    integer = ctypes.c_int
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    func.argtypes = [
        integer,
        ints,
        ints,
        integer,
        integer,
        ints,
        integer,
        integer,
        integer,
        doubles,
        doubles,
        doubles,
        doubles,
        doubles,
        ctypes.c_void_p,
        doubles,
    ]
    func.restype = integer
    return func


def fast_scorer(cost, work, limits, host):
    """Return a native scorer only for the clock and workload it implements."""
    if any(
        (
            host.initial_gap_ms,
            host.input_to_stage_ms,
            host.retire_ms,
            host.emit_gap_ms,
            host.client_done_ms,
            host.refill_ms,
            host.after_result_ms,
            host.poll_ms,
        )
    ):
        return None
    if (
        not work
        or len(cost.weights) != limits.inflight
        or any(type(x) is not int or x < 1 for r in work for x in (r.prompt, r.output))
    ):
        return None
    max_int = np.iinfo(np.int32).max
    if (
        max(
            len(work),
            limits.concurrency,
            limits.token_budget,
            limits.max_seqs,
            limits.long_prefill_token_threshold,
            max(r.prompt + r.output for r in work),
        )
        >= max_int
    ):
        return None
    native = _native_library()
    if native is None:
        return None
    prompts = np.array([r.prompt for r in work], dtype=np.int32)
    timing = np.array(
        [
            host.ingress_ms,
            host.admit_gap_ms,
            host.dispatch_ms,
            host.emit_ms,
            host.prefill_result_ms,
            host.mixed_result_ms,
            host.decode_result_ms,
        ],
        dtype=np.float64,
    )
    outputs = np.array([r.output for r in work], dtype=np.int32)

    def score(parts):
        if len(parts) != limits.inflight or min(parts) < 1 or max(parts) >= max_int:
            raise ValueError("invalid replay partition")
        ttft = np.empty(len(work))
        code = native(
            len(work),
            prompts,
            outputs,
            limits.concurrency,
            len(parts),
            np.array(parts, dtype=np.int32),
            limits.token_budget,
            limits.max_seqs,
            limits.long_prefill_token_threshold,
            timing,
            cost.weights,
            cost.fixed,
            cost.links,
            cost.tail_slopes,
            None if cost.sender is None else cost.sender.ctypes.data,
            ttft,
        )
        if 10 <= code < 13:
            raise _missing_phase(code - 10)
        if code or not np.isfinite(ttft).all():
            raise ValueError(f"invalid native replay result (code {code})")
        return ttft.tolist()

    return score
