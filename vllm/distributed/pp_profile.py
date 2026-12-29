# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Profile CPU/Gloo or native HCCL PP, then plan a layer split.

Collection admits PP4, Gloo PP3 and PP2 (native HCCL or Gloo).
The controller writes a
bound manifest; offline planning refuses unbound old traces. A DP result is a
candidate under measured-cost and supplied-memory assumptions, not a measured
throughput improvement or an unconditional memory-safety guarantee.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import random
import shlex
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import regex as re

from vllm.distributed.pp_memory import PPMemoryProfile
from vllm.distributed.pp_partition import PPPartitionPlan, format_plan
from vllm.logger import init_logger

logger = init_logger(__name__)
_ROOT = Path(__file__).resolve().parents[2]
_TRACE_ENV = (
    "VLLM_PP_STAGE_TRACE",
    "VLLM_PP_TRACE_SESSION",
    "VLLM_PP_COMPUTE_MODEL",
    "VLLM_PP_COMM_TIMING",
    "VLLM_PP_COMPUTE_TIMING",
    "VLLM_HETERO_PP_PLAN",
)
_TRANSPORT = "cpu_gloo"
_NATIVE_TRANSPORT = "native_hccl"


def _validate_profile_topology_size(pp_size, transport):
    supported = {"gloo": (2, 3, 4), "hccl": (2, 4)}.get(transport, (3, 4))
    if pp_size not in supported:
        raise ValueError("profiling requires PP4, Gloo PP3 or PP2")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


@dataclass(frozen=True)
class ProfileWorkload:
    prompts: list[dict[str, list[int]]]
    max_tokens: int
    num_iters: int = 1
    num_iters_warmup: int = 0
    ignore_eos: bool = True
    temperature: float = 0.0
    warmup_prompts: list[dict[str, list[int]]] | None = None
    iteration_prompts: list[list[dict[str, list[int]]]] | None = None
    warmup_iteration_prompts: list[list[dict[str, list[int]]]] | None = None
    staggered: bool = False
    ttft_calibration: bool = False
    dataset_sha256: str | None = None
    mixed_chunk_size: int | None = None

    def warmup_batches(self) -> list[list[dict[str, list[int]]]]:
        """Return the warmup rounds, accepting a single reusable legacy batch."""
        if self.warmup_iteration_prompts is not None:
            return self.warmup_iteration_prompts
        if self.warmup_prompts is not None:
            return [self.warmup_prompts] * self.num_iters_warmup
        return []


def build_profile_workload(
    *,
    num_prompts: int,
    input_len: int,
    output_len: int,
    seed: int = 0,
    vocab_size: int = 32000,
    num_iters: int = 1,
    num_iters_warmup: int = 0,
    calibration_width: int | None = None,
    staggered: bool = False,
    ttft_calibration: bool = False,
):
    """Create deterministic, disjoint synthetic warmup and measured prompts."""
    for name, value in (
        ("num_prompts", num_prompts),
        ("input_len", input_len),
        ("output_len", output_len),
        ("num_iters", num_iters),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(vocab_size) is not int or vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    if type(num_iters_warmup) is not int or num_iters_warmup < 0:
        raise ValueError("num_iters_warmup must be nonnegative")
    rng, previous = random.Random(seed), set()

    if ttft_calibration and (not staggered or not calibration_width or input_len < 4):
        raise ValueError(
            "TTFT sampling needs staggered rounds, width and input_len >= 4"
        )
    sequence = 0

    def fresh():
        nonlocal sequence
        prompts = []
        for _ in range(num_prompts):
            length = (
                input_len * (1 + sequence % 4) // 4 if ttft_calibration else input_len
            )
            sequence += 1
            for _attempt in range(1000):
                ids = tuple(rng.randrange(1, vocab_size) for _ in range(length))
                if ids not in previous:
                    break
            else:
                raise ValueError("not enough distinct synthetic prompts")
            previous.add(ids)
            prompts.append({"prompt_token_ids": list(ids)})
        return prompts

    measured = [fresh() for _ in range(num_iters)]
    warmup = [fresh() for _ in range(num_iters_warmup)]
    if calibration_width is not None:
        if calibration_width < 1:
            raise ValueError("calibration_width must be positive")

        def calibration_rounds(rounds):
            prompts = [p for group in rounds for p in group]
            if not prompts:
                return []
            if ttft_calibration:
                # Include adjacent wide batches, repeated observations and a singleton.
                w = calibration_width
                widths = [
                    1,
                    max(1, w - 3),
                    w,
                    max(1, w - 2),
                    max(1, w - 3),
                    max(1, w // 2),
                ]
                batches: list[list[dict[str, list[int]]]] = []
                pos = 0
                while pos < len(prompts):
                    width = widths[len(batches) % len(widths)]
                    batches.append(prompts[pos : pos + width])
                    pos += len(batches[-1])
                return batches
            if staggered:
                batches = []
                pos, width = 0, 1
                while pos < len(prompts):
                    batches.append(prompts[pos : pos + width])
                    pos += len(batches[-1])
                    width = min(2 * width, calibration_width)
                return batches
            # Measure a singleton separately so any remainder can be modeled.
            body = prompts[:-1]
            return [
                body[start : start + calibration_width]
                for start in range(0, len(body), calibration_width)
            ] + [prompts[-1:]]

        measured = calibration_rounds(measured)
        warmup = calibration_rounds(warmup)
    return ProfileWorkload(
        measured[0],
        output_len,
        len(measured),
        len(warmup),
        warmup_prompts=warmup[0] if warmup else None,
        iteration_prompts=measured,
        warmup_iteration_prompts=warmup,
        staggered=staggered,
        ttft_calibration=ttft_calibration,
    )


def mixed_shape_workload(args):
    """Sample prompt chunks alongside live decoders on a 4096-token budget.

    Release each cohort together. Short prompts enter decode before the long
    prompts finish, including with four in-flight PP batches. The trace, not
    the requested cohort shape, determines the actual batch type and width.
    """
    if (
        args.pp_transport != "gloo"
        or args.skip_run
        or args.profile_dataset
        or args.staggered_calibration
        or args.ttft_calibration
        or not args.enable_chunked_prefill
        or args.long_prefill_token_threshold not in (0, 512)
        or args.max_num_batched_tokens != 4096
        or (args.max_num_seqs or 0) < (32 if args.long_prefill_token_threshold else 14)
        or (args.max_model_len or 0) < 4102
        or args.output_len != 6
        or args.vocab_size < 128
    ):
        raise ValueError("invalid Gloo mixed profiling settings")
    rng = random.Random(args.seed or 0)

    def group(sizes):
        return [
            {"prompt_token_ids": [rng.randrange(1, args.vocab_size) for _ in range(n)]}
            for n in sizes
        ]

    warmup = [group([64] * 8), group([512] * 8)]
    warmup.extend([group([64] * 6 + [4096] * 2), group([512] * 8)])
    rounds = []
    for repeat in range(2):
        for tokens in (64, 192, 256, 512, 1024, 2048, 3072, 4096):
            rounds.append(group([min(512, tokens)] * max(1, tokens // 512)))
        if not args.long_prefill_token_threshold:
            # Without a per-request cap, admit the second half after the
            # first half has produced a token. Include a full prompt as well.
            # The first decode can also coincide with a small prompt or
            # the tail of a chunk. Sample both sides of the HBM threshold.
            for n, size in (
                (1, 4),
                (1, 32),
                (2, 32),
                (4, 32),
                (4, 45),
                (4, 47),
                (1, 256),
                (4, 128),
                (2, 512),
                (4, 512),
                (6, 512),
                (1, 4095),
            ):
                rounds.append(group([64] * n + [size] * n))
            rounds.extend([group([4096]), group([64] * 14)])
            continue
        for long_count in (1, 2, 3, 4, 5, 6, 7):
            short = (1, 4, 8, 16, 24, 12, 4)[long_count - 1]
            if repeat:
                short = (16, 24, 12, 4, 8, 1, 16)[long_count - 1]
            # Keep full prompts on the first pass. On the second pass
            # pair decoders with a short final chunk instead of sampling
            # only multiples of 512 prefill tokens in mixed batches.
            tail = (1, 20, 28, 31, 37, 43, 57)[long_count - 1]
            prompt = 512 + tail if repeat else 4096
            rounds.append(group([32] * short + [prompt] * long_count))
        rounds.append(group([64] * 32))
        rounds.append(group([32] * 8 + [4096] * 8))
    return ProfileWorkload(
        prompts=rounds[0],
        max_tokens=args.output_len,
        num_iters=len(rounds),
        num_iters_warmup=len(warmup),
        iteration_prompts=rounds,
        warmup_iteration_prompts=warmup,
        staggered=True,
        mixed_chunk_size=args.long_prefill_token_threshold,
    )


def chat_workload(path, tokenizer, *, context, budget, slots, width, cap, ttft):
    """Keep measured questions in file order and use disjoint warmup rows."""
    raw = Path(path).read_bytes()
    rows = [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    count = 100 if ttft else 64
    if len(rows) < count + 32:
        raise ValueError(f"need at least {count + 32} training questions")
    if min(cap, budget, slots, context, width) < 1 or (not ttft and cap != 1):
        raise ValueError("invalid profile budget or output cap")
    prompts = []
    for i, row in enumerate(rows[: count + 32]):
        text = row.get("question")
        if (
            row.get("split", "train") != "train"
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(f"expected a training question at row {i + 1}")
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        if not ids or len(ids) + cap > context:
            raise ValueError(f"training row {i + 1} does not fit the context")
        prompts.append({"prompt_token_ids": list(ids)})

    def rounds(items, limit, chunked=False):
        groups: list[list[dict[str, list[int]]]] = []
        while items:
            # Include a small staggered group for mixed batches, then the
            # full concurrency. The engine chunks large prompt groups.
            n = min(len(items), limit, slots)
            if chunked and not groups:
                n = min(n, 4)
            if not chunked:
                while n and sum(len(p["prompt_token_ids"]) for p in items[:n]) > budget:
                    n -= 1
            if n == 0:
                raise ValueError("single prefill exceeds the profile token budget")
            groups.append(items[:n])
            items = items[n:]
        return groups

    measured = rounds(prompts[:count], width if ttft else 4, ttft)
    warmup = rounds(prompts[count:], min(slots, 16), ttft)
    print(
        f"Profile training SHA256={hashlib.sha256(raw).hexdigest()} "
        f"warmup=32 measured={count} cap={cap} natural_eos={ttft}",
        flush=True,
    )
    return ProfileWorkload(
        measured[0],
        cap,
        len(measured),
        len(warmup),
        ignore_eos=not ttft,
        iteration_prompts=measured,
        warmup_iteration_prompts=warmup,
        staggered=ttft,
        ttft_calibration=ttft,
        dataset_sha256=hashlib.sha256(raw).hexdigest(),
    )


def prepare_trace_dir(
    dump_dir: str | Path | None = None,
    comm_timing="shared-clock",
    compute_timing="event",
) -> Path:
    """Reserve a new/empty trace directory; never delete prior evidence."""
    if comm_timing not in ("shared-clock", "ack"):
        raise ValueError("unknown communication timing")
    if compute_timing not in ("event", "host-sync"):
        raise ValueError("unknown compute timing")
    if dump_dir is None:
        path = Path(tempfile.mkdtemp(prefix="vllm_staged_pp_profile_"))
    else:
        path = Path(dump_dir).expanduser().resolve()
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError(
                "trace directory must be new or empty; preserve old evidence"
            )
        path.mkdir(parents=True, exist_ok=True)
    os.environ["VLLM_PP_STAGE_TRACE"] = str(path)
    os.environ["VLLM_PP_TRACE_SESSION"] = uuid.uuid4().hex
    os.environ["VLLM_PP_COMPUTE_MODEL"] = "layer-measured"
    os.environ["VLLM_PP_COMM_TIMING"] = comm_timing
    os.environ["VLLM_PP_COMPUTE_TIMING"] = compute_timing
    return path


def _run_staggered_round(
    engine, prompts, params, iteration, *, full_prefill=False, observations=None
):
    """Start a known prefill cohort, then admit the rest after its first token."""
    from vllm.inputs.engine import tokens_input

    pending = set()

    def admit(start, end):
        for j in range(start, end):
            key = f"pp-cal-{iteration}-{j}"
            if observations is not None:
                start_ns = time.monotonic_ns()
            engine_id = engine.add_request(
                key, tokens_input(prompts[j]["prompt_token_ids"]), params
            )
            if observations is not None:
                observations[key] = dict(
                    submit_ns=start_ns,
                    submitted_ns=time.monotonic_ns(),
                    prompt_tokens=len(prompts[j]["prompt_token_ids"]),
                    engine_id=engine_id,
                )
            pending.add(key)

    split = len(prompts)
    if params.max_tokens > 1 and not full_prefill:
        split = max(1, split // 2)
    utility = getattr(getattr(engine, "engine_core", None), "call_utility", None)

    def submit(start, end, *, barrier):
        # SyncMPClient schedules independently. Drain in-flight steps but keep
        # their decoders live so the next schedule also sees the new prompts.
        # An in-process engine cannot schedule until the next step() call.
        if utility is None or not barrier:
            admit(start, end)
            return
        utility("pause_scheduler", "keep", False)
        try:
            admit(start, end)
        finally:
            utility("resume_scheduler")

    submit(0, split, barrier=split > 1)
    while pending:
        if not engine.has_unfinished_requests():
            raise ValueError("calibration engine stopped before all requests finished")
        returned_token = False
        for row in engine.step():
            if row.request_id not in pending or len(row.outputs) != 1:
                raise ValueError("unexpected calibration response")
            output = row.outputs[0]
            if observations is not None and output.token_ids:
                observed_ns = time.monotonic_ns()
                observations[row.request_id].setdefault(
                    "first_observed_ns", observed_ns
                )
                if row.finished:
                    observations[row.request_id]["finished_ns"] = observed_ns
            returned_token |= bool(output.token_ids)
            if row.finished:
                size = len(output.token_ids)
                natural = not getattr(params, "ignore_eos", True)
                if not (
                    (size == params.max_tokens and output.finish_reason == "length")
                    or (
                        natural
                        and 1 <= size <= params.max_tokens
                        and output.finish_reason == "stop"
                    )
                ):
                    raise ValueError(
                        "calibration request did not generate the requested length"
                    )
                if observations is not None:
                    observations[row.request_id].update(
                        output_tokens=size, finish_reason=output.finish_reason
                    )
                pending.remove(row.request_id)
        if returned_token and split < len(prompts):
            # Only measured TTFT rounds need the additional refill barrier.
            submit(split, len(prompts), barrier=observations is not None)
            split = len(prompts)


def run_traced_generate(llm: Any, workload: ProfileWorkload, *, pp_size=4):
    """Run distinct warmup and measured batches through barriered worker RPCs."""
    from vllm.sampling_params import SamplingParams

    measured = workload.iteration_prompts or [workload.prompts] * workload.num_iters
    if len(measured) != workload.num_iters or any(not rows for rows in measured):
        raise ValueError("provide one nonempty prompt batch per measured iteration")
    warmup_batches = workload.warmup_batches()
    if len(warmup_batches) != workload.num_iters_warmup or any(
        not batch for batch in warmup_batches
    ):
        raise ValueError("provide one nonempty prompt batch per warmup iteration")
    keys = {tuple(p["prompt_token_ids"]) for rows in measured for p in rows}
    if any(
        tuple(p["prompt_token_ids"]) in keys for batch in warmup_batches for p in batch
    ):
        raise ValueError("warmup requires separate, disjoint warmup_prompts")
    params = SamplingParams(
        temperature=workload.temperature,
        ignore_eos=workload.ignore_eos,
        max_tokens=workload.max_tokens,
    )
    wide_rounds: set[int] = set()
    observations: dict[str, dict] | None = {} if workload.ttft_calibration else None
    if observations is not None:
        client = llm.llm_engine.engine_core
        utility = getattr(client, "call_utility", None)

        def clock(start):
            if utility is not None:
                return utility("pp_calibration_clock", start)
            return client.engine_core.pp_calibration_clock(start)

    if workload.staggered and workload.max_tokens > 1:
        for offset, rounds in ((0, warmup_batches), (len(warmup_batches), measured)):
            multiple = [j for j, group in enumerate(rounds) if len(group) > 1]
            if workload.ttft_calibration:
                # With e.g. [1, 63] the only multi-request round must stagger
                # admission, otherwise no round can produce a mixed batch.
                if len(multiple) > 1:
                    wide_rounds.update(offset + j for j in multiple[::2])
            elif len(multiple) >= 2:
                wide_rounds.add(offset + max(multiple, key=lambda j: len(rounds[j])))
    for i, prompts in enumerate([*warmup_batches, *measured]):
        warmup = i < len(warmup_batches)
        # The staged executor drains previously admitted RPCs before these
        # worker control calls. generate() returning alone is not the barrier.
        rpc_args = (warmup, True) if workload.ttft_calibration else (warmup,)
        result = llm.collective_rpc("set_pp_profile_warmup", args=rpc_args)
        if not isinstance(result, list) or len(result) != pp_size:
            raise ValueError("warmup RPC must return every worker receipt")
        if observations is not None and i == len(warmup_batches):
            clock(True)
        if workload.staggered:
            _run_staggered_round(
                llm.llm_engine,
                prompts,
                params,
                i,
                full_prefill=(
                    i in wide_rounds
                    if workload.mixed_chunk_size is None
                    else bool(workload.mixed_chunk_size)
                    or warmup
                    or len(prompts[0]["prompt_token_ids"])
                    == len(prompts[-1]["prompt_token_ids"])
                ),
                **(
                    {"observations": observations}
                    if observations is not None and not warmup
                    else {}
                ),
            )
        else:
            llm.generate(prompts, sampling_params=params, use_tqdm=False)
    if observations is not None:
        return {"requests": observations, "scheduler": clock(False)}
    return None


def shutdown_llm(llm: Any) -> None:
    engine = getattr(llm, "llm_engine", None)
    shutdown = getattr(getattr(engine, "engine_core", None), "shutdown", None)
    if callable(shutdown):
        shutdown()


def _load_topology(value: str | Path | dict | None) -> dict:
    if value is None:
        raise ValueError("--hetero-plan is required for PP profiling")
    raw = (
        copy.deepcopy(value)
        if isinstance(value, dict)
        else json.loads(Path(value).read_text())
    )
    from vllm.distributed.hetero_pp.config import PipelinePlan

    total = sum(s.get("layers", 0) for s in raw.get("stages", []))
    PipelinePlan.from_dict(raw, total)
    return raw


def validate_profile_args(args: Any) -> None:
    """Reject unsupported requests before constructing a real engine."""
    if not getattr(args, "hetero_plan", None):
        raise ValueError("--hetero-plan is required")
    if getattr(args, "comm_timing", None) not in (None, "shared-clock", "ack"):
        raise ValueError("unknown communication timing")
    if (
        getattr(args, "pp_transport", "gloo") == "hccl"
        and getattr(args, "comm_timing", None) == "shared-clock"
    ):
        raise ValueError("native HCCL profiling requires ACK timing")
    if getattr(args, "compute_timing", None) not in (None, "event", "host-sync"):
        raise ValueError("unknown compute timing")
    if getattr(args, "collect_only", False) and getattr(args, "skip_run", False):
        raise ValueError("--collect-only cannot be combined with --skip-run")
    if getattr(args, "skip_run", False) and not getattr(args, "trace_dir", None):
        raise ValueError("--trace-dir is required with --skip-run")
    pp_size = getattr(args, "pipeline_parallel_size", 4)
    _validate_profile_topology_size(pp_size, getattr(args, "pp_transport", None))
    if getattr(args, "tensor_parallel_size", 1) != 1:
        raise ValueError("profiling requires TP=1")
    if getattr(args, "compute_model", "layer-measured") != "layer-measured":
        raise ValueError("only layer-measured is supported")
    if not getattr(args, "skip_run", False):
        if not getattr(args, "enforce_eager", False):
            raise ValueError("profiling requires --enforce-eager")
        if getattr(args, "async_scheduling", None) is not False:
            raise ValueError("profiling requires synchronous --no-async-scheduling")


def _configure_engine(engine_args, transport=_TRANSPORT, topology=None):
    if engine_args is None:
        raise ValueError("engine_args are required for live profiling")
    args = copy.copy(engine_args)
    # The generated command deliberately supports a small dense-model scope.
    # Semantic extras must not silently disappear when a candidate is served.
    allowed: dict[str, tuple[Any, ...]] = {
        "model_weights": (None, ""),
        "tokenizer": (None,),
        "tokenizer_revision": (None,),
        "tokenizer_mode": (None, "auto"),
        "skip_tokenizer_init": (None, False),
        "enable_prompt_embeds": (None, False),
        "hf_config_path": (None,),
        "hf_overrides": (None, {}),
        "trust_remote_code": (None, False),
        "load_format": (None, "auto"),
        "config_format": (None, "auto"),
        "model_impl": (None, "auto"),
        "model_loader_extra_config": (None, {}),
        "rope_scaling": (None,),
        "rope_theta": (None,),
        "attention_backend": (None,),
        "disable_sliding_window": (None, False),
        "disable_cascade_attn": (None, False, True),
    }
    for name, values in allowed.items():
        if getattr(args, name, None) not in values:
            raise ValueError(f"{name} is not replayed by the minimal profile entry")
    attention = getattr(args, "attention_config", None)
    if (
        attention is not None
        and attention != {}
        and (
            not dataclasses.is_dataclass(attention)
            or isinstance(attention, type)
            or _jsonable(attention) != _jsonable(type(attention)())
        )
    ):
        raise ValueError("custom attention_config is not replayed by this entry")
    pp_size = len(topology["stages"]) if topology is not None else 4
    if args.pipeline_parallel_size != pp_size or args.tensor_parallel_size != 1:
        raise ValueError("live profiling requires the configured PP size and TP=1")
    if not args.enforce_eager or args.async_scheduling is not False:
        raise ValueError("live profiling requires eager synchronous execution")
    backend = getattr(args, "distributed_executor_backend", None)
    if transport == _NATIVE_TRANSPORT:
        from vllm.distributed.hetero_pp.native_worker import NATIVE_WORKER

        if topology is None:
            raise ValueError("native HCCL profiling requires a topology")
        stages = topology["stages"]
        if (
            backend not in (None, "mp")
            or args.nnodes != len({stage["node_ip"] for stage in stages})
            or args.node_rank != 0
            or args.master_addr != stages[0]["node_ip"]
            or args.worker_cls not in ("auto", NATIVE_WORKER)
            or args.enable_prefix_caching is not False
        ):
            raise ValueError(
                "native HCCL requires mp, head node rank 0, matching node count "
                "and master address, and prefix cache disabled"
            )
        args.distributed_executor_backend = "mp"
        args.worker_cls = NATIVE_WORKER
        return args

    from vllm.v1.executor.hetero_pp_executor import HeteroPPExecutor

    if backend not in (None, "auto", HeteroPPExecutor):
        raise ValueError(
            "omit --distributed-executor-backend; the profile entry selects its class"
        )
    args.distributed_executor_backend = HeteroPPExecutor
    return args


def _default_llm_factory(engine_args):
    from vllm import LLM

    return LLM.from_engine_args(engine_args)


def _jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, type) or callable(value):
        return (
            getattr(value, "__module__", "")
            + "."
            + getattr(value, "__qualname__", type(value).__name__)
        )
    if dataclasses.is_dataclass(value):
        return {
            f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if isinstance(value, SimpleNamespace):
        return {k: _jsonable(v) for k, v in vars(value).items()}
    return str(value)


def _engine_snapshot(config):
    from vllm.distributed.hetero_pp.profile_memory import serving_config_from_engine

    result = serving_config_from_engine(config)
    result.update(
        num_layers=config.model_config.get_total_num_hidden_layers(),
        pipeline_parallel_size=config.parallel_config.pipeline_parallel_size,
        tensor_parallel_size=config.parallel_config.tensor_parallel_size,
        data_parallel_size=getattr(config.parallel_config, "data_parallel_size", None),
        enforce_eager=config.model_config.enforce_eager,
        disable_cascade_attn=config.model_config.disable_cascade_attn,
        async_scheduling=config.scheduler_config.async_scheduling,
        enable_chunked_prefill=getattr(
            config.scheduler_config, "enable_chunked_prefill", None
        ),
        enable_prefix_caching=getattr(
            config.cache_config, "enable_prefix_caching", None
        ),
        num_gpu_blocks_override=getattr(
            config.cache_config, "num_gpu_blocks_override", None
        ),
        kv_cache_memory_bytes=getattr(
            config.cache_config, "kv_cache_memory_bytes", None
        ),
        use_v2_model_runner=getattr(config, "use_v2_model_runner", None),
        seed=getattr(config.model_config, "seed", None),
        served_model_name=getattr(config.model_config, "served_model_name", None),
        additional_config=_jsonable(getattr(config, "additional_config", {})),
    )
    return result


def _snapshot_config(snapshot):
    """Rebuild only the typed fields read by the memory scope validator."""
    return SimpleNamespace(
        model_config=SimpleNamespace(
            **{
                k: snapshot[k]
                for k in ("model", "revision", "dtype", "quantization", "max_model_len")
            },
            get_total_num_hidden_layers=lambda: snapshot["num_layers"],
        ),
        cache_config=SimpleNamespace(
            cache_dtype=snapshot["kv_cache_dtype"],
            **{
                k: snapshot[k]
                for k in (
                    "block_size",
                    "gpu_memory_utilization",
                    "num_gpu_blocks_override",
                    "kv_cache_memory_bytes",
                )
            },
        ),
        scheduler_config=SimpleNamespace(
            **{k: snapshot[k] for k in ("max_num_seqs", "max_num_batched_tokens")}
        ),
        parallel_config=SimpleNamespace(
            **{
                k: snapshot[k]
                for k in ("pipeline_parallel_size", "tensor_parallel_size")
            }
        ),
    )


def _source_hashes():
    paths = list((_ROOT / "vllm/distributed/hetero_pp").glob("*.py"))
    paths += [p for p in (_ROOT / "vllm/distributed").glob("pp_*.py")]
    paths += [
        _ROOT / rel
        for rel in (
            "vllm/distributed/device_communicators/cpu_staging.py",
            "vllm/v1/executor/hetero_pp_executor.py",
            "vllm/entrypoints/cli/pp_profile.py",
        )
    ]
    return {str(p.relative_to(_ROOT)): _sha(p) for p in sorted(set(paths))}


def _validate_native_worker_config(rank, observation, scope):
    if not isinstance(observation, dict):
        raise ValueError(f"rank {rank} lacks serving_config_observation")
    # The checkpoint identity is verified separately; paths may differ by node.
    groups = {
        "model": (
            "revision",
            "dtype",
            "quantization",
            "max_model_len",
            "enforce_eager",
            "disable_cascade_attn",
        ),
        "cache": (
            "kv_cache_dtype",
            "block_size",
            "gpu_memory_utilization",
            "num_gpu_blocks_override",
            "kv_cache_memory_bytes",
            "enable_prefix_caching",
        ),
        "scheduler": (
            "max_num_seqs",
            "max_num_batched_tokens",
            "async_scheduling",
            "enable_chunked_prefill",
        ),
        "parallel": (
            "pipeline_parallel_size",
            "tensor_parallel_size",
            "data_parallel_size",
        ),
    }
    for group, fields in groups.items():
        actual = observation.get(group)
        if not isinstance(actual, dict):
            raise ValueError(f"rank {rank} lacks serving_config_observation.{group}")
        for field in fields:
            name = "cache_dtype" if field == "kv_cache_dtype" else field
            if name not in actual or field not in scope:
                raise ValueError(f"rank {rank} lacks effective {group}.{name}")
            observed, expected = actual[name], scope[field]
            if field == "dtype" and isinstance(observed, str):
                observed = observed.removeprefix("torch.")
            if type(observed) is not type(expected) or observed != expected:
                raise ValueError(
                    f"rank {rank} {group}.{name}: "
                    f"expected {expected!r}, observed {observed!r}"
                )


def _validate_memory_observations(observations, scope, transport):
    pp_size = scope["pipeline_parallel_size"]
    if (
        not isinstance(observations, list)
        or len(observations) != pp_size
        or any(
            not isinstance(row, dict) or type(row.get("pp_rank")) is not int
            for row in observations
        )
        or {r.get("pp_rank") for r in observations} != set(range(pp_size))
    ):
        raise ValueError("memory observation RPC must cover all PP ranks")
    if transport == _NATIVE_TRANSPORT:
        blocks = scope["num_gpu_blocks_override"]
        for row in observations:
            rank = row["pp_rank"]
            if row.get("tp_rank") != 0:
                raise ValueError(f"rank {rank} memory observation requires TP rank 0")
            _validate_native_worker_config(
                rank, row.get("serving_config_observation"), scope
            )
            actual_blocks = row.get("num_gpu_blocks")
            if blocks is not None and (
                type(actual_blocks) is not int or actual_blocks != blocks
            ):
                raise ValueError(
                    f"rank {rank} actual KV block count differs from configured policy"
                )


def _native_checkpoint_sha256(reports) -> str:
    expected = reports[0].get("checkpoint_sha256")
    for rank, report in enumerate(reports):
        observed = report.get("checkpoint_sha256")
        if not isinstance(observed, str) or not re.fullmatch(r"[0-9a-f]{64}", observed):
            raise ValueError(f"rank {rank} lacks a valid HCCL checkpoint SHA-256")
        if observed != expected:
            raise ValueError(f"rank {rank} HCCL checkpoint SHA-256 differs from rank 0")
    return expected


def _validate_startup(reports, topology, config, transport=_TRANSPORT) -> str | None:
    stages = topology["stages"]
    if not isinstance(reports, list) or len(reports) != len(stages):
        raise ValueError("profile manifest requires all actual startup reports")
    model_sha = hashlib.sha256(
        config.model_config.hf_config.to_json_string().encode()
    ).hexdigest()
    end = 0
    sources = _source_hashes()
    native = transport == _NATIVE_TRANSPORT
    scope = _engine_snapshot(config) if native else None
    local_devices: dict[str, set[int]] = {}
    for rank, (stage, report) in enumerate(zip(stages, reports, strict=True)):
        if (
            report.get("rank") != rank
            or report.get("node_ip") != stage["node_ip"]
            or report.get("soc") != stage["soc"]
            or report.get("layers")
            not in ([end, end + stage["layers"]], (end, end + stage["layers"]))
            or (not native and report.get("world_backend") != "gloo")
            or (
                native
                and (
                    report.get("pp_tensor_backend") != "hccl"
                    or report.get("control_backend") != "gloo"
                )
            )
            or report.get("model_config_sha256") != model_sha
        ):
            raise ValueError(
                f"rank {rank} startup does not match profile topology/model/transport"
            )
        if report.get("vnpu_fraction", "1") != stage.get("vnpu_fraction", "1") or (
            list(report.get("hbm_gbps", ())) != stage.get("hbm_gbps", [])
        ):
            raise ValueError(f"rank {rank} vNPU configuration differs from plan")
        fraction = str(Fraction(stage.get("npu_core_fraction", "1")))
        if "gloo_links" in topology:
            from vllm.distributed.hetero_pp.config import adjacent_data_peers

            paths = report.get("gloo_data_links", [])
            observed = [
                (p.get("peer_rank"), p.get("local_ip"), p.get("peer_ip"))
                for p in paths
                if p.get("interface")
            ]
            if observed != list(adjacent_data_peers(topology["gloo_links"], rank)):
                raise ValueError(
                    f"rank {rank} Gloo data links differ from profile plan"
                )
        actual = report.get("npu_core_limit", {}).get("fraction", "1")
        if actual != fraction:
            raise ValueError(
                f"rank {rank} NPU core limit does not match profile topology"
            )
        for name, digest in report.get("sources", {}).items():
            relative = (
                "vllm/distributed/device_communicators/"
                if name == "cpu_staging.py"
                else "vllm/distributed/hetero_pp/"
            ) + name
            if sources.get(relative) != digest:
                raise ValueError(f"rank {rank} source SHA does not match {relative}")
        if not report.get("sources"):
            raise ValueError("startup report lacks actual adapter source hashes")
        if scope is not None:
            _validate_native_worker_config(
                rank, report.get("serving_config_observation"), scope
            )
        devices = local_devices.setdefault(stage["node_ip"], set())
        device_id = report.get("identity", {}).get("device_id")
        if type(device_id) is not int or device_id < 0 or device_id in devices:
            raise ValueError("profile requires distinct actual devices on each node")
        devices.add(device_id)
        end += stage["layers"]
    keys: tuple[str, ...] = (
        "vllm",
        "torch",
        "torch_npu",
        "model_config_sha256",
        "sources",
    )
    if not native:
        keys += ("ray",)
    for key in keys:
        if any(r.get(key) != reports[0].get(key) for r in reports) or not reports[
            0
        ].get(key):
            raise ValueError(f"workers disagree on actual {key}")
    if end != config.model_config.get_total_num_hidden_layers():
        raise ValueError("topology does not cover model layers")
    return _native_checkpoint_sha256(reports) if native else None


def _validate_flush(
    directory,
    receipts,
    session,
    topology,
    *,
    live=False,
    comm_timing=None,
    compute_timing=None,
    transport=_TRANSPORT,
):
    pp_size = len(topology["stages"])
    if not isinstance(receipts, list) or len(receipts) != pp_size:
        raise ValueError("flush must return one receipt per PP rank")
    ordered = sorted(receipts, key=lambda r: r.get("rank", r.get("pp_rank", -1)))
    timing = comm_timing or ordered[0].get("comm_timing", "shared-clock")
    compute_mode = compute_timing or ordered[0].get("compute_timing", "event")
    if compute_mode not in ("event", "host-sync"):
        raise ValueError("unknown compute timing")
    if timing not in ("shared-clock", "ack"):
        raise ValueError("unknown communication timing")
    raw_files, end = {}, 0
    for rank, receipt in enumerate(ordered):
        if receipt.get("compute_timing", "event") != compute_mode:
            raise ValueError("rank receipt compute timing mismatch")
        if receipt.get("comm_timing", "shared-clock") != timing:
            raise ValueError("rank receipt communication timing mismatch")
        name = f"pp_stage_pp{rank}_tp0.jsonl"
        path = directory / name
        remote_path = Path(receipt.get("trace_path", receipt.get("trace_file", "")))
        if (
            receipt.get("rank", receipt.get("pp_rank")) != rank
            or receipt.get("enabled") is not True
            or receipt.get("complete") is not True
            or receipt.get("pending") != 0
            or receipt.get("errors") != []
            or receipt.get("transport") != transport
            or receipt.get("trace_session", receipt.get("session")) != session
            or remote_path.name != name
        ):
            raise ValueError(f"incomplete or mismatched rank {rank} flush receipt")
        if live and remote_path.resolve() != path.resolve():
            raise ValueError("rank trace path must match this profiling run directory")
        if not path.is_file() or _sha(path) != receipt.get("trace_sha256"):
            raise ValueError(f"raw trace SHA changed or missing: {name}")
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        if (
            not rows
            or len(rows) != receipt.get("record_count")
            or sum(bool(r.get("is_warmup")) for r in rows)
            != receipt.get("warmup_records")
            or sum(not r.get("is_warmup", False) for r in rows)
            != receipt.get("measured_records")
            or receipt.get("measured_records", 0) < 1
        ):
            raise ValueError(f"rank {rank} trace count differs from flush")
        stop = end + topology["stages"][rank]["layers"]
        simulated = "hbm_gbps" in topology["stages"][rank]
        for row in rows:
            for key in ("hbm_wait_ms", "hbm_target_ms"):
                if (key in row) != simulated or (
                    simulated
                    and (
                        type(row[key]) not in (int, float)
                        or not math.isfinite(row[key])
                        or row[key] < 0
                    )
                ):
                    raise ValueError(f"rank {rank} invalid HBM timing field {key}")
            if row.get("compute_timing", "event") != compute_mode:
                raise ValueError("rank raw compute timing mismatch")
            if compute_mode == "host-sync":
                from vllm.distributed.pp_layer_cost import _validate_layer_record

                _validate_layer_record(row, pp_size)
            if row.get("comm_timing", "shared-clock") != timing:
                raise ValueError("rank raw communication timing mismatch")
            if (
                row.get("pp_rank") != rank
                or row.get("tp_rank") != 0
                or row.get("pp_size") != pp_size
                or row.get("tp_size") != 1
                or row.get("trace_session") != session
                or row.get("transport") != transport
                or row.get("compute_model") != "layer-measured"
                or row.get("device_id") != rank
                or row.get("profile_device_id", rank) != rank
                or (row.get("start_layer"), row.get("end_layer")) != (end, stop)
            ):
                raise ValueError(f"rank {rank} raw identity/config/transport mismatch")
        raw_files[name] = _sha(path)
        end = stop
    if timing == "ack":
        from vllm.distributed.pp_link_profile import measured_transfer_ms
        from vllm.distributed.pp_partition import load_trace_records

        paired = load_trace_records(directory)
        for rank in range(pp_size - 1):
            for row in paired[rank]:
                measured_transfer_ms(row)
    return ordered, raw_files


def _load_bound_manifest(directory, topology, transport=None):
    path = directory / "profile_manifest.json"
    if not path.is_file():
        raise ValueError(
            "trusted PP profile_manifest.json is required; old traces are not admitted"
        )
    manifest = json.loads(path.read_text())
    expected_transport = manifest.get("transport") if transport is None else transport
    if (
        manifest.get("version") != 1
        or manifest.get("complete") is not True
        or expected_transport not in (_TRANSPORT, _NATIVE_TRANSPORT)
        or manifest.get("transport") != expected_transport
        or (
            (
                expected_transport == _NATIVE_TRANSPORT
                or len(topology["stages"]) in (2, 3)
            )
            and manifest.get("comm_timing") != "ack"
        )
        or manifest.get("topology_sha256") != _digest(topology)
        or manifest.get("hetero_plan") != topology
        or manifest.get("engine_config_sha256")
        != _digest(manifest.get("engine_config"))
        or manifest.get("source_manifest_sha256")
        != _digest(manifest.get("source_hashes"))
    ):
        raise ValueError("profile manifest topology/config/transport binding mismatch")
    for relative, digest in manifest["source_hashes"].items():
        file = (_ROOT / relative).resolve()
        if not file.is_relative_to(_ROOT) or not file.is_file() or _sha(file) != digest:
            raise ValueError(f"profile source SHA changed: {relative}")
    receipts, raw = _validate_flush(
        directory,
        manifest["flush_receipts"],
        manifest["trace_session"],
        topology,
        comm_timing=manifest.get("comm_timing", "shared-clock"),
        compute_timing=manifest.get("compute_timing", "event"),
        transport=expected_transport,
    )
    if raw != manifest.get("raw_files"):
        raise ValueError("raw trace hash manifest changed")
    for name, key in (
        ("memory_observations.json", "memory_observations_sha256"),
        ("pp_memory_profile.json", "memory_profile_sha256"),
        ("memory_evidence.json", "memory_evidence_sha256"),
        ("engine_config.json", "engine_config_full_sha256"),
        ("model_config.json", "model_config_sha256"),
        ("flush_receipts.json", "flush_receipts_sha256"),
        ("engine_args.json", "engine_args_sha256"),
    ):
        if not (directory / name).is_file() or _sha(directory / name) != manifest.get(
            key
        ):
            raise ValueError(f"profile evidence SHA changed: {name}")
    if expected_transport == _NATIVE_TRANSPORT:
        scope = manifest["engine_config"]
        if receipts != json.loads((directory / "flush_receipts.json").read_text()):
            raise ValueError(
                "native manifest flush receipts differ from saved receipts"
            )
        reports = [receipt.get("identity") for receipt in receipts]
        if reports != manifest.get("startup_reports") or not all(
            isinstance(report, dict) for report in reports
        ):
            raise ValueError("native worker startup reports differ from trace receipts")
        _native_checkpoint_sha256(reports)
        for rank, report in enumerate(reports):
            _validate_native_worker_config(
                rank, report.get("serving_config_observation"), scope
            )
        _validate_memory_observations(
            json.loads((directory / "memory_observations.json").read_text()),
            scope,
            expected_transport,
        )
    return manifest


def _collect(*, directory, topology, args, llm_factory, workload, memory, transport):
    from vllm.distributed.hetero_pp.profile_memory import validate_fixed_kv_capacity

    pp_size = len(topology["stages"])
    llm = None
    supplied_memory = memory is not None
    checkpoint_sha256 = None
    requested_limits = {
        key: getattr(args, key, None)
        for key in ("max_num_batched_tokens", "max_num_seqs")
    }
    try:
        llm = llm_factory() if llm_factory else _default_llm_factory(args)
        config = llm.llm_engine.vllm_config
        snapshot = _engine_snapshot(config)
        for key, expected in requested_limits.items():
            if expected is not None and snapshot[key] != expected:
                raise ValueError(
                    f"profile {key}={snapshot[key]} differs from requested {expected}"
                )
        if transport == _NATIVE_TRANSPORT:
            validate_fixed_kv_capacity(config)
        if memory is not None:
            memory.validate_engine_config(config)
        if transport == _NATIVE_TRANSPORT:
            reports = llm.collective_rpc(
                "start_native_pp_profile",
                timeout=120,
                args=(
                    str(directory),
                    os.environ["VLLM_PP_TRACE_SESSION"],
                    os.environ["VLLM_PP_COMPUTE_TIMING"],
                ),
            )
            checkpoint_sha256 = _validate_startup(reports, topology, config, transport)
        client_clock = run_traced_generate(llm, workload, pp_size=pp_size)
        receipts = llm.collective_rpc("flush_pp_profile")
        from vllm.distributed.hetero_pp.trace_export import collect_profile_traces

        collect_profile_traces(llm, directory, receipts, pp_size=pp_size)
        receipts, raw_files = _validate_flush(
            directory,
            receipts,
            os.environ["VLLM_PP_TRACE_SESSION"],
            topology,
            live=True,
            comm_timing=os.environ.get("VLLM_PP_COMM_TIMING", "shared-clock"),
            compute_timing=os.environ["VLLM_PP_COMPUTE_TIMING"],
            transport=transport,
        )
        # Worker provenance crosses the same RPC boundary in both in-process
        # and multiprocess EngineCore mode. The driver need not own Executor.
        reports = [receipt.get("identity") for receipt in receipts]
        if _validate_startup(reports, topology, config, transport) != checkpoint_sha256:
            raise ValueError(
                "HCCL checkpoint SHA-256 changed between startup and flush"
            )
        observations = llm.collective_rpc("get_pp_memory_observation")
        _validate_memory_observations(observations, snapshot, transport)
        if memory is None:
            from vllm.distributed.hetero_pp.profile_memory import (
                build_fixed_block_memory_profile,
            )

            memory = build_fixed_block_memory_profile(observations, config)
        memory.validate_engine_config(config)
        _write(directory / "memory_observations.json", observations)
        _write(directory / "engine_config.json", _jsonable(config))
        _write(directory / "engine_args.json", _jsonable(args))
        (directory / "model_config.json").write_text(
            config.model_config.hf_config.to_json_string()
        )
        _write(directory / "pp_memory_profile.json", memory.to_dict())
        _write(directory / "flush_receipts.json", receipts)
        from vllm.distributed.hetero_pp.profile_memory import (
            memory_envelope_assumptions,
        )

        evidence = {
            "raw_observations": observations,
            "engine_config_scope": snapshot,
            "memory_profile": memory.to_dict(),
            "basis": (
                "explicit_supplied_bounds"
                if supplied_memory
                else "derived_fixed_block_envelope"
            ),
            "assumptions": (
                "User supplied bounds; worker observations are evidence, "
                "not a new safety guarantee."
                if supplied_memory
                else memory_envelope_assumptions()
            ),
        }
        _write(directory / "memory_evidence.json", evidence)
        sources = _source_hashes()
        manifest = dict(
            version=1,
            complete=True,
            transport=transport,
            comm_timing=os.environ.get("VLLM_PP_COMM_TIMING", "shared-clock"),
            compute_timing=os.environ["VLLM_PP_COMPUTE_TIMING"],
            trace_session=os.environ["VLLM_PP_TRACE_SESSION"],
            hetero_plan=topology,
            topology_sha256=_digest(topology),
            engine_config=snapshot,
            engine_config_sha256=_digest(snapshot),
            engine_config_full_sha256=_sha(directory / "engine_config.json"),
            source_hashes=sources,
            source_manifest_sha256=_digest(sources),
            model_config_sha256=reports[0]["model_config_sha256"],
            startup_reports=reports,
            actual_runtimes=[
                {
                    k: r[k]
                    for k in ("rank", "vllm", "torch", "torch_npu", "ray")
                    if k in r
                }
                for r in reports
            ],
            flush_receipts=receipts,
            raw_files=raw_files,
            memory_observations_sha256=_sha(directory / "memory_observations.json"),
            memory_profile_sha256=_sha(directory / "pp_memory_profile.json"),
            memory_evidence_sha256=_sha(directory / "memory_evidence.json"),
            flush_receipts_sha256=_sha(directory / "flush_receipts.json"),
            engine_args_sha256=_sha(directory / "engine_args.json"),
            workload=_jsonable(workload),
            sampling_boundary=(
                "execute_model and sample_tokens are separate measured intervals; "
                "the intervening RPC gap is excluded"
            ),
            throughput_scope=(
                "stage bottleneck candidate only; overlapped pipeline "
                "throughput is not measured by this DP"
            ),
        )
        if workload.ttft_calibration:
            _write(directory / "ttft_calibration_clients.json", client_clock)
            manifest["ttft_calibration_clients_sha256"] = _sha(
                directory / "ttft_calibration_clients.json"
            )
    finally:
        if llm is not None:
            shutdown_llm(llm)
    # A complete manifest is written only after flush, memory and teardown succeed.
    _write(directory / "profile_manifest.json", manifest)
    return manifest, memory


def write_profile_result(plan, dump_dir, output_json=None, *, workload_kind=None):
    path = (
        Path(output_json) if output_json else Path(dump_dir) / "pp_partition_plan.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    content = plan.to_dict()
    if workload_kind is not None:
        content["workload"] = workload_kind
    _write(path, content)
    return path


def write_device_selection(
    fixed,
    stages,
    directory,
    output_json=None,
    *,
    extra_links_ms=None,
    token_return_ms=None,
):
    """Write a planning artifact separately from a launchable fixed-size plan."""
    from vllm.distributed.pp_device_partition import select_profile_devices

    selected, details = select_profile_devices(
        fixed, stages, extra_links_ms=extra_links_ms, token_return_ms=token_return_ms
    )
    path = Path(output_json) if output_json else directory / "device_selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(
        path,
        {
            **selected.to_dict(),
            **details,
            "profile_manifest_sha256": _sha(directory / "profile_manifest.json"),
            "workload": "prefill",
        },
    )
    print(f"全卡对照 {fixed.partitions}，预测 {details['fixed_cost_ms']:.4f} ms")
    print(f"原 rank 顺序 {list(selected.device_order)}，分层 {selected.partitions}")
    print(f"未选 rank {details['unused_profile_ranks']}，选卡结果 {path}")
    if token_return_ms is None:
        print("没有生成 token 的回传计时，未计入该项。")
    if details["output_role_moved"]:
        print("输出层已迁移，耗时按原末卡估算。")
    return selected


def profile_pp_partition(
    *,
    dump_dir=None,
    hetero_plan=None,
    skip_run=False,
    engine_args=None,
    llm_factory: Callable | None = None,
    workload=None,
    num_prompts=16,
    input_len=256,
    output_len=1,
    num_iters=3,
    num_iters_warmup=1,
    seed=0,
    vocab_size=32000,
    objective="latency",
    workload_kind="prefill",
    warmup_steps=0,
    num_layers=None,
    min_pp_size=None,
    max_pp_size=None,
    memory_profile=None,
    allow_unchecked_memory=False,
    output_json=None,
    compute_model="layer-measured",
    fit_trace_dirs: Sequence[str | Path] = (),
    collect_only=False,
    device_selection=False,
    layer_aggregation="microbatch",
    comm_timing=None,
    compute_timing=None,
    pp_transport=None,
    calibration_width=None,
    staggered=False,
    ttft_calibration=False,
):
    """Collect validated traces and plan on all devices or a selected subset."""
    topology = _load_topology(hetero_plan)
    pp_size = len(topology["stages"])
    transports = {"gloo": _TRANSPORT, "hccl": _NATIVE_TRANSPORT}
    if pp_transport is not None and pp_transport not in transports:
        raise ValueError("unknown PP transport")
    transport = transports.get(pp_transport, _TRANSPORT)
    _validate_profile_topology_size(pp_size, pp_transport)
    if pp_size == 2 and (transport == _TRANSPORT) != (
        topology.get("validation_mode") == "gloo_pp2"
    ):
        raise ValueError("PP2 profile transport does not match topology")
    if transport == _NATIVE_TRANSPORT:
        if any("hbm_gbps" in s for s in topology["stages"]):
            raise ValueError("HBM pacing requires Gloo")
        if any("vnpu_fraction" in s for s in topology["stages"]):
            raise ValueError("vNPU profile requires Gloo")
        if any(s["soc"] != "910B" for s in topology["stages"]):
            raise ValueError("native HCCL profiling requires 910B devices")
        if comm_timing == "shared-clock":
            raise ValueError("native HCCL profiling requires ACK timing")
        comm_timing = "ack"
    elif pp_size in (2, 3):
        if comm_timing == "shared-clock":
            raise ValueError("Gloo PP2/PP3 profiling requires ACK timing")
        comm_timing = "ack"
    if comm_timing not in (None, "shared-clock", "ack"):
        raise ValueError("unknown communication timing")
    if compute_timing not in (None, "event", "host-sync"):
        raise ValueError("unknown compute timing")
    if collect_only and skip_run:
        raise ValueError("--collect-only cannot be combined with --skip-run")
    if device_selection and (
        objective != "latency" or workload_kind != "prefill" or collect_only
    ):
        raise ValueError("--device-selection needs a prefill latency planning run")
    if (
        compute_model != "layer-measured"
        or fit_trace_dirs
        or min_pp_size not in (None, pp_size)
        or max_pp_size not in (None, pp_size)
        or warmup_steps != 0
    ):
        raise ValueError(
            "profile backend requires layer-measured, fixed stage order, "
            "no extra fit traces and warmup_steps=0"
        )
    if allow_unchecked_memory:
        raise ValueError("unchecked memory is not a release path for this backend")
    if objective not in ("latency", "throughput"):
        raise ValueError("unknown objective")
    memory = (
        memory_profile
        if isinstance(memory_profile, PPMemoryProfile)
        else PPMemoryProfile.from_file(memory_profile)
        if memory_profile
        else None
    )
    if not skip_run:
        args = _configure_engine(engine_args, transport, topology)
        if memory is None and getattr(args, "num_gpu_blocks_override", None) is None:
            raise ValueError(
                "automatic KV allocation needs an explicit --memory-profile; "
                "otherwise set --num-gpu-blocks-override for the fixed-block envelope"
            )
        previous = {key: os.environ.get(key) for key in _TRACE_ENV}
        try:
            directory = prepare_trace_dir(
                dump_dir, comm_timing or "shared-clock", compute_timing or "event"
            )
            os.environ["VLLM_HETERO_PP_PLAN"] = json.dumps(topology)
            workload = workload or build_profile_workload(
                num_prompts=num_prompts,
                input_len=input_len,
                output_len=output_len,
                seed=seed,
                vocab_size=vocab_size,
                num_iters=num_iters,
                num_iters_warmup=num_iters_warmup,
                calibration_width=calibration_width,
                staggered=staggered,
                ttft_calibration=ttft_calibration,
            )
            if transport == _NATIVE_TRANSPORT:
                if args.max_num_seqs is None or args.max_num_batched_tokens is None:
                    raise ValueError(
                        "native HCCL profiling requires explicit "
                        "--max-num-seqs and --max-num-batched-tokens"
                    )
                measured = workload.iteration_prompts or [workload.prompts]
                batches = [*workload.warmup_batches(), *measured]
                if (workload.max_tokens != 1 and not workload.staggered) or any(
                    len(batch) > args.max_num_seqs
                    or (
                        not (
                            workload.dataset_sha256
                            and workload.ttft_calibration
                            and args.enable_chunked_prefill
                        )
                        and sum(len(p["prompt_token_ids"]) for p in batch)
                        > args.max_num_batched_tokens
                    )
                    for batch in batches
                ):
                    raise ValueError(
                        "native HCCL profiling needs one full prefill batch "
                        "per iteration; use staggered calibration for multiple outputs"
                    )
            manifest, memory = _collect(
                directory=directory,
                topology=topology,
                args=args,
                llm_factory=llm_factory,
                workload=workload,
                memory=memory,
                transport=transport,
            )
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    else:
        if dump_dir is None:
            raise ValueError("--trace-dir is required with --skip-run")
        directory = Path(dump_dir).expanduser().resolve()
        manifest = _load_bound_manifest(
            directory, topology, transport if pp_transport is not None else None
        )
        if compute_timing is not None and compute_timing != manifest.get(
            "compute_timing", "event"
        ):
            raise ValueError("requested compute timing differs from bound profile")
        if comm_timing is not None and comm_timing != manifest.get(
            "comm_timing", "shared-clock"
        ):
            raise ValueError(
                "requested communication timing differs from bound profile"
            )
        memory = memory or PPMemoryProfile.from_file(
            directory / "pp_memory_profile.json"
        )
    if collect_only:
        return None
    memory.validate_engine_config(_snapshot_config(manifest["engine_config"]))
    if num_layers is not None and num_layers != manifest["engine_config"]["num_layers"]:
        raise ValueError("num_layers does not match the bound model")
    from vllm.distributed.pp_partition import plan_from_trace_dir

    plan = plan_from_trace_dir(
        directory,
        expected_pp_size=pp_size,
        objective=objective,
        workload=workload_kind,
        warmup_steps=0,
        num_layers=manifest["engine_config"]["num_layers"],
        min_pp_size=pp_size,
        max_pp_size=pp_size,
        memory_profile=memory,
        compute_model="layer-measured",
        device_selection=False,
        layer_aggregation=layer_aggregation,
    )
    if device_selection:
        return write_device_selection(plan, topology["stages"], directory, output_json)
    write_profile_result(plan, directory, output_json, workload_kind=workload_kind)
    recommendation = copy.deepcopy(topology)
    for stage, count in zip(recommendation["stages"], plan.partitions):
        stage["layers"] = count
    _write(directory / "recommended_hetero_plan.json", recommendation)
    _write(
        directory / "recommendation_receipt.json",
        {
            "compute_timing": manifest.get("compute_timing", "event"),
            "transport": manifest["transport"],
            "profile_manifest_sha256": _sha(directory / "profile_manifest.json"),
            "recommended_hetero_plan_sha256": _sha(
                directory / "recommended_hetero_plan.json"
            ),
            "plan_sha256": _sha(
                Path(output_json)
                if output_json
                else directory / "pp_partition_plan.json"
            ),
            "plan_content_sha256": _digest(plan.to_dict()),
            "objective": objective,
            "workload": workload_kind,
            "trace_off_validation_required": True,
            "measured_performance_improvement": False,
        },
    )
    return plan


def _native_trace_off_args(
    topology, scope, engine_args, checkpoint_sha256
) -> list[str]:
    stages = topology["stages"]
    arguments = ["--transport", "hccl", "--head", stages[0]["node_ip"]]
    if stages[-1]["node_ip"] != stages[0]["node_ip"]:
        arguments += ["--peer", stages[-1]["node_ip"]]
    if len(stages) == 2:
        arguments += ["--pp-size", "2"]
    arguments += [
        "--layers",
        ",".join(str(stage["layers"]) for stage in stages),
        "--npu-core-fractions",
        ",".join(stage.get("npu_core_fraction", "1") for stage in stages),
        "--expected-checkpoint-sha256",
        checkpoint_sha256,
        "--model-runner-v1",
        "--seed",
        str(engine_args["seed"]),
    ]
    if engine_args.get("master_port") is not None:
        arguments += ["--master-port", str(engine_args["master_port"])]
    for key in (
        "max_model_len",
        "max_num_batched_tokens",
        "max_num_seqs",
        "gpu_memory_utilization",
        "block_size",
        "num_gpu_blocks_override",
    ):
        if scope[key] is not None:
            arguments += ["--" + key.replace("_", "-"), str(scope[key])]
    arguments.append("--no-async-scheduling")
    arguments.append(
        "--enable-chunked-prefill"
        if scope["enable_chunked_prefill"]
        else "--no-enable-chunked-prefill"
    )
    return arguments


def format_serve_command(plan: PPPartitionPlan, dump_dir=None) -> str:
    """Generate the dedicated trace-off entrypoint from the bound runtime scope."""
    if plan.device_order:
        return (
            "选卡方案仅供规划，原 rank 编号不等于物理卡号。"
            "请按照 selected_stages 重新部署并实测。"
        )
    if dump_dir is None:
        return (
            "Use the bound profile directory to generate the trace-off "
            "hetero serving command."
        )
    directory = Path(dump_dir).resolve()
    raw = json.loads((directory / "recommended_hetero_plan.json").read_text())
    manifest = _load_bound_manifest(
        directory,
        json.loads((directory / "profile_manifest.json").read_text())["hetero_plan"],
    )
    expected = copy.deepcopy(manifest["hetero_plan"])
    for stage, count in zip(expected["stages"], plan.partitions):
        stage["layers"] = count
    receipt = json.loads((directory / "recommendation_receipt.json").read_text())
    if (
        raw != expected
        or receipt.get("recommended_hetero_plan_sha256")
        != _sha(directory / "recommended_hetero_plan.json")
        or receipt.get("profile_manifest_sha256")
        != _sha(directory / "profile_manifest.json")
        or receipt.get("plan_content_sha256") != _digest(plan.to_dict())
    ):
        raise ValueError(
            "recommended hetero topology/plan SHA does not match DP output"
        )
    scope = manifest["engine_config"]
    if manifest["transport"] == _NATIVE_TRANSPORT:
        launcher_settings = {
            "revision": None,
            "dtype": "float16",
            "quantization": None,
            "kv_cache_dtype": "auto",
            "kv_cache_memory_bytes": None,
            "enforce_eager": True,
            "disable_cascade_attn": False,
            "enable_prefix_caching": False,
            "use_v2_model_runner": False,
        }
        mismatches = [
            key for key, value in launcher_settings.items() if scope[key] != value
        ]
        if type(scope["enable_chunked_prefill"]) is not bool:
            mismatches.append("enable_chunked_prefill")
        if mismatches:
            raise ValueError(
                f"HCCL launcher cannot replay profiled settings: {mismatches}"
            )
        engine_args = json.loads((directory / "engine_args.json").read_text())
        seed = engine_args.get("seed")
        if type(seed) is not int or seed != scope["seed"]:
            raise ValueError("HCCL launcher seed differs from the profiled engine")
        args = _native_trace_off_args(
            raw,
            scope,
            engine_args,
            manifest["startup_reports"][0]["checkpoint_sha256"],
        )
        original_layers = ",".join(
            str(stage["layers"]) for stage in manifest["hetero_plan"]["stages"]
        )
        return (
            "Trace-off HCCL candidate using the profiled capacity:\n"
            f"{shlex.join(args)}\n"
            "Reuse the local model path and device selection on each node. "
            "Use synchronous scheduling with prefix caching disabled. "
            f"For the baseline, change only --layers to {original_layers}. "
            "Validate full token IDs and actual memory after re-serve."
        )
    command = [
        sys.executable,
        "-m",
        "vllm.distributed.hetero_pp.serve",
        "--model",
        scope["model"],
        "--pipeline-parallel-size",
        str(len(raw["stages"])),
        "--tensor-parallel-size",
        "1",
        "--enforce-eager",
        "--no-async-scheduling",
        "--dtype",
        scope["dtype"],
    ]
    if any("vnpu_fraction" in stage for stage in raw["stages"]) or (
        len(raw["stages"]) in (2, 3)
        and any("hbm_gbps" in stage for stage in raw["stages"])
    ):
        command.append("--language-model-only")
    for key in (
        "revision",
        "quantization",
        "kv_cache_dtype",
        "block_size",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "num_gpu_blocks_override",
        "kv_cache_memory_bytes",
        "seed",
    ):
        if scope.get(key) is not None:
            command += ["--" + key.replace("_", "-"), str(scope[key])]
    for key in (
        "enable_prefix_caching",
        "enable_chunked_prefill",
        "disable_cascade_attn",
    ):
        if scope.get(key) is not None:
            command.append("--" + ("" if scope[key] else "no-") + key.replace("_", "-"))
    served = scope.get("served_model_name")
    if served:
        command += ["--served-model-name"]
        command += [served] if isinstance(served, str) else served
    prefix = (
        "env -u VLLM_PP_STAGE_TRACE -u VLLM_PP_TRACE_SESSION -u VLLM_PP_COMPUTE_MODEL "
        "-u VLLM_PP_COMPUTE_TIMING "
    )
    prefix += (
        "VLLM_USE_V2_MODEL_RUNNER=0 VLLM_HETERO_PP_PLAN="
        + shlex.quote(json.dumps(raw))
        + " "
    )
    return (
        "Trace-off candidate; validate full token IDs and actual memory "
        "after re-serve:\n" + prefix + shlex.join(command)
    )


def add_cli_args(parser):
    from vllm.engine.arg_utils import EngineArgs

    parser.add_argument("model_tag", nargs="?")
    parser.add_argument("--hetero-plan", type=str, help="Required PP topology JSON.")
    parser.add_argument("--pp-transport", choices=("gloo", "hccl"))
    parser.add_argument("--trace-dir", type=str)
    parser.add_argument("--output-json", type=str)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument(
        "--device-selection",
        action="store_true",
        help="Select a subset of profiled devices for prefill latency.",
    )
    parser.add_argument("--skip-run", action="store_true")
    parser.add_argument(
        "--compute-timing",
        choices=("event", "host-sync"),
        default=None,
        help="Live default: event. host-sync uses per-boundary device barriers and "
        "CPU elapsed time on every rank. Offline default: infer bound mode.",
    )
    parser.add_argument(
        "--comm-timing",
        choices=("shared-clock", "ack"),
        default=None,
        help=(
            "Live default: shared-clock; use ack across physical hosts. "
            "Offline default: infer bound mode."
        ),
    )
    parser.add_argument("--profile-dataset", type=Path)
    parser.add_argument("--input-len", type=int, default=256)
    parser.add_argument(
        "--ttft-calibration",
        action="store_true",
        help="Measure mixed prompt lengths and adjacent batch widths.",
    )
    parser.add_argument(
        "--staggered-calibration",
        action="store_true",
        help="Measure growing batches and submit new prompts during decode.",
    )
    parser.add_argument("--output-len", type=int, default=1)
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--num-iters", type=int, default=3)
    parser.add_argument("--num-iters-warmup", type=int, default=1)
    parser.add_argument(
        "--calibration-width",
        type=int,
        help=(
            "Regroup the same calibration prompts in rounds up to this width, "
            "including a separate singleton for TTFT tail batches."
        ),
    )
    parser.add_argument("--mixed-shapes", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument(
        "--objective",
        choices=("latency", "throughput"),
        default="latency",
        help=(
            "throughput means a stage-bottleneck candidate, "
            "not measured single-inflight throughput."
        ),
    )
    parser.add_argument(
        "--workload",
        dest="workload_kind",
        choices=("all", "prefill", "decode", "mixed"),
        default="prefill",
        help=(
            "Cost samples used for planning; "
            "defaults to prefill for first-token latency."
        ),
    )
    parser.add_argument(
        "--compute-model", choices=("layer-measured",), default="layer-measured"
    )
    parser.add_argument(
        "--layer-aggregation",
        choices=("microbatch", "phase-balanced"),
        default="microbatch",
    )
    parser.add_argument("--memory-profile", type=str)
    parser = EngineArgs.add_cli_args(parser)
    parser.set_defaults(
        pipeline_parallel_size=4, tensor_parallel_size=1, enable_prefix_caching=False
    )
    return parser


def run_from_cli_args(args):
    validate_profile_args(args)
    if args.model_tag is not None:
        args.model = args.model_tag
    engine_args = None
    if not args.skip_run:
        from vllm.engine.arg_utils import EngineArgs

        engine_args = EngineArgs.from_cli_args(args)
    workload = None
    if getattr(args, "mixed_shapes", False):
        workload = mixed_shape_workload(args)
    elif getattr(args, "profile_dataset", None):
        if args.skip_run or (args.staggered_calibration and not args.ttft_calibration):
            raise ValueError("training rows require live latency or TTFT profiling")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        if not tokenizer.chat_template:
            from transformers import AutoProcessor

            tokenizer.chat_template = AutoProcessor.from_pretrained(
                args.model, local_files_only=True
            ).chat_template
        workload = chat_workload(
            args.profile_dataset,
            tokenizer,
            context=args.max_model_len,
            budget=args.max_num_batched_tokens,
            slots=args.max_num_seqs,
            width=args.calibration_width or 4,
            cap=args.output_len,
            ttft=args.ttft_calibration,
        )
    return profile_pp_partition(
        workload=workload,
        dump_dir=args.trace_dir,
        hetero_plan=args.hetero_plan,
        skip_run=args.skip_run,
        engine_args=engine_args,
        num_prompts=args.num_prompts,
        input_len=args.input_len,
        output_len=args.output_len,
        num_iters=args.num_iters,
        num_iters_warmup=args.num_iters_warmup,
        calibration_width=getattr(args, "calibration_width", None),
        staggered=getattr(args, "staggered_calibration", False),
        ttft_calibration=getattr(args, "ttft_calibration", False),
        seed=getattr(args, "seed", 0) or 0,
        vocab_size=args.vocab_size,
        objective=args.objective,
        workload_kind=args.workload_kind,
        memory_profile=args.memory_profile,
        output_json=args.output_json,
        compute_model=args.compute_model,
        layer_aggregation=args.layer_aggregation,
        collect_only=args.collect_only,
        device_selection=getattr(args, "device_selection", False),
        comm_timing=getattr(args, "comm_timing", None),
        compute_timing=getattr(args, "compute_timing", None),
        pp_transport=getattr(args, "pp_transport", None),
    )


def main(argv=None):
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = add_cli_args(FlexibleArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    plan = run_from_cli_args(args)
    if plan is not None:
        print(format_plan(plan))
        print(format_serve_command(plan, args.trace_dir))


if __name__ == "__main__":
    main()
