# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Controller contracts; the engine double supplies genuine raw trace files."""

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_profile():
    path = ROOT / "vllm/distributed/pp_profile.py"
    if not path.exists():
        return None
    import sys

    spec = importlib.util.spec_from_file_location("control_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_mixed_shape_workload_uses_short_and_chunked_prompts():
    profile = load_profile()
    args = NS(
        pp_transport="gloo", skip_run=False, profile_dataset=None,
        staggered_calibration=False, ttft_calibration=False, enable_chunked_prefill=True,
        long_prefill_token_threshold=512, max_num_batched_tokens=4096, max_num_seqs=42,
        max_model_len=4608, output_len=6, vocab_size=32000, seed=7,
    )
    work = profile.mixed_shape_workload(args)
    assert work == profile.mixed_shape_workload(args)
    assert sum(map(len, work.warmup_batches())) == 32
    assert work.staggered and work.mixed_chunk_size == 512
    shapes = [[len(p["prompt_token_ids"]) for p in r] for r in work.iteration_prompts]
    assert [512] * 8 in shapes
    assert len(shapes) == 34
    assert any(4096 in s and 32 in s for s in shapes)
    assert any(513 in s and 32 in s for s in shapes)
    # After one 512-token chunk, each short request contributes a decode.
    small = [s for s in shapes if 512 < max(s) < 1024]
    assert len(small) == 7
    mixed = [sum(1 if n == 32 else n - 512 for n in s) for s in small]
    assert min(mixed) < 32 and max(mixed) > 384
    assert max(map(len, shapes)) <= args.max_num_seqs
    args.max_num_seqs = 14
    args.long_prefill_token_threshold = 0
    local = profile.mixed_shape_workload(args)
    assert local.mixed_chunk_size == 0
    assert any(
        [len(p["prompt_token_ids"]) for p in group] == [64, 4]
        for group in local.iteration_prompts
    )
    assert max(map(len, local.iteration_prompts)) == 14
    assert any(len(r[0]["prompt_token_ids"]) == 4096 for r in local.iteration_prompts)
    args.max_num_batched_tokens = 2048
    with pytest.raises(ValueError, match="invalid Gloo"):
        profile.mixed_shape_workload(args)


def test_closed_loop_calibration_covers_batch_widths_and_preserves_every_prompt():
    profile = load_profile()
    workload = profile.build_profile_workload(
        num_prompts=4,
        num_iters_warmup=8,
        num_iters=16,
        input_len=64,
        output_len=8,
        calibration_width=16,
        staggered=True,
    )
    warm = workload.warmup_batches()
    measured = workload.iteration_prompts
    assert sum(map(len, warm)) == 32
    assert sum(map(len, measured)) == 64
    assert {1, 2, 4, 8, 16} <= {len(batch) for batch in measured}
    assert max(map(len, measured)) == 16
    assert len({tuple(p["prompt_token_ids"]) for b in warm + measured for p in b}) == 96


def test_staggered_capture_admits_remaining_requests_after_first_token():
    profile = load_profile()

    # A two-token engine records each real call's active requests before advancing.
    class Engine:
        def __init__(self):
            self.active = {}
            self.steps = []

        def add_request(self, request_id, prompt, params):
            self.active[request_id] = 0
            assert prompt["type"] == "token" and params.max_tokens == 2

        def has_unfinished_requests(self):
            return bool(self.active)

        def step(self):
            self.steps.append(tuple(self.active.values()))
            rows = []
            for req, before in list(self.active.items()):
                count = before + 1
                finished = count == 2
                rows.append(
                    NS(
                        request_id=req,
                        finished=finished,
                        outputs=[
                            NS(
                                token_ids=[7] * count,
                                finish_reason="length" if finished else None,
                            )
                        ],
                    )
                )
                if finished:
                    del self.active[req]
                else:
                    self.active[req] = count
            return rows

    engine = Engine()
    run = getattr(profile, "_run_staggered_round", None)
    assert callable(run), "missing staggered capture"
    run(engine, [{"prompt_token_ids": [i]} for i in range(4)], NS(max_tokens=2), 0)
    assert engine.steps == [(0, 0), (1, 1, 0, 0), (1, 1)]


def test_calibration_submits_wide_prefill_before_multiprocess_core_can_step(
    monkeypatch,
):
    profile = load_profile()
    calls = []

    class Engine:
        def __init__(self):
            self.engine_core = NS(call_utility=self.control)
            self.paused = False
            self.pending = []

        def control(self, method, *args):
            calls.append((method, args))
            self.paused = method == "pause_scheduler"

        def add_request(self, key, prompt, params):
            assert self.paused, "independent engine can schedule a partial cohort"
            self.pending.append(key)

        def has_unfinished_requests(self):
            return bool(self.pending)

        def step(self):
            assert not self.paused
            rows = self.pending
            self.pending = []
            return [
                NS(
                    request_id=k,
                    finished=True,
                    outputs=[NS(token_ids=[1, 2], finish_reason="length")],
                )
                for k in rows
            ]

    engine = Engine()
    profile._run_staggered_round(
        engine,
        [{"prompt_token_ids": [i]} for i in range(4)],
        NS(max_tokens=2),
        0,
        full_prefill=True,
    )
    assert calls == [("pause_scheduler", ("keep", False)), ("resume_scheduler", ())]

    def fail(*args):
        raise ValueError("invalid prompt")

    monkeypatch.setattr(engine, "add_request", fail)
    with pytest.raises(ValueError, match="invalid prompt"):
        profile._run_staggered_round(
            engine,
            [{"prompt_token_ids": [1]}] * 4,
            NS(max_tokens=2),
            1,
            full_prefill=True,
        )
    assert not engine.paused


@pytest.mark.parametrize("width", [32, 65, 96])
def test_ttft_collects_mixed_batches_even_when_one_wide_group_fits(width):
    profile = load_profile()
    work = profile.build_profile_workload(
        num_prompts=4,
        num_iters=16,
        num_iters_warmup=8,
        input_len=64,
        output_len=2,
        calibration_width=width,
        staggered=True,
        ttft_calibration=True,
    )
    active: dict[str, int] = {}
    batches = []
    paused = recording = False

    def utility(method, *args):
        nonlocal paused, recording
        if method == "pp_calibration_clock":
            recording = args[0]
            return {}
        if method == "pause_scheduler":
            assert not paused and args == ("keep", False)
            paused = True
        else:
            assert method == "resume_scheduler" and paused
            paused = False

    def add(key, prompt, params):
        if recording and any(active.values()):
            assert paused, "prefill may run separately while decode is in flight"
        active[key] = 0
        return key

    def step():
        assert not paused
        if recording:
            batches.append(set(active.values()))
        result = []
        for key, previous in list(active.items()):
            done = previous == 1
            if done:
                del active[key]
            else:
                active[key] = 1
            out = NS(
                token_ids=[7] * (previous + 1), finish_reason="length" if done else None
            )
            result.append(NS(request_id=key, finished=done, outputs=[out]))
        return result

    engine = NS(
        engine_core=NS(call_utility=utility),
        add_request=add,
        step=step,
        has_unfinished_requests=lambda: bool(active),
    )
    llm = NS(llm_engine=engine, collective_rpc=lambda *a, **kw: [True, True])
    report = profile.run_traced_generate(llm, work, pp_size=2)
    assert len(report["requests"]) == 64
    assert sum(map(len, work.warmup_batches())) == 32
    assert {0} in batches and {1} in batches and {0, 1} in batches


def test_ttft_resumes_scheduler_if_refill_fails():
    profile = load_profile()
    paused = False

    def control(method, *args):
        nonlocal paused
        paused = method == "pause_scheduler"

    def add(key, prompt, params):
        if key == "pp-cal-0-1":
            assert paused
            raise ValueError("refill failed")
        return key

    row = NS(request_id="pp-cal-0-0", finished=False, outputs=[NS(token_ids=[1])])
    engine = NS(
        engine_core=NS(call_utility=control),
        add_request=add,
        step=lambda: [row],
        has_unfinished_requests=lambda: True,
    )
    with pytest.raises(ValueError, match="refill failed"):
        profile._run_staggered_round(
            engine,
            [{"prompt_token_ids": [1]}] * 2,
            NS(max_tokens=2),
            0,
            observations={},
        )
    assert not paused


def test_staggered_profile_reserves_one_wide_prefill_per_phase(monkeypatch):
    profile = load_profile()
    workload = profile.build_profile_workload(
        num_prompts=4,
        num_iters_warmup=8,
        num_iters=16,
        input_len=64,
        output_len=8,
        calibration_width=24,
        staggered=True,
    )
    records = []
    monkeypatch.setattr(
        profile,
        "_run_staggered_round",
        lambda engine, prompts, params, it, *, full_prefill=False: records.append(
            (it, len(prompts), full_prefill)
        ),
    )
    llm = NS(collective_rpc=lambda *a, **kw: [True, True], llm_engine=object())
    profile.run_traced_generate(llm, workload, pp_size=2)
    cut = len(workload.warmup_batches())
    for segment, count in ((records[:cut], 32), (records[cut:], 64)):
        assert sum(w for _, w, _ in segment) == count
        assert [w for _, w, full in segment if full] == [max(w for _, w, _ in segment)]
        assert any(w >= 2 and not full for _, w, full in segment)


def topology():
    return {
        "validation_mode": "910b_only",
        "timeout_s": 30,
        "stages": [
            {"node_ip": "10.0.0.1", "soc": "910B", "layers": 2},
            {"node_ip": "10.0.0.1", "soc": "910B", "layers": 2},
            {"node_ip": "10.0.0.2", "soc": "910B", "layers": 2},
            {"node_ip": "10.0.0.2", "soc": "910B", "layers": 2},
        ],
    }


def engine_args():
    return NS(
        pipeline_parallel_size=4,
        tensor_parallel_size=1,
        enforce_eager=True,
        async_scheduling=False,
        distributed_executor_backend=None,
        num_gpu_blocks_override=None,
        kv_cache_memory_bytes=None,
    )


def config():
    model = NS(
        model="fixture-model",
        revision=None,
        dtype="float16",
        quantization=None,
        max_model_len=128,
        enforce_eager=True,
        disable_cascade_attn=False,
        hf_config=NS(to_json_string=lambda: '{"num_hidden_layers":8}'),
        get_total_num_hidden_layers=lambda: 8,
    )
    return NS(
        model_config=model,
        parallel_config=NS(
            pipeline_parallel_size=4, tensor_parallel_size=1, data_parallel_size=1
        ),
        cache_config=NS(
            cache_dtype="auto",
            block_size=16,
            gpu_memory_utilization=0.9,
            enable_prefix_caching=False,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
        ),
        scheduler_config=NS(
            max_num_seqs=2,
            max_num_batched_tokens=32,
            async_scheduling=False,
            enable_chunked_prefill=True,
        ),
        use_v2_model_runner=False,
    )


def memory_profile(pp_size=4):
    from vllm.distributed.pp_memory import DeviceMemory, PPMemoryProfile

    scope = dict(
        model="fixture-model",
        revision=None,
        dtype="float16",
        quantization=None,
        kv_cache_dtype="auto",
        block_size=16,
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=32,
        gpu_memory_utilization=0.9,
    )
    devices = tuple(
        DeviceMemory(
            rank,
            0,
            1_000_000,
            (1,) * (2 * pp_size),
            (1,) * (2 * pp_size),
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
        )
        for rank in range(pp_size)
    )
    return PPMemoryProfile(2 * pp_size, pp_size, 1, scope, devices)


def add_ack_windows(row, rank):
    for key, src in (("send", rank), ("recv", rank - 1)):
        start, end = row[f"{key}_start_ns"], row[f"{key}_end_ns"]
        if start is None:
            continue
        identity = dict(
            session=row["trace_session"],
            step=row["step"],
            batch_id=row["batch_id"],
            src_rank=src,
            dst_rank=src + 1,
            payload_bytes=8,
        )
        window = dict(
            ready_start_ns=start,
            ready_end_ns=start,
        )
        if key == "send":
            window.update(
                ready_received=True,
                done_received=True,
                start_ns=start,
                end_ns=end + 100,
            )
        else:
            window.update(
                ready_sent=True,
                done_sent=True,
                data_ready_ns=end,
                done_start_ns=end,
                done_end_ns=end + 10,
            )
        row[f"{key}_ack"] = dict(protocol=1, identity=identity, **window)


class FixtureEngine:
    """Only device execution is replaced; controller file/RPC checks stay real."""

    def __init__(
        self,
        *,
        bad_sha=False,
        missing_rank=False,
        bad_device=False,
        expose_executor=True,
        layout=None,
    ):
        layout = layout or topology()
        self.pp_size = len(layout["stages"])
        self.calls = []
        self.bad_sha, self.missing_rank = bad_sha, missing_rank
        self.bad_device = bad_device
        self.closed = False
        self.rows: list[list[dict[str, Any]]] = [[] for _ in range(self.pp_size)]
        self.warmup = False
        cfg = config()
        cfg.parallel_config.pipeline_parallel_size = self.pp_size
        cfg.model_config.get_total_num_hidden_layers = lambda: 2 * self.pp_size
        cfg.model_config.hf_config.to_json_string = lambda: json.dumps(
            {"num_hidden_layers": 2 * self.pp_size}, separators=(",", ":")
        )
        model_sha = hashlib.sha256(
            cfg.model_config.hf_config.to_json_string().encode()
        ).hexdigest()
        sources = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "vllm/distributed/hetero_pp").glob("*.py")
        }
        sources["cpu_staging.py"] = hashlib.sha256(
            (ROOT / "vllm/distributed/device_communicators/cpu_staging.py").read_bytes()
        ).hexdigest()
        reports = [
            dict(
                rank=r,
                soc=layout["stages"][r]["soc"],
                node_ip=layout["stages"][r]["node_ip"],
                layers=[r * 2, r * 2 + 2],
                identity={"node_id": "node" + str(r // 2), "device_id": r % 2},
                vllm="0.23.0",
                torch="2.10.0",
                torch_npu="2.10.0.post4",
                ray="2.48.0",
                sources=sources,
                model_config_sha256=model_sha,
                world_backend="gloo",
            )
            for r in range(self.pp_size)
        ]
        self.llm_engine = NS(
            vllm_config=cfg,
            model_executor=NS(startup_reports=reports),
            engine_core=NS(shutdown=self.shutdown),
        )
        self.worker_reports = reports
        if not expose_executor:
            del self.llm_engine.model_executor

    def shutdown(self):
        self.closed = True

    def generate(self, prompts, sampling_params, use_tqdm=False):
        self.calls.append(("generate", self.warmup, prompts))
        step = len(self.rows[0])
        last = self.pp_size - 1
        for rank in range(self.pp_size):
            self.rows[rank].append(
                dict(
                    step=step,
                    sequence=step,
                    pp_rank=rank,
                    pp_size=self.pp_size,
                    tp_rank=0,
                    tp_size=1,
                    trace_session=os.environ["VLLM_PP_TRACE_SESSION"],
                    transport="cpu_gloo",
                    device_id=rank % 2 if self.bad_device else rank,
                    is_warmup=self.warmup,
                    clock_domain="fixture-clock",
                    batch_id="batch-" + str(step),
                    start_layer=rank * 2,
                    end_layer=rank * 2 + 2,
                    num_tokens=2,
                    num_reqs=1,
                    batch_shape=[
                        dict(query_tokens=2, context_tokens=0, prompt_tokens=2)
                    ],
                    num_ctx_requests=1,
                    num_ctx_tokens=2,
                    num_generation_requests=0,
                    num_generation_tokens=0,
                    compute_model="layer-measured",
                    layer_compute_ms={str(rank * 2): 1.0, str(rank * 2 + 1): 1.0},
                    compute_ms=3.0,
                    compute_wall_ms=3.0,
                    non_layer_compute_ms=1.0,
                    runner_overhead_ms=0.75
                    if rank == 0
                    else 0.5
                    if rank == last
                    else 1.0,
                    embedding_ms=0.25 if rank == 0 else None,
                    final_norm_ms=0.25 if rank == last else None,
                    lm_head_ms=0.25 if rank == last else None,
                    compute_scale=1.0,
                    comm_scale=1.0,
                    recv_bytes=None if rank == 0 else 8,
                    send_bytes=None if rank == last else 8,
                    send_start_ns=(
                        None if rank == last else step * 1_000_000 + rank * 10_000 + 1
                    ),
                    send_end_ns=(
                        None
                        if rank == last
                        else step * 1_000_000 + rank * 10_000 + 1001
                    ),
                    recv_start_ns=(
                        None
                        if rank == 0
                        else step * 1_000_000 + (rank - 1) * 10_000 + 1
                    ),
                    recv_end_ns=(
                        None
                        if rank == 0
                        else step * 1_000_000 + (rank - 1) * 10_000 + 1001
                    ),
                )
            )
        return []

    def collective_rpc(self, method, args=(), **kwargs):
        self.calls.append(("rpc", method))
        if method == "set_pp_profile_warmup":
            self.warmup = args[0]
            return [None] * self.pp_size
        if method == "get_pp_memory_observation":
            return [
                dict(pp_rank=r, tp_rank=0, observation="fixture")
                for r in range(self.pp_size)
            ]
        if method != "flush_pp_profile":
            raise AssertionError(method)
        receipts = []
        directory = Path(os.environ["VLLM_PP_STAGE_TRACE"])
        for rank, rows in enumerate(self.rows):
            path = directory / f"pp_stage_pp{rank}_tp0.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            receipts.append(
                dict(
                    enabled=True,
                    complete=True,
                    rank=rank,
                    pp_rank=rank,
                    trace_path=str(path),
                    trace_file=str(path),
                    trace_sha256=(
                        "bad"
                        if self.bad_sha
                        else hashlib.sha256(path.read_bytes()).hexdigest()
                    ),
                    record_count=len(rows),
                    rows=len(rows),
                    warmup_records=sum(x["is_warmup"] for x in rows),
                    measured_records=sum(not x["is_warmup"] for x in rows),
                    pending=0,
                    errors=[],
                    session=os.environ["VLLM_PP_TRACE_SESSION"],
                    trace_session=os.environ["VLLM_PP_TRACE_SESSION"],
                    transport="cpu_gloo",
                    clock_domain="fixture-clock",
                    identity=self.worker_reports[rank],
                )
            )
        return receipts[:-1] if self.missing_rank else receipts


class ProfileControllerTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_profile()
        self.assertIsNotNone(self.mod, "v0.23 profiling controller is not implemented")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name) / "trace"

    def collect(self, engine):
        return self.mod.profile_pp_partition(
            dump_dir=self.directory,
            hetero_plan=topology(),
            engine_args=engine_args(),
            llm_factory=lambda: engine,
            memory_profile=memory_profile(),
            collect_only=True,
            num_prompts=1,
            input_len=2,
            output_len=2,
            num_iters=1,
            num_iters_warmup=1,
        )

    def test_host_sync_collects_and_plans_offline_with_one_bound_mode(self):
        class HostEngine(FixtureEngine):
            def generate(self, *args, **kwargs):
                super().generate(*args, **kwargs)
                assert os.environ["VLLM_PP_COMPUTE_TIMING"] == "host-sync"
                for rows in self.rows:
                    rows[-1].update(
                        compute_timing="host-sync",
                        timing_source="synchronized_host_perf_counter",
                        execute_compute_ms=3.0,
                        sample_compute_ms=0.0,
                        execute_device_ms=None,
                        sample_device_ms=None,
                    )

            def collective_rpc(self, method, *args, **kwargs):
                result = super().collective_rpc(method, *args, **kwargs)
                if method == "flush_pp_profile":
                    for receipt in result:
                        receipt["compute_timing"] = "host-sync"
                return result

        engine = HostEngine()
        self.mod.profile_pp_partition(
            dump_dir=self.directory,
            hetero_plan=topology(),
            engine_args=engine_args(),
            llm_factory=lambda: engine,
            memory_profile=memory_profile(),
            collect_only=True,
            num_prompts=1,
            input_len=2,
            num_iters=1,
            num_iters_warmup=1,
            compute_timing="host-sync",
        )
        manifest = json.loads((self.directory / "profile_manifest.json").read_text())
        self.assertEqual(manifest["compute_timing"], "host-sync")
        self.assertTrue(engine.closed)
        plan = self.mod.profile_pp_partition(
            dump_dir=self.directory,
            hetero_plan=topology(),
            skip_run=True,
        )
        self.assertEqual(sum(plan.partitions), 8)
        receipt = json.loads(
            (self.directory / "recommendation_receipt.json").read_text()
        )
        self.assertEqual(receipt["compute_timing"], "host-sync")
        with self.assertRaisesRegex(ValueError, "compute timing differs"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory,
                hetero_plan=topology(),
                skip_run=True,
                compute_timing="event",
            )

    def test_pp3_gloo_profile_keeps_two_ack_hops_and_middle_quota(self):
        layout = {
            "validation_mode": "gloo_pp3",
            "gloo_links": ["192.0.2.1", "192.0.2.2", "198.51.100.1", "198.51.100.2"],
            "stages": [
                {"node_ip": "10.0.0.1", "soc": "310P", "layers": 2},
                {
                    "node_ip": "10.0.0.2",
                    "soc": "910B",
                    "layers": 2,
                    "npu_core_fraction": "1/2",
                },
                {"node_ip": "10.0.0.3", "soc": "910B", "layers": 2},
            ],
        }

        class ThreeHostEngine(FixtureEngine):
            def generate(self, *args, **kwargs):
                super().generate(*args, **kwargs)
                for rank, rows in enumerate(self.rows):
                    row = rows[-1]
                    row.update(
                        compute_timing="host-sync",
                        comm_timing="ack",
                        timing_source="synchronized_host_perf_counter",
                        execute_compute_ms=3.0,
                        sample_compute_ms=0.0,
                        execute_device_ms=None,
                        sample_device_ms=None,
                    )
                    add_ack_windows(row, rank)
                    if rank == 1:
                        row["send_ack"]["end_ns"] += 1000

            def collective_rpc(self, method, *args, **kwargs):
                result = super().collective_rpc(method, *args, **kwargs)
                if method == "flush_pp_profile":
                    for receipt in result:
                        receipt.update(compute_timing="host-sync", comm_timing="ack")
                return result

        engine = ThreeHostEngine(layout=layout)
        a, b_left, b_right, c = layout["gloo_links"]
        paths = [
            [(1, a, b_left, "nic1")],
            [(0, b_left, a, "nic2"), (2, b_right, c, "nic3")],
            [(1, c, b_right, "nic4")],
        ]
        for rank, report in enumerate(engine.worker_reports):
            report["identity"] = {"node_id": str(rank), "device_id": 0}
            report["gloo_data_links"] = [
                dict(peer_rank=peer, local_ip=local_ip, peer_ip=peer_ip, interface=nic)
                for peer, local_ip, peer_ip, nic in paths[rank]
            ]
        engine.worker_reports[1]["npu_core_limit"] = {"fraction": "1/2"}
        args = engine_args()
        args.pipeline_parallel_size = 3
        self.mod.profile_pp_partition(
            dump_dir=self.directory,
            hetero_plan=layout,
            engine_args=args,
            llm_factory=lambda: engine,
            memory_profile=memory_profile(3),
            collect_only=True,
            num_prompts=1,
            input_len=2,
            output_len=1,
            num_iters=1,
            num_iters_warmup=1,
            compute_timing="host-sync",
        )
        plan = self.mod.profile_pp_partition(
            dump_dir=self.directory,
            hetero_plan=layout,
            skip_run=True,
            objective="latency",
            workload_kind="prefill",
        )
        assert len(plan.partitions) == 3 and sum(plan.partitions) == 6
        hops = [stage.t_comm_out_ms for stage in plan.rank_costs]
        self.assertAlmostEqual(hops[0], 0.0011)
        self.assertAlmostEqual(hops[1], 0.0021)
        assert hops[2] is None
        recommendation = json.loads(
            (self.directory / "recommended_hetero_plan.json").read_text()
        )
        assert recommendation["stages"][1]["npu_core_fraction"] == "1/2"
        assert recommendation["gloo_links"] == layout["gloo_links"]
        engine.worker_reports[1]["gloo_data_links"].pop()
        with self.assertRaisesRegex(ValueError, "rank 1 Gloo data links"):
            self.mod._validate_startup(
                engine.worker_reports, layout, engine.llm_engine.vllm_config
            )
        assert "--pipeline-parallel-size 3" in self.mod.format_serve_command(
            plan, self.directory
        )

    def test_requested_host_sync_rejects_workers_that_silently_use_events(self):
        engine = FixtureEngine()
        with self.assertRaisesRegex(ValueError, "compute timing mismatch"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory,
                hetero_plan=topology(),
                engine_args=engine_args(),
                llm_factory=lambda: engine,
                memory_profile=memory_profile(),
                collect_only=True,
                num_prompts=1,
                input_len=2,
                num_iters=1,
                compute_timing="host-sync",
            )
        self.assertTrue(engine.closed)
        self.assertFalse((self.directory / "profile_manifest.json").exists())

    def test_nonempty_trace_directory_is_preserved(self):
        self.directory.mkdir()
        receipt = self.directory / "successful_receipt.json"
        receipt.write_text("original")
        with self.assertRaisesRegex(ValueError, "empty|new"):
            self.mod.prepare_trace_dir(self.directory)
        self.assertEqual(receipt.read_text(), "original")

    def test_missing_plan_is_rejected_before_engine_creation(self):
        calls = []
        with self.assertRaisesRegex(ValueError, "hetero.plan"):
            self.mod.profile_pp_partition(
                engine_args=engine_args(),
                llm_factory=lambda: calls.append(True),
                memory_profile=memory_profile(),
            )
        self.assertFalse(calls)

    def test_unreplayed_custom_model_and_compute_flags_are_rejected(self):
        for key, value in (
            ("hf_overrides", {"num_hidden_layers": 9}),
            ("tokenizer", "/alternate/tokenizer"),
            ("attention_config", {"backend": "CUSTOM"}),
            ("load_format", "dummy"),
        ):
            args = engine_args()
            setattr(args, key, value)
            with self.subTest(flag=key), self.assertRaisesRegex(ValueError, key):
                self.mod._configure_engine(args)

    def test_core_default_cascade_flag_is_admitted(self):
        args = engine_args()
        args.disable_cascade_attn = True
        selected = self.mod._configure_engine(args)
        self.assertTrue(selected.disable_cascade_attn)
        self.assertIsNotNone(selected.distributed_executor_backend)

    def test_generated_command_replays_effective_cascade_bool(self):
        for effective in (True, False):
            with (
                self.subTest(effective=effective),
                tempfile.TemporaryDirectory() as tmp,
            ):
                self.directory = Path(tmp) / "trace"
                engine = FixtureEngine(expose_executor=False)
                engine.llm_engine.vllm_config.model_config.disable_cascade_attn = (
                    effective
                )
                self.collect(engine)
                plan = self.mod.profile_pp_partition(
                    dump_dir=self.directory, hetero_plan=topology(), skip_run=True
                )
                manifest = json.loads(
                    (self.directory / "profile_manifest.json").read_text()
                )
                self.assertIs(
                    manifest["engine_config"]["disable_cascade_attn"], effective
                )
                command = self.mod.format_serve_command(plan, self.directory)
                words = shlex.split(command.splitlines()[-1])
                parser = argparse.ArgumentParser(add_help=False)
                parser.add_argument(
                    "--disable-cascade-attn",
                    action=argparse.BooleanOptionalAction,
                    default=None,
                )
                actual, _ = parser.parse_known_args(words[words.index("-m") + 2 :])
                self.assertIs(actual.disable_cascade_attn, effective)

    def test_workload_uses_disjoint_warmup_and_measured_tokens(self):
        workload = self.mod.build_profile_workload(
            num_prompts=3,
            input_len=4,
            output_len=2,
            num_iters=2,
            num_iters_warmup=1,
            seed=5,
        )
        warm = {tuple(x["prompt_token_ids"]) for x in workload.warmup_prompts}
        measured = [
            tuple(x["prompt_token_ids"])
            for rows in workload.iteration_prompts
            for x in rows
        ]
        self.assertEqual(len(set(measured)), 6)
        self.assertFalse(warm.intersection(measured))

    def test_collection_saves_trusted_flush_memory_and_bound_manifest(self):
        engine = FixtureEngine()
        self.assertIsNone(self.collect(engine))
        manifest = json.loads((self.directory / "profile_manifest.json").read_text())
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["transport"], "cpu_gloo")
        self.assertEqual(len(manifest["flush_receipts"]), 4)
        self.assertTrue(engine.closed)
        memory = json.loads((self.directory / "memory_observations.json").read_text())
        self.assertEqual([r["pp_rank"] for r in memory], [0, 1, 2, 3])
        self.assertEqual(
            [c[1] for c in engine.calls if c[0] == "generate"], [True, False]
        )
        self.assertTrue((self.directory / "pp_memory_profile.json").exists())

    def test_batch_limit_mismatch_is_reported_before_first_request(self):
        for key in ("max_num_batched_tokens", "max_num_seqs"):
            with self.subTest(key=key):
                args = engine_args()
                setattr(args, key, 7)
                engine = FixtureEngine()
                directory = self.directory / key
                with self.assertRaisesRegex(ValueError, f"profile {key}=.*requested 7"):
                    self.mod.profile_pp_partition(
                        dump_dir=directory,
                        hetero_plan=topology(),
                        engine_args=args,
                        llm_factory=lambda engine=engine: engine,
                        memory_profile=memory_profile(),
                        collect_only=True,
                    )
                self.assertTrue(engine.closed)
                self.assertFalse(any(call[0] == "generate" for call in engine.calls))

    def test_only_measured_rounds_contribute_to_edge_shard_costs(self):
        engine = FixtureEngine()
        plan = self.mod.profile_pp_partition(
            dump_dir=self.directory,
            hetero_plan=topology(),
            engine_args=engine_args(),
            llm_factory=lambda: engine,
            memory_profile=memory_profile(),
            workload_kind="prefill",
            num_prompts=4,
            input_len=64,
            output_len=1,
            num_iters=16,
            num_iters_warmup=8,
            seed=7,
        )
        calls = [(call[1], call[2]) for call in engine.calls if call[0] == "generate"]
        self.assertEqual([warmup for warmup, _ in calls], [True] * 8 + [False] * 16)
        self.assertEqual([len(prompts) for _, prompts in calls], [4] * 24)
        tokens = {
            tuple(prompt["prompt_token_ids"])
            for _, prompts in calls
            for prompt in prompts
        }
        self.assertEqual(len(tokens), 96)
        self.assertEqual([rank.n_steps for rank in plan.rank_costs], [16] * 4)

    def test_collection_uses_worker_provenance_with_multiprocess_core(self):
        engine = FixtureEngine(expose_executor=False)
        self.collect(engine)
        manifest = json.loads((self.directory / "profile_manifest.json").read_text())
        self.assertEqual([r["rank"] for r in manifest["startup_reports"]], [0, 1, 2, 3])

    def test_startup_requires_matching_core_limit_for_profile(self):
        plan = topology()
        plan["stages"][2]["npu_core_fraction"] = "0.5"
        reports = FixtureEngine().worker_reports
        with self.assertRaisesRegex(ValueError, "rank 2 NPU core limit"):
            self.mod._validate_startup(reports, plan, config())
        reports[2]["npu_core_limit"] = {"fraction": "1/2"}
        self.mod._validate_startup(reports, plan, config())

    def test_insufficient_fixed_blocks_fail_before_workload(self):
        engine = FixtureEngine()
        args = engine_args()
        cfg = engine.llm_engine.vllm_config
        args.nnodes, args.node_rank, args.master_addr = 2, 0, "10.0.0.1"
        args.worker_cls, args.enable_prefix_caching = "auto", False
        args.max_num_seqs, args.max_num_batched_tokens = 2, 32
        args.num_gpu_blocks_override = cfg.cache_config.num_gpu_blocks_override = 15
        with self.assertRaisesRegex(ValueError, "need at least 16 blocks"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory,
                hetero_plan=topology(),
                engine_args=args,
                pp_transport="hccl",
                llm_factory=lambda: engine,
                collect_only=True,
                num_prompts=1,
                input_len=2,
                num_iters=1,
                num_iters_warmup=1,
            )
        self.assertEqual(engine.calls, [])
        self.assertTrue(engine.closed)

    def test_hccl_profile_collects_ack_and_plans_with_same_core_fractions(self):
        from dataclasses import replace

        from vllm.distributed.hetero_pp.profiling import serving_config_observation

        plan = topology()
        for stage, ratio in zip(plan["stages"][2:], ("1/2", "1/4"), strict=True):
            stage["npu_core_fraction"] = ratio
        checkpoint_sha256 = "a" * 64

        class NativeEngine(FixtureEngine):
            bad_startup_config = False
            bad_memory_config = False
            wrong_block_count = False
            wrong_checkpoint = False

            def serving_scope(self):
                return serving_config_observation(
                    NS(vllm_config=self.llm_engine.vllm_config)
                )

            def generate(self, *args, **kwargs):
                super().generate(*args, **kwargs)
                for rank, rows in enumerate(self.rows):
                    row = rows[-1]
                    row.update(transport="native_hccl", comm_timing="ack")
                    add_ack_windows(row, rank)

            def collective_rpc(self, method, args=(), **kwargs):
                if method == "start_native_pp_profile":
                    self.calls.append(("rpc", method))
                    assert args[0] == os.environ["VLLM_PP_STAGE_TRACE"]
                    assert args[1] == os.environ["VLLM_PP_TRACE_SESSION"]
                    for rank, report in enumerate(self.worker_reports):
                        report.pop("ray")
                        report.update(
                            world_backend="hccl",
                            pp_tensor_backend="hccl",
                            control_backend="gloo",
                            checkpoint_sha256=checkpoint_sha256,
                            serving_config_observation=self.serving_scope(),
                        )
                        if "npu_core_fraction" in plan["stages"][rank]:
                            report["npu_core_limit"] = {
                                "fraction": plan["stages"][rank]["npu_core_fraction"]
                            }
                    if self.bad_startup_config:
                        report = self.worker_reports[2]["serving_config_observation"]
                        report["scheduler"]["async_scheduling"] = True
                    if self.wrong_checkpoint:
                        self.worker_reports[3]["checkpoint_sha256"] = "b" * 64
                    return self.worker_reports
                receipts = super().collective_rpc(method, args, **kwargs)
                if method == "flush_pp_profile":
                    for receipt in receipts:
                        receipt.update(transport="native_hccl", comm_timing="ack")
                if method == "get_pp_memory_observation":
                    cache = self.llm_engine.vllm_config.cache_config
                    for row in receipts:
                        row["serving_config_observation"] = self.serving_scope()
                        row["num_gpu_blocks"] = cache.num_gpu_blocks_override
                    if self.bad_memory_config:
                        row = receipts[3]["serving_config_observation"]
                        row["cache"]["gpu_memory_utilization"] = 0.5
                    if self.wrong_block_count:
                        receipts[1]["num_gpu_blocks"] -= 1
                return receipts

        supplied_profile = memory_profile()
        fixed_profile = replace(
            supplied_profile,
            serving_config=dict(
                supplied_profile.serving_config, max_num_batched_tokens=128
            ),
            cache_policy=dict(
                mode="fixed_blocks",
                num_gpu_blocks=16,
                block_size=16,
                kv_cache_dtype="auto",
            ),
        )

        def collect(engine, directory):
            args = engine_args()
            args.nnodes = len({stage["node_ip"] for stage in plan["stages"]})
            args.node_rank, args.master_addr = 0, "10.0.0.1"
            args.pipeline_parallel_size = len(plan["stages"])
            args.master_port = 29501
            args.worker_cls, args.enable_prefix_caching = "auto", False
            args.max_num_seqs, args.max_num_batched_tokens = 2, 128
            args.num_gpu_blocks_override = 16
            args.seed = 7
            cfg = engine.llm_engine.vllm_config
            cfg.model_config.seed = 7
            cfg.cache_config.num_gpu_blocks_override = 16
            cfg.scheduler_config.enable_chunked_prefill = False
            cfg.scheduler_config.max_num_batched_tokens = 128
            self.mod.profile_pp_partition(
                dump_dir=directory,
                hetero_plan=plan,
                engine_args=args,
                pp_transport="hccl",
                llm_factory=lambda: engine,
                memory_profile=fixed_profile,
                collect_only=True,
                num_prompts=1,
                input_len=2,
                num_iters=1,
                num_iters_warmup=1,
            )

        for name, error in (
            ("bad_startup_config", r"rank 2.*async_scheduling"),
            ("bad_memory_config", r"rank 3.*gpu_memory_utilization"),
            ("wrong_block_count", r"rank 1 actual KV block count"),
            ("wrong_checkpoint", r"rank 3.*checkpoint"),
        ):
            with self.subTest(name=name):
                engine = NativeEngine()
                setattr(engine, name, True)
                directory = self.directory.with_name(name)
                with self.assertRaisesRegex(ValueError, error):
                    collect(engine, directory)
                self.assertFalse((directory / "profile_manifest.json").exists())
                self.assertTrue(engine.closed)
                if name in ("bad_startup_config", "wrong_checkpoint"):
                    self.assertEqual(engine.calls, [("rpc", "start_native_pp_profile")])

        engine = NativeEngine()
        collect(engine, self.directory)
        self.assertEqual(engine.calls[0], ("rpc", "start_native_pp_profile"))
        self.assertTrue(engine.closed)
        with self.assertRaisesRegex(ValueError, "transport binding"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory,
                hetero_plan=plan,
                pp_transport="gloo",
                skip_run=True,
            )
        result = self.mod.profile_pp_partition(
            dump_dir=self.directory,
            hetero_plan=plan,
            pp_transport="hccl",
            skip_run=True,
        )
        command = self.mod.format_serve_command(result, self.directory)
        for argument in (
            "--npu-core-fractions 1,1,1/2,1/4",
            "--head 10.0.0.1 --peer 10.0.0.2",
            "--master-port 29501",
            "--max-model-len 128",
            "--max-num-seqs 2",
            "--max-num-batched-tokens 128",
            "--gpu-memory-utilization 0.9",
            "--block-size 16",
            "--num-gpu-blocks-override 16",
            f"--expected-checkpoint-sha256 {checkpoint_sha256}",
            "--model-runner-v1",
            "--seed 7",
            "--no-async-scheduling",
            "--no-enable-chunked-prefill",
            "change only --layers to 2,2,2,2",
        ):
            self.assertIn(argument, command)
        self.assertNotIn("--profile", command)

        raw_path = self.directory / "memory_observations.json"
        raw = json.loads(raw_path.read_text())
        manifest_path = self.directory / "profile_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["startup_reports"][2]["checkpoint_sha256"] = "broken"
        manifest["flush_receipts"][2]["identity"]["checkpoint_sha256"] = "broken"
        flush_path = self.directory / "flush_receipts.json"
        self.mod._write(flush_path, manifest["flush_receipts"])
        manifest["flush_receipts_sha256"] = self.mod._sha(flush_path)
        self.mod._write(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, r"rank 2.*checkpoint"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory,
                hetero_plan=plan,
                pp_transport="hccl",
                skip_run=True,
            )
        manifest["startup_reports"][2]["checkpoint_sha256"] = checkpoint_sha256
        manifest["flush_receipts"][2]["identity"]["checkpoint_sha256"] = (
            checkpoint_sha256
        )
        self.mod._write(flush_path, manifest["flush_receipts"])
        manifest["flush_receipts_sha256"] = self.mod._sha(flush_path)
        raw[2]["serving_config_observation"]["cache"]["enable_prefix_caching"] = True
        self.mod._write(raw_path, raw)
        manifest["memory_observations_sha256"] = self.mod._sha(raw_path)
        self.mod._write(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, r"rank 2.*enable_prefix_caching"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory,
                hetero_plan=plan,
                pp_transport="hccl",
                skip_run=True,
            )

        fixed_profile = replace(
            fixed_profile,
            num_layers=4,
            pp_size=2,
            devices=tuple(
                replace(d, layer_weights_bytes=(1,) * 4, layer_kv_bytes=(1,) * 4)
                for d in fixed_profile.devices[:2]
            ),
        )
        for peer in ("10.0.0.1", "10.0.0.2"):
            with self.subTest(peer=peer):
                plan = {
                    "validation_mode": "910b_pp2",
                    "stages": [
                        {"node_ip": "10.0.0.1", "soc": "910B", "layers": 2},
                        {
                            "node_ip": peer,
                            "soc": "910B",
                            "layers": 2,
                            "npu_core_fraction": "1/2",
                        },
                    ],
                }
                engine = NativeEngine(layout=plan)
                if peer != "10.0.0.1":
                    engine.worker_reports[1]["identity"]["device_id"] = 0
                directory = self.directory.with_name("pp2-" + peer)
                collect(engine, directory)
                self.assertTrue(engine.closed)
                manifest = json.loads((directory / "profile_manifest.json").read_text())
                self.assertEqual(
                    set(manifest["raw_files"]),
                    {
                        "pp_stage_pp0_tp0.jsonl",
                        "pp_stage_pp1_tp0.jsonl",
                    },
                )
                result = self.mod.profile_pp_partition(
                    dump_dir=directory,
                    hetero_plan=plan,
                    pp_transport="hccl",
                    skip_run=True,
                )
                self.assertEqual(len(result.partitions), 2)
                self.assertEqual(sum(result.partitions), 4)
                self.assertTrue(all(layers > 0 for layers in result.partitions))
                command = self.mod.format_serve_command(result, directory)
                self.assertIn("--pp-size 2", command)
                self.assertIn("--npu-core-fractions 1,1/2", command)
                self.assertEqual("--peer" in command, peer != "10.0.0.1")

    def test_collection_rejects_incomplete_or_corrupt_rank_receipts(self):
        for engine in (
            FixtureEngine(missing_rank=True),
            FixtureEngine(bad_sha=True),
            FixtureEngine(bad_device=True),
        ):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                self.directory = Path(tmp) / "trace"
                with self.assertRaises(ValueError):
                    self.collect(engine)
                self.assertFalse((self.directory / "profile_manifest.json").exists())
                self.assertTrue(engine.closed)

    def test_offline_rejects_unbound_old_trace(self):
        self.directory.mkdir()
        (self.directory / "pp_stage_pp0_tp0.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory,
                hetero_plan=topology(),
                skip_run=True,
                memory_profile=memory_profile(),
            )

    def test_offline_plan_reuses_raw_and_rejects_tampering(self):
        self.collect(FixtureEngine())
        plan = self.mod.profile_pp_partition(
            dump_dir=self.directory, hetero_plan=topology(), skip_run=True
        )
        self.assertEqual(len(plan.partitions), 4)
        self.assertEqual(sum(plan.partitions), 8)
        receipt = json.loads(
            (self.directory / "recommendation_receipt.json").read_text()
        )
        saved_plan = json.loads((self.directory / "pp_partition_plan.json").read_text())
        self.assertEqual(receipt["workload"], "prefill")
        self.assertEqual(saved_plan["workload"], "prefill")
        recommended = json.loads(
            (self.directory / "recommended_hetero_plan.json").read_text()
        )
        self.assertEqual(
            [s["node_ip"] for s in recommended["stages"]],
            [s["node_ip"] for s in topology()["stages"]],
        )
        raw = self.directory / "pp_stage_pp1_tp0.jsonl"
        raw.write_text(raw.read_text() + "{}\n")
        with self.assertRaisesRegex(ValueError, "SHA|hash|changed"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory, hetero_plan=topology(), skip_run=True
            )

    def test_offline_rejects_changed_full_runtime_configuration(self):
        self.collect(FixtureEngine())
        runtime = self.directory / "engine_config.json"
        runtime.write_text('{"cache_config":{"enable_prefix_caching":true}}')
        with self.assertRaisesRegex(ValueError, "SHA|hash|changed"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory, hetero_plan=topology(), skip_run=True
            )

    def test_offline_rejects_changed_checkpoint_configuration(self):
        self.collect(FixtureEngine())
        (self.directory / "model_config.json").write_text('{"num_hidden_layers":9}')
        with self.assertRaisesRegex(ValueError, "SHA|hash|changed"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory, hetero_plan=topology(), skip_run=True
            )

    def test_offline_rejects_changed_original_engine_arguments(self):
        self.collect(FixtureEngine())
        (self.directory / "engine_args.json").write_text('{"hf_overrides":{"x":1}}')
        with self.assertRaisesRegex(ValueError, "SHA|hash|changed"):
            self.mod.profile_pp_partition(
                dump_dir=self.directory, hetero_plan=topology(), skip_run=True
            )

    def test_generated_command_rejects_changed_node_placement(self):
        self.collect(FixtureEngine())
        plan = self.mod.profile_pp_partition(
            dump_dir=self.directory, hetero_plan=topology(), skip_run=True
        )
        path = self.directory / "recommended_hetero_plan.json"
        changed = json.loads(path.read_text())
        changed["stages"][2]["node_ip"] = "10.0.0.9"
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "recommend|topology|SHA"):
            self.mod.format_serve_command(plan, self.directory)

    def test_explicit_fixed_block_bounds_are_labelled_supplied(self):
        from dataclasses import replace

        engine = FixtureEngine()
        engine.llm_engine.vllm_config.cache_config.num_gpu_blocks_override = 64
        args = engine_args()
        args.num_gpu_blocks_override = 64
        memory = replace(
            memory_profile(),
            cache_policy=dict(
                mode="fixed_blocks",
                num_gpu_blocks=64,
                block_size=16,
                kv_cache_dtype="auto",
            ),
        )
        self.mod.profile_pp_partition(
            dump_dir=self.directory,
            hetero_plan=topology(),
            engine_args=args,
            llm_factory=lambda: engine,
            memory_profile=memory,
            collect_only=True,
            num_prompts=1,
            input_len=2,
            output_len=2,
            num_iters=1,
            num_iters_warmup=0,
        )
        evidence = json.loads((self.directory / "memory_evidence.json").read_text())
        self.assertEqual(evidence["basis"], "explicit_supplied_bounds")


if __name__ == "__main__":
    unittest.main()
