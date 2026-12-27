# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise offline speed statistics through the actual single-file wrapper."""

import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "examples/online_serving/hetero_pp/profile_edgeshard.sh"
)


def test_headless_peer_receives_resolved_limits_before_starting(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    interpreter = tmp_path / "resolve"
    interpreter.write_text('#!/bin/sh\necho "PP_BATCH_LIMITS 2048 256 1024"\n')
    interpreter.chmod(0o700)
    result = subprocess.run(
        ["bash", str(SCRIPT), "--native-profile-peer", "echo", "peer", "--headless"],
        env={
            **os.environ,
            "MODEL": str(tmp_path),
            "PLAN": str(plan),
            "TRACE_ROOT": str(tmp_path / "unused"),
            "PY": str(interpreter),
            "PROFILE_TRANSPORT": "hccl",
            "PROFILE_MASTER_ADDR": "192.0.2.10",
            "PROFILE_MASTER_PORT": "29501",
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert result.stdout.splitlines()[-1].split() == [
        "peer",
        "--headless",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "256",
        "--num-gpu-blocks-override",
        "1024",
    ]
    assert not (tmp_path / "unused").exists()


def write_trace(directory, *, defect=None, compute_timing="event", pp_size=4):
    directory.mkdir()
    rows: list[list[dict]] = [[] for _ in range(pp_size)]
    transport = "native_hccl" if pp_size == 2 else "cpu_gloo"
    # Prefill speeds 8 / 2 Gbps; ignore warmup, decode and mixed steps.
    for step, (payload, duration, ctx, gen) in enumerate(
        [
            (1_000_000, 100_000, 4, 0),
            (1_000_000, 1_000_000, 4, 0),
            (500_000, 2_000_000, 0, 4),
            (500_000, 1_000_000, 2, 2),
            (500_000, 2_000_000, 4, 0),
        ]
    ):
        for rank in range(pp_size):
            compute = 10_000 if step == 0 else 10 * step * (rank + 1)
            sample = 2 if rank == pp_size - 1 else 0
            row = dict(
                pp_rank=rank,
                pp_size=pp_size,
                tp_rank=0,
                tp_size=1,
                trace_session="test-session",
                step=step,
                batch_id=f"b{step}",
                is_warmup=step == 0,
                comm_timing="ack",
                transport=transport,
                num_ctx_tokens=ctx,
                num_generation_tokens=gen,
                compute_wall_ms=compute,
                execute_device_ms=compute - sample,
                sample_device_ms=sample,
                # These host/legacy values must not replace device intervals.
                execute_host_ms=123456,
                compute_ms=999999,
            )
            if rank < pp_size - 1:
                start = 100_000_000
                row.update(
                    send_bytes=payload,
                    send_start_ns=start,
                    send_end_ns=start + duration // 2,
                    send_ack=dict(
                        protocol=1,
                        ready_received=True,
                        done_received=True,
                        ready_start_ns=start - 2,
                        ready_end_ns=start - 1,
                        start_ns=start,
                        end_ns=start + duration,
                        identity=dict(
                            session="test-session",
                            step=step,
                            batch_id=f"b{step}",
                            src_rank=rank,
                            dst_rank=rank + 1,
                            payload_bytes=payload,
                        ),
                    ),
                )
            if rank:
                # Deliberately different clock domain from sender's timestamps.
                row.update(
                    recv_bytes=payload,
                    recv_start_ns=1000,
                    recv_end_ns=2000,
                    recv_ack=dict(
                        protocol=1,
                        ready_sent=True,
                        done_sent=True,
                        ready_start_ns=100,
                        ready_end_ns=200,
                        data_ready_ns=2000,
                        done_start_ns=2100,
                        done_end_ns=2200,
                        identity=dict(
                            session="test-session",
                            step=step,
                            batch_id=f"b{step}",
                            src_rank=rank - 1,
                            dst_rank=rank,
                            payload_bytes=payload,
                        ),
                    ),
                )
            if compute_timing == "host-sync":
                row.update(
                    compute_timing="host-sync",
                    timing_source="synchronized_host_perf_counter",
                    execute_compute_ms=compute - sample,
                    sample_compute_ms=sample,
                    execute_device_ms=None,
                    sample_device_ms=None,
                )
            rows[rank].append(row)
    if defect == "missing_peer":
        rows[2].pop()
    elif defect == "bad_ack":
        rows[2][-1]["recv_ack"]["done_sent"] = False
    elif defect == "duplicate":
        rows[1].append(rows[1][-1])
    elif defect == "warmup_mismatch":
        rows[1][0]["is_warmup"] = False
    elif defect == "phase_mismatch":
        rows[1][1]["num_ctx_tokens"] = 0
    elif defect == "missing_compute":
        rows[3][1].pop("compute_wall_ms")
    elif defect == "nonfinite_compute":
        rows[2][1]["compute_wall_ms"] = float("nan")
    elif defect == "negative_compute":
        rows[0][1]["compute_wall_ms"] = -1
    elif defect == "compute_conservation":
        rows[3][1]["sample_device_ms"] += 3
    elif defect == "mixed_compute_timing":
        rows[3][1]["compute_timing"] = "event"
    raw = {}
    for rank, records in enumerate(rows):
        name = f"pp_stage_pp{rank}_tp0.jsonl"
        content = "".join(json.dumps(row) + "\n" for row in records).encode()
        (directory / name).write_bytes(content)
        raw[name] = hashlib.sha256(content).hexdigest()
    manifest = dict(
        version=1,
        complete=True,
        transport=transport,
        engine_config={"pipeline_parallel_size": pp_size},
        comm_timing="ack",
        trace_session="test-session",
        raw_files=raw,
        compute_timing=compute_timing,
    )
    (directory / "profile_manifest.json").write_text(json.dumps(manifest))
    if defect == "hash":
        with (directory / "pp_stage_pp0_tp0.jsonl").open("a") as stream:
            stream.write("\n")


def run_summary(directory):
    return subprocess.run(
        ["bash", str(SCRIPT), "--stats-only", str(directory)],
        env={**os.environ, "PY": sys.executable},
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_pp2_summary_reports_two_compute_stages_and_one_link(tmp_path):
    directory = tmp_path / "pp2-trace"
    write_trace(directory, pp_size=2)
    result = run_summary(directory)
    assert result.returncode == 0, result.stderr
    with (directory / "stage_and_link_timing_summary.csv").open() as stream:
        assert [row["item"] for row in csv.DictReader(stream)] == [
            "stage0",
            "stage1",
            "stage0->1",
        ]
    with (directory / "communication_speed_summary.csv").open() as stream:
        assert [row["link"] for row in csv.DictReader(stream)] == ["stage0->1"]


def test_host_sync_summary_uses_host_costs_without_claiming_device_events(tmp_path):
    directory = tmp_path / "host-trace"
    write_trace(directory, compute_timing="host-sync")
    result = run_summary(directory)
    assert result.returncode == 0, result.stderr
    assert "host-sync" in result.stdout
    assert "compute=execute+sample 的设备事件区间和" not in result.stdout
    rows = list(csv.DictReader((directory / "stage_compute_samples.csv").open()))
    assert rows and all(r["compute_timing"] == "host-sync" for r in rows)
    assert all(float(r["execute_compute_ms"]) >= 0 for r in rows)


def test_summary_rejects_mixed_host_and_event_compute_costs(tmp_path):
    directory = tmp_path / "mixed-trace"
    write_trace(directory, compute_timing="host-sync", defect="mixed_compute_timing")
    result = run_summary(directory)
    assert result.returncode != 0
    assert not (directory / "stage_compute_samples.csv").exists()


def test_readonly_timing_check_finds_invalid_fields_without_model_or_manifest(tmp_path):
    path = tmp_path / "pp_stage_pp3_tp0.jsonl"
    row = dict(
        pp_rank=3,
        step=10,
        num_ctx_tokens=64,
        num_generation_tokens=0,
        layer_compute_ms={"36": -0.001},
        compute_wall_ms=100.0,
        non_layer_compute_ms=10.0,
        runner_overhead_ms=10.0,
        embedding_ms=None,
        lm_head_ms=None,
        final_norm_ms=0.0,
    )
    original = (json.dumps(row) + "\n").encode()
    path.write_bytes(original)
    result = subprocess.run(
        ["bash", str(SCRIPT), "--check-timing", str(tmp_path)],
        env={**os.environ, "PY": sys.executable},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1, result.stderr
    assert "pp_rank=3 step=10 field=layer_compute_ms[36] value=-0.001" in result.stdout
    assert "field=lm_head_ms" not in result.stdout
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_readonly_timing_check_accepts_nullable_head_and_excludes_other_phases(
    tmp_path,
):
    row = dict(
        pp_rank=0,
        step=1,
        num_ctx_tokens=4,
        num_generation_tokens=0,
        layer_compute_ms={"0": 1.0},
        compute_wall_ms=2.0,
        non_layer_compute_ms=1.0,
        runner_overhead_ms=1.0,
        lm_head_ms=None,
    )
    rows = [
        row,
        dict(row, is_warmup=True, runner_overhead_ms=-999),
        dict(row, num_ctx_tokens=0, num_generation_tokens=1, runner_overhead_ms=-999),
    ]
    path = tmp_path / "pp_stage_pp0_tp0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = subprocess.run(
        ["bash", str(SCRIPT), "--check-timing", str(tmp_path)],
        env={**os.environ, "PY": sys.executable},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "checked_prefill_rows=1 invalid_fields=0" in result.stdout


def test_prefill_speed_summary_excludes_other_phases_and_distinguishes_means(tmp_path):
    directory = tmp_path / "trace with spaces"
    write_trace(directory)
    result = run_summary(directory)
    assert result.returncode == 0, result.stderr
    with (directory / "communication_speed_summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert {r["phase"] for r in rows} == {"prefill"}
    for row in rows:
        assert int(row["samples"]) == 2
        assert float(row["mean_gbps"]) == pytest.approx(5)
        assert float(row["aggregate_gbps"]) == pytest.approx(4)
        for key, expected in {
            "p10_gbps": 2.6,
            "p50_gbps": 5,
            "p90_gbps": 7.4,
            "p95_gbps": 7.7,
            "p99_gbps": 7.94,
        }.items():
            assert float(row[key]) == pytest.approx(expected)
    with (directory / "communication_speed_samples.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == 6
    assert {row["phase"] for row in samples} == {"prefill"}
    assert "stage1->2" in result.stdout


@pytest.mark.parametrize(
    "defect",
    [
        "missing_peer",
        "bad_ack",
        "duplicate",
        "hash",
        "warmup_mismatch",
        "phase_mismatch",
    ],
)
def test_speed_summary_refuses_invalid_evidence(tmp_path, defect):
    directory = tmp_path / "trace"
    write_trace(directory, defect=defect)
    result = run_summary(directory)
    assert result.returncode != 0
    assert not (directory / "communication_speed_summary.csv").exists()


def test_speed_summary_requires_complete_manifest(tmp_path):
    directory = tmp_path / "trace"
    write_trace(directory)
    path = directory / "profile_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["complete"] = False
    path.write_text(json.dumps(manifest))
    assert run_summary(directory).returncode != 0


def test_timing_table_uses_device_compute_and_sender_ack_windows(tmp_path):
    directory = tmp_path / "trace"
    write_trace(directory)
    result = run_summary(directory)
    assert result.returncode == 0, result.stderr
    with (directory / "stage_and_link_timing_summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7  # Four stages + three links, prefill only.
    assert {r["phase"] for r in rows} == {"prefill"}
    lookup = {(r["item"], r["phase"]): r for r in rows}
    for rank in range(4):
        row = lookup[(f"stage{rank}", "prefill")]
        assert row["kind"] == "compute"
        assert int(row["samples"]) == 2
        assert float(row["mean_ms"]) == pytest.approx(25 * (rank + 1))
        assert float(row["p90_ms"]) == pytest.approx(37 * (rank + 1))
    for rank in range(3):
        row = lookup[(f"stage{rank}->{rank + 1}", "prefill")]
        assert row["kind"] == "handoff"
        assert float(row["mean_ms"]) == 1.5
        assert float(row["p50_ms"]) == 1.5
        assert float(row["p90_ms"]) == pytest.approx(1.9)
        assert float(row["p95_ms"]) == pytest.approx(1.95)
        assert float(row["p99_ms"]) == pytest.approx(1.99)
    with (directory / "stage_compute_samples.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 8
    for label in ("stage0", "stage1", "stage2", "stage3", "计算与交接耗时"):
        assert label in result.stdout


@pytest.mark.parametrize(
    "defect",
    [
        "missing_compute",
        "nonfinite_compute",
        "negative_compute",
        "compute_conservation",
    ],
)
def test_timing_table_rejects_missing_or_invalid_device_intervals(tmp_path, defect):
    directory = tmp_path / "trace"
    write_trace(directory, defect=defect)
    result = run_summary(directory)
    assert result.returncode != 0
    assert not (directory / "stage_and_link_timing_summary.csv").exists()


@pytest.mark.parametrize("collect_exit", [0, 42])
@pytest.mark.parametrize("pp_size, nnodes", [(4, 2), (3, 3), (2, 1), (2, 2)])
@pytest.mark.parametrize("ttft", [False, True, "closed", "selection"])
def test_profile_automatically_summarizes_only_after_success(
    tmp_path, collect_exit, pp_size, nnodes, ttft
):
    fixture = tmp_path / "fixture"
    write_trace(fixture, pp_size=pp_size)
    model = tmp_path / "model"
    model.mkdir()
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    calls = tmp_path / "calls"
    interpreter = tmp_path / "fake-python"
    # Replace only the model CLI; run the actual inline statistics unchanged.
    interpreter.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'if [[ "$1" == */profile_batching.py ]]; then '
        'echo "PP_BATCH_LIMITS 1024 8 64"; exit; fi\n'
        f'if [[ "$1" == - ]]; then exec {shlex.quote(sys.executable)} "$@"; fi\n'
        'printf "%s\\n" "$*" >> "$CALL_LOG"\n'
        'if [[ " $* " == *" --collect-only "* ]]; then\n'
        f"  if [[ {collect_exit} != 0 ]]; then exit {collect_exit}; fi\n"
        '  while [[ "$1" != --trace-dir ]]; do shift; done\n'
        '  cp "$FIXTURE"/* "$2/"\n'
        "fi\n"
    )
    interpreter.chmod(0o700)
    result = subprocess.run(
        ["bash", str(SCRIPT)],
        env={
            **os.environ,
            "PY": str(interpreter),
            "MODEL": str(model),
            "PLAN": str(plan),
            "RAY_ADDRESS": "141.147.135.53:16379",
            "PROFILE_TRANSPORT": "hccl" if pp_size == 2 else "gloo",
            "PROFILE_PP_SIZE": str(pp_size),
            "PROFILE_NNODES": str(nnodes),
            "PROFILE_MASTER_ADDR": "141.147.135.53",
            "PROFILE_MASTER_PORT": "29501",
            "TRACE_ROOT": str(tmp_path / "shared"),
            "CALL_LOG": str(calls),
            "FIXTURE": str(fixture),
            "PROFILE_GPU_MEMORY_UTILIZATION": "0.7",
            "PROFILE_MAX_NUM_SEQS": "8",
            "PROFILE_TTFT_CONCURRENCY": "48" if ttft is True else "",
            "PROFILE_CLOSED_LOOP": "12:150" if ttft == "closed" else "",
            "PROFILE_DEVICE_SELECTION": "1" if ttft == "selection" else "0",
            "PROFILE_OUTPUT_TOKENS": "8" if ttft == "closed" else "",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == collect_exit, result.stderr
    captured = calls.read_text().splitlines()
    if ttft is True:
        assert "--calibration-width 8" in captured[0]
        assert "--staggered-calibration --ttft-calibration" in captured[0]
    if ttft == "closed":
        assert "--staggered-calibration" in captured[0]
        assert "--calibration-width 8" in captured[0]
        if not collect_exit:
            assert (
                "12:150 --closed-loop --prompt-tokens 64 --output-tokens 8"
                in captured[-1]
            )
    assert "--comm-timing ack" in captured[0]
    assert "--gpu-memory-utilization 0.7" in captured[0]
    assert "--max-num-seqs 8" in captured[0]
    assert "--max-num-batched-tokens 1024" in captured[0]
    assert f"--output-len {8 if ttft == 'closed' else 1} " in captured[0]
    assert "--num-prompts 4 " in captured[0]
    assert "--num-iters-warmup 8 " in captured[0]
    assert "--num-iters 16 " in captured[0]
    if pp_size == 2:
        assert f"--nnodes {nnodes} --node-rank 0" in captured[0]
        assert "--pp-transport hccl --pipeline-parallel-size 2" in captured[0]
    summaries = list((tmp_path / "shared").glob("*/communication_speed_summary.csv"))
    if collect_exit:
        assert len(captured) == 1 and not summaries
    else:
        assert len(captured) == 2 and len(summaries) == 1
        if ttft == "closed":
            assert "examples.online_serving.hetero_pp.replan_ttft" in captured[1]
        elif ttft == "selection":
            assert "--device-selection" not in captured[0]
            assert "--skip-run" in captured[1] and "--device-selection" in captured[1]
            assert captured[1].endswith("/device_selection.json")
        elif ttft:
            assert "examples.online_serving.hetero_pp.profile_ttft" in captured[1]
            assert "--requests 150 --concurrency 48 --objective p90" in captured[1]
            assert captured[1].endswith("/ttft_plan.json")
        else:
            assert "--skip-run" in captured[1]
            assert "--objective latency --workload prefill" in captured[1]
            assert "--device-selection" not in captured[1]
            assert captured[1].endswith("/latency_plan.json")
            assert f"--pipeline-parallel-size {pp_size}" in captured[1]
        assert "stage0->1" in result.stdout
        assert ("stage1->2" in result.stdout) == (pp_size >= 3)
        assert ("stage2->3" in result.stdout) == (pp_size == 4)


def test_vnpu_pp2_gloo_summary_separates_wait_from_compute(tmp_path):
    directory = tmp_path / "vnpu"
    write_trace(directory, pp_size=2)
    path = directory / "profile_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["transport"] = "cpu_gloo"
    for name in manifest["raw_files"]:
        trace = directory / name
        rows = [
            dict(json.loads(line), transport="cpu_gloo", hbm_wait_ms=2.5)
            for line in trace.read_text().splitlines()
        ]
        trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["raw_files"][name] = hashlib.sha256(trace.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    result = run_summary(directory)
    assert result.returncode == 0, result.stderr
    assert "HBM" in result.stdout
    with (directory / "stage_compute_samples.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        raw = float(row["execute_compute_ms"]) + float(row["sample_compute_ms"])
        assert float(row["hbm_wait_ms"]) == 2.5
        assert float(row["elapsed_ms"]) == pytest.approx(raw + 2.5)
