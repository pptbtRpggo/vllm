# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only sidecar alongside an already running api-6 worker."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools import experiment_progress as p

RUN = "vlm-123456abcdef"
JOB = "job-vlm-edge-active"


def initial(state):
    box = state / "outbox"
    box.mkdir()
    data = dict(
        job_id=JOB, phase="started", stage="resume", source=p.api.vlm.SOURCE, run=RUN
    )
    (box / f"{RUN}-started.json").write_text(json.dumps(data))
    return box


def test_standalone_reader(tmp_path):
    client = tmp_path / RUN / "client"
    client.mkdir(parents=True)
    script = Path(p.__file__).with_suffix(".sh").read_text("ascii")
    for name, body in {
        "timeout": 'shift; exec "$@"',
        "docker": """
test "$*" = "logs --tail 150 vlm-123456abcdef-local-53" || exit 22
echo 'Avg generation throughput: 18.4 tokens/s, Running: 8 reqs, Waiting: 0 reqs'
""",
        "stat": "echo 'bytes=1024 mtime=107'",
    }.items():
        file = tmp_path / name
        file.write_text("#!/bin/sh\n" + body + "\n")
        file.chmod(0o755)

    def sample(run):
        result = subprocess.run(
            ["bash", "-s", "--", run],
            cwd=tmp_path,
            text=True,
            timeout=5,
            input=script,
            check=True,
            capture_output=True,
            env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        )
        return p.summarize(result.stdout)

    with pytest.raises(subprocess.CalledProcessError):
        sample("../other")
    assert sample(RUN) == {"group": None}
    warm = client / "local-equal-8-warmup"
    warm.mkdir()
    (warm / "run.log").write_text("Warmup: 32%| 32/100 [00:03]\r")
    assert sample(RUN)["warmup"]["completed"] == 32
    (warm / "run.log").write_text("| Total / Success / Failed | 100 / 100 / 0 |\n")
    evaluate = client / "local-equal-8-eval"
    evaluate.mkdir()
    log = evaluate / "run.log"
    log.write_text("secret prompt\nBenchmarking: 40%| 160/400 [04:05]\r")
    os.utime(warm, (10, 10))
    snap = sample(RUN)
    assert snap["group"] == "local-equal-8"
    assert snap["warmup"]["success"] == 100
    assert snap["eval"]["completed"] == 160 and "success" not in snap["eval"]
    assert snap["service"]["Running"] == 8 and "secret" not in str(snap)
    assert log.read_text().startswith("secret prompt")
    log.write_text("No progress information yet\n")
    assert "completed" not in sample(RUN)["eval"]
    log.write_text("| 400 / 390 / 10 |\n")
    assert sample(RUN)["eval"]["failed"] == 10


def test_watch_in_parallel_does_not_claim_or_rewrite(tmp_path, monkeypatch):
    box = initial(tmp_path)
    job = tmp_path / JOB
    job.mkdir()
    for filename in ("experiment.json", "status.json"):
        (job / filename).write_bytes(b"old worker owns this")
    monkeypatch.setattr(p.api, "configure", lambda *_: pytest.fail("No PAT access"))
    step = 0

    def sample(run):
        assert run == RUN
        return {"group": "local-equal-8", "eval": {"completed": step}}

    def tick(seconds):
        nonlocal step
        assert seconds == 30
        step += 1
        assert step <= 3
        if step == 3:
            (box / f"{RUN}-finished.json").write_text("{}")

    monkeypatch.setattr(p, "sample", sample)
    monkeypatch.setattr(p.time, "sleep", tick)
    monkeypatch.setattr(p.time, "monotonic", lambda: 1000 + 100 * step)
    with (tmp_path / "worker.lock").open("a+b") as lock:
        p.api.worker.lock_worker(lock)
        p.watch(tmp_path)
    assert step == 3
    assert not list(box.glob("*.part"))
    (report,) = box.glob("*-progress-*.log")
    assert json.loads(report.read_bytes())["job_id"] == JOB
    assert all(f.read_bytes() == b"old worker owns this" for f in job.iterdir())
    seen: dict = {}
    list(p.api.manual_files(tmp_path, seen))
    assert report in [item[0] for item in p.api.manual_files(tmp_path, seen)]
    with pytest.raises(p.api.ApiError, match="No active"):
        p.watch(tmp_path)
