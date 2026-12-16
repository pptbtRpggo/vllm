# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local tests for the experiment queue. Neither SSH nor GitHub is required."""

import json
import os
import signal
import subprocess
import sys
import time
from argparse import Namespace

import pytest

from tools import run_experiment_queue as worker


def test_publish_non_ascii_filename_and_keep_directory_guard(tmp_path):
    repo = tmp_path / "reports"
    origin = tmp_path / "origin.git"
    state = tmp_path / "state"
    state.mkdir()
    args = Namespace(report_git_repo=repo, state_dir=state)
    worker.git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    worker.git(tmp_path, "clone", "-q", str(origin), str(repo))
    worker.git(repo, "config", "user.name", "Test Worker")
    worker.git(repo, "config", "user.email", "test@localhost")
    worker.git(repo, "config", "core.quotePath", "true")
    worker.git(repo, "commit", "-qm", "Initial", "--allow-empty")
    worker.git(repo, "push", "-qu", "origin", "HEAD")

    name = "results/实验记录/两卡 96.csv"
    (repo / name).parent.mkdir(parents=True)
    (repo / name).write_text("ttft_ms\n456\n", encoding="utf-8")
    worker.publish_reports(args)
    assert worker.git(origin, "show", f"HEAD:{name}", capture=True) == "ttft_ms\n456\n"

    # A file staged outside results must still block the whole upload.
    before = worker.git(origin, "rev-parse", "HEAD", capture=True)
    (repo / "other.txt").write_text("local only")
    worker.git(repo, "add", "--", "other.txt")
    (repo / name).write_text("changed")
    worker.publish_reports(args)
    assert worker.git(origin, "rev-parse", "HEAD", capture=True) == before


def test_watch_recovers_and_drains_queue(monkeypatch):
    calls = []
    outcomes = iter([ValueError("invalid queue"), 1, 0, None, KeyboardInterrupt()])

    def poll(args):
        calls.append("poll")
        outcome = next(outcomes)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(worker, "poll_once", poll)
    monkeypatch.setattr(worker.time, "sleep", calls.append)
    args = Namespace(state_dir="local", poll_seconds=60)
    with pytest.raises(KeyboardInterrupt):
        worker.watch(args)
    assert calls == ["poll", 60, "poll", "poll", "poll", 60, "poll"]


def test_console_and_raw_log(tmp_path, capsys):
    log = tmp_path / "run.log"
    command = [
        sys.executable,
        "-c",
        "import os,sys; os.write(1, b'out\\n'); os.write(2, b'err\\n'); sys.exit(3)",
    ]
    assert worker.stream_handler(command, tmp_path, log) == 3
    assert log.read_bytes().replace(b"\r\n", b"\n") == b"out\nerr\n"
    assert capsys.readouterr().out == "out\nerr\n"


def wait_for(path, text, process):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        assert process.poll() is None
        if path.exists() and text in path.read_text("utf-8"):
            return
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for {text!r} in {path}")


@pytest.mark.skipif(os.name == "nt", reason="Test handler uses a POSIX shell")
def test_live_worker_and_restart(tmp_path):
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=tmp_path, text=True, timeout=10
        ).strip()

    git("init", "-q", "-b", "queue")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@localhost")
    queue = tmp_path / "experiment_queue.json"
    queue.write_text("[]")
    git("add", queue.name)
    git("commit", "-qm", "Empty queue")
    commit = git("rev-parse", "HEAD")
    handler = tmp_path / "handler"
    handler.write_text(
        '#!/bin/sh\necho "first line"\n'
        'while [ ! -f "$3/release" ]; do sleep 0.1; done\n'
        'echo "last line" >&2\n'
    )
    handler.chmod(0o700)
    reports = tmp_path / "reports"
    reports.mkdir()
    state = tmp_path / "state"
    job = state / "job-live"
    console = tmp_path / "console"
    cmd = [
        sys.executable,
        worker.__file__,
        "--repo",
        str(tmp_path),
        "--remote",
        ".",
        "--state-dir",
        str(state),
        "--handler",
        str(handler),
        "--report-dir",
        str(reports),
        "--code-ref",
        "refs/heads/queue",
        "--queue-branch",
        "queue",
    ]
    with console.open("w") as output:
        proc = subprocess.Popen([*cmd, "--watch", "--poll-seconds", "1"], stdout=output)
        try:
            wait_for(console, "Waiting for jobs", proc)
            queue.write_text(
                json.dumps([{"id": "job-live", "commit": commit, "parameters": {}}])
            )
            git("commit", "-qam", "Enqueue after startup")
            wait_for(console, "first line", proc)
            assert (job / "run.log").read_text() == "first line\n"
            assert "running" in (reports / "job-live.json").read_text()
            assert "already running" in subprocess.check_output(
                cmd, text=True, timeout=5
            )
            (job / "release").touch()
            wait_for(reports / "job-live.json", '"passed"', proc)
            assert (reports / "job-live.log").read_text() == "first line\nlast line\n"
            assert "last line" in console.read_text()
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=5) == 0
        finally:
            if proc.poll() is None:
                if job.is_dir():
                    (job / "release").touch()
                proc.kill()
                proc.wait(timeout=5)
    restarted = subprocess.check_output(cmd, text=True, timeout=10)
    assert "already running" not in restarted
    assert (state / "worker.log").read_text().count("Starting job-live") == 1
