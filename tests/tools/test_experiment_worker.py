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


def test_git_is_unattended_private_and_handles_transient_faults(
    tmp_path, monkeypatch, caplog
):
    calls = []
    errors = iter([b"Could not resolve proxy: example", b"", b"HTTP 403 token=secret"])
    monkeypatch.setenv("HTTPS_PROXY", "local-proxy")
    monkeypatch.setattr(worker.time, "sleep", lambda seconds: None)

    def fake_run(command, **kwargs):
        calls.append(command)
        env = kwargs["env"]
        assert env["GCM_AUTODETECT_TIMEOUT"] == "0"
        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert env["GCM_INTERACTIVE"] == "never"
        assert env["HTTPS_PROXY"] == "local-proxy"
        assert kwargs["stdin"] == subprocess.DEVNULL
        error = next(errors)
        return subprocess.CompletedProcess(command, 128 if error else 0, b"", error)

    monkeypatch.setattr(worker.subprocess, "run", fake_run)
    worker.git(tmp_path, "fetch", "origin")
    assert len(calls) == 2
    with pytest.raises(OSError, match="403") as exc:
        worker.git(tmp_path, "push", "origin")
    assert len(calls) == 3
    assert "secret" not in caplog.text + str(exc.value)


def test_unavailable_code_is_not_claimed(tmp_path, monkeypatch):
    args = Namespace(
        repo=tmp_path,
        state_dir=tmp_path,
        report_git_repo=None,
        report_dir=None,
        remote="origin",
        queue_branch="queue",
        code_ref="refs/heads/code",
    )
    job = {"id": "job-new", "commit": "a" * 40, "parameters": {}}
    monkeypatch.setattr(worker, "read_jobs", lambda *_: [job])

    def offline(*args, **kwargs):
        raise OSError("NETWORK-ERROR")

    monkeypatch.setattr(worker, "git", offline)
    with pytest.raises(OSError, match="NETWORK-ERROR"):
        worker.poll_once(args)
    assert not (tmp_path / job["id"]).exists()


def test_restart_keeps_finished_jobs_and_flags_uncertain_ones(tmp_path):
    for name, status in (("job-end", "passed"), ("job-old", "running")):
        folder = tmp_path / name
        folder.mkdir()
        worker.write_json(folder / "status.json", {"id": name, "status": status})
    bad = tmp_path / "job-bad"
    bad.mkdir()
    (bad / "status.json").write_text("{")
    before = (tmp_path / "job-end/status.json").read_bytes()
    worker.recover_interrupted(tmp_path)
    assert (tmp_path / "job-end/status.json").read_bytes() == before
    assert (bad / "status.json").read_text() == "{"
    old = json.loads((tmp_path / "job-old/status.json").read_text())
    assert old["status"] == "interrupted"
    reports = tmp_path / "reports"
    reports.mkdir()
    worker.sync_reports(tmp_path, reports)
    assert (reports / "job-end.json").exists()
    assert (reports / "job-old.json").exists()
    assert not (reports / "job-bad.json").exists()


def test_private_receipts_recover_without_rerunning_job(tmp_path, monkeypatch):
    # Separate local remotes. Simulate a working queue and a disconnected
    # results server, then reverse the outage. No external network access.
    repo = tmp_path / "worker"
    state = tmp_path / "state"
    receipt = state / "worker-receipts"
    origin = tmp_path / "receipts.git"
    state.mkdir()
    ref = "worker-receipts"
    git = worker.git
    git(tmp_path, "init", "--bare", "-b", ref, str(origin))
    git(tmp_path, "clone", str(origin), str(receipt))
    git(tmp_path, "init", "-b", "queue", str(repo))
    for folder in (repo, receipt):
        git(folder, "config", "user.name", "Test")
        git(folder, "config", "user.email", "test@localhost")
        git(folder, "commit", "--allow-empty", "-qm", "initial")
    git(receipt, "push", "-u", "origin", "HEAD")
    initial = git(repo, "rev-parse", "HEAD", capture=True).strip()
    job = {"id": "job-test", "commit": initial, "parameters": {"action": "smoke"}}
    worker.write_json(repo / "experiment_queue.json", [job])
    git(repo, "add", "experiment_queue.json")
    git(repo, "commit", "-qm", "queue job")
    sentinel = repo / ".git/FETCH_HEAD"
    sentinel.write_text("manual fetch")
    args = Namespace(
        repo=repo,
        state_dir=state,
        remote=".",
        queue_branch="queue",
        code_ref="refs/heads/queue",
        report_git_repo=receipt,
        handler=tmp_path / "script",
        poll_seconds=60,
    )
    calls = []

    def handler(command, source, log_path):
        calls.append(command)
        log_path.write_text("completed")
        return 0

    monkeypatch.setattr(worker, "stream_handler", handler)
    unavailable = tmp_path / "offline.git"
    origin.rename(unavailable)
    assert worker.poll_once(args) == 0
    assert args.report_failures == 1
    status = json.loads((state / "job-test/status.json").read_text())
    assert status["status"] == "passed"
    assert sentinel.read_text() == "manual fetch"
    assert worker.poll_once(args) is None
    assert args.report_failures == 1
    unavailable.rename(origin)
    args.next_report_attempt = 0
    args.remote = "absent"
    with pytest.raises(OSError, match="git fetch"):
        worker.poll_once(args)
    assert args.report_failures == 0
    assert git(origin, "show", "HEAD:results/job-test.log", capture=True) == "completed"
    data = json.loads(git(origin, "show", "HEAD:results/job-test.json", capture=True))
    assert data["status"] == "passed"
    assert data["worker_version"] == worker.WORKER_VERSION
    online = json.loads(
        git(origin, "show", "HEAD:results/worker-online.json", capture=True)
    )
    assert online == args.online
    before = git(origin, "rev-parse", "HEAD", capture=True)
    args.remote = "."
    assert worker.poll_once(args) is None
    assert git(origin, "rev-parse", "HEAD", capture=True) == before
    assert len(calls) == 1


def test_persistent_poll_failures_back_off_then_reset(monkeypatch):
    waits = []
    failures = iter([True] * 5 + [False, True, None])

    def poll(args):
        failure = next(failures)
        if failure is None:
            raise KeyboardInterrupt
        if failure:
            raise OSError("git fetch: HTTP-403")
        return None

    monkeypatch.setattr(worker, "poll_once", poll)
    monkeypatch.setattr(worker.time, "sleep", waits.append)
    with pytest.raises(KeyboardInterrupt):
        worker.watch(Namespace(state_dir="local", poll_seconds=60))
    assert waits == [60, 120, 240, 300, 300, 60, 60]


@pytest.mark.parametrize(
    "text, reason",
    [
        (b"CONNECT tunnel failed, response 403", "PROXY-403"),
        (b"The requested URL returned error: 403", "HTTP-403"),
        (b"RPC failed; HTTP 403 curl 22", "HTTP-403"),
        (b"Proxy Authentication Required", "PROXY-407"),
        (b"curl 28 Connection timed out", "NETWORK-ERROR"),
        (b"Could not resolve proxy: foo", "PROXY-DNS"),
        (b"fatal: Authentication failed", "AUTH-FAILED"),
    ],
)
def test_failure_reason(text, reason):
    assert worker.git_failure(text) == reason
