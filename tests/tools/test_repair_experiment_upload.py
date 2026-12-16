# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import sys
from argparse import Namespace

import pytest

from tools import repair_experiment_upload as upload
from tools import run_experiment_queue as worker


@pytest.mark.parametrize(
    "method, headers, expected",
    [
        ("POST", "", "POST-403"),
        ("GET", "x-github-request-id: abc", "GITHUB-GET-403"),
        ("POST", "x-github-request-id: def", "GITHUB-POST-403"),
        ("POST", "X-Squid-Error: ERR_ACCESS_DENIED", "PROXY-403"),
        ("CONNECT", "", "PROXY-403"),
    ],
)
def test_http_failure_does_not_disclose_headers(method, headers, expected):
    trace = (
        "=> Send header: GET /info/refs HTTP/2\n"
        "<= Recv header: HTTP/2 200\n"
        "<= Recv header: x-github-request-id: old\n"
        f"=> Send header: {method} /another HTTP/1.1\n"
        "=> Send header: Authorization: fake-secret\n"
        "<= Recv header: HTTP/1.1 403 Forbidden\n"
        f"<= Recv header: {headers}\n"
        "error: RPC failed; HTTP 403 curl 22\n"
        "send-pack: unexpected disconnect while reading side band packet"
    )
    assert upload.failure_code(trace) == expected


def test_repair_preserves_commits_and_working_tree(tmp_path, monkeypatch):
    git = upload.git
    repo = tmp_path / "results checkout"
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", str(origin), str(repo))
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@localhost")
    git(repo, "commit", "--allow-empty", "-m", "initial")
    git(repo, "push", "-u", "origin", "HEAD")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    config = tmp_path / "vllm-experiment-worker/task-launch.json"
    config.parent.mkdir()
    config.write_text(
        json.dumps({"arguments": ["--report-git-repo", str(repo)]}),
        encoding="utf-8-sig",
    )
    assert upload.results_checkout() == repo
    with pytest.raises(ValueError, match="CHECK-RESULTS-ORIGIN"):
        upload.repair(repo)
    monkeypatch.setattr(upload, "checked_origin", lambda repo: None)
    assert upload.repair(repo).startswith("UP-TO-DATE")
    results = repo / "results"
    results.mkdir()
    (results / "实验数据.bin").write_bytes(os.urandom(1477 * 1024))
    with pytest.raises(ValueError, match="FILES-NOT-COMMITTED"):
        upload.repair(repo)
    git(repo, "add", "--", "results")
    git(repo, "commit", "-m", "Data")
    (results / "job-test.log").write_text("ok")
    git(repo, "add", "--", "results")
    git(repo, "commit", "-m", "Receipt")
    head = git(repo, "rev-parse", "HEAD")
    (repo / "other").write_text("leave this file alone")
    git(repo, "add", "--", "other")
    before = git(repo, "status", "--porcelain")
    assert upload.repair(repo) == "VERIFIED " + head[:12]
    assert git(origin, "rev-parse", "HEAD") == head
    assert git(repo, "status", "--porcelain") == before
    git(repo, "commit", "-m", "Other")
    with pytest.raises(ValueError, match="CHECK-PENDING-PATHS"):
        upload.repair(repo)
    assert git(origin, "rev-parse", "HEAD") == head


def test_receipt_uses_published_parent_only(tmp_path, monkeypatch):
    git = upload.git
    repo = tmp_path / "main"
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", str(origin), str(repo))
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@localhost")
    git(repo, "commit", "--allow-empty", "-m", "initial")
    git(repo, "push", "-u", "origin", "HEAD")
    base = git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(upload, "checked_origin", lambda repo: None)
    (repo / "results").mkdir()
    (repo / "results/experiment.zip").write_text("never upload")
    git(repo, "add", "results")
    git(repo, "commit", "-m", "local result")
    pending = git(repo, "rev-parse", "HEAD")
    state = tmp_path / "worker state"
    job = state / "job-smoke-005"
    job.mkdir(parents=True)
    status = {"id": job.name, "status": "passed", "extra": "not for upload"}
    (job / "status.json").write_text(json.dumps(status))
    assert upload.separate_receipts(repo, state).startswith("VERIFIED-RECEIPTS")
    ref = upload.RECEIPTS
    assert git(repo, "rev-parse", "HEAD") == pending
    assert git(origin, "rev-parse", "main") == base
    assert git(origin, "rev-parse", f"{ref}^") == base
    name = "results/job-smoke-005.json"
    assert git(origin, "ls-tree", "-r", "--name-only", ref) == name
    assert json.loads(git(origin, "show", f"{ref}:{name}")) == {
        "id": job.name,
        "status": "passed",
    }
    assert git(state / ref, "rev-parse", "--abbrev-ref", "@{u}") == f"origin/{ref}"
    args = Namespace(report_git_repo=state / ref, state_dir=state)
    worker.publish_reports(args)
    assert json.loads(git(origin, "show", f"{ref}:{name}")) == status
    # Recovery must work again after the worker has published full results.
    assert upload.separate_receipts(repo, state).startswith("VERIFIED-RECEIPTS")
    marker = state / "receipt-folder.txt"
    assert marker.read_text().strip() == ref
    assert json.loads(git(origin, "show", f"{ref}:{name}")) == status
    published = git(origin, "rev-parse", ref)
    original = state / ref
    (original / "results/local.csv").write_text("pending")
    git(original, "add", "results")
    git(original, "commit", "-m", "unpublished")
    saved = git(original, "rev-parse", "HEAD")
    (original / "results/tiny").write_text("a")
    worker.publish_reports(args)
    assert git(origin, "rev-parse", ref) == published
    assert upload.separate_receipts(repo, state).startswith("VERIFIED-RECEIPTS")
    assert git(origin, "rev-parse", f"{ref}^") == published
    assert git(original, "rev-parse", "HEAD") == saved
    assert (original / "results/tiny").read_text() == "a"
    assert (original / "results/local.csv").read_text() == "pending"
    assert marker.read_text().strip() == ref + "-2"
    fresh = state / marker.read_text().strip()
    args.report_git_repo = fresh
    (fresh / "results/manual.txt").write_text("b")
    new_job = state / "job-smoke-008"
    new_job.mkdir()
    (new_job / "status.json").write_text(
        json.dumps({"id": new_job.name, "status": "passed"})
    )
    (new_job / "run.log").write_text("ok")
    worker.publish_reports(args)
    assert git(origin, "show", f"{ref}:results/job-smoke-008.log") == "ok"
    assert (
        json.loads(git(origin, "show", f"{ref}:results/job-smoke-008.json"))["status"]
        == "passed"
    )
    assert set(git(origin, "ls-tree", "-r", "--name-only", ref).splitlines()) == {
        name,
        "results/worker-check.json",
        "results/job-smoke-008.log",
        "results/job-smoke-008.json",
    }
    assert git(origin, "branch", "--list", ref + "-2") == ""
    assert git(repo, "rev-parse", "HEAD") == pending
    assert git(origin, "rev-parse", "main") == base

    # A rejected test POST must never activate the next checkout.
    def reject_push(repo, *args, **kwargs):
        if args[0] == "push":
            raise RuntimeError("POST-403")
        return git(repo, *args, **kwargs)

    monkeypatch.setattr(upload, "git", reject_push)
    with pytest.raises(RuntimeError, match="POST-403"):
        upload.separate_receipts(repo, state)
    assert marker.read_text().strip() == ref + "-2"


def test_repair_refuses_active_worker(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["repair_experiment_upload.py", "--receipts"])
    state = tmp_path / "vllm-experiment-worker"
    state.mkdir()
    with (state / "worker.lock").open("a+b") as lock:
        worker.lock_worker(lock)
        assert upload.main() == 1
    assert "STOP-IDLE-WORKER-FIRST" in capsys.readouterr().out
