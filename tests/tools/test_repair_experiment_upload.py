# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os

import pytest

from tools import repair_experiment_upload as upload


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
    assert upload.separate_receipts(repo, state).startswith("VERIFIED-RECEIPTS")
