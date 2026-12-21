# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the Windows worker's protocol without credentials or a network."""

import binascii
import hashlib
import json
from concurrent.futures import Future
from http.client import HTTPMessage
from io import BytesIO
from typing import Any
from urllib.error import HTTPError, URLError

import pytest

from tools import experiment_api as w
from tools import experiment_github as g
from tools.restore_experiment_files import restore

JOB = {"id": "job-smoke-010", "parameters": {"action": "smoke"}, "commit": "a" * 40}


def response(data):
    return {
        "size": len(data),
        "sha": g.blob_id(data),
        "encoding": "base64",
        "content": binascii.b2a_base64(data).decode(),
        "type": "file",
    }


class Repo(g.GitHub):
    def __init__(self):
        self.repo = "test/vllm-experiment-results"
        self.jobs = [JOB]
        self.edge_jobs = []
        self.resume_jobs = []
        self.continue_jobs = []
        self.blobs = {}
        self.tree_map = {}
        self.beats = []
        self.writes = 0
        self.drop = False
        self.private = True
        self.preflights = 0

    def contents(self, branch, path, etag=""):
        if branch == g.QUEUE:
            if path == w.TASKS:
                raise g.ApiError("missing", 404)
            if path == "edgeshard_continue_queue.json":
                if not self.continue_jobs:
                    raise g.ApiError("missing", 404)
                return (
                    None if etag else response(g.encode(self.continue_jobs))
                ), "continue"
            if path == "edgeshard_resume_queue.json":
                if not self.resume_jobs:
                    raise g.ApiError("missing", 404)
                return (
                    None if etag else response(g.encode(self.resume_jobs))
                ), "resume"
            if path == "edgeshard_queue.json":
                if not self.edge_jobs:
                    raise g.ApiError("missing", 404)
                return (None if etag else response(g.encode(self.edge_jobs))), "edge"
            assert path == "experiment_queue.json"
            return (None if etag else response(g.encode(self.jobs))), "tag"
        assert branch == g.RESULTS
        if path not in self.tree_map:
            raise g.ApiError("missing", 404)
        return response(self.blobs[self.tree_map[path]]), ""

    def heartbeat(self, payload):
        self.beats.append(payload)

    def call(self, path, method="GET", body=None, etag=""):
        if path == "repos/" + self.repo:
            return {"private": self.private, "full_name": self.repo}, ""
        if path.startswith(f"repos/{g.CODE}/compare/"):
            self.preflights += 1
            return {"status": "ahead", "behind_by": 0}, ""
        assert path.startswith(f"repos/{g.CODE}/contents/")
        return response(b"script"), ""

    def head(self):
        return f"rev-{self.writes}"

    def tree(self, commit):
        assert commit == self.head()
        return "base", dict(self.tree_map)

    def data(self, path, method="GET", body=None):
        if method == "GET":
            assert path.startswith("git/blobs/")
            return response(self.blobs[path.split("/")[-1]])
        if path == "git/blobs":
            raw = binascii.a2b_base64(body["content"])
            self.blobs[g.blob_id(raw)] = raw
            return {"sha": g.blob_id(raw)}
        if path == "git/trees":
            assert body["base_tree"] == "base"
            self.pending = {i["path"]: i["sha"] for i in body["tree"]}
            return {"sha": "tree"}
        if path == "git/commits":
            assert body["parents"] == [self.head()]
            return {"sha": f"rev-{self.writes + 1}"}
        assert method == "PATCH" and path == "git/refs/heads/worker-receipts"
        assert body["force"] is False
        self.tree_map.update(self.pending)
        self.writes += 1
        if self.drop:
            raise g.ApiError("Connection lost")
        return {}


@pytest.fixture
def state(tmp_path):
    for name in ("outbox", "verified-files"):
        (tmp_path / name).mkdir()
    return tmp_path


def test_manual_upload_retries_lost_reply_without_another_commit(state):
    api = Repo()
    raw = bytes(range(256)) * 7000 + b"\r\n\x00"
    (state / "outbox" / "实验 记录.bin").write_bytes(raw)
    (state / "outbox" / "unfinished.part").touch()
    (state / "outbox" / "directory").mkdir()
    (state / "sensitive").touch()
    seen: dict = {}
    assert not list(w.manual_files(state, seen))
    (item,) = w.manual_files(state, seen)
    api.drop = True
    with pytest.raises(g.ApiError, match="lost"):
        w.send_manual(api, *item)
    assert not item[1].exists()
    api.drop = False
    assert w.send_manual(api, *item) == ("实验 记录.bin", "rev-1")
    assert api.writes == 1 and not list(w.manual_files(state, {}))
    digest = hashlib.sha256(raw).hexdigest()
    name = f"data/{digest}/实验 记录.bin"
    manifest = f"manifests/{item[1].stem}-{digest}.json"
    entry = json.loads(api.blobs[api.tree_map[manifest]])["files"][name]
    assert entry["size"] == len(raw) and entry["sha256"] == digest
    assert b"".join(api.blobs[api.tree_map[k]] for k in entry["parts"]) == raw
    assert json.loads(item[1].read_text())["sha256"] == digest
    item[0].write_bytes(b"replacement")
    with pytest.raises(g.ApiError, match="changed"):
        w.send_manual(api, *item)


def test_split_restore_and_detect_damage(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "PART_SIZE", 4)
    api = Repo()
    log = tmp_path / "source"
    raw = b"\0\xfeabc\r\ndef\0"
    log.write_bytes(raw)
    empty = tmp_path / "empty"
    empty.touch()
    manifest = "results/job-x.manifest.json"
    files = {"results/job-x.log": log, "results/job-x.empty": empty}
    _, data = g.publish(api, files, manifest)
    assert len(data["files"]["results/job-x.log"]["parts"]) == 3
    for name, sha in api.tree_map.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(api.blobs[sha])
    dest = tmp_path / "verified"
    restore(tmp_path / manifest, dest)
    assert (dest / "job-x.log").read_bytes() == raw
    assert (dest / "job-x.empty").read_bytes() == b""
    with pytest.raises(FileExistsError):
        restore(tmp_path / manifest, dest)
    (tmp_path / "results/job-x.log.parts/00000000").write_bytes(b"evil")
    with pytest.raises(ValueError, match="Verification"):
        restore(tmp_path / manifest, tmp_path / "damaged")
    assert not list((tmp_path / "damaged").iterdir())


def test_no_overwrite_and_no_publication_to_public_repo(tmp_path):
    api = Repo()
    f = tmp_path / "f"
    f.write_bytes(b"one")
    files = {"results/job-a.log": f}
    dest = "results/job-a.manifest.json"
    api.private = False
    with pytest.raises(g.ApiError, match="private"):
        g.publish(api, files, dest)
    assert not api.blobs
    api.private = True
    with pytest.raises(g.ApiError, match="changed"):
        g.publish(api, files, dest, {"results/job-a.log": "other"})
    assert not api.tree_map
    g.publish(api, files, dest)
    f.write_bytes(b"two")
    with pytest.raises(g.ApiError, match="different"):
        g.publish(api, files, dest)
    assert api.writes == 1


def test_corrupted_readback_never_marks_verified(state):
    api = Repo()
    job = state / JOB["id"]
    job.mkdir()
    (job / "status.json").write_text("{}")
    (job / "run.log").write_bytes(b"original")
    api.drop = True
    with pytest.raises(g.ApiError):
        w.send_job(api, job)
    api.drop = False
    api.blobs[g.blob_id(b"original")] = b"tampered"
    with pytest.raises(g.ApiError, match="SHA-256"):
        w.send_job(api, job)
    assert not (job / "verified.json").exists()


@pytest.mark.parametrize(
    "params",
    [
        {"action": "shell"},
        {"action": "inventory", "include_55": "yes"},
        {"action": "smoke", "file": "../private"},
        {"action": "smoke", "command": "echo"},
    ],
)
def test_refuse_uninstalled_commands(params):
    api = Repo()
    api.jobs = [dict(JOB, parameters=params)]
    with pytest.raises(g.ApiError, match="Invalid job"):
        w.load_queue(api)


class Immediate:
    def submit(self, fn, *args):
        result: Future[Any] = Future()
        try:
            result.set_result(fn(*args))
        except Exception as error:
            result.set_exception(error)
        return result


def test_worker_lifecycle_restart_and_dedup(state, monkeypatch):
    api = Repo()
    now = 1000
    monkeypatch.setattr(w.time, "monotonic", lambda: now)
    monitor = w.Monitor(api, state, Immediate())
    for _ in range(5):
        monitor.tick()
        now += 16
    assert api.beats[0]["state"] == "running"
    assert api.beats[1]["state"] == "uploading"
    assert api.beats[-1]["last_task"]["status"] == "passed"
    assert api.beats[-1]["state"] == "idle"
    assert api.beats[-1]["last_verified"]["commit"] == "rev-1"
    assert not list(w.pending_jobs(state))
    assert w.load_queue(api, "tag") == (None, "tag")
    w.Monitor(api, state, Immediate()).tick()
    clean = state / "fresh"
    clean.mkdir()
    w.Monitor(api, clean, Immediate()).poll()
    assert api.preflights == 1 and api.writes == 1


def test_interruption_records_failure_without_execution(state):
    api = Repo()
    folder = state / JOB["id"]
    folder.mkdir()
    w.worker.write_json(
        folder / "status.json", dict(JOB, worker_version=w.VERSION, status="running")
    )
    w.worker.recover_interrupted(state)
    m = w.Monitor(api, state, Immediate())
    m.tick()
    assert api.preflights == 0 and api.writes == 1
    assert m.last["status"] == "interrupted"


def test_conflict_does_not_starve_other_files(state, monkeypatch):
    api = Repo()
    api.jobs = []
    now = 1000
    monkeypatch.setattr(w.time, "monotonic", lambda: now)
    for name in ("job-a", "job-b"):
        folder = state / name
        folder.mkdir()
        w.worker.write_json(
            folder / "status.json",
            {"id": name, "status": "passed", "worker_version": w.VERSION},
        )
    api.tree_map["results/job-a.json"] = "existing"
    m = w.Monitor(api, state, Immediate())
    for _ in range(3):
        m.tick()
        now += 16
    assert (state / "job-b" / "verified.json").exists()
    assert not (state / "job-a" / "verified.json").exists()


def test_status_uses_previous_sha(monkeypatch):
    api = g.GitHub("dummy")
    api.repo = "test/repo"
    monkeypatch.setattr(api, "check_private", lambda: None)
    monkeypatch.setattr(api, "contents", lambda *args: ({"sha": "old"}, ""))
    requests = []
    monkeypatch.setattr(api, "data", lambda *args: requests.append(args))
    api.heartbeat({"state": "idle"})
    [(path, method, body)] = requests
    assert path == "contents/worker.json" and method == "PUT"
    assert body["sha"] == "old" and body["branch"] == "worker-status"
    assert json.loads(binascii.a2b_base64(body["content"])) == {"state": "idle"}


def github_headers():
    headers = HTTPMessage()
    headers["X-GitHub-Request-Id"] = "id"
    return headers


@pytest.mark.parametrize(
    "error,reason",
    [
        (
            HTTPError("private", 403, "private", github_headers(), BytesIO()),
            "GITHUB-403",
        ),
        (URLError(TimeoutError("private")), "TIMEOUT"),
        (URLError("Tunnel connection failed: 403 private"), "PROXY-CONNECT-403"),
    ],
)
def test_error_redaction(monkeypatch, error, reason):
    class Opener:
        def open(self, req, timeout):
            assert req.get_header("If-none-match") == "test"
            raise error

    monkeypatch.setattr(g.request, "build_opener", lambda *args: Opener())
    with pytest.raises(g.ApiError) as exc:
        g.GitHub("private", "http://localhost:8080").call("user", etag="test")
    assert str(exc.value) == f"GET {reason}"
    if reason == "GITHUB-403":
        assert exc.value.retry >= 60


def test_queue_outage_does_not_stop_heartbeat_or_upload(state, monkeypatch):
    api = Repo()
    now = 2000
    monkeypatch.setattr(w.time, "monotonic", lambda: now)
    folder = state / "job-prior"
    folder.mkdir()
    w.worker.write_json(
        folder / "status.json",
        {"id": folder.name, "status": "failed", "worker_version": w.VERSION},
    )
    (folder / "run.log").write_bytes(b"full log\x00not cut\r\n")
    (folder / "ttft_ms.json").write_bytes(b'{"p99":123}')
    original = api.contents

    def down(*args):
        raise g.ApiError("GET GITHUB-403", 403, 90)

    monkeypatch.setattr(api, "contents", down)
    m = w.Monitor(api, state, Immediate())
    m.tick()
    assert api.beats[-1]["errors"]["queue"] == "GET GITHUB-403"
    assert m.due["queue"] == 2090
    assert api.writes == 1 and (folder / "verified.json").exists()
    assert (
        api.blobs[api.tree_map["results/job-prior.log"]]
        == (folder / "run.log").read_bytes()
    )
    assert "results/job-prior.ttft_ms.json" in api.tree_map
    monkeypatch.setattr(api, "contents", original)
    now += 60
    m.tick()
    assert not api.preflights
    now += 30
    m.tick()
    assert api.preflights == 1 and not api.beats[-1]["errors"]


def test_304_and_conditional_request(monkeypatch):
    class Unchanged:
        def open(self, req, timeout):
            assert req.get_header("If-none-match") == '"tag"'
            raise HTTPError("url", 304, "not modified", HTTPMessage(), BytesIO())

    monkeypatch.setattr(g.request, "build_opener", lambda *args: Unchanged())
    assert g.GitHub("dummy").call("user", etag='"tag"') == (None, '"tag"')


def test_proxy_with_credentials_not_saved():
    with pytest.raises(g.ApiError):
        g.GitHub("dummy", "http://user:secret@example.com:8080")


def test_setup_and_restart_use_protected_token(state, monkeypatch):
    api = Repo()
    token = "example-secret"
    monkeypatch.setattr(w.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(w.getpass, "getpass", lambda _: token)
    monkeypatch.setattr(w, "GitHub", lambda key, proxy: api if key == token else None)
    monkeypatch.setattr(w, "protect", lambda value, decrypt=False: value[::-1])
    monkeypatch.setattr(api, "connect", lambda: None)
    w.configure(state, True, "http://localhost:8080")
    assert api.beats[0]["state"] == "installing"
    assert token not in (state / "api-settings.json").read_text()
    monkeypatch.setattr(
        w.getpass, "getpass", lambda _: pytest.fail("prompt on restart")
    )
    assert w.configure(state, False, "") == api


def edge_repo(stage="check"):
    api = Repo()
    api.jobs = []
    api.edge_jobs = [
        {
            "id": "job-vlm-test",
            "commit": w.vlm.SOURCE,
            "parameters": {
                "action": "vlm_edgeshard",
                "topology": "both",
                "stage": stage,
            },
        }
    ]
    return api


@pytest.mark.parametrize(
    "changes",
    [
        {"topology": "63"},
        {"stage": "shell"},
        {"command": "echo"},
        {"action": "smoke"},
        {"topology": []},
        {"stage": None},
    ],
)
def test_edge_preset_is_closed(changes):
    api = edge_repo()
    api.edge_jobs[0]["parameters"].update(changes)
    with pytest.raises(g.ApiError, match="preset"):
        w.load_queue(api, edge=True)


def test_edge_revision_and_queue():
    api = edge_repo()
    api.jobs = api.edge_jobs
    with pytest.raises(g.ApiError, match="installed actions"):
        w.load_queue(api)
    api.edge_jobs[0]["commit"] = "b" * 40
    with pytest.raises(g.ApiError, match="preset"):
        w.load_queue(api, edge=True)


def test_only_updated_worker_claims_resumes():
    api = edge_repo("resume")
    params = api.edge_jobs[0]["parameters"]
    params.update(
        resume_from="job-original", archives={"local": "a" * 64, "pair": "b" * 64}
    )
    with pytest.raises(g.ApiError, match="preset"):
        w.load_queue(api, edge=True)
    api.resume_jobs, api.edge_jobs = api.edge_jobs, []
    assert w.load_queue(api, resume=True)[0] == api.resume_jobs
    params["resume_from"] = "../job-other"
    with pytest.raises(g.ApiError, match="preset"):
        w.load_queue(api, resume=True)
    params["resume_from"] = "job-original"
    del params["archives"]["local"]
    with pytest.raises(g.ApiError, match="preset"):
        w.load_queue(api, resume=True)


def test_fixed_sample_continuation_is_separate_from_legacy_queue(state):
    api = edge_repo("resume")
    job = api.edge_jobs.pop()
    params = job["parameters"]
    params.update(
        resume_from="job-profile",
        archives={"local": "a" * 64, "pair": "b" * 64},
        eval_count=150,
        completed={"job-old": {"local-equal-8": "c" * 64}},
    )
    api.continue_jobs = [job]
    m = w.Monitor(api, state, Immediate())
    assert m.snapshot()["fixed_sample_resume"] is True
    assert m.ready_jobs(0, False) == []
    assert m.ready_jobs(0, True) == [job]
    (state / job["id"]).mkdir()
    assert m.ready_jobs(0, True) == []
    api.resume_jobs = [job]
    with pytest.raises(g.ApiError, match="preset"):
        w.load_queue(api, resume=True)
    for bad in [
        {},
        {"../job-old": {}},
        {"job-old": {"local-edge-8": "c" * 64}},
        {"job-old": {"pair-equal-64": "bad"}},
    ]:
        params["completed"] = bad
        with pytest.raises(g.ApiError, match="preset"):
            w.load_queue(api, continuation=True)
    params.pop("completed")
    with pytest.raises(g.ApiError, match="preset"):
        w.load_queue(api, continuation=True)


def test_edge_waits_for_manual_run_and_deduplicates(state, monkeypatch):
    api = edge_repo()
    monitor = w.Monitor(api, state, Immediate())
    monkeypatch.setattr(w.vlm, "installed", lambda _: b"fixed")
    monkeypatch.setattr(w.worker, "stream_handler", lambda *_: pytest.fail("no SSH"))
    with (state / "vlm.lock").open("a+b") as lock:
        w.worker.lock_worker(lock)
        monitor.poll()
        assert monitor.running is None
        assert not (state / "job-vlm-test").exists()
    monitor.poll()
    assert monitor.running is not None
    result = monitor.running.result()
    assert result["status"] == "passed"
    assert result["bundle_sha256"] == hashlib.sha256(b"fixed").hexdigest()
    monitor.heartbeat()
    assert api.beats[-1]["vlm_source"] == w.vlm.SOURCE
    w.Monitor(api, state, Immediate()).poll()
    assert api.preflights == 1


@pytest.mark.parametrize(
    "stage,phase,rc,expected",
    [
        ("profile", "profile-complete", 0, "passed"),
        ("full", "finished", 0, "passed"),
        ("full", "needs-review", 3, "needs-review"),
        ("full", "profile-complete", 0, "failed"),
        ("full", "wrong-job", 0, "failed"),
        ("profile", None, 0, "failed"),
    ],
)
def test_edge_receipts(state, monkeypatch, stage, phase, rc, expected):
    api = edge_repo(stage)

    def handler(cmd, folder, log):
        assert cmd[-3:] == [
            "-EdgeShard",
            "-QueuedRequest",
            str(folder / "request.json"),
        ]
        assert json.loads((folder / "request.json").read_bytes()) == api.edge_jobs[0]
        log.write_bytes(b"test")
        if phase:
            w.worker.write_json(
                folder / "experiment.json",
                dict(
                    job_id="other" if phase == "wrong-job" else folder.name,
                    source=w.vlm.SOURCE,
                    phase=phase,
                ),
            )
        return rc

    monkeypatch.setattr(w.worker, "stream_handler", handler)
    monitor = w.Monitor(api, state, Immediate())
    monitor.poll()
    assert monitor.running.result()["status"] == expected
    (folder,) = w.pending_jobs(state)
    w.send_job(api, folder)
    assert "results/job-vlm-test.json" in api.tree_map
