# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise live backfill alongside a running experiment."""

import binascii
import json
from urllib.parse import unquote

import pytest

from tests.tools.test_experiment_api import Immediate, Repo
from tools import experiment_api as w
from tools import experiment_github as g


@pytest.fixture
def state(tmp_path):
    for folder in ("outbox", "verified-files"):
        (tmp_path / folder).mkdir()
    return tmp_path


def test_live_backfill_never_touches_worker_or_unfinished_output(state, monkeypatch):
    folder = state / "job-busy"
    folder.mkdir()
    status = folder / "status.json"
    w.worker.write_json(
        status, dict(id=folder.name, status="running", worker_version="api-3")
    )
    original = status.read_bytes()
    api = Repo()
    done = state / "outbox" / "first.json"
    done.write_bytes(b"test")
    partial = state / "outbox" / "next.json.part"
    partial.write_bytes(b"incomplete")
    for method in ("poll", "heartbeat"):
        monkeypatch.setattr(w.Monitor, method, lambda *_: pytest.fail("touched worker"))
    monkeypatch.setattr(
        w.worker, "recover_interrupted", lambda *_: pytest.fail("recovery")
    )
    monkeypatch.setattr(w, "configure", lambda *_: api)
    ticks: list[int] = []

    def advance(sec):
        ticks.append(sec)
        assert len(ticks) < 100
        if len(ticks) == 5:
            assert status.read_bytes() == original
            assert not any("incomplete" in str(b) for b in api.blobs.values())
            assert not (folder / "verified.json").exists()
            partial.write_bytes(b"next")
            partial.rename(state / "outbox" / "next.json")
            w.worker.write_json(
                status, dict(id=folder.name, status="passed", worker_version="api-3")
            )

    monkeypatch.setattr(w, "ThreadPoolExecutor", lambda **kw: SyncPool())
    monkeypatch.setattr(w.time, "sleep", advance)
    monkeypatch.setattr(w.time, "monotonic", lambda: 1000 + len(ticks) * 2)
    with (state / "worker.lock").open("a+b") as lock:
        w.worker.lock_worker(lock)
        assert w.backfill(state) == 0
    assert len(ticks) >= 5 and api.writes == 3
    assert api.preflights == 0 and not api.beats
    assert done.read_bytes() == b"test"
    assert b"next" in api.blobs.values()
    assert b"incomplete" not in api.blobs.values()
    assert (folder / "verified.json").exists()
    assert w.drain_uploads(api, state) == 0
    assert api.writes == 3


class SyncPool(Immediate):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def test_retry_fairness_and_late_receipt(state, monkeypatch):
    api = Repo()
    time = 1000
    monkeypatch.setattr(w.time, "monotonic", lambda: time)
    archive = state / "outbox" / "a.tar.gz"
    archive.write_bytes(b"archive")
    original = api.blob

    def reject(data):
        if data == b"archive":
            raise g.ApiError("POST HTTP-403", 403, 60)
        return original(data)

    monkeypatch.setattr(api, "blob", reject)
    m = w.Monitor(api, state, Immediate(), upload_only=True)
    for i in range(24):
        if i == 10:
            (state / "outbox" / "z.json").write_bytes(b"small")
        m.tick()
        time += 2
    assert b"small" in api.blobs.values()
    assert b"archive" not in api.blobs.values()
    assert len(m.deferred) == 1
    assert api.writes == 1
    monkeypatch.setattr(api, "blob", original)
    for i in range(40):
        m.tick()
        time += 2
    assert api.writes == 2 and not m.deferred and not m.errors
    assert not api.beats and api.preflights == 0


def test_server_wide_limit_is_honored(state, monkeypatch):
    api = Repo()
    now = 1000
    monkeypatch.setattr(w.time, "monotonic", lambda: now)
    for name in ("a.json", "b.json"):
        (state / "outbox" / name).write_bytes(b"file")

    def fail(*_):
        raise g.ApiError("POST API-RATE-LIMIT", 403, 120, shared=True)

    monkeypatch.setattr(api, "blob", fail)
    m = w.Monitor(api, state, Immediate(), upload_only=True)
    for _ in range(6):
        m.tick()
        now += 16
    assert len(m.deferred) == 1 and m.due["upload"] > now


@pytest.mark.parametrize("size", [5, 17])
def test_verify_legacy_manifest_without_reposting(state, monkeypatch, size):
    api = Repo()
    monkeypatch.setattr(g, "PART_SIZE", 8)
    file = state / "outbox" / "legacy.tar.gz"
    file.write_bytes(bytes(range(size)))
    seen: dict = {}
    list(w.manual_files(state, seen))
    (item,) = w.manual_files(state, seen)
    api.drop = True
    with pytest.raises(g.ApiError, match="lost"):
        w.send_manual(api, *item)
    monkeypatch.setattr(g, "PART_SIZE", 3)
    api.drop = False
    w.send_manual(api, *item)
    assert api.writes == 1
    assert json.loads(item[1].read_bytes())["commit"] == "rev-1"


class ContentsRepo(Repo):
    def data(self, path, method="GET", body=None):
        if method != "PUT":
            return super().data(path, method, body)
        assert path.startswith("contents/")
        assert body["branch"] == g.RESULTS and "sha" not in body
        key = unquote(path[len("contents/") :])
        assert key not in self.tree_map
        payload = binascii.a2b_base64(body["content"])
        sha = g.blob_id(payload)
        self.blobs[sha] = payload
        self.tree_map[key] = sha
        self.writes += 1
        return {"content": {"sha": sha}}


def test_new_parts_restore_and_private_receipts(state, monkeypatch):
    api = ContentsRepo()
    data = b"z" * (g.PART_SIZE + 1)
    (state / "outbox" / "logs.tar.gz").write_bytes(data)
    seen: dict = {}
    list(w.manual_files(state, seen))
    (item,) = w.manual_files(state, seen)
    item[1].with_suffix(".tmp").write_bytes(b"other process")
    w.send_manual(api, *item)
    assert item[1].with_suffix(".tmp").read_bytes() == b"other process"
    assert sum(".parts/" in k for k in api.tree_map) == 2
    assert not list(w.manual_files(state, {}))


def test_exact_profile_size_round_trip(state, monkeypatch, tmp_path):
    from tools.restore_experiment_files import restore

    api = ContentsRepo()
    path = state / "outbox" / "local-profile-53.tar.gz"
    data = (bytes(range(251)) * 1000)[:250833]
    path.write_bytes(data)
    original = api.data
    requests: list[int] = []

    def limited(endpoint, method="GET", body=None):
        if method in ("POST", "PUT"):
            length = len(g.encode(body))
            requests.append(length)
            # Artificial request limit, not an assertion about the proxy.
            if length > 45000:
                raise g.ApiError("POST HTTP-403", 403, 60)
        return original(endpoint, method, body)

    monkeypatch.setattr(api, "data", limited)
    seen: dict = {}
    list(w.manual_files(state, seen))
    (item,) = w.manual_files(state, seen)
    with monkeypatch.context() as old:
        old.setattr(g, "PART_SIZE", 256 * 1024)
        old.setattr(w, "PART_SIZE", 256 * 1024)
        with pytest.raises(g.ApiError, match="HTTP-403"):
            w.send_manual(api, *item)
    assert not item[1].exists() and not api.writes
    requests.clear()
    w.send_manual(api, *item)
    assert max(requests) <= 45000
    assert api.writes == 9 and item[1].is_file()
    assert sum(".parts/" in name for name in api.tree_map) == 8
    checkout = tmp_path / "checkout"
    for key, sha in api.tree_map.items():
        dest = checkout / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(api.blobs[sha])
    (manifest,) = (checkout / "manifests").iterdir()
    restore(manifest, tmp_path / "restored")
    assert (tmp_path / "restored" / path.name).read_bytes() == data
    assert not list(w.manual_files(state, {}))


def test_rejected_request_diagnostics_hide_secrets(monkeypatch, caplog):
    from http.client import HTTPMessage
    from io import BytesIO
    from urllib.error import HTTPError

    class Denied:
        def open(self, req, timeout):
            headers = HTTPMessage()
            headers["Retry-After"] = "90"
            raise HTTPError(
                "private-url", 403, "denied", headers, BytesIO(b"private-message")
            )

    monkeypatch.setattr(g.request, "build_opener", lambda *_: Denied())
    api = g.GitHub("private-token")
    api.repo = "private-repo"
    with pytest.raises(g.ApiError) as exc:
        api.blob(b"private-test")
    assert exc.value.shared and exc.value.retry == 90
    assert "POST blobs, body=" in caplog.text and "HTTP-403" in caplog.text
    assert "private" not in caplog.text and "cHJpdmF0" not in caplog.text


@pytest.mark.parametrize("stop_at", [3, 9])
def test_resume_after_lost_put_reply_no_overwrite(state, monkeypatch, stop_at):
    api = ContentsRepo()
    path = state / "outbox" / "采集 53.tar.gz"
    path.write_bytes(b"x" * 250833)
    seen: dict = {}
    list(w.manual_files(state, seen))
    (item,) = w.manual_files(state, seen)
    old = api.data

    def drop(endpoint, method="GET", body=None):
        if method == "POST":
            pytest.fail("unexpected POST")
        reply = old(endpoint, method, body)
        if method == "PUT" and api.writes == stop_at:
            raise g.ApiError("lost")
        return reply

    monkeypatch.setattr(api, "data", drop)
    with pytest.raises(g.ApiError, match="lost"):
        w.send_manual(api, *item, backfill=True)
    assert not item[1].exists()
    assert api.writes == stop_at
    if stop_at == 3:
        assert not any(k.startswith("manifests/") for k in api.tree_map)
    w.send_manual(api, *item, backfill=True)
    assert api.writes == 9 and item[1].exists()
    assert list(api.tree_map)[-1].startswith("manifests/")


def test_403_in_contents_no_marker_or_method_switch(state, monkeypatch):
    api = ContentsRepo()
    path = state / "outbox" / "logs.tar.gz"
    path.write_bytes(b"x" * 250833)
    seen: dict = {}
    list(w.manual_files(state, seen))
    (item,) = w.manual_files(state, seen)
    count: list[str] = []

    def denied(endpoint, method, body):
        count.append(method)
        raise g.ApiError("PUT GITHUB-403", 403, 90, shared=True)

    monkeypatch.setattr(api, "data", denied)
    with pytest.raises(g.ApiError, match="PUT GITHUB-403"):
        w.send_manual(api, *item, backfill=True)
    assert count == ["PUT"] and not item[1].exists()
