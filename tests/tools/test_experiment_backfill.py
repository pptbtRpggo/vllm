# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise live backfill alongside a running experiment."""

import json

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


def test_new_parts_restore_and_private_receipts(state, monkeypatch):
    api = Repo()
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
