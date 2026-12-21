# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import json

import pytest

from tests.tools.test_experiment_api import Immediate, Repo
from tools import experiment_idle_install as idle

app = idle.release.app
upgrade = idle.upgrade


def test_all_receipts_bound_to_final_status(tmp_path):
    for job in idle.JOBS:
        folder = tmp_path / job
        folder.mkdir()
        path = folder / "status.json"
        assert not idle.confirmed(tmp_path, job)
        for status in ["running", "passed", "failed"]:
            app.worker.write_json(path, {"id": job, "status": status})
            assert not idle.confirmed(tmp_path, job)
            entry = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            files = {f"results/{job}.json": entry}
            app.worker.write_json(
                folder / "verified.json", {"manifest": {"files": files}}
            )
            assert idle.confirmed(tmp_path, job) == (status != "running")


@pytest.fixture
def launch(tmp_path):
    for key in ("outbox", "verified-files", "api-managed-old", "api-managed-new"):
        (tmp_path / key).mkdir()
    old = tmp_path / "api-managed-old"
    entry = old / "experiment_release.py"
    entry.write_text("legacy")
    config = {
        "repo": str(old),
        "arguments": ["-3", "-u", str(entry), "--state-dir", str(tmp_path)],
    }
    path = tmp_path / "task-launch.json"
    path.write_text(json.dumps(config), encoding="utf-8-sig")
    return path


def test_only_live_matching_installer_and_idle_legacy_worker(tmp_path, launch):
    m = app.Monitor(Repo(), tmp_path, Immediate())
    ticket = {
        "commit": "1" * 40,
        "id": "a" * 32,
        "launch": hashlib.sha256(launch.read_bytes()).hexdigest(),
    }
    app.worker.write_json(tmp_path / "v2-request.json", ticket)
    lock = tmp_path / ("v2-" + ticket["id"] + ".lock")
    with upgrade.exclusive(lock):
        assert not app.local_handoff(m)
        m.release = {"commit": ticket["commit"], "protocol": 2}
        assert not app.local_handoff(m)
        del m.release["protocol"]
        m.upload = True
        assert not app.local_handoff(m)
        m.upload = None
        m.current = "another job"
        assert not app.local_handoff(m)
        m.current = None
        assert not (tmp_path / "v2-idle.json").exists()
        assert app.local_handoff(m)
        assert json.loads((tmp_path / "v2-idle.json").read_bytes()) == ticket
        launch.write_text("changed")
        assert not app.local_handoff(m)
    assert not app.local_handoff(m)


@pytest.mark.parametrize("failed", [True, False])
def test_one_handoff_after_all_receipts_and_rollback(
    tmp_path, launch, monkeypatch, failed
):
    original = launch.read_bytes()
    dest = tmp_path / "api-managed-new"
    rec = {"commit": "1" * 40}
    for name in ["base.json", "active.json"]:
        app.worker.write_json(dest / name, rec)
    pending = list(idle.JOBS)
    calls = []
    m = app.Monitor(Repo(), tmp_path, Immediate())
    m.release = rec

    def task(which):
        calls.append(which)
        if which == "start" and len(calls) == 2:
            assert not pending
            assert json.loads(launch.read_bytes())["repo"] == str(dest)
            if failed:
                raise RuntimeError("startup")
            app.worker.write_json(dest / "started.json", rec)

    def tick(_):
        assert launch.read_bytes() == original
        if pending:
            assert not (tmp_path / "v2-request.json").exists()
            pending.pop()
        else:
            assert app.local_handoff(m)

    monkeypatch.setattr(idle.release, "install", lambda _: dest)
    monkeypatch.setattr(idle.release, "verify", lambda *_: None)
    monkeypatch.setattr(idle, "confirmed", lambda state, job: job not in pending)
    monkeypatch.setattr(idle, "task_ready", lambda: True)
    monkeypatch.setattr(upgrade, "task", task)
    monkeypatch.setattr(idle.time, "sleep", tick)
    if failed:
        with pytest.raises(RuntimeError, match="startup"):
            idle.arm(tmp_path)
        assert calls == ["check", "start", "start"]
        assert launch.read_bytes() == original
    else:
        idle.arm(tmp_path)
        assert calls == ["check", "start"]
        assert json.loads(launch.read_bytes())["repo"] == str(dest)
    assert (dest / "previous-launch.json").read_bytes() == original
    assert not (tmp_path / "v2-request.json").exists()
