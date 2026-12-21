# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest

from tools import experiment_upgrade as u

JOB = "job-vlm-edge-test"
RUN = "vlm-123456abcdef"


def test_completion_guard(tmp_path):
    folder = tmp_path / JOB
    folder.mkdir()
    box = tmp_path / "outbox"
    box.mkdir()
    log = box / f"{RUN}-local-equal-8-recorded.json"
    log.write_text("{}")
    assert not u.ready(tmp_path, RUN, JOB)
    report = dict(job_id=JOB, run=RUN, phase="finished")
    data = dict(id=JOB, worker_version="api-6", status="passed", experiment=report)
    (folder / "status.json").write_text(json.dumps(data))
    assert not u.ready(tmp_path, RUN, JOB)
    (folder / "verified.json").write_text("{}")
    with pytest.raises(SystemExit):
        u.ready(tmp_path, "different", JOB)
    assert not u.ready(tmp_path, RUN, JOB)
    log.unlink()
    assert u.ready(tmp_path, RUN, JOB)
    other = tmp_path / "job-other"
    other.mkdir()
    (other / "status.json").write_text('{"id":"job-other","status":"running"}')
    assert not u.ready(tmp_path, RUN, JOB)


@pytest.mark.parametrize("failure", [True, False])
def test_switch(tmp_path, monkeypatch, failure):
    old = tmp_path / "api-worker"
    args = ["-3", "-u", str(old / "experiment_api.py"), "--state-dir", str(tmp_path)]
    original = json.dumps(dict(repo=str(old), arguments=args)).encode("utf-8-sig")
    launch = tmp_path / "task-launch.json"
    launch.write_bytes(original)
    monkeypatch.setattr(u.api.vlm, "package", lambda: b"bundle")
    updated = u.prepare(tmp_path, original)
    assert launch.read_bytes() == original
    assert Path(json.loads(updated)["arguments"][2]).is_file()
    actions: list[str] = []

    def task(action):
        actions.append(action)
        if action == "start" and failure and len(actions) == 2:
            raise RuntimeError("start failed")

    monkeypatch.setattr(u, "task", task)
    monkeypatch.setattr(u, "worker_running", lambda _: not actions)
    monkeypatch.setattr(u, "wait_worker", lambda *_: None)
    if failure:
        with pytest.raises(RuntimeError):
            u.switch(tmp_path, original, updated)
        assert actions == ["stop", "start", "start"]
        assert launch.read_bytes() == original
    else:
        u.switch(tmp_path, original, updated)
        assert actions == ["stop", "start"]
        assert launch.read_bytes() == updated
