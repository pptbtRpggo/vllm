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


def test_retirement_never_stops_client_with_wrong_mount(tmp_path):
    import os
    import subprocess

    group = tmp_path / RUN / "client/local-equal-8-eval"
    group.mkdir(parents=True)
    (group / "run.log").write_bytes(b"finished")
    script = Path(u.__file__).with_name("retire_eval.sh")
    for tool, source in {
        "sha256sum": "cat >/dev/null",
        "timeout": 'shift; exec "$@"',
        "docker": """
case "$1 $3" in
 *".Id"*) echo "$CID";;
 *"Mounts"*) echo "$DEST";;
 stop*) test "$4" = "$CID" && echo "stopped";;
 *) exit 91;;
esac""",
    }.items():
        path = tmp_path / tool
        path.write_text("#!/bin/sh\n" + source + "\n")
        path.chmod(0o755)
    for mount, expected in (("wrong", 5), (str(group.resolve().parent), 0)):
        result = subprocess.run(
            ["bash", str(script), RUN],
            cwd=tmp_path,
            env=dict(
                os.environ,
                PATH=f"{tmp_path}:{os.environ['PATH']}",
                CID="a" * 64,
                DEST=mount,
            ),
            capture_output=True,
            timeout=5,
        )
        assert result.returncode == expected
        assert (b"stopped" in result.stdout) == (expected == 0)
