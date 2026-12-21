# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

from tools import vlm_edgeshard as v

FREE = b"No running processes found in NPU 3\nNo running processes found in NPU 5"


def test_valid_plan_and_cards():
    assert v.layers('{"stages":[{"layers":22},{"layers":6}]}') == "22,6"
    for x, y in [(14, 13), (0, 28), (27, True), (15.5, 12.5)]:
        with pytest.raises(ValueError):
            v.layers(json.dumps({"stages": [{"layers": x}, {"layers": y}]}))
    assert v.idle_cards(FREE) == ["3", "5"]
    assert not v.idle_cards(b"occupied")
    assert list(v.cases("pair", "14,14")) == [("equal", "14,14", [8, 12, 64, 96])]


def test_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "package", lambda step: b"test")
    run = v.Experiment(tmp_path, "53", "55")
    phases = []
    benchmarks = []

    @contextmanager
    def mock_launch(mode, action, split=v.EQUAL):
        phases.append((mode, action, split))
        yield

    def mock_node(host, mode, action, args="", timeout=90):
        if action == "plan":
            return '{"stages":[{"layers":22},{"layers":6}]}'
        if action == "check":
            return FREE
        if action == "probe":
            return b"NPU_OPEN_OK"
        assert host == "53" and action == "bench"
        benchmarks.append((mode, args))
        return b"100 / 100 / 0\n400 / 400 / 0"

    monkeypatch.setattr(run, "running", mock_launch)
    monkeypatch.setattr(run, "node", mock_node)
    monkeypatch.setattr(run, "upload", lambda *_: None)
    monkeypatch.setattr(run, "archive", lambda *_: None)
    run.execute()
    assert phases[:2] == [("local", "profile", "14,14"), ("pair", "profile", "14,14")]
    assert phases[-1] == ("pair", "serve", "22,6")
    assert len(benchmarks) == 12 and len(set(benchmarks)) == 12
    assert [r for r in benchmarks if r[1].startswith("edge")] == [
        ("local", "edge 12"),
        ("local", "edge 24"),
        ("pair", "edge 12"),
        ("pair", "edge 96"),
    ]
    assert not run.unverified
    assert list(run.out.glob("*finished.json")) and not list(run.out.glob("*.part"))


@pytest.mark.parametrize(
    "host,mode,devices",
    [("53", "local", "3,5"), ("53", "pair", "3"), ("55", "pair", "5")],
)
def test_profile_entry(tmp_path, host, mode, devices):
    work = tmp_path / "vlm-0123456789ab"
    entry = work / "examples/online_serving/hetero_pp"
    entry.mkdir(parents=True)
    (entry / "start_hetero_pp_docker.sh").write_text('echo "$@"\n')
    for name, body in {
        "npu-smi": "echo '" + FREE.decode() + "'",
        "ss": "exit 0",
        "timeout": 'if [ "$1" = "-k" ]; then shift 3; else shift; fi; exec "$@"',
    }.items():
        stub = work / name
        stub.write_text("#!/bin/sh\n" + body + "\n")
        stub.chmod(0o755)
    node = Path(v.__file__).with_name("vlm_edge_node.sh")
    cmd = ["bash", str(node), "profile", host, mode, devices, "14,14"]
    env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}")
    call = subprocess.check_output(cmd, cwd=work, env=env, text=True, timeout=10)
    assert "--profile --profile-dataset" in call and "--profile-ttft" not in call
    assert "--pp-size 2 --transport hccl" in call
    assert "--npu-core-fractions 1/7,1/14" in call
    assert ("--peer" in call) == (mode == "pair")
    cmd[2] = "serve"
    call = subprocess.check_output(cmd, cwd=work, env=env, text=True, timeout=10)
    assert "--profile" not in call


def test_bundled_data_integrity_without_network(monkeypatch):
    import hashlib
    import io
    import tarfile

    data = b'{"question":"hello"}\n'
    buf = io.BytesIO()
    with tarfile.open(mode="w", fileobj=buf) as files:
        member = tarfile.TarInfo(f"{v.ENTRY}/data/mixed_v2/train_600.jsonl")
        member.size = len(data)
        files.addfile(member, io.BytesIO(data))
    monkeypatch.setattr(
        v, "HASHES", {"train_600.jsonl": hashlib.sha256(data).hexdigest()}
    )

    def only_archive(root, *args):
        assert args[2] == "archive"
        return buf.getvalue()

    monkeypatch.setattr(v, "git", only_archive)
    monkeypatch.setattr(
        v.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0)
    )
    assert v.package()
    monkeypatch.setattr(v, "HASHES", {"train_600.jsonl": "bad"})
    with pytest.raises(ValueError, match="Unexpected SOW version"):
        v.package()


def test_installed_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "package", lambda: b"fixed")
    v.prepare(tmp_path)
    assert v.installed(tmp_path) == b"fixed"
    next(tmp_path.glob("*.tgz")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        v.installed(tmp_path)


def test_skip_unusable_npu_but_abort_on_lost_ssh(tmp_path, monkeypatch):
    run = v.Experiment(tmp_path, "53", "55")
    checked = []
    rc = 4

    def node(host, mode, action, args="", timeout=90):
        if action == "check":
            return b"No running processes found in NPU 2\n" + FREE
        assert action == "probe"
        checked.append(args)
        if args == "2":
            raise subprocess.CalledProcessError(rc, action, output=b"not available")
        return b"NPU_OPEN_OK\n"

    monkeypatch.setattr(run, "node", node)
    assert run.select_devices("53", "local") == "3,5"
    assert checked == ["2", "3", "5"]
    assert next(run.out.glob("*-probe-53-2.log")).read_bytes() == b"not available"
    checked.clear()
    rc = 255
    with pytest.raises(subprocess.CalledProcessError):
        run.select_devices("53", "pair")
    assert checked == ["2"]


def test_local_profile_only(tmp_path, monkeypatch):
    job = tmp_path / "job-local"
    job.mkdir()
    run = v.Experiment(tmp_path, "53", "unused", job_dir=job)
    actions = []
    monkeypatch.setattr(run, "upload", lambda h, b: actions.append((h, b)))
    monkeypatch.setattr(run, "profile", lambda mode: actions.append(mode))
    run.execute("local", "profile", bundle=b"fixed")
    assert actions == [("53", b"fixed"), "local"]
    receipt = json.loads((job / "experiment.json").read_bytes())
    assert receipt["phase"] == "profile-complete"
    assert receipt["job_id"] == job.name
