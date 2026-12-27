# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline controller, worker and cleanup checks for project tasks."""

import binascii
import gzip
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.tools.test_experiment_api import Immediate, Repo, response
from tools import experiment_api as app
from tools import experimentctl as ctl
from tools import vlm_edgeshard as vlm

ID = "job-plan-pair"
MATRIX: dict = {
    "action": "vlm_edgeshard",
    "stage": "matrix",
    "topology": "pair",
    "devices": {"53": [3], "55": [3]},
    "eval_count": 150,
    "runs": [
        {"layers": [14, 14], "parallel": [8, 12, 64, 96]},
        {"layers": [27, 1], "parallel": [12, 96]},
    ],
}


class Project(Repo):
    def __init__(self):
        super().__init__()
        self.jobs = []
        self.spec = {"jobs": [ctl.job(ID, MATRIX)], "cancel": []}

    def contents(self, branch, path, etag=""):
        if branch == app.QUEUE and path == app.TASKS:
            obj = response(json.dumps(self.spec).encode())
            return (None if etag == obj["sha"] else obj), obj["sha"]
        return super().contents(branch, path, etag)


def test_dispatch_and_cancel_exact_task(tmp_path):
    api = Project()
    m = app.Monitor(api, tmp_path, Immediate())
    m.process_control()
    assert m.snapshot()["plans_waiting"] == [ID]
    assert m.ready_jobs(2, False) == []
    assert m.ready_jobs(2, True) == api.spec["jobs"]
    assert m.process_control() and m.ready_jobs(2, True) == api.spec["jobs"]
    m.current = "job-vlm-edge-017"
    folder = tmp_path / m.current
    folder.mkdir()
    api.spec["cancel"].append(ID)
    m.process_control()
    assert not (folder / "cancel.json").exists()
    assert not m.snapshot()["cancel_requested"]
    assert m.ready_jobs(2, True) == []
    api.spec["cancel"].append(m.current)
    m.process_control()
    assert m.snapshot()["cancel_requested"]
    assert json.loads((folder / "cancel.json").read_bytes())["id"] == m.current
    assert m.ready_jobs(2, True) == []


def test_plan_generator_and_preview():
    tools = Path(ctl.__file__).parent
    cmd = [sys.executable, str(tools / "experiment_plans" / "pp_sweep.py")]
    args = [
        "pair",
        "--cards",
        "3",
        "3",
        "--split",
        "14",
        "8",
        "12",
        "64",
        "96",
        "--split",
        "27",
        "12",
        "96",
    ]
    data = subprocess.check_output(cmd + args, timeout=10)
    assert json.loads(data) == MATRIX
    preview = subprocess.check_output(
        [sys.executable, str(tools / "experimentctl.py"), "submit", ID, "-"],
        input=data,
        timeout=10,
    )
    assert json.loads(preview)["item"] == ctl.job(ID, MATRIX)


def test_new_launcher_does_not_change_frozen_resume(tmp_path, monkeypatch):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as archive:
        for name in ("source.tar", "node.sh", "eval_150.jsonl", "sample_ids.json"):
            entry = tarfile.TarInfo(name)
            entry.size = len(name)
            archive.addfile(entry, io.BytesIO(name.encode()))
    monkeypatch.setattr(vlm, "package", raw.getvalue)
    vlm.prepare(tmp_path)
    (tmp_path / "vlm_edge_node.sh").write_bytes(b"new\r\n")
    plan = vlm.plan_bundle(tmp_path)
    assert vlm.installed(tmp_path) == raw.getvalue()
    with tarfile.open(fileobj=io.BytesIO(plan), mode="r:gz") as archive:
        node = archive.extractfile("node.sh")
        assert node and node.read() == b"new\n"
        for name in ("source.tar", "eval_150.jsonl", "sample_ids.json"):
            member = archive.extractfile(name)
            assert member and member.read() == name.encode()


def test_matrix_uses_selected_width_and_frozen_eval_only(tmp_path):
    work = tmp_path / "vlm-0123456789ab"
    work.mkdir()
    for tool, body in {
        "timeout": 'shift; exec "$@"',
        "docker": 'echo "$@"',
        "sha256sum": "cat > checked",
    }.items():
        path = work / tool
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o700)
    node = Path(vlm.__file__).with_name("vlm_edge_node.sh")
    cmd = ["bash", str(node), "bench", "53", "pair", "split-18-10", "37", "eval"]
    env = dict(os.environ, PATH=str(work) + os.pathsep + os.environ["PATH"])
    assert subprocess.run(cmd, cwd=work, env=env, timeout=8).returncode == 2
    out = subprocess.check_output(
        [*cmd, "150"], cwd=work, env=env, timeout=8, text=True
    )
    assert "--parallel 37 --number 150" in out
    assert "--dataset-path /results/eval_150.jsonl" in out
    assert "--output-dir /results/pair-split-18-10-37-eval" in out
    assert (work / "checked").read_text().strip() == (
        vlm.SAMPLE_SHA + "  client/eval_150.jsonl"
    )


def test_control_failure_does_not_block_old_queues(tmp_path):
    api = Project()
    m = app.Monitor(api, tmp_path, Immediate())
    m.process_control()
    api.spec["jobs"] = [{"id": "broken"}]
    api.jobs = [ctl.job("job-plan-status", {"action": "smoke"}) | {"id": "job-old"}]
    with pytest.raises(ValueError):
        m.process_control()
    assert m.ready_jobs(2, True) == api.jobs


def test_fixed_output_matrix_checks_each_row(tmp_path, monkeypatch):
    params = MATRIX | {"fixed_output_tokens": 32}
    assert ctl.job(ID, params)["parameters"] == params
    exp = vlm.Experiment(tmp_path, "53", "55")
    exp.eval_count = 150
    exp.fixed_output_tokens = 32
    commands = []

    def node(host, mode, action, args, **kwargs):
        commands.append(args)
        count = int(args.split()[-2])
        return f"| {count} / {count} / 0 |".encode()

    monkeypatch.setattr(exp, "node", node)
    monkeypatch.setattr(exp, "archive", lambda *_: None)
    exp.bench("pair", "split-19-9", 96)
    assert commands == ["split-19-9 96 warmup 100 32", "split-19-9 96 eval 150 32"]
    rec = json.loads(next(exp.out.glob("*-recorded.json")).read_bytes())
    assert rec["fixed_output_tokens"] == 32 and rec["ignore_eos"] is True

    script = Path(vlm.__file__).with_name("vlm_edge_node.sh").read_text()
    check = script.split("<<'CHECK'\n")[1].split("\nCHECK\n")[0]
    path = tmp_path / "results" / "benchmark_data.db"
    path.parent.mkdir()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE result(request, success, completion_tokens)")
        req = json.dumps({"max_tokens": 32, "min_tokens": 32, "ignore_eos": True})
        db.executemany("INSERT INTO result VALUES (?, 1, 32)", [(req,)] * 150)
    cmd = [sys.executable, "-c", check, str(tmp_path), "150", "32", "fixed"]
    subprocess.run(cmd, check=True, timeout=5)
    with db:
        db.execute("UPDATE result SET completion_tokens=31 WHERE rowid=1")
    assert subprocess.run(cmd, capture_output=True, timeout=5).returncode != 0
    cmd[-2:] = ["512", "eos"]
    req = json.dumps({"max_tokens": 512, "ignore_eos": False})
    with db:
        db.execute("UPDATE result SET request=?", (req,))
        db.execute("UPDATE result SET completion_tokens=512 WHERE rowid=2")
    subprocess.run(cmd, check=True, timeout=5)
    for delta in ({"min_tokens": 1}, {"ignore_eos": True}, {"max_tokens": 511}):
        with db:
            bad = json.dumps(json.loads(req) | delta)
            db.execute("UPDATE result SET request=? WHERE rowid=1", (bad,))
        assert subprocess.run(cmd, capture_output=True, timeout=5).returncode != 0
    db.close()


@pytest.mark.parametrize(
    "bad",
    [
        {"runs": [{"layers": [0, 28], "parallel": [1]}]},
        {"runs": [{"layers": [13, 16], "parallel": [1]}]},
        {"runs": [{"layers": [18, 10], "parallel": [12, 12]}]},
        {"runs": [{"layers": [18, 10], "parallel": ["8;echo"]}]},
        {"runs": [MATRIX["runs"][0]] * 2},
        {"devices": {"53": [3], "55": [False]}},
        {"eval_count": 400},
        {"fixed_output_tokens": True},
        {"fixed_output_tokens": "32"},
        {"fixed_output_tokens": 0},
        {"fixed_output_tokens": 1025},
        {"core_fractions": "1/4,1/14;echo"},
        {"edgeshard": 1},
        {"edgeshard": True},
        {"topology": "local"},
        {"cmd": "echo"},
    ],
)
def test_reject_before_dispatch(bad):
    with pytest.raises(ValueError):
        ctl.job(ID, MATRIX | bad)


def test_matrix_scope_and_deployment_order(tmp_path, monkeypatch):
    run = vlm.Experiment(tmp_path, "53", "55")
    launches, groups, archives = [], [], []

    @contextmanager
    def launch(mode, action, split=vlm.EQUAL):
        launches.append((mode, action, split))
        yield

    monkeypatch.setattr(run, "running", launch)
    monkeypatch.setattr(run, "select_devices", lambda host, mode, device: device)
    monkeypatch.setattr(run, "bench", lambda *args: groups.append(args))
    monkeypatch.setattr(run, "archive", lambda *args: archives.append(args))
    run.eval_count = 150
    run.matrix(MATRIX)
    assert run.phase == "finished"
    assert run.devices == {"pair": {"53": "3", "55": "3"}}
    assert launches == [
        ("local", "client", "14,14"),
        ("pair", "serve", "14,14"),
        ("pair", "serve", "27,1"),
    ]
    assert groups == [("pair", "split-14-14", n) for n in (8, 12, 64, 96)] + [
        ("pair", "split-27-1", n) for n in (12, 96)
    ]
    assert len(archives) == 4


@pytest.mark.parametrize("mode", ["local", "pair"])
def test_profiled_matrix(tmp_path, monkeypatch, mode):
    exp = vlm.Experiment(tmp_path, "53", "55")
    devices = MATRIX["devices"] if mode == "pair" else {"53": [3, 5]}
    widths = [8, 12, 64, 96] if mode == "pair" else [8, 12, 16, 24]
    params = dict(
        MATRIX,
        topology=mode,
        devices=devices,
        runs=[{"layers": [14, 14], "parallel": widths}],
        fixed_output_tokens=32,
        core_fractions="1/4,1/14",
        edgeshard=True,
    )
    ctl.job(ID, params)
    launches, groups = [], []
    choices = {"latency": [27, 1], "throughput": [21, 7]}
    result = {
        k: dict(objective=k, partitions=v, memory_feasibility_checked=True)
        for k, v in choices.items()
    }

    @contextmanager
    def launch(topology, action, split=vlm.EQUAL):
        assert exp.core_fractions == "1/4,1/14"
        launches.append((action, split))
        yield

    def profile(path, topology, digest, fractions, head):
        assert head == "53"
        assert fractions == "1/4,1/14" and topology == mode
        return "27,1", "a" * 64

    monkeypatch.setattr(vlm, "read_profile", profile)
    monkeypatch.setattr(exp, "running", launch)
    monkeypatch.setattr(exp, "select_devices", lambda host, mode, cards: cards)
    monkeypatch.setattr(exp, "archive", lambda *args: "b" * 64)
    monkeypatch.setattr(exp, "node", lambda *a, **kw: json.dumps(result).encode())
    monkeypatch.setattr(exp, "bench", lambda *args: groups.append(args))
    exp.matrix(params)
    assert launches == [
        ("profile", "14,14"),
        ("client", "14,14"),
        ("serve", "14,14"),
        ("serve", "27,1"),
        ("serve", "21,7"),
    ]
    assert exp.recommendations == choices and exp.checkpoint == "a" * 64
    assert [g[2] for g in groups] == widths + widths[1::2] * 2
    assert len(params["runs"]) == 1


def test_cancel_during_ssh_wait_retains_partial_log(tmp_path):
    folder = tmp_path / ID
    folder.mkdir()
    exp = vlm.Experiment(tmp_path, "53", "55", job_dir=folder)
    log = exp.work / "progress.log"
    cmd = [
        sys.executable,
        "-c",
        (
            "import pathlib,time; print('partial',flush=True);"
            f"pathlib.Path({str(folder / 'cancel.json')!r}).touch();time.sleep(15)"
        ),
    ]
    with pytest.raises(vlm.Cancelled):
        exp.wait_ssh(cmd, log, 7)
    assert b"partial" in log.read_bytes()


def test_cancel_cleans_only_the_current_services(tmp_path, monkeypatch):
    folder = tmp_path / ID
    folder.mkdir()
    exp = vlm.Experiment(tmp_path, "53", "55", job_dir=folder)
    exp.devices = {"pair": {"53": "3", "55": "3"}}
    stopped = []

    class Child:
        def __init__(self, cmd, **kwargs):
            assert cmd[-1].startswith("cd " + exp.run + " && ")

        def poll(self):
            return None

        def wait(self, **kwargs):
            return 0

    def node(host, mode, action, *args, **kwargs):
        if action.startswith("stop"):
            stopped.append((host, mode, action))

    monkeypatch.setattr(vlm.subprocess, "Popen", Child)
    monkeypatch.setattr(exp, "node", node)
    with (
        pytest.raises(vlm.Cancelled),
        exp.running("local", "client"),
        exp.running("pair", "serve", "27,1"),
    ):
        (folder / "cancel.json").touch()
        exp.bench("pair", "split-27-1", 12)
    assert stopped == [
        ("55", "pair", "stop"),
        ("53", "pair", "stop"),
        ("53", "local", "stopclient"),
    ]


def test_cancelled_receipt_upload(tmp_path, monkeypatch):
    folder = tmp_path / ID
    folder.mkdir()
    app.worker.write_json(
        folder / "status.json",
        {"id": ID, "worker_version": app.VERSION, "status": "running"},
    )

    def cancelled(*args):
        app.worker.write_json(
            folder / "experiment.json",
            {"job_id": ID, "source": vlm.SOURCE, "phase": "cancelled"},
        )
        return 4

    monkeypatch.setattr(app.worker, "stream_handler", cancelled)
    result = app.run_job(folder, ctl.job(ID, MATRIX))
    assert result["status"] == "interrupted" and result["cancelled"]
    assert list(app.pending_jobs(tmp_path)) == [folder]
    app.send_job(Repo(), folder)
    assert not list(app.pending_jobs(tmp_path))


def test_submit_lost_reply_and_duplicate_id(monkeypatch):
    repo = "test/vllm-experiment-results"
    plan = ctl.job(ID, MATRIX)
    stored: list[dict] = []

    def api(name, path="", body=None, missing=False):
        assert name == repo
        if not path:
            return dict(private=True, full_name=repo)
        if "worker.json" in path:
            return response(b'{"project_tasks":1}')
        if "results/" in path:
            return None
        assert "tasks/current.json" in path
        if body:
            assert body["branch"] == app.QUEUE
            if stored:
                assert body["sha"] == stored[-1]["sha"]
            stored.append(response(binascii.a2b_base64(body["content"])))
            if len(stored) == 1:
                raise TimeoutError
            return {"commit": {"sha": "abc"}}
        return stored[-1] if stored else None

    monkeypatch.setattr(ctl, "api", api)
    with pytest.raises(TimeoutError):
        ctl.change(repo, item=plan)
    assert ctl.change(repo, item=plan) == "Already submitted"
    with pytest.raises(ValueError, match="different task"):
        ctl.change(repo, item=ctl.job(ID, {"action": "smoke"}))
    ctl.change(repo, cancel=ID)
    assert len(stored) == 2
    assert app.parse_tasks(app.decode_blob(stored[-1])) == ([plan], {ID})


@pytest.mark.skipif(not shutil.which("pwsh"), reason="PowerShell unavailable")
@pytest.mark.parametrize("host", ["53", "55", "63"])
def test_selected_inventory_only(tmp_path, host):
    ssh = tmp_path / "ssh.exe"
    ssh.write_text(
        '#!/bin/sh\nif [ "$1" = "-G" ]; then\n'
        ' case "$2" in experiment-head) n=53;; experiment-55) n=55;;'
        " experiment-peer) n=63;; esac\n"
        ' echo "hostname 141.147.135.$n"\nelse echo "$@" >> "$TRACE";fi\n'
    )
    ssh.chmod(0o700)
    trace = tmp_path / "calls"
    request = tmp_path / "request.json"
    app.worker.write_json(request, ctl.job(ID, {"action": "inventory", "host": host}))
    handler = Path(app.__file__).with_name("experiment_worker_handler.ps1")
    proc = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(handler),
            str(tmp_path),
            str(request),
            str(tmp_path),
        ],
        env=dict(
            os.environ,
            PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
            TRACE=str(trace),
        ),
        capture_output=True,
        text=True,
        timeout=12,
        check=True,
    )
    assert proc.stdout.strip() == f"=== 141.147.135.{host} ==="
    assert len(trace.read_text().splitlines()) == 1


@pytest.mark.parametrize(
    ("rc", "expected"),
    [(0, "present"), (1, "unknown"), (2, "not_matched")],
)
def test_53_permission_probe_lists_only(tmp_path, rc, expected):
    script = Path(app.__file__).with_name("experiment_status.sh").read_text("ascii")
    probe = script[script.index("vnpu53_policy()"):script.index("run=$1 node=$2")]
    sudo = tmp_path / "sudo"
    sudo.write_text(
        '#!/bin/sh\necho "$@" >> "$TRACE"\n'
        'echo "    (root) NOPASSWD: /private/irrelevant"\n'
        'if [ "$CASE" = 1 ]; then exit 1; fi\n'
        'if [ "$CASE" = 0 ]; then echo "    (root) NOPASSWD: $TOOL"; fi\n'
    )
    sudo.chmod(0o700)
    timer = tmp_path / "timeout"
    timer.write_text('#!/bin/sh\nshift\nexec "$@"\n')
    timer.chmod(0o700)
    tool = tmp_path / "npu-smi"
    tool.mkdir()
    trace = tmp_path / "calls"
    probe = probe.replace("/usr/local/sbin/npu-smi", '"$TOOL"')
    result = subprocess.run(
        ["bash", "-ec", "set -uo pipefail\n" + probe + "\nvnpu53_policy"],
        env=dict(
            os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
            TRACE=str(trace), TOOL=str(tool), CASE=str(rc),
        ),
        timeout=3, check=True, capture_output=True, text=True,
    )
    assert "kind=directory" in result.stdout
    assert f"direct_nopasswd={expected}" in result.stdout
    assert "irrelevant" not in result.stdout + result.stderr
    assert trace.read_text().splitlines() == [
        "-n -l",
        f"-n -l -- {tool} set -t create-vnpu -i 5 -c 0 -f vir10_3c_16g",
        f"-n -l -- {tool} set -t create-vnpu -i 5 -c 0 -f vir10_3c_32g",
    ]


def test_pp3_inventory_slow_device(tmp_path):
    entry = Path(app.__file__).with_name("experiment_status.sh")
    (tmp_path / "timeout").write_text(
        '#!/bin/sh\necho "$@"\ncase "$*" in *"info") exit 124;;\n'
        '*"info -m") echo "16 1 1 310P3"; echo "64 1 5 310P3"; '
        'echo "32 0 2 310P3";; esac\n'
    )
    (tmp_path / "npu-smi").write_text("#!/bin/sh\nexit 99\n")
    (tmp_path / "ip").write_text("#!/bin/sh\necho ip\n")
    for f in tmp_path.iterdir():
        f.chmod(0o700)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"])
    for node, expected in (("63", 124), ("55", 124), ("64", 2)):
        proc = subprocess.run(
            ["bash", str(entry), "pp3_inventory", node],
            capture_output=True, text=True, env=env, timeout=3,
        )
        assert proc.returncode == expected
        assert ("65s npu-smi info" in proc.stdout) == (node == "63")
        assert ("npu-smi info -l" in proc.stdout) == (node == "63")
        assert ("npu-smi info -m" in proc.stdout) == (node in ("55", "63"))
        assert ("info -t template-info" in proc.stdout) == (node == "55")
        assert ("info-vnpu -i 7 -c 0" in proc.stdout) == (node == "55")
        assert ("health -i 16 -c 1" in proc.stdout) == (node == "63")
        assert ("usages -i 64 -c 1" in proc.stdout) == (node == "63")
        assert "health -i 32 -c 0" not in proc.stdout
        assert ("PP3 /dev/davinci7 container mappings" in proc.stdout) == (node == "63")
        assert ("PP3 driver namespace table" in proc.stdout) == (node == "63")
        assert ("docker top hetero-pp-worker" in proc.stdout) == (node == "63")
        assert ("info-vnpu -i 32800 -c 1" in proc.stdout) == (node == "63")


@pytest.mark.parametrize("cards", [[], [0, 0], [-1], [8], [True], ["2;exit"], "4"])
def test_link_query_requires_unique_physical_ids(cards):
    with pytest.raises(app.ApiError):
        ctl.job(ID, {"action": "hccn_links", "host": "53", "cards": cards})


def test_link_query_waits_for_compatible_worker(monkeypatch):
    job = ctl.job(ID, {"action": "hccn_links", "host": "53", "cards": [2, 4, 7]})
    monkeypatch.setattr(ctl, "read_status", lambda repo: {"project_tasks": 1})
    with pytest.raises(ValueError, match="link query worker"):
        ctl.change("unused", item=job)


@pytest.mark.skipif(not shutil.which("pwsh"), reason="PowerShell unavailable")
def test_read_link_output_even_when_one_card_fails(tmp_path):
    job = ctl.job(ID, {"action": "hccn_links", "host": "53", "cards": [2, 4, 7]})
    request = tmp_path / "request.json"
    app.worker.write_json(request, job)
    for name, body in {
        "ssh.exe": """
if [ "$1" = -G ]; then echo 'hostname 141.147.135.53'; exit; fi
case "$*" in
  *"experiment-head tr "*"bash -s -- links 53 2,4,7") ;;
  *) exit 10 ;;
esac
tr -d '\\015' | bash -s -- links 53 2,4,7
""",
        "timeout": 'shift 3; exec "$@"',
        "hccn_tool": """
echo "$@" >> calls
case "$2" in
  2) echo "link status: DOWN" ;;
  4) echo "device error" >&2; exit 13 ;;
  7) echo "link status: UP" ;;
esac
""",
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o700)
    handler = Path(app.__file__).with_name("experiment_worker_handler.ps1")
    proc = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(handler),
            str(tmp_path),
            str(request),
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"]),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 1, proc.stderr
    assert (tmp_path / "calls").read_text().splitlines() == [
        "-i 2 -link -g",
        "-i 4 -link -g",
        "-i 7 -link -g",
        "-i 7 -speed -g",
    ]
    assert "link status: DOWN" in proc.stdout
    assert "device error" in proc.stdout
    assert "card=4 rc=13" in proc.stdout
    assert "link status: UP" in proc.stdout
    assert "card=7 rc=0" in proc.stdout


def test_hccn_speed_only_for_up_links(tmp_path):
    script = Path(app.__file__).with_name("experiment_status.sh")
    for name, body in {
        "timeout": 'shift 3; exec "$@"',
        "hccn_tool": """
echo "$@" >> calls
case "$2 $3" in
    "0 -link") echo "link status: DOWN" ;;
    "1 -link"|"3 -link") echo "link status: UP" ;;
    "1 -speed") echo "Speed:100000 Mb/s" ;;
    "3 -speed") exit 9 ;;
    *) exit 13 ;;
esac
""",
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o700)
    out = subprocess.check_output(
        ["bash", str(script), "links", "55", "0,1,3"],
        cwd=tmp_path,
        env=dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"]),
        text=True,
    )
    assert (tmp_path / "calls").read_text().splitlines() == [
        "-i 0 -link -g",
        "-i 1 -link -g",
        "-i 1 -speed -g",
        "-i 3 -link -g",
        "-i 3 -speed -g",
    ]
    assert "driver." in out
    assert "npu-smi=" in out
    assert "Speed:100000 Mb/s" in out
    assert "<<< speed_card=1 rc=0" in out
    assert "<<< card=3 rc=0" in out
    assert "<<< speed_card=3 rc=9" in out


def test_local_ttft_55_no_second_host_or_duplicate_cases(tmp_path, monkeypatch):
    params = dict(
        MATRIX,
        topology="local",
        local_host="55",
        devices={"55": [3, 5]},
        fixed_output_tokens=32,
        ttft=True,
        runs=[
            {"layers": [27, 1], "parallel": [12, 24]},
            {"layers": [18, 10], "parallel": [12, 24]},
        ],
    )
    ctl.job(ID, params)
    for wrong in (
        {"devices": {"53": [1, 2]}},
        {"local_host": "63"},
        {"topology": "pair"},
        {"ttft": 1},
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, {**params, **wrong})
    exp = vlm.Experiment(tmp_path, "unused", "peer")
    calls, groups = [], []

    def node(host, mode, action, *args, **kwargs):
        assert host == "55" and mode == "local"
        calls.append(action)
        if action == "rank":
            assert args[0] == "32"
            return json.dumps(
                dict(
                    checkpoint="a" * 64,
                    fractions=["1/7", "1/14"],
                    cap=32,
                    rankings={
                        label: [dict(partition=cut, p90=1, p99=1)]
                        for label, cut in zip(
                            ["p99-8", "p99-12", "p90-16", "p90-24"],
                            [[23, 5], [27, 1], [22, 6], [24, 4]],
                            strict=True,
                        )
                    },
                )
            ).encode()

    @contextmanager
    def launch(mode, action, split=vlm.EQUAL):
        assert exp.head == "55" and mode == "local"
        calls.append(action)
        yield

    def upload(host, data):
        assert host == "55"
        calls.append("upload")

    def archive(host, *args):
        assert host == "55"

    def select(host, mode, cards):
        assert host == "55" and cards == "3,5"
        return cards

    monkeypatch.setattr(exp, "running", launch)
    monkeypatch.setattr(exp, "upload", upload)
    monkeypatch.setattr(exp, "node", node)
    monkeypatch.setattr(exp, "archive", archive)
    monkeypatch.setattr(exp, "select_devices", select)
    monkeypatch.setattr(exp, "bench", lambda mode, name, c: groups.append((name, c)))
    monkeypatch.setattr(vlm, "SAMPLE_SHA", vlm.hashlib.sha256(b"sample").hexdigest())
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as pkg:
        for name, raw in [("eval_150.jsonl", b"sample"), ("sample_ids.json", b"[]")]:
            item = tarfile.TarInfo(name)
            item.size = len(raw)
            pkg.addfile(item, io.BytesIO(raw))
    exp.execute("local", "matrix", buffer.getvalue(), params)
    assert calls == [
        "upload",
        "wait-ports",
        "ttft",
        "rank",
        "client",
        "serve",
        "serve",
        "serve",
    ]
    assert groups == [
        ("split-27-1", 12),
        ("split-27-1", 24),
        ("split-18-10", 12),
        ("split-18-10", 24),
        ("split-24-4", 24),
    ]
    assert exp.recommendations["p99-12"] == [27, 1]
    assert exp.recommendations["p90-24"] == [24, 4]
    assert exp.phase == "finished"


@pytest.mark.parametrize("cap", ["16", "32", "1024"])
@pytest.mark.parametrize(("host", "mode"), [("55", "local"), ("53", "pair")])
def test_cpu_rank_does_not_autoload_torch_npu(tmp_path, cap, host, mode):
    root = tmp_path / "vlm-abcdef012345"
    (root / f"results/{mode}/ttft-14-14").mkdir(parents=True)
    for name, body in {
        "timeout": 'shift; exec "$@"',
        "docker": 'printf "%s\\n" "$@" > args; cat > rank.py',
    }.items():
        script = root / name
        script.write_text("#!/bin/sh\n" + body)
        script.chmod(0o755)
    node = Path(vlm.__file__).with_name("vlm_edge_node.sh")
    subprocess.run(
        ["bash", str(node), "rank", host, mode, cap],
        cwd=root,
        env=dict(os.environ, PATH=f"{root}:{os.environ['PATH']}"),
        timeout=5,
        check=True,
    )
    args = (root / "args").read_text().splitlines()
    assert args[-2:] == [host, cap]
    assert f"PP_TOPOLOGY={mode}" in args
    assert "TORCH_DEVICE_BACKEND_AUTOLOAD=0" in args
    assert "HF_HUB_OFFLINE=1" in args
    assert "--device" not in args and args[args.index("--network") + 1] == "none"
    compile((root / "rank.py").read_text(), "rank.py", "exec")


@pytest.mark.parametrize("new_cut", [False, True])
def test_pair_ttft_profiles_both_hosts_and_skips_controls(
    tmp_path, monkeypatch, new_cut
):
    params = dict(MATRIX, ttft=True, ttft_only_new=True)
    ctl.job(ID, params)
    for wrong in (
        {"ttft_only_new": 1},
        {"edgeshard": True},
        {"fixed_output_tokens": 5},
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, {**params, **wrong})
    with pytest.raises(ValueError):
        ctl.job(ID, dict(MATRIX, ttft_only_new=True))
    run = vlm.Experiment(tmp_path, "53", "55")
    launches, groups, archives = [], [], []
    other = [21, 7] if new_cut else [14, 14]

    def node(host, mode, action, *args, **kwargs):
        assert host == "53" and mode == "pair"
        if action == "wait-ports":
            return
        assert action == "rank" and args[0] == "1024"
        return json.dumps(
            dict(
                checkpoint="a" * 64,
                fractions=["1/7", "1/14"],
                cap=1024,
                rankings={
                    "p99-8": [dict(partition=[22, 6], p99=2)],
                    "p99-12": [dict(partition=[27, 1], p99=1)],
                    "p90-64": [dict(partition=[23, 5], p90=1)],
                    "p90-96": [dict(partition=other, p90=1)],
                },
            )
        ).encode()

    @contextmanager
    def launch(mode, action, split=vlm.EQUAL):
        launches.append((mode, action, split))
        yield

    monkeypatch.setattr(run, "node", node)
    monkeypatch.setattr(run, "running", launch)
    monkeypatch.setattr(run, "select_devices", lambda host, mode, device: device)
    monkeypatch.setattr(run, "bench", lambda *args: groups.append(args))
    monkeypatch.setattr(run, "archive", lambda *args: archives.append(args))
    run.eval_count = 150
    run.matrix(params)
    assert run.phase == "finished"
    assert run.devices == {"pair": {"53": "3", "55": "3"}}
    assert launches[0] == ("pair", "ttft", "14,14")
    assert archives[:2] == [
        (host, "pair-ttft", "results/pair/ttft-14-14") for host in ("53", "55")
    ]
    assert run.recommendations["p90-96"] == other
    if new_cut:
        assert groups == [("pair", "split-21-7", 96)]
    else:
        assert not groups and len(launches) == 1


def test_fixed_pp2_factorial_plans():
    params = dict(
        MATRIX,
        ttft=True,
        token_budget=8192,
        extra_input_tokens=0,
        fixed_output_tokens=16,
    )
    for budget in (8192, 16384):
        for extra in (0, 2048):
            for cap in (16, 32):
                ctl.job(
                    ID,
                    dict(
                        params,
                        token_budget=budget,
                        extra_input_tokens=extra,
                        fixed_output_tokens=cap,
                    ),
                )
    for update in (
        {"extra_input_tokens": False},
        {"extra_input_tokens": 1536},
        {"token_budget": "8192"},
        {"token_budget": 0},
        {"fixed_output_tokens": 15},
        {"ttft": False},
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, {**params, **update})


def test_measure_only_replays_exact_cells(tmp_path, monkeypatch):
    params = dict(
        MATRIX,
        measure_only=True,
        token_budget=8192,
        extra_input_tokens=2048,
        fixed_output_tokens=16,
        pair_lane=1,
        runs=[dict(layers=[19, 9], parallel=[12, 96])],
    )
    assert ctl.job(ID, params)["parameters"] == params
    for change in (
        dict(measure_only=1),
        dict(ttft=True),
        dict(edgeshard=True),
        dict(compare_edgeshard=True),
        dict(pair_lane=0),
        dict(extra_input_tokens=1),
        dict(fixed_output_tokens=15),
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, {**params, **change})
    for key in ("pair_lane", "token_budget", "extra_input_tokens", "devices"):
        with pytest.raises(ValueError):
            ctl.job(ID, {k: v for k, v in params.items() if k != key})

    exp = vlm.Experiment(tmp_path, "53", "55")
    measured, launches = [], []

    @contextmanager
    def launch(mode, action, split=vlm.EQUAL):
        launches.append((mode, action, split))
        yield

    monkeypatch.setattr(exp, "running", launch)
    monkeypatch.setattr(exp, "select_devices", lambda host, mode, device: device)
    monkeypatch.setattr(exp, "bench", lambda *args: measured.append(args))
    monkeypatch.setattr(exp, "archive", lambda *args: None)
    exp.run_matrix(params, "pair", ("53", "55"), params["devices"])
    assert measured == [("pair", "split-19-9", w) for w in (12, 96)]
    assert launches == [("local", "client", vlm.EQUAL), ("pair", "serve", "19,9")]


def test_extended_input_keeps_question_and_order():
    questions = [
        dict(id=i, split="train", question="原问题", source="text", prompt_sha256="old")
        for i in ("one", "two")
    ]
    raw = "\n".join(map(json.dumps, questions)).encode()
    extended = vlm.extended_rows(raw)
    assert extended == vlm.extended_rows(raw)
    rows = list(map(json.loads, extended.splitlines()))
    assert [r["id"] for r in rows] == ["one", "two"]
    assert rows[0]["question"] != rows[1]["question"]
    for row in rows:
        assert row["question"].endswith("原问题")
        assert row["question"].count("Station ") == 32
        assert "prompt_sha256" not in row


def test_locked_log_preview_cannot_abort_experiment(tmp_path, monkeypatch):
    exp = vlm.Experiment(tmp_path, "53", "55")

    def locked(*args):
        raise PermissionError

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(vlm.time, "sleep", lambda _: None)
    exp.publish("preview-tail.log", b"partial")
    with pytest.raises(PermissionError):
        exp.publish("final.json", b"important")


def pair_job(key, lane, head, peer):
    return ctl.job(
        f"job-plan-pair-{key}",
        dict(
            MATRIX,
            devices={"53": [head], "55": [peer]},
            pair_lane=lane,
            ttft=True,
            token_budget=8192,
            extra_input_tokens=2048,
            fixed_output_tokens=16,
        ),
    )


class DualProject(Project):
    def __init__(self):
        super().__init__()
        self.spec["jobs"] = []
        self.parallel: dict = {"jobs": [], "cancel": []}

    def contents(self, branch, path, etag=""):
        if branch == app.QUEUE and path == app.UP_TASKS:
            spec = getattr(self, "maintenance", {"jobs": [], "cancel": []})
            obj = response(json.dumps(spec).encode())
            return (None if etag == obj["sha"] else obj), obj["sha"]
        if branch == app.QUEUE and path == app.LINK_TASKS:
            spec = getattr(self, "links", {"jobs": [], "cancel": []})
            obj = response(json.dumps(spec).encode())
            return (None if etag == obj["sha"] else obj), obj["sha"]
        if branch == app.QUEUE and path in (app.PAIR_TASKS, app.COMPARISONS):
            spec = (
                self.parallel
                if path == app.PAIR_TASKS
                else getattr(self, "comparison", {"jobs": [], "cancel": []})
            )
            obj = response(json.dumps(spec).encode())
            return (None if etag == obj["sha"] else obj), obj["sha"]
        return super().contents(branch, path, etag)


def test_staged_link_probe_preserves_experiments_and_cannot_cancel():
    api = DualProject()
    experiment = pair_job("a", 1, 0, 3)
    api.parallel["jobs"] = [experiment]
    link = ctl.job(ID, {"action": "hccn_links", "host": "53", "cards": [2, 4, 7]})
    api.links = {"jobs": [link], "cancel": []}
    data, tag = app.read_managed_tasks(api, "")
    assert data == ([experiment, link], set())
    assert app.read_managed_tasks(api, tag)[0] is None
    api.links["cancel"] = [experiment["id"]]
    with pytest.raises(ValueError, match="read-only link probes"):
        app.read_managed_tasks(api, tag)
    api.links = {"jobs": [ctl.job(ID, MATRIX)], "cancel": []}
    with pytest.raises(ValueError, match="read-only link probes"):
        app.read_managed_tasks(api, tag)


def test_parallel_queue_validation():
    api = DualProject()
    for i in (0, 5, False, 1.0, "2"):
        with pytest.raises(ValueError):
            pair_job("bad", i, 0, 3)
    a = pair_job("a", 1, 0, 3)
    api.parallel["jobs"] = [a]
    data, tag = app.read_managed_tasks(api, "")
    assert data == ([a], set())
    assert app.read_managed_tasks(api, tag)[0] is None
    api.spec["cancel"].append(a["id"])
    assert app.read_managed_tasks(api, tag)[0] == ([a], {a["id"]})
    api.spec["jobs"] = [a]
    with pytest.raises(ValueError, match="Duplicate"):
        app.read_managed_tasks(api, tag)
    api.parallel["jobs"] = [ctl.job(ID, MATRIX)]
    with pytest.raises(ValueError, match="explicit"):
        app.read_managed_tasks(api, tag)


@pytest.mark.parametrize("second", [(1, 7, 7), (2, 0, 7), (2, 7, 3)])
def test_parallel_queue_reserves_ports_and_cards(tmp_path, second):
    api = DualProject()
    a = pair_job("a", 1, 0, 3)
    b = pair_job("b", *second)
    c = pair_job("c", 2, 7, 7)
    api.parallel["jobs"] = [a, b, c]
    m = app.Monitor(api, tmp_path, Immediate())
    m.release = {"protocol": 2}
    m.process_control()
    assert m.ready_jobs(0, True) == [a, c]
    assert m.ready_jobs(0, True, (a["parameters"],)) == [c]
    m.plan_jobs = [ctl.job(ID, MATRIX), c]
    assert m.ready_jobs(0, True) == [m.plan_jobs[0]]
    assert m.ready_jobs(0, True, (a["parameters"],)) == [c]


@pytest.mark.parametrize("n", [2, 4])
def test_pair_threads_keep_separate_receipts_and_refill(tmp_path, monkeypatch, n):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    api = DualProject()
    jobs = [pair_job(str(i), i, i - 1, 8 - i) for i in range(1, n + 1)]
    jobs.append(pair_job("next", n, 6, 1))
    api.parallel["jobs"] = jobs
    ids = [j["id"] for j in jobs]
    active = ids[:n]
    a, b, c = active[0], active[-1], ids[-1]
    entered = {k: Event() for k in ids}
    finish = {k: Event() for k in ids}

    def handle(cmd, folder, log):
        key = folder.name
        lane = json.loads((folder / "request.json").read_bytes())["parameters"][
            "pair_lane"
        ]
        exp = vlm.Experiment(tmp_path, "53", "55", job_dir=folder)
        exp.pair_lane = lane
        exp.status("pair-ttft-14-14-profiling")
        entered[key].set()
        assert finish[key].wait(15)
        exp.status("finished")
        return 0

    monkeypatch.setattr(app.worker, "stream_handler", handle)
    with ThreadPoolExecutor(max_workers=app.WORKERS) as pool:
        m = app.Monitor(api, tmp_path, pool)
        m.release = {"protocol": 2}
        m.due = dict.fromkeys(m.due, float("inf"))

        def run(fn, key):
            if not fn():
                getattr(m, key).result(timeout=5)
                assert fn()

        try:
            run(m.process_control, "control")
            run(m.poll, "checking")
            assert all(entered[key].wait(5) for key in active)
            snap = m.snapshot()
            assert snap["pair_lanes"] == 4
            assert snap["active_experiments"] == active
            assert snap["plans_waiting"] == [c]
            assert not m.can_switch()
            assert not entered[c].is_set()
            lives = snap["live_experiments"]
            assert len({r["run"] for r in lives.values()}) == n
            assert [
                (lives[k]["api_port"], lives[k]["master_port"]) for k in active
            ] == [vlm.PAIR_PORTS[i] for i in range(1, n + 1)]
            with (
                (tmp_path / "vlm.lock").open("a+b") as lock,
                pytest.raises(OSError),
            ):
                app.worker.lock_worker(lock)
            api.parallel["cancel"].append(b)
            run(m.process_control, "control")
            assert (tmp_path / b / "cancel.json").exists()
            assert not (tmp_path / a / "cancel.json").exists()
            finish[b].set()
            assert m.paired[b][1].result(timeout=5)["status"] == "passed"
            m.tick()
            if not m.paired.get(c):
                run(m.poll, "checking")
            assert entered[c].wait(5) and not m.paired[a][1].done()
            assert list(m.paired) == active[:-1] + [c]
            m.plan_jobs = []
            for key in active[:-1] + [c]:
                finish[key].set()
                assert m.paired[key][1].result(timeout=5)["status"] == "passed"
            m.tick()
            assert m.pair_lock is None and not m.paired
            with (tmp_path / "vlm.lock").open("a+b") as lock:
                app.worker.lock_worker(lock)
        finally:
            for marker in finish.values():
                marker.set()


def test_paired_device_wait_only_reads_inventory(tmp_path, monkeypatch):
    exp = vlm.Experiment(tmp_path, "53", "55")
    calls = []

    def check(host, mode, action):
        assert mode == "pair" and action == "check"
        calls.append(host)
        if len(calls) == 2:
            return b"No running processes found in NPU 6"
        return b"No running processes found in NPU 7"

    monkeypatch.setattr(exp, "node", check)
    monkeypatch.setattr(vlm.time, "sleep", lambda _: None)
    exp.wait_pair_cards({"53": [7], "55": [7]})
    assert calls == ["53", "55", "53", "55"]
    receipt = next(exp.out.glob("*-waiting-for-devices.json"))
    assert json.loads(receipt.read_bytes())["busy_hosts"] == ["55"]


def test_comparison_queue_rejects_mismatched_jobs():
    api = DualProject()
    d = pair_job("base", 1, 0, 3)
    p = dict(d["parameters"], runs=MATRIX["runs"][:1], compare_edgeshard=True)
    api.comparison = dict(jobs=[ctl.job(ID, p)], cancel=[])
    result, tag = app.read_managed_tasks(api, "")
    assert result == ([ctl.job(ID, p)], frozenset())
    assert app.read_managed_tasks(api, tag)[0] is None
    api.comparison["jobs"] = [d]
    with pytest.raises(ValueError, match="matched"):
        app.read_managed_tasks(api, tag)
    for delta in (
        dict(ttft_from="../a"),
        dict(prefill_from=3),
        dict(ttft_only_new=True),
        dict(compare_edgeshard=False),
        dict(runs=MATRIX["runs"]),
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, p | delta)


def test_deduplicate_by_cut_and_width():
    choices = {
        "p99-12": [25, 3],
        "p90-96": [19, 9],
        "latency": [27, 1],
        "throughput": [19, 9],
    }
    expected = {
        ((14, 14), 8),
        ((14, 14), 12),
        ((14, 14), 64),
        ((14, 14), 96),
        ((25, 3), 12),
        ((19, 9), 96),
        ((19, 9), 12),
        ((27, 1), 12),
        ((27, 1), 96),
    }
    rows = vlm.comparison_runs(choices, [])
    assert len(rows) == 4
    cells = [(tuple(r["layers"]), w) for r in rows for w in r["parallel"]]
    assert set(cells) == expected and len(cells) == 9
    old = [
        MATRIX["runs"][0],
        dict(layers=[25, 3], parallel=[12]),
        dict(layers=[19, 9], parallel=[96]),
    ]
    assert vlm.comparison_runs(choices, old) == [
        dict(layers=[27, 1], parallel=[12, 96]),
        dict(layers=[19, 9], parallel=[12]),
    ]
    choices.update(latency=[14, 14], throughput=[14, 14])
    assert vlm.comparison_runs(choices, old) == []


def test_parent_uses_matching_cards_cap_and_trace(tmp_path, monkeypatch):
    parent = "job-plan-complete"
    folder = tmp_path / parent
    folder.mkdir()
    exp = vlm.Experiment(tmp_path, "53", "55")
    exp.devices = {"pair": {"53": "0", "55": "3"}}
    exp.workload = dict(sample="x", token_budget=16384, eval_sha256="b" * 64)
    exp.fixed_output_tokens = 16
    cuts = {"p99-12": [25, 3], "p90-96": [19, 9]}
    rows = [
        MATRIX["runs"][0],
        dict(layers=[25, 3], parallel=[12]),
        dict(layers=[19, 9], parallel=[96]),
    ]
    rec = dict(
        run="vlm-abcdef012345",
        job_id=parent,
        source=vlm.SOURCE,
        data=vlm.DATA,
        phase="finished",
        head="53",
        eval_count=150,
        ignore_eos=True,
        fixed_output_tokens=16,
        npus=exp.devices,
        core_fractions=exp.core_fractions,
        unverified=[],
        runs=rows,
        recommendations=cuts,
        **exp.workload,
    )

    def save():
        app.worker.write_json(
            folder / "status.json", dict(id=parent, status="passed", experiment=rec)
        )

    save()
    rank = dict(
        checkpoint="a" * 64,
        cap=16,
        sample_sha256="b" * 64,
        token_budget=16384,
        fractions=exp.core_fractions.split(","),
        rankings={k: [dict(partition=v)] for k, v in cuts.items()},
    )
    app.worker.write_json(exp.out / (rec["run"] + "-ttft-ranking.json"), rank)

    def collect(mode, baseline):
        exp.recommendations.update(latency=[27, 1], throughput=[19, 9])

    monkeypatch.setattr(exp, "profiled_runs", collect)
    config = dict(runs=MATRIX["runs"][:1], ttft_from=parent)
    assert exp.comparison(config) == [
        dict(layers=[27, 1], parallel=[12, 96]),
        dict(layers=[19, 9], parallel=[12]),
    ]
    exp.fixed_output_tokens = 32
    with pytest.raises(ValueError, match="does not match"):
        exp.comparison(config)
    rec.update(
        checkpoint="a" * 64,
        prefill_from=None,
        recommendations={"latency": [27, 1], "throughput": [19, 9]},
    )
    save()
    exp.recommendations = {}

    def fresh(mode, baseline):
        exp.recommendations.update(cuts)
        exp.checkpoint = "a" * 64

    monkeypatch.setattr(exp, "ttft_runs", fresh)
    runs = exp.comparison(dict(prefill_from=parent, runs=config["runs"]))
    assert len(runs) == 4 and exp.comparison_info["prefill_from"] == parent
    exp.workload["token_budget"] = 8192
    exp.comparison(dict(prefill_from=parent, runs=config["runs"]))
    assert exp.comparison_info["prefill_from"] is None
    exp.workload["token_budget"] = 16384
    exp.devices = {"pair": {"53": "7", "55": "7"}}
    with pytest.raises(ValueError, match="does not match"):
        exp.previous_comparison(parent, prefill=True)


def test_spares_require_an_explicit_fresh_comparison():
    p = dict(
        pair_job("fresh", 2, 2, 6)["parameters"],
        runs=MATRIX["runs"][:1],
        compare_edgeshard=True,
        link_candidates={"53": [2, 0], "55": [6, 3]},
    )
    assert ctl.job(ID, p)["parameters"] == p
    for delta in (
        dict(ttft_from="job-plan-pair-parent"),
        dict(link_candidates={"53": [2], "55": [6, 3]}),
        dict(link_candidates={"53": [2, 2], "55": [6, 3]}),
        dict(link_candidates={"53": [2, 0], "55": [6, 9]}),
        dict(link_candidates={"53": [3, 0], "55": [6, 3]}),
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, p | delta)


def test_third_pair_needs_distinct_ports_and_available_physical_cards(tmp_path):
    api = DualProject()
    jobs = [
        pair_job(f"lane-{i}", i, h, p) for i, h, p in [(1, 0, 3), (2, 2, 6), (3, 4, 7)]
    ]
    api.parallel["jobs"] = jobs
    m = app.Monitor(api, tmp_path, Immediate())
    m.release = {"protocol": 2}
    m.process_control()
    assert m.ready_jobs(0, True) == jobs
    assert len({p for pair in vlm.PAIR_PORTS.values() for p in pair}) == 8
    second, third = (vlm.Experiment(tmp_path, "53", "55") for _ in range(2))
    args = {"link_candidates": {"53": [2, 4, 0], "55": [6, 7, 3]}}
    for exp in (second, third):
        exp.node = lambda h, *a: {
            "53": b"AVAILABLE 2\nAVAILABLE 4",
            "55": b"AVAILABLE 6\nAVAILABLE 7",
        }[h]
    with second.paired_cards(args) as a, third.paired_cards(args) as b:
        assert a == {"53": [2], "55": [6]}
        assert b == {"53": [4], "55": [7]}


def test_measure_length_trial():
    trial = dict(chunk=320, eval=[12] * 150, warmup=[8] * 100)
    params = dict(
        MATRIX,
        measure_only=True,
        token_budget=2048,
        length_trial=trial,
        pair_lane=1,
        fixed_output_tokens=1,
        extra_input_tokens=0,
    )
    assert ctl.job(ID, params)["parameters"] == params
    for bad in (
        dict(chunk=2048),
        dict(chunk=-1),
        dict(eval=[False] * 150),
        dict(eval=[71] * 150),
        dict(warmup=[0] * 150),
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, params | {"length_trial": trial | bad})
    for invalid in (
        dict(extra_input_tokens=2048),
        dict(token_budget=1234),
        dict(fixed_output_tokens=1024),
        dict(ttft=True),
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, params | invalid)
    with pytest.raises(ValueError):
        ctl.job(ID, {k: v for k, v in params.items() if k != "measure_only"})
    rows = [dict(id=i, split="x", source="text", question="q") for i in range(2)]
    raw = "\n".join(map(json.dumps, rows)).encode()
    a, b = map(json.loads, vlm.extended_rows(raw, [0, 3]).splitlines())
    assert a == rows[0] and b["question"].count("Station ") == 3
    with pytest.raises(ValueError):
        vlm.extended_rows(raw, [1])
    path = f"{vlm.ENTRY}/start_hetero_pp.py"
    cmd = b'    peer_profile_command = [*command, "--headless", "--seed", "7"]'
    source = vlm.canonical_source({path: ("100644", cmd)})
    changed, digest = vlm.length_trial_source(source, 320)
    entries = vlm.source_entries(changed)
    assert digest == vlm.source_digest(entries)
    assert b'"--long-prefill-token-threshold", "320"' in entries[path][1]
    with pytest.raises(ValueError):
        vlm.length_trial_source(vlm.canonical_source({path: ("100644", b"x")}), 320)


def test_qwen_exact_length_trial():
    raw = b'{"id":1,"split":"x","source":"text","question":"hi"}\n'
    assert vlm.extended_rows(raw, [0], tokens=True) == raw
    assert vlm.extended_rows(raw, [128], tokens=True) == vlm.extended_rows(raw, [2])
    for n in (1, 2, 63, 64, 65, 127, 128, 129, 3551, 4480):
        question = json.loads(vlm.extended_rows(raw, [n], tokens=True))["question"]
        assert question.endswith("hi")
        assert (
            len(question)
            - len(json.loads(vlm.extended_rows(raw, [n // 64]))["question"])
            == n % 64
        )

    trial = dict(unit="tokens", chunk=256, warmup=[3000] * 100, eval=[3551] * 150)
    params = dict(
        MATRIX,
        measure_only=True,
        token_budget=1024,
        length_trial=trial,
        pair_lane=1,
        fixed_output_tokens=32,
        extra_input_tokens=0,
    )
    assert ctl.job(ID, params)["parameters"] == params
    for invalid in (dict(unit="x"), dict(warmup=[4481] * 100), dict(eval=[True] * 150)):
        with pytest.raises(ValueError):
            ctl.job(ID, params | {"length_trial": trial | invalid})


def test_frozen_sow_eval_order(monkeypatch):
    indices = list(range(399, 249, -1))
    trial = dict(unit="tokens", chunk=0, warmup=[0] * 100, eval=[0] * 150)
    params = dict(
        MATRIX,
        measure_only=True,
        token_budget=16384,
        length_trial=trial | dict(eval_indices=indices),
        pair_lane=1,
        fixed_output_tokens=32,
        extra_input_tokens=0,
    )
    assert ctl.job(ID, params)["parameters"] == params
    for bad in (
        None,
        indices[:-1],
        [0] * 150,
        *([v] + indices[1:] for v in (-1, 400, True)),
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, params | {"length_trial": trial | dict(eval_indices=bad)})
    lines = [json.dumps({"id": i}).encode() for i in range(400)]
    monkeypatch.setattr(vlm, "eval_lines", lambda _: lines)
    raw, ids = vlm.sample_150(b"", indices)
    assert ids == indices
    assert raw.splitlines() == [lines[i] for i in indices]


def test_single_host_length_trial(tmp_path, monkeypatch):
    params = dict(
        MATRIX,
        topology="local",
        local_host="55",
        devices={"55": [0, 1]},
        measure_only=True,
        token_budget=2048,
        extra_input_tokens=0,
        fixed_output_tokens=1,
        core_fractions="1/7,1/14",
        length_trial=dict(
            chunk=320, eval=[0] * 120 + [40] * 30, warmup=[0] * 80 + [40] * 20
        ),
        runs=[
            dict(layers=[14, 14], parallel=[64, 8, 16, 32]),
            dict(layers=[19, 9], parallel=[96, 12, 24, 48]),
        ],
    )
    assert ctl.job(ID, params)["parameters"] == params
    for change in (
        dict(pair_lane=1),
        dict(ttft=True),
        dict(devices={"55": [0]}),
        dict(devices={"53": [0, 1]}),
        dict(devices={"55": [0, 0]}),
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, params | change)
    for missing in ("devices", "measure_only", "length_trial"):
        with pytest.raises(ValueError):
            ctl.job(ID, {k: v for k, v in params.items() if k != missing})
    exp = vlm.Experiment(tmp_path, "53", "55")
    selected = []
    measured = []

    @contextmanager
    def launch(mode, action, split=vlm.EQUAL):
        assert mode == "local" and exp.head == "55"
        yield

    def choose(host, mode, ids):
        selected.append((host, mode, ids))
        return ids

    monkeypatch.setattr(exp, "select_devices", choose)
    monkeypatch.setattr(exp, "running", launch)
    monkeypatch.setattr(exp, "bench", lambda *args: measured.append(args))
    monkeypatch.setattr(exp, "archive", lambda *args: None)
    exp.matrix(params)
    assert selected == [("55", "local", "0,1")]
    assert measured == [("local", "split-14-14", x) for x in (64, 8, 16, 32)] + [
        ("local", "split-19-9", x) for x in (96, 12, 24, 48)
    ]
    params.update(
        profile_after=True,
        core_fractions="1/6,1/14",
        runs=[
            dict(layers=[14, 14], parallel=[16]),
            dict(layers=[27, 1], parallel=[24]),
        ],
    )
    assert ctl.job(ID, params)["parameters"] == params
    with pytest.raises(ValueError):
        ctl.job(ID, params | {"profile_after": 1})
    with pytest.raises(ValueError):
        ctl.job(ID, MATRIX | {"profile_after": True})
    measured.clear()
    sequence = []

    @contextmanager
    def record(mode, action, split=vlm.EQUAL):
        sequence.append((action, split))
        yield

    def read(path, mode, digest, fractions, *, head, settings):
        assert mode == "local" and head == "55"
        assert fractions == "1/6,1/14" and exp.plans[mode] == "14,14"
        assert settings == exp.workload
        return "27,1", "a" * 64

    monkeypatch.setattr(exp, "running", record)
    monkeypatch.setattr(exp, "node", lambda *args, **kwargs: None)
    monkeypatch.setattr(vlm, "read_profile", read)
    exp.matrix(params)
    assert sequence == [
        ("client", vlm.EQUAL),
        ("serve", "14,14"),
        ("serve", "27,1"),
        ("profile", "14,14"),
    ]
    assert measured == [("local", "split-14-14", 16), ("local", "split-27-1", 24)]
    assert exp.recommendations["latency"] == [27, 1]


@pytest.mark.parametrize("complete", [False, True])
def test_recover_equal_profile_never_repeats_benchmarks(
    tmp_path, monkeypatch, complete
):
    parent = "job-plan-local-001"
    params = dict(
        MATRIX,
        topology="local",
        local_host="55",
        devices={"55": [6, 7]},
        measure_only=True,
        token_budget=16384,
        extra_input_tokens=0,
        fixed_output_tokens=32,
        core_fractions="1/6,1/14",
        length_trial=dict(chunk=0, eval=[0] * 150, warmup=[0] * 100),
        runs=[],
        profile_after=True,
        recover_profile_from=parent,
    )
    assert ctl.job(ID, params)["parameters"] == params
    for invalid in (
        dict(runs=MATRIX["runs"]),
        dict(profile_after=False),
        dict(recover_profile_from="../other"),
    ):
        with pytest.raises(ValueError):
            ctl.job(ID, params | invalid)
    exp = vlm.Experiment(tmp_path, "53", "55")
    exp.workload = dict(token_budget=16384)
    (tmp_path / parent).mkdir()
    record = dict(
        job_id=parent,
        phase="failed",
        failed_step="local-profile-14-14-profiling",
        run="vlm-123456abcdef",
        head="55",
        source=exp.source,
        npus={"local": {"55": "6,7"}},
        core_fractions="1/6,1/14",
        token_budget=16384,
    )
    old = tmp_path / parent / "experiment.json"
    old.write_text(json.dumps(record))
    sequence = []

    @contextmanager
    def launch(mode, action, split=vlm.EQUAL):
        sequence.append((mode, action, split))
        yield

    def read(path, *args, **kwargs):
        if path.name == "previous-profile.tar.gz" and not complete:
            raise ValueError("missing profile_exit.json")
        return "27,1", "a" * 64

    monkeypatch.setattr(exp, "select_devices", lambda host, mode, ids: ids)
    monkeypatch.setattr(exp, "node", lambda *a, **k: None)
    monkeypatch.setattr(exp, "remote", lambda *a, **k: b"archive")
    monkeypatch.setattr(exp, "archive", lambda *a, **k: None)
    monkeypatch.setattr(exp, "running", launch)
    monkeypatch.setattr(vlm, "read_profile", read)
    exp.matrix(params)
    assert sequence == ([] if complete else [("local", "profile", "14,14")])
    assert exp.recommendations["latency"] == [27, 1]
    assert bool(exp.comparison_info.get("recovered_from")) is complete
    old.write_text(json.dumps(record | {"core_fractions": "1/7,1/14"}))
    with pytest.raises(ValueError, match="Mismatched"):
        exp.matrix(params)


def test_read_only_pp4_archive(tmp_path):
    params = {"action": "pp4_archive", "host": "53"}
    ctl.job(ID, params)
    for invalid in [dict(params, host="55"), dict(params, path="/")]:
        with pytest.raises(app.ApiError):
            ctl.job(ID, invalid)
    root = tmp_path / "hetero_pp_head_20261126_171205_abc123"
    (root / "start").mkdir(parents=True)
    plan = {"stages": [{"layers": 12}] * 4}
    (root / "start/plan.json").write_text(json.dumps(plan))
    data = root / "profiles/edgeshard_20261126_091303_xx"
    data.mkdir(parents=True)
    (data / "model_config.json").write_text('{"num_hidden_layers":48,"secret":"XYZ"}')
    row = {
        "pp_size": 4,
        "num_tokens": 4300,
        "num_ctx_tokens": 4296,
        "num_generation_tokens": 4,
        "is_warmup": False,
        "compute_ms": 40,
        "send_ms": 7,
        "batch_shape": [{"secret": "XYZ"}],
        "layer_compute_ms": {"12": 3},
    }
    (data / "pp_stage_pp1_tp0.jsonl").write_text(
        json.dumps(dict(row, is_warmup=True)) + "\n" + json.dumps(row) + "\n"
    )
    (data / "pp_stage_pp3_tp0.jsonl").symlink_to(data / "pp_stage_pp1_tp0.jsonl")
    script = Path(app.__file__).with_name("experiment_status.sh").read_text()
    reader = script.split("<<'ARCHIVE'\n")[1].split("\nARCHIVE\n")[0]
    out = subprocess.check_output([sys.executable, "-I", "-c", reader], cwd=tmp_path)
    parts = [line.split()[-1] for line in out.splitlines()[2:]]
    raw = gzip.decompress(b"".join(binascii.a2b_base64(p) for p in parts))
    info = json.loads(raw)
    assert b"XYZ" not in raw and not info["errors"]
    (profile,) = info["profiles"]
    (stage,) = profile["stages"]
    assert profile["nl"] == 48 and stage["warm"] == stage["n"] == 1
    assert stage["rows"][0][1] == 4300


def port_request(**kwargs):
    return ctl.job(
        "job-plan-port-test",
        dict(
            {
                "action": "hccn_up",
                "host": "53",
                "cards": [2, 3, 7],
                "expires": int(app.time.time()) + 1000,
            },
            **kwargs,
        ),
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"host": "55"},
        {"cards": []},
        {"cards": [2, 2]},
        {"cards": [6]},
        {"cards": [2.0]},
        {"cards": [True]},
        {"cards": ["7"]},
        {"expires": True},
        {"command": "down"},
    ],
)
def test_port_allowlist(fields):
    with pytest.raises(ValueError):
        port_request(**fields)


def test_pp4_network_is_fixed_and_serial(tmp_path, monkeypatch):
    request = ctl.job(ID, {"action": "pp4_network"})
    for extra in ({"host": "55"}, {"port": 80}, {"command": "other"}):
        with pytest.raises(ValueError, match="no parameters"):
            ctl.job(ID, {"action": "pp4_network", **extra})
    api = DualProject()
    api.spec["jobs"] = [request]
    monitor = app.Monitor(api, tmp_path, Immediate())
    monitor.release = {"protocol": 2}
    assert monitor.process_control()
    assert monitor.ready_jobs(2, False) == []
    assert monitor.ready_jobs(2, True, [pair_job("a", 1, 0, 3)["parameters"]]) == []
    assert monitor.ready_jobs(0, True) == [request]
    monkeypatch.setattr(ctl, "read_status", lambda _: {"project_tasks": 1})
    with pytest.raises(ValueError, match="PP4 network worker"):
        ctl.change("repo", item=request)


def test_pp4_network_waits_for_own_listener(tmp_path, monkeypatch):
    exp = vlm.Experiment(tmp_path, "a", "b")
    calls = []

    def fake_ssh(node, cmd):
        role = cmd.split()[-1]
        calls.append((node, role))
        code = "import sys; sys.stdin.buffer.read(); print('PP4_READY')"
        if role == "pinned":
            code = "import sys; sys.stdin.buffer.read(); sys.exit(1)"
        return [sys.executable, "-c", code]

    script = Path(app.__file__).with_name("experiment_status.sh").read_text()
    probe = script.split("<<'PP4_CHECK'\n")[1].split("\nPP4_CHECK\n")[0]
    compile(probe, "<PP4_CHECK>", "exec")
    monkeypatch.setattr(exp, "command", fake_ssh)
    assert exp.check_pp4_network() == 1
    assert calls == [
        ("53", "listen"),
        ("55", "connect"),
        ("55", "listen"),
        ("53", "connect"),
        ("55", "pinned"),
    ]


def test_port_maintenance_is_serial(tmp_path):
    api = DualProject()
    request = port_request()
    api.maintenance = {"jobs": [request], "cancel": []}
    m = app.Monitor(api, tmp_path, Immediate())
    m.release = {"protocol": 2}
    assert m.process_control()
    assert m.ready_jobs(2, False) == []
    assert m.ready_jobs(2, True, [pair_job("a", 1, 0, 3)["parameters"]]) == []
    assert m.ready_jobs(0, True) == [request]
    with pytest.raises(app.ApiError):
        app.validate_query(request["parameters"])
    api.spec["jobs"] = [request]
    with pytest.raises(ValueError, match="maintenance queue"):
        app.read_managed_tasks(api, {})


def test_port_expiry_and_lock(tmp_path, monkeypatch):
    calls = []

    def record_call(*args):
        calls.append(args)
        return 0

    monkeypatch.setattr(app.worker, "stream_handler", record_call)
    folder = tmp_path / "request"
    folder.mkdir()
    app.worker.write_json(folder / "status.json", {"id": "job-plan-port-test"})
    assert app.run_job(folder, port_request(expires=1))["status"] == "failed"
    with (tmp_path / "vlm.lock").open("a+b") as lock:
        app.worker.lock_worker(lock)
        assert app.run_job(folder, port_request())["status"] == "failed"
    assert not calls
    assert app.run_job(folder, port_request())["status"] == "passed"
    assert len(calls) == 1


def test_port_cli_preview(monkeypatch):
    cmd = [sys.executable, ctl.__file__, "link-up", ID, "--cards", "2", "3"]
    task = json.loads(subprocess.check_output(cmd))["item"]
    assert task["parameters"]["cards"] == [2, 3]
    monkeypatch.setattr(ctl, "read_status", lambda _: {"project_tasks": 1})
    with pytest.raises(ValueError, match="link-up worker"):
        ctl.change("unused", item=task)


@pytest.mark.skipif(not shutil.which("pwsh"), reason="PowerShell unavailable")
@pytest.mark.parametrize("mode", ["good", "busy", "unhealthy", "no-change", "denied"])
def test_port_bring_up_ssh(tmp_path, mode):
    tools = Path(app.__file__).parent
    handler = tmp_path / "experiment_worker_handler.ps1"
    shutil.copy(tools / handler.name, handler)
    sh = tools / "experiment_status.sh"
    # This fixture never calls a real NPU, SSH or sudo.
    fake = sh.read_text().replace("/usr/bin/hccn_tool", "./hccn_tool")
    (tmp_path / sh.name).write_text(fake)
    app.worker.write_json(tmp_path / "request.json", port_request())
    for cmd, body in {
        "ssh.exe": r"""
if [ "$1" = -G ]; then echo 'hostname 141.147.135.53'; exit; fi
case "$*" in *"experiment-head tr "*"bash -s -- link_up 53 2,3,7") ;; *) exit 10 ;; esac
tr -d '\015' | bash -s -- link_up 53 2,3,7
""",
        "hostname": "echo npu-53",
        "timeout": 'shift; exec "$@"',
        "sleep": "exit 0",
        "sudo": "exit 1",
        "npu-smi": """
for i in 2 3 7; do
    state=OK
    if [ "$MODE" = unhealthy ]; then state=WARN; fi
    echo "| $i 910B4-1 | $state | 100 40 0 / 0 |"
    echo "| 0 | 0000:41:00.0 | 0 0 / 0 3196 / 65536 |"
    if [ "$MODE" != busy ]; then echo "| No running processes found in NPU $i |"; fi
done
""",
        "hccn_tool": """
echo "$@" >> calls
case "$3 $4" in
  "-link -g")
    if [ "$2" = 3 ] || [ -f "$2.up" ]; then echo 'link status: UP'
    else echo 'link status: DOWN'; fi ;;
  "-link -s")
    [ "$5" = up ] || exit 2
    if [ "$MODE" = denied ]; then exit 1; fi
    if [ "$MODE" = good ]; then touch "$2.up"; fi ;;
  "-speed -g") echo 'Speed: 100000 Mb/s' ;;
  *) exit 3 ;;
esac
""",
    }.items():
        file = tmp_path / cmd
        file.write_text("#!/bin/sh\n" + body)
        file.chmod(0o700)
    proc = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(handler),
            str(tmp_path),
            str(tmp_path / "request.json"),
            str(tmp_path),
        ],
        env=dict(
            os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"], MODE=mode
        ),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == (0 if mode == "good" else 1), (proc.stdout, proc.stderr)
    calls = (tmp_path / "calls").read_text().splitlines()
    writes = [c for c in calls if " -s " in c]
    if mode in ("busy", "unhealthy"):
        assert not writes
    else:
        assert writes == ["-i 2 -link -s up", "-i 7 -link -s up"]
        assert calls.count("-i 7 -link -g") >= 2
        assert (
            "after=UP" in proc.stdout if mode == "good" else "after=DOWN" in proc.stdout
        )


def test_pp4_collective_requires_both_receipts(tmp_path, monkeypatch):
    exp = vlm.Experiment(tmp_path, "a", "b")

    def fake_ssh(node, cmd):
        assert cmd.endswith(f"pp4-network-only {node} pair")
        return [node]

    def run(cmd, input, **kwargs):
        assert b'pp4-gloo-probe)' in input
        out = b"PP4_GLOO_OK\n" if cmd[0] in verified else b"no response"
        return vlm.subprocess.CompletedProcess(cmd, 0, stdout=out)

    verified = {"53"}
    monkeypatch.setattr(exp, "command", fake_ssh)
    monkeypatch.setattr(vlm.subprocess, "run", run)
    assert exp.check_pp4_collective() == 1
    verified.add("55")
    assert exp.check_pp4_collective() == 0
