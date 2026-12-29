# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import io
import json
import os
import subprocess
import tarfile
from contextlib import contextmanager
from itertools import product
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

    def mock_node(host, mode, action, args="", timeout=90, *, log=None):
        if action == "plan":
            return '{"stages":[{"layers":22},{"layers":6}]}'
        if action == "check":
            return FREE
        if action == "probe":
            return b"NPU_OPEN_OK"
        assert host == "53" and action == "bench"
        label_width, part = args.rsplit(" ", 1)
        benchmarks.append((mode, label_width, part))
        assert log.name == f"{mode}-{args.replace(' ', '-')}.log"
        return b"100 / 100 / 0" if part == "warmup" else b"400 / 400 / 0"

    monkeypatch.setattr(run, "running", mock_launch)
    monkeypatch.setattr(run, "node", mock_node)
    monkeypatch.setattr(run, "upload", lambda *_: None)
    monkeypatch.setattr(run, "archive", lambda *_: None)
    run.execute()
    assert phases[:2] == [("local", "profile", "14,14"), ("pair", "profile", "14,14")]
    assert phases[-1] == ("pair", "serve", "22,6")
    assert len(benchmarks) == 24 and len(set(benchmarks)) == 24
    assert [r[2] for r in benchmarks] == ["warmup", "eval"] * 12
    assert [r[:2] for r in benchmarks[::2] if r[1].startswith("edge")] == [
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
    probe = cmd[:3] + ["55", "local", "3,5", "14,14"]
    variant = dict(env, VNPU55="1000,950,900")
    virtual = subprocess.check_output(probe, cwd=work, env=variant, text=True)
    assert "--vnpu-fractions 1/2,1/4 --create-vnpus" in virtual
    assert "--simulate-hbm-bandwidth 1000,950,900" in virtual
    assert "--transport gloo" in virtual and "--npu-core-fractions" not in virtual
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.check_output(cmd, cwd=work, env=variant)
    assert "--pp-size 2 --transport hccl" in call
    assert "--npu-core-fractions 1/7,1/14" in call
    assert ("--peer" in call) == (mode == "pair")
    env["NPU_CORE_FRACTIONS"] = "1/4,1/14"
    call = subprocess.check_output(cmd, cwd=work, env=env, text=True, timeout=10)
    assert "--npu-core-fractions 1/4,1/14" in call
    cmd[2] = "serve"
    call = subprocess.check_output(cmd, cwd=work, env=env, text=True, timeout=10)
    assert "--npu-core-fractions 1/4,1/14" in call
    assert "--profile" not in call
    for action in ("profile", "serve"):
        cmd[2] = action
        call = subprocess.check_output(
            cmd, cwd=work, env=env | {"NPU_CORE_FRACTIONS": "1/6,1/14"}, text=True
        )
        assert "--npu-core-fractions 1/6,1/14" in call

    if mode == "pair":
        for name in ("train", "eval"):
            (work / f"{name}_bench.jsonl").write_bytes(b"data")
        digest = hashlib.sha256(b"data").hexdigest()
        (work / "bench.conf").write_text(f"16384 2048 {digest} {digest}\n")
        for lane, action in product((2, 4), ("ttft", "profile", "serve")):
            api, master = v.PAIR_PORTS[lane]
            (work / "pair.ports").write_text(f"{api} {master}\n")
            cmd[2] = action
            args = cmd + (["16"] if action == "ttft" else [])
            call = subprocess.check_output(args, cwd=work, env=env, text=True)
            assert f"--api-port {api} --master-port {master}" in call
            assert "--max-num-batched-tokens 16384" in call
            assert "--num-gpu-blocks-override 3456" in call
            assert "--max-model-len 4608" in call
            if action == "profile":
                assert "--profile --profile-dataset" in call
                assert "train_bench.jsonl" in call and "--output-tokens" not in call
            if action == "ttft":
                assert "--output-tokens 16" in call and "train_bench.jsonl" in call
        (work / "pair.ports").write_text("18387 29687\n")
        assert subprocess.run(cmd, cwd=work, env=env).returncode == 2
        (work / "pair.ports").write_text("18387 29987\n")
        (work / "eval_bench.jsonl").write_bytes(b"wrong")
        with pytest.raises(subprocess.CalledProcessError):
            subprocess.check_call(cmd, cwd=work, env=env)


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


@pytest.mark.parametrize("error", [None, "53", "55"])
def test_headless_peer_is_stopped_after_head_plan(tmp_path, monkeypatch, error):
    run = v.Experiment(tmp_path, "53", "55")
    calls = []
    step = 0

    class Child:
        def __init__(self, command, stdout, **kwargs):
            self.host = command[-2]
            stdout.write(b"live logs")
            stdout.flush()

        def poll(self):
            if not step:
                return None
            if self.host == error:
                return 1
            if self.host == "53" and error != "55":
                return 0
            return None

        def wait(self, timeout):
            assert ("stop", self.host) in calls
            return 0

    def tick(seconds):
        nonlocal step
        step += 1
        assert step == 1, "controller waited for a persistent peer"

    def node(host, mode, action, args="", timeout=90):
        calls.append((action, host))
        if action == "plan":
            return b'{"stages":[{"layers":27},{"layers":1}]}'

    monkeypatch.setattr(v.time, "sleep", tick)
    monkeypatch.setattr(v.subprocess, "Popen", Child)
    monkeypatch.setattr(run, "node", node)
    monkeypatch.setattr(run, "select_devices", lambda *_: "3")
    monkeypatch.setattr(run, "archive", lambda *_: None)
    if error:
        with pytest.raises(RuntimeError, match="failed"):
            run.profile("pair")
        assert ("plan", "53") not in calls
        assert not run.plans
    else:
        run.profile("pair")
        assert calls[0] == ("plan", "53")
        assert run.plans == {"pair": "27,1"}
    assert calls[-2:] == [("stop", "55"), ("stop", "53")]
    assert len(list(run.out.glob("*-tail.log"))) == 2
    assert len(list(run.out.glob("*-14-14-??.log"))) == 2


def test_resume_preserves_cards_and_requires_verified_head_plans(tmp_path, monkeypatch):
    run = v.Experiment(tmp_path, "53", "55")
    parent = tmp_path / "job-previous"
    parent.mkdir()
    report = dict(
        job_id=parent.name,
        run="vlm-0123456789ab",
        source=v.SOURCE,
        data=v.DATA,
        phase="failed",
        failed_step="pair-profiling",
        npus={"local": {"53": "3,5"}, "pair": {"53": "3", "55": "3"}},
    )
    (parent / "experiment.json").write_text(json.dumps(report))
    params = {"resume_from": parent.name, "archives": {}}
    for mode, kind, peer in (("local", "profile", "53"), ("pair", "diagnostics", "55")):
        path = run.out / f"{report['run']}-{mode}-{kind}-53.tar.gz"
        objects = {
            "profile_exit.json": dict(
                role="head", returncode=0, profile_and_planning_completed=True
            ),
            "profile_manifest.json": dict(
                complete=True,
                transport="native_hccl",
                workload=dict(dataset_sha256=v.HASHES["train_600.jsonl"], max_tokens=1),
                startup_reports=[dict(checkpoint_sha256="a" * 64)] * 2,
            ),
            "recommended_hetero_plan.json": dict(
                stages=[
                    dict(layers=22, node_ip="141.147.135.53", npu_core_fraction="1/7"),
                    dict(
                        layers=6,
                        node_ip="141.147.135." + peer,
                        npu_core_fraction="1/14",
                    ),
                ]
            ),
        }
        with tarfile.open(path, "w:gz") as archive:
            for name, obj in objects.items():
                item = tarfile.TarInfo("profile/" + name)
                payload = json.dumps(obj).encode()
                item.size = len(payload)
                archive.addfile(item, io.BytesIO(payload))
        params["archives"][mode] = hashlib.sha256(path.read_bytes()).hexdigest()

    def node(host, mode, action, args="", timeout=90):
        if action == "check":
            return b"No running processes found in NPU 0\n" + FREE
        assert action == "probe" and args in {"3", "5"}
        return b"NPU_OPEN_OK\n"

    monkeypatch.setattr(run, "node", node)
    run.resume_profiles(params)
    assert run.devices == report["npus"]
    assert run.plans == {"local": "22,6", "pair": "22,6"}
    assert run.checkpoint == "a" * 64
    with pytest.raises(RuntimeError, match="unavailable"):
        run.select_devices("55", "pair", "7")
    params["archives"]["pair"] = "0" * 64
    with pytest.raises(ValueError, match="archive mismatch"):
        run.resume_profiles(params)


@pytest.mark.parametrize("part,total", [("warmup", 100), ("eval", 400)])
def test_bench_node_runs_exactly_one_part(tmp_path, part, total):
    work = tmp_path / "vlm-123456abcdef"
    work.mkdir()
    for tool, body in {"timeout": 'shift; exec "$@"', "docker": 'echo "$@"'}.items():
        path = work / tool
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)
    node = Path(v.__file__).with_name("vlm_edge_node.sh")
    command = ["bash", str(node), "bench", "53", "pair", "edge", "96", part]
    env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}")
    cmd = subprocess.check_output(command, cwd=work, env=env, text=True, timeout=5)
    assert cmd.count("exec vlm-123456abcdef-eval ") == 1
    assert f"--parallel 96 --number {total} --warmup-num 0" in cmd
    assert f"--dataset-path /results/{part}.jsonl --max-tokens 1024" in cmd
    assert f"--output-dir /results/pair-edge-96-{part}" in cmd
    invalid = subprocess.run(
        [*command[:-1], "both"], cwd=work, env=env, capture_output=True, timeout=5
    )
    assert invalid.returncode and not invalid.stdout


@pytest.mark.parametrize(
    "eval_log,verified",
    [
        (b"100%| 400/400\r", False),
        (b"| Total / Success / Failed | 400 / 399 / 1 |\n", False),
        (b"| 100 / 100 / 0 |\n", False),
        (b"| 400 / 400 / 0 |\r\n", True),
        ("│ 400 / 400 / 0 │\n100%| 400/400\r".encode(), True),
    ],
)
def test_bench_streams_before_completion_and_checks_each_summary(
    tmp_path, monkeypatch, eval_log, verified
):
    from tools.experiment_api import live_snapshot

    job = tmp_path / "job-active"
    job.mkdir()
    exp = v.Experiment(tmp_path, "53", "55", job_dir=job)
    exp.service_logs = ["pair-serve-27-1-53.log", "pair-serve-27-1-55.log"]
    for log in exp.service_logs:
        (exp.work / log).write_bytes(b"serving")
    phases = []

    def ssh(cmd, stdout, **kwargs):
        assert kwargs["timeout"] == 7250
        part = cmd[-1].split()[-1]
        total = 100 if part == "warmup" else 400
        stdout.write(f"15%| {total * 15 // 100}/{total}".encode())
        stdout.flush()
        live = live_snapshot(tmp_path, job.name)
        phases.append(live["phase"])
        assert live["expected"] == total
        assert live["progress"]["completed"] == total * 15 // 100
        assert len(live["logs"]) == 3
        stdout.write(b"\r\n")
        stdout.write(b"| 100 / 100 / 0 |\n" if part == "warmup" else eval_log)

    def wait_ssh(cmd, path, timeout):
        with path.open("wb") as output:
            ssh(cmd, output, timeout=timeout)
        return path.read_bytes()

    monkeypatch.setattr(exp, "wait_ssh", wait_ssh)
    monkeypatch.setattr(exp, "archive", lambda *_: None)
    exp.bench("pair", "edge", 96)
    assert phases == ["pair-edge-96-warmup", "pair-edge-96-eval"]
    receipt = json.loads((job / "experiment.json").read_bytes())
    assert receipt["counts_verified"] is verified
    assert exp.unverified == ([] if verified else ["pair-edge-96"])
    assert next(exp.out.glob("*-edge-96.log")).read_bytes().endswith(eval_log)


def test_dropped_eval_keeps_both_logs(tmp_path, monkeypatch):
    run = v.Experiment(tmp_path, "53", "55")

    def ssh(cmd, stdout, **kwargs):
        if cmd[-1].endswith("warmup"):
            stdout.write(b"100 / 100 / 0")
        else:
            stdout.write(b"partial eval")
            raise subprocess.TimeoutExpired(cmd, 7250)

    monkeypatch.setattr(v.subprocess, "run", ssh)
    with pytest.raises(subprocess.TimeoutExpired):
        run.bench("local", "equal", 8)
    assert (
        next(run.out.glob("*failed.log")).read_bytes() == b"100 / 100 / 0\npartial eval"
    )
    assert not list(run.out.glob("*recorded.json"))


def test_fixed150_guard(tmp_path, monkeypatch):
    run = v.Experiment(tmp_path, "53", "55")
    run.eval_count = 150
    calls = []

    def node(host, mode, action, args, **kw):
        calls.append(args)
        return b"100 / 100 / 0" if args.endswith("warmup") else b"150 / 150 / 0"

    monkeypatch.setattr(run, "node", node)
    monkeypatch.setattr(run, "archive", lambda *args: None)
    run.bench("local", "equal", 8)
    assert calls == ["equal 8 warmup", "equal 8 eval 150"]
    assert run.unverified == []
    assert (
        json.loads(next(run.out.glob("*recorded.json")).read_bytes())["eval_sha256"]
        == v.SAMPLE_SHA
    )
    job = dict(
        commit=v.SOURCE,
        parameters=dict(
            action="vlm_edgeshard",
            topology="both",
            stage="resume",
            eval_count=150,
            resume_from="job-old",
            archives={"local": "1" * 64, "pair": "2" * 64},
        ),
    )
    assert v.validate_job(job)["eval_count"] == 150
    job["parameters"]["eval_count"] = 151
    with pytest.raises(ValueError):
        v.validate_job(job)


def test_fixed_sample_resume_only_missing_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "SAMPLE_SHA", hashlib.sha256(b"test").hexdigest())
    parent = tmp_path / "job-previous"
    parent.mkdir()
    previous = v.Experiment(tmp_path, "53", "55", job_dir=parent)
    run = v.Experiment(tmp_path, "53", "55")
    params: dict = dict(
        resume_from="job-profile",
        archives={"local": "a" * 64, "pair": "b" * 64},
        eval_count=150,
        completed={parent.name: {}},
    )
    for exp in (previous, run):
        exp.plans = {"local": "27,1", "pair": "27,1"}
        exp.devices = {"local": {"53": "3,5"}, "pair": {"53": "3", "55": "3"}}
    previous.eval_count = 150
    previous.status(
        "profiles-reused", parent="job-profile", archives=params["archives"]
    )
    for c in (8, 12, 16, 24):
        name = f"local-equal-{c}"
        for part, n in (("warmup", 100), ("eval", 150)):
            previous.status(
                f"{name}-{part}-done",
                counts_verified=True,
                progress=dict(source="summary", completed=n, success=n, failed=0),
            )
        previous.status(name + "-recorded", counts_verified=True)
        previous.publish(name + "-53.tar.gz", name.encode())
        params["completed"][parent.name][name] = hashlib.sha256(
            name.encode()
        ).hexdigest()
    previous.status("failed", failed_step="local-serve-27-1-starting")
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w:gz") as ar:
        for name, data in (("eval_150.jsonl", b"test"), ("sample_ids.json", b"[]")):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            ar.addfile(item, io.BytesIO(data))
    launched = []
    measured = []

    @contextmanager
    def launch(mode, action, split=v.EQUAL):
        if action == "serve":
            launched.append((mode, split))
        yield

    monkeypatch.setattr(run, "upload", lambda *_: None)
    monkeypatch.setattr(run, "resume_profiles", lambda *_: None)
    monkeypatch.setattr(run, "running", launch)
    monkeypatch.setattr(run, "bench", lambda *args: measured.append(args))
    monkeypatch.setattr(run, "archive", lambda *_: None)
    run.execute(stage="resume", bundle=bundle.getvalue(), resume=params)
    assert launched == [("local", "27,1"), ("pair", "14,14"), ("pair", "27,1")]
    assert measured == [
        ("local", "edge", 12),
        ("local", "edge", 24),
        ("pair", "equal", 8),
        ("pair", "equal", 12),
        ("pair", "equal", 64),
        ("pair", "equal", 96),
        ("pair", "edge", 12),
        ("pair", "edge", 96),
    ]
    assert (
        len(json.loads((run.out / f"{run.run}-finished.json").read_bytes())["reused"])
        == 4
    )
    run.devices["pair"]["55"] = "4"
    with pytest.raises(ValueError, match="receipt"):
        run.verified_groups(params)
    run.devices["pair"]["55"] = "3"
    previous.publish("local-equal-8-53.tar.gz", b"changed")
    with pytest.raises(ValueError, match="Archive mismatch"):
        run.verified_groups(params)
    previous.status("local-equal-8-eval-done", counts_verified=False)
    previous.status("failed", failed_step="local-serve-27-1-starting")
    with pytest.raises(ValueError, match="receipt"):
        run.verified_groups(params)


@pytest.mark.parametrize("mode", ["local", "pair"])
def test_port_drain_distinguishes_wait_from_permanent_conflict(tmp_path, mode):
    work = tmp_path / "vlm-0123456789ab"
    work.mkdir()
    ss = work / "ss"
    ss.write_text(
        '#!/bin/sh\necho "$@" >>calls\n'
        "if [ ! -f seen ] || [ -f busy ]; then\n"
        '  touch seen; echo "TIME-WAIT 0 0 127.0.0.1:18087 other"\nfi\n'
    )
    sleep = work / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    for path in (ss, sleep):
        path.chmod(0o755)
    node = Path(v.__file__).with_name("vlm_edge_node.sh")
    cmd = ["bash", str(node), "wait-ports", "53", mode]
    env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}")
    subprocess.run(cmd, cwd=work, env=env, timeout=10, check=True)
    calls = (work / "calls").read_text().splitlines()
    assert len(calls) == 2
    assert all("-tan" in call and ":18087" in call for call in calls)
    assert (":29687" in calls[0]) == (mode == "pair")
    (work / "pair.ports").write_text("18187 29787\n")
    if mode == "pair":
        (work / "pp4.json").write_text(json.dumps({"transport": "gloo"}))
    else:
        (work / "bench.conf").touch()
        (work / "slo_qwen").write_text("local")
        cmd[-2] = "55"
    subprocess.run(cmd, cwd=work, env=env, timeout=10, check=True)
    last = (work / "calls").read_text().splitlines()[-1]
    assert ":18187" in last and ":29787" in last
    assert (":20687" in last) == (mode == "pair")
    (work / "busy").touch()
    rc = subprocess.run(cmd, cwd=work, env=env, timeout=10).returncode
    assert rc == 5


def test_port_failure_does_not_launch_or_stop_any_service(tmp_path, monkeypatch):
    run = v.Experiment(tmp_path, "53", "55")

    def reject(host, mode, action, timeout):
        assert (host, mode, action) == ("53", "pair", "wait-ports")
        raise subprocess.CalledProcessError(5, action)

    monkeypatch.setattr(run, "node", reject)
    monkeypatch.setattr(v.subprocess, "Popen", lambda *a, **kw: pytest.fail("started"))
    with (
        pytest.raises(subprocess.CalledProcessError),
        run.running("pair", "serve", "27,1"),
    ):
        pytest.fail("unexpected service")


def test_spare_links_require_healthy_idle_cards(tmp_path):
    work = tmp_path / "vlm-0123456789ab"
    work.mkdir()
    smi = work / "npu-smi"
    links = work / "hccn_tool"
    smi.write_text(
        "#!/bin/sh\ncat <<'INFO'\n"
        + "".join(
            f"| {card}  910B4-1   | OK  | 10 |\n"
            f"| 0  | 0000 | 0   0 / 0     {used} / 65536 |\n"
            for card, used in enumerate([3200, 3300, 3100, 30000, 3550])
        )
        + "".join(f"No running processes found in NPU {n}\n" for n in (0, 2, 3, 4))
        + "INFO\n"
    )
    links.write_text(
        '#!/bin/sh\necho "$*" >> probes\n'
        'if [ "$2" = 2 ]; then echo "link status: DOWN"; '
        'elif [ "$2" = 4 ]; then exit 1; else echo "link status: UP"; fi\n'
    )
    timeout = work / "timeout"
    timeout.write_text('#!/bin/sh\nshift\nexec "$@"\n')
    for p in (smi, links, timeout):
        p.chmod(0o755)
    script = Path(v.__file__).with_name("vlm_edge_node.sh")
    raw = subprocess.check_output(
        ["bash", str(script), "links", "53", "pair", "0,1,2,3,4"],
        cwd=work,
        env=dict(os.environ, PATH=f"{work}:{os.environ['PATH']}"),
    )
    assert [x for x in raw.splitlines() if x.startswith(b"AVAILABLE")] == [
        b"AVAILABLE 0"
    ]
    assert (work / "probes").read_text().splitlines() == [
        f"-i {n} -link -g" for n in (0, 2, 4)
    ]


def test_pair_reservation_rechecks_spares_and_releases_on_failure(
    tmp_path, monkeypatch
):
    first = v.Experiment(tmp_path, "53", "55")
    second = v.Experiment(tmp_path, "53", "55")
    main = {"53": [0], "55": [3]}
    args = {"link_candidates": {"53": [2, 4, 0], "55": [6, 7, 3]}}
    links = {"53": b"AVAILABLE 4", "55": b"No confirmed link on 6"}
    second.node = lambda host, *args: links[host]
    monkeypatch.setattr(v.time, "sleep", lambda _: links.update({"55": b"AVAILABLE 6"}))
    with first.paired_cards({"devices": main}):
        with second.paired_cards(args) as actual:
            assert actual == {"53": [4], "55": [6]}
        assert second.phase == "waiting-for-devices"
    links["53"] = b""
    with (
        pytest.raises(RuntimeError, match="test abort"),
        second.paired_cards(args) as p,
    ):
        assert p == main
        raise RuntimeError("test abort")
    with first.paired_cards({"devices": main}) as obtained:
        assert obtained == main


@pytest.mark.parametrize("net", ["hccl", "gloo"])
def test_pp4_latency_plan_and_controls(net):
    from tools.experiment_api import compatible

    assert not compatible(
        dict(pair_lane=1, devices={"53": [0, 4], "55": [3, 6]}),
        [dict(pair_lane=2, devices={"53": [1, 4], "55": [4, 5]})],
    )
    h = net == "hccl"
    ips = (
        {"53": "141.147.135.53", "55": "141.147.135.55"}
        if h
        else {"53": "192.168.23.28", "55": "192.168.23.29"}
    )
    cut = [17, 17, 13, 1]

    def stages(counts):
        result = []
        for host, f, n in zip(
            ("53", "53", "55", "55"), v.PP4_CORES[net].split(","), counts, strict=True
        ):
            s = dict(node_ip=ips[host], layers=n)
            if f != "1":
                s["npu_core_fraction"] = f
            result.append(s)
        return dict(stages=result)

    manifest = dict(
        complete=True,
        transport="native_hccl" if h else "cpu_gloo",
        engine_config=dict(
            num_layers=48,
            max_model_len=4608,
            max_num_batched_tokens=16384,
            max_num_seqs=96,
            block_size=128,
            num_gpu_blocks_override=3456,
            enable_prefix_caching=False,
        ),
        hetero_plan=stages([12] * 4),
        startup_reports=[dict(checkpoint_sha256="a" * 64) if h else {}] * 4,
        workload=dict(
            max_tokens=1,
            iteration_prompts=[[1] * 4] * 16,
            warmup_iteration_prompts=[[1] * 4] * 8,
        ),
    )
    dp = dict(
        partitions=cut,
        memory_feasibility_checked=True,
        objective="latency",
        workload="prefill",
    )

    def load():
        f = {
            "profile_exit": dict(returncode=0, profile_and_planning_completed=True),
            "profile_manifest": manifest,
            "latency_plan": dp,
            "recommended_hetero_plan": stages(cut),
        }
        raw = v.pack_files(
            {f"dir/{key}.json": json.dumps(obj).encode() for key, obj in f.items()}
        )
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as ar:
            return v.read_pp4(ar, net, ips)

    assert load() == (cut, "a" * 64 if h else None)
    uniform, chosen = v.pp4_runs(net, cut)
    assert chosen["parallel"] == ([12, 24, 48, 96] if h else [24])
    assert uniform["parallel"] == ([8, 12, 16, 24, 32, 48, 64, 96] if h else [16, 24])
    assert v.pp4_runs(net, [12] * 4) == [uniform]
    dp["objective"] = "throughput"
    with pytest.raises(ValueError):
        load()
    dp["objective"] = "latency"
    manifest["hetero_plan"] = stages(cut)
    with pytest.raises(ValueError):
        load()


def test_resume_pp4_after_uniform_only(tmp_path, monkeypatch):
    parent = "job-plan-pp4-lat-hccl-1"
    (tmp_path / parent).mkdir()
    old = v.Experiment(tmp_path, "53", "55", job_dir=tmp_path / parent)
    new = v.Experiment(tmp_path, "53", "55")
    for exp in (old, new):
        exp.pair_lane = 1
        exp.devices = {"pair": {"53": "0,1", "55": "3,4"}}
        exp.eval_count = 150
        exp.fixed_output_tokens = 32
        exp.core_fractions = v.PP4_CORES["hccl"]
        exp.workload = dict(pp4="hccl", addresses={}, eval_sha256="c" * 64)
    cut = [17, 17, 13, 1]
    old.recommendations["latency"] = cut
    old.plans = {"pair": "12,12,12,12"}
    base, chosen = v.pp4_runs("hccl", cut)
    names = ["pair-profile-53", "pair-profile-55"]
    prefix = "pair-split-12-12-12-12"
    names.extend(f"{prefix}-service-{host}" for host in ("53", "55"))
    for width in base["parallel"]:
        old.status(f"{prefix}-{width}-recorded", counts_verified=True)
        names.append(f"{prefix}-{width}-53")
    old.status("failed", failed_step="pair-serve-17-17-13-1-starting")
    hashes = {}
    for name in names:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz"):
            pass
        old.publish(name + ".tar.gz", buf.getvalue())
        hashes[name] = hashlib.sha256(buf.getvalue()).hexdigest()
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    resume = dict(parent=parent, archives=digest)
    monkeypatch.setattr(v, "read_pp4", lambda *args: (cut, "e" * 64))
    with pytest.raises(ValueError, match="archive mismatch"):
        new.pp4_resume("hccl", dict(resume, archives="b" * 64))
    new.devices["pair"]["55"] = "2,3"
    with pytest.raises(ValueError, match="Mismatched"):
        new.pp4_resume("hccl", resume)
    new.devices["pair"]["55"] = "3,4"
    old.status("failed", failed_step="pair-split-17-17-13-1-24-eval")
    with pytest.raises(ValueError, match="unstarted"):
        new.pp4_resume("hccl", resume)
    old.status("failed", failed_step="pair-serve-17-17-13-1-starting")
    assert new.pp4_resume("hccl", resume) == [chosen]
    assert new.checkpoint == "e" * 64
    assert new.recommendations["latency"] == cut
    assert new.workload["resumed_from"] == resume


def test_pp4_gloo_route_is_job_private():
    # Test binding at launch after host discovery, not in a shared environment.
    key = f"{v.ENTRY}/start_hetero_pp.py"
    src = b"""def launch(role, environment):
    updates = {"VLLM_HOST_IP": "control", "GLOO_SOCKET_IFNAME": "control"}
    ray = [
        python,
        "-m",
        "ray.scripts.scripts",
    ]
    return updates
"""
    original = v.canonical_source({key: ("100644", src)})
    changed, digest = v.pp4_gloo_source(original)
    assert v.source_entries(original)[key][1] == src
    entries = v.source_entries(changed)
    assert v.source_digest(entries) == digest
    assert b"enp61s0f3" in entries[key][1]
    assert b'if role == "worker":' in entries[key][1]
    assert b'"/work/vllm/pp4-net/pin.so"' in entries[key][1]
    compile(entries[key][1], key, "exec")
    with pytest.raises(ValueError, match="Unknown PP4"):
        v.pp4_gloo_source(v.canonical_source({key: ("100644", b"changed")}))


def test_three_host_matrix_controls(monkeypatch):
    uniform = [10, 9, 9]
    cfg = dict(lengths=[10], uniform=uniform)
    pp = dict(
        action="vlm_edgeshard",
        topology="triple",
        stage="matrix",
        core_fractions=v.PP3_CORES,
        fixed_output_tokens=32,
        eval_count=150,
        token_budget=16384,
        extra_input_tokens=0,
        runs=v.pp3_runs(uniform),
        devices={h: [3] for h in v.PP3_HOSTS},
        pp3=cfg,
        length_trial={},
    )

    monkeypatch.setattr(v, "PP4_INPUT", hashlib.sha256(b"[{},[10]]").hexdigest())
    v.validate_job(dict(parameters=pp, commit=v.SOURCE))
    pinned = dict(cfg, idle_peer_sha256="b" * 64)
    with pytest.raises(ValueError, match="pinned"):
        v.validate_matrix(dict(pp, pp3=pinned))
    v.validate_matrix(dict(pp, pp3=pinned, devices={**pp["devices"], "63": [7]}))
    for mismatch in (
        dict(devices={"55": [3], "53": [3]}),
        dict(pair_lane=1),
        dict(pp3=dict(cfg, lengths=[11])),
        dict(runs=v.pp3_runs(uniform, [26, 1, 1])),
        dict(topology="pair"),
        dict(core_fractions="1,1/2,1"),
    ):
        with pytest.raises(ValueError):
            v.validate_matrix(dict(pp, **mismatch))
    base, chosen = v.pp3_runs(uniform, [24, 3, 1])
    assert base["parallel"] == [8, 12, 16, 24, 32, 48]
    assert chosen == dict(parallel=[12, 24, 48], layers=[24, 3, 1])
    assert v.pp3_runs(uniform, uniform) == [base]


def test_pp3_stop_pinned_idle_peer_only(tmp_path):
    run = tmp_path / "vlm-123456abcdef"
    run.mkdir()
    (run / "pp3.json").write_text("{}")
    cid = "a" * 64
    pin = hashlib.sha256(b"aaaaaaaaaaaa:123").hexdigest()
    mocks = {
        "ip": "echo '1: eth0 inet 141.147.135.63/21'",
        "npu-smi": (
            "echo '| 32800 310P3 | OK | NA 48 0 / 0 |'\n"
            "echo '| 1 7 | 0000:82:00.0 | 0 1253 / 21005 |'\n"
            "echo '| NPU Chip | Process id | Process name | Process memory |'"
        ),
        "timeout": 'if [ "$1" = -k ]; then shift 2; fi; shift; exec "$@"',
        "sha256sum": f'[ "$(cat)" = aaaaaaaaaaaa:123 ] && echo "{pin}  -"',
        "docker": (
            'case "$1" in\n'
            f'inspect) echo "{cid} /hetero-pp-worker 123 true false /dev/davinci7";;\n'
            'top) echo "PID COMMAND"; echo "123 bash"; echo "128 $CHILD";;\n'
            'stop) echo "$@" >> stopped;;\n'
            'ps) exit 0;;\n'
            '*) exit 9;; esac'
        ),
    }
    for name, body in mocks.items():
        (run / name).write_text("#!/bin/sh\n" + body + "\n")
        (run / name).chmod(0o700)
    env = dict(os.environ, PATH=str(run) + os.pathsep + os.environ["PATH"])
    node = Path(v.__file__).with_name("vlm_edge_node.sh")
    cmd = ["bash", str(node), "pp3-retire-idle", "63", "triple"]
    for digest, child in [("f" * 64, "sleep"), (pin, "python"), (pin, "sleep")]:
        proc = subprocess.run(
            cmd + [digest], cwd=run, env=dict(env, CHILD=child), timeout=4,
            capture_output=True, text=True,
        )
        if child != "sleep" or digest != pin:
            assert proc.returncode and not (run / "stopped").exists()
        else:
            assert proc.returncode == 0 and "PP3_PREVIOUS_PEER_STOPPED" in proc.stdout
            assert (run / "stopped").read_text().strip() == f"stop --time 18 {cid}"


def test_pp3_node_arguments(tmp_path):
    run = tmp_path / "vlm-123456abcdef"
    run.mkdir()
    (run / "pp3.json").write_text("{}")
    (run / "bench.conf").write_text("16384 0 " + ("a" * 64 + " ") * 2 + "\n")
    for cmd, body in {
        "sha256sum": "cat >/dev/null",
        "ss": "exit 0",
        "npu-smi": (
            "echo 'No running processes found in NPU 7'\n"
            "echo '| 32800 310P3 | OK | NA 48 0 / 0 |'\n"
            "echo '| 1 7 | 0000:82:00.0 | 0 1253 / 21005 |'\n"
            "echo '| NPU Chip | Process id | Process name | Process memory |'\n"
            "echo '| 32800 0 | 3244 | other | 15124 |'"
        ),
        "timeout": 'case "$*" in *npu-smi*) npu-smi info;; *) echo "$@";; esac',
    }.items():
        (run / cmd).write_text("#!/bin/sh\n" + body + "\n")
        (run / cmd).chmod(0o700)
    env = dict(
        os.environ,
        PATH=str(run) + os.pathsep + os.environ["PATH"],
        NPU_CORE_FRACTIONS=v.PP3_CORES,
    )
    node = Path(v.__file__).with_name("vlm_edge_node.sh")
    for host in v.PP3_HOSTS:
        cmd = ["bash", str(node), "profile", host, "triple", "7", "10,9,9"]
        raw = subprocess.check_output(cmd, env=env, cwd=run, text=True, timeout=4)
        assert "--pp-size 3 --transport gloo" in raw
        assert "--head 141.147.135.55" in raw
        assert "--middle 141.147.135.53" in raw
        assert "--peer 141.147.135.63 --peer-soc 310p" in raw
        assert "--gloo-links " + ",".join(v.PP3_LINKS) in raw
        assert "--max-num-batched-tokens 16384" in raw
        assert "--profile" in raw and "--profile-ttft" not in raw
    probe = ["bash", str(node), "probe", "63", "triple", "7"]
    raw = subprocess.check_output(probe, env=env, cwd=run, text=True, timeout=4)
    assert "--device /dev/davinci7 " in raw and raw.strip().endswith("ascend310p 7")
    assert "drvGetDevNum" in raw and "if count != 1:" in raw
    compile(raw.split("python -c ", 1)[1].rsplit(" ascend310p 7", 1)[0], "probe", "exec")
    with (run / "npu-smi").open("a") as f:
        f.write("echo '| 32800 1 | 3322 | other | 80 |'\n")
    assert subprocess.run(probe, env=env, cwd=run, timeout=4).returncode == 4
    assert subprocess.run(cmd, env=env, cwd=run, timeout=4).returncode == 4
    serve = ["bash", str(node), "serve", "55", "triple", "7", "10,9,9"]
    raw = subprocess.check_output(serve, env=env, cwd=run, text=True, timeout=4)
    assert "--chat-template /work/vllm/pp3_chat.jinja" in raw


def test_pp3_prompt_equality():
    from jinja2 import Template

    msg = "A question\nwithout any truncation"
    out = Template(v.PP3_CHAT).render(
        messages=[{"role": "user", "content": msg}], add_generation_prompt=True
    )
    assert out == (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n"
    )


def test_pp3_old_docker_checks_local_image(tmp_path):
    run = tmp_path / "vlm-123456abcdef"
    run.mkdir()
    (run / "pp3.json").write_text("{}")
    node = Path(v.__file__).with_name("vlm_edge_node.sh")
    for cmd, body in {
        "docker": "echo sha256:" + "a" * 64,
        "cat": "echo 25000",
        "timeout": 'echo "$@"',
    }.items():
        (run / cmd).write_text("#!/bin/sh\n" + body + "\n")
        (run / cmd).chmod(0o700)
    env = dict(os.environ, PATH=str(run) + os.pathsep + os.environ["PATH"])
    for host in ("53", "63"):
        cmd = ["bash", str(node), "pp3-link", host, "triple", "1"]
        raw = subprocess.check_output(cmd, env=env, cwd=run, text=True, timeout=4)
        assert ("--pull" in raw) == (host == "53")
        assert ("sha256:" + "a" * 64 in raw) == (host == "63")
        assert ("seccomp=unconfined" in raw) == (host == "63")
        assert "--cap-drop ALL" in raw and "--security-opt no-new-privileges" in raw
        assert "--device" not in raw and "--mount" not in raw


@pytest.mark.parametrize("net", ["hccl", "gloo"])
def test_pp4_eos_inputs_and_cap(net, monkeypatch):
    trial = dict(chunk=128)
    frozen = json.dumps([trial, [10]], sort_keys=True, separators=(",", ":"))
    monkeypatch.setattr(v, "PP4_INPUT_128", hashlib.sha256(frozen.encode()).hexdigest())
    cfg = dict(
        transport=net, max_output_tokens=512, lengths=[10],
        checkpoint="a" * 64 if net == "hccl" else None,
    )
    args = dict(
        action="vlm_edgeshard", stage="matrix", topology="pair",
        core_fractions=v.PP4_CORES[net], pp4=cfg, length_trial=trial,
        runs=v.pp4_runs(net, [17, 17, 13, 1]), eval_count=150,
        token_budget=16384, extra_input_tokens=0, pair_lane=1,
        devices={"53": [0, 1], "55": [0, 1]},
    )
    v.validate_pp4(args)
    for delta in (
        dict(fixed_output_tokens=512), dict(length_trial=dict(chunk=0)),
        dict(pp4=dict(cfg, max_output_tokens=513)), dict(runs=v.pp4_runs(net)),
    ):
        with pytest.raises(ValueError):
            v.validate_pp4(dict(args, **delta))
    main = f"{v.ENTRY}/start_hetero_pp.py"
    launch = (
        b'            "--enable-chunked-prefill",\n'
        b'    peer_profile_command = [*command, "--headless", "--seed", "7"]\n'
    )
    raw = v.canonical_source({main: ("100644", launch)})
    source, sha = v.pp4_chunk_source(raw, net, 128)
    entries = v.source_entries(source)
    assert v.source_digest(entries) == sha
    assert entries[main][1].count(b'"--long-prefill-token-threshold", "128"') == 1


def test_vnpu55_pinned_profile():
    params = dict(
        action="vlm_edgeshard",
        topology="local",
        stage="profile",
        local_host="55",
        vnpu55=[3, 4],
        source_sha256="c" * 64,
        hbm_gbps=[1000, 950, 900],
    )
    job = dict(id="job-plan-vnpu55-001", commit="a" * 40, parameters=params)
    mixed = dict(params, mixed_profile=True)
    assert v.validate_job(dict(job, parameters=mixed)) == mixed
    with pytest.raises(ValueError):
        v.validate_job(dict(job, parameters=dict(params, mixed_profile="true")))
    assert v.validate_job(job) == params
    for patch in (
        dict(local_host="53"),
        dict(vnpu55=[4, 4]),
        dict(vnpu55=[3, 8]),
        dict(stage="matrix"),
        dict(stage="full"),
        dict(topology="pair"),
        dict(hbm_gbps=["x", 10, 20]),
        dict(hbm_gbps=[100]),
        dict(vnpu55=[True, 4]),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=params | patch))


@pytest.mark.parametrize("budget", [4096, 8192, 16384])
def test_vnpu55_matrix_preserves_real_devices_and_hbm(tmp_path, budget, monkeypatch):
    params = dict(
        action="vlm_edgeshard",
        topology="local",
        stage="matrix",
        local_host="55",
        devices={"55": [3, 5]},
        vnpu55=[3, 5],
        source_sha256="b" * 64,
        measure_only=True,
        eval_count=150,
        fixed_output_tokens=32,
        token_budget=budget,
        extra_input_tokens=0,
        hbm_gbps=[1000, 900, 830],
        length_trial=dict(unit="tokens", warmup=[0] * 100, eval=[0] * 150, chunk=0),
        runs=[
            dict(layers=[14, 14], parallel=[64]),
            dict(layers=[27, 1], parallel=[96]),
        ],
    )
    job = dict(id="job-plan-vnpu55-bench-001", commit="a" * 40, parameters=params)
    if budget == 8192:
        with pytest.raises(ValueError):
            v.validate_job(job)
        params["length_trial"]["chunk"] = 4096
        with pytest.raises(ValueError, match="input schedule"):
            v.validate_job(job)
        raw = json.dumps(params["length_trial"], sort_keys=True, separators=(",", ":"))
        monkeypatch.setattr(v, "PP2_INPUT_8192", hashlib.sha256(raw.encode()).hexdigest())
    assert v.validate_job(job) == params
    for patch in (
        dict(devices={"55": [0, 1]}),
        dict(local_host="53"),
        dict(profile_after=True),
        dict(core_fractions="1/7,1/14"),
        dict(pair_lane=1),
        dict(runs=[dict(layers=[20, 8], parallel=[96])]),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=params | patch))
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
    for part in ("train", "eval"):
        (work / f"{part}_bench.jsonl").write_bytes(b"data")
    digest = hashlib.sha256(b"data").hexdigest()
    (work / "bench.conf").write_text(f"{budget} 0 {digest} {digest}\n")
    node = Path(v.__file__).with_name("vlm_edge_node.sh")
    for split in ("14,14", "27,1"):
        env = dict(
            os.environ, PATH=f"{work}:{os.environ['PATH']}", VNPU55="1000,900,830"
        )
        args = subprocess.check_output(
            ["bash", str(node), "serve", "55", "local", "3,5", split],
            cwd=work,
            env=env,
            text=True,
        )
        assert f"--layers {split}" in args
        assert "--transport gloo" in args
        assert "--vnpu-fractions 1/2,1/4 --create-vnpus" in args
        assert "--simulate-hbm-bandwidth 1000,900,830" in args
        assert (
            f"--max-model-len 4608 --max-num-batched-tokens {budget} --max-num-seqs 96"
            in args
        )
        for flag in ("--profile", "--npu-core-fractions", "--num-gpu-blocks-override"):
            assert flag not in args


def test_vnpu_pp4_requires_fresh_profile(monkeypatch):
    trial = dict(chunk=128)
    frozen = json.dumps([trial, [10]], sort_keys=True, separators=(",", ":"))
    monkeypatch.setattr(v, "PP4_INPUT_128", hashlib.sha256(frozen.encode()).hexdigest())
    cfg = dict(transport="gloo", max_output_tokens=512, lengths=[10], checkpoint=None)
    spec = dict(
        action="vlm_edgeshard", stage="matrix", topology="pair",
        pp4=cfg, length_trial=trial, runs=[], eval_count=150,
        token_budget=16384, extra_input_tokens=0, pair_lane=1,
        devices={"53": [1, 2], "55": [3, 4]}, vnpu55=[3, 4],
        vnpu_baseline="16,16,11,5", hbm_gbps=[1000, 950, 900],
        source_sha256="a" * 64,
    )
    job = dict(id="job-plan-vnpu-pp4", commit="a" * 40, parameters=spec)
    assert v.validate_job(job) == spec
    mixed = dict(
        spec, token_budget=4096, length_trial=dict(chunk=512),
        pp4=dict(cfg, max_output_tokens=180),
    )
    assert v.validate_job(dict(job, parameters=mixed)) == mixed
    cann = dict(mixed, cann_hbm=True, core_fractions=v.CANN_PP4, hbm_gbps=[1233.8]*3)
    del cann["vnpu55"], cann["vnpu_baseline"]
    assert v.validate_job(dict(job, parameters=cann)) == cann
    hybrid = dict(
        cann, hybrid_pp4=True, core_fractions="1,1,1,1/4",
        hbm_gbps=[1233.8, 1118.1, 1233.8],
    )
    assert v.validate_job(dict(job, parameters=hybrid)) == hybrid
    for change in (
        dict(hbm_gbps=[1233.8] * 3), dict(core_fractions=v.CANN_PP4),
        dict(vnpu55=[3, 4]), dict(cann_hbm=False), dict(hybrid_pp4=False),
        dict(runs=v.pp4_runs("gloo")), dict(measure_only=True),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(hybrid, **change)))
    for change in (
        dict(hbm_gbps=[1233.8, 1118.1, 801.8]), dict(core_fractions="1,1,1/3,1/6"),
        dict(runs=v.pp4_runs("gloo")), dict(vnpu55=[2, 5]), dict(cann_hbm=False),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(cann, **change)))
    for invalid in (dict(chunk=128), dict(chunk=0)):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(mixed, length_trial=invalid)))
    for change in (
        dict(vnpu55=[4, 3]), dict(hbm_gbps=[0, 1, 2]), dict(vnpu_baseline="12,12,12,12"),
        dict(core_fractions="1,1,1/2,1/4"), dict(runs=v.pp4_runs("gloo")),
        dict(pp4=dict(cfg, transport="hccl", checkpoint="a" * 64)),
        dict(stage="profile"), dict(source_sha256=None),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(spec, **change)))


def test_pp4_full_cards_skip_busy_and_failed_probes(tmp_path, monkeypatch):
    exp = v.Experiment(tmp_path, "head", "peer")
    exp.workload.update(pp4="gloo", vnpu_baseline="16,16,11,5")
    seen = []

    def node(host, mode, op, card="", **kwargs):
        if op == "check":
            return b"PP4_DSMI_PROBE 7\nPP4_DSMI_PROBE 5\nPP4_DSMI_PROBE 4\n"
        seen.append(card)
        if card == "7":
            raise subprocess.CalledProcessError(4, "probe", output=b"busy")
        return b"NPU_OPEN_OK\n"

    monkeypatch.setattr(exp, "node", node)
    assert exp.select_devices("53", "pair", "7,6,5,4") == "5,4"
    assert seen == ["7", "5", "4"]


def test_vnpu_pp4_measurements_preserve_sample_and_check_splits(monkeypatch):
    trial = dict(chunk=128, eval_indices=[9, 12])
    frozen = json.dumps([trial, [10]], sort_keys=True, separators=(",", ":"))
    monkeypatch.setattr(v, "PP4_INPUT_128", hashlib.sha256(frozen.encode()).hexdigest())
    cfg = dict(transport="gloo", max_output_tokens=512, lengths=[10], checkpoint=None)
    runs = [
        dict(layers=[17, 16, 11, 4], parallel=[8, 16, 32, 64]),
        dict(layers=[18, 17, 9, 4], parallel=[12, 24, 48, 96]),
    ]
    spec = dict(
        action="vlm_edgeshard", stage="matrix", topology="pair",
        pp4=cfg, length_trial=dict(trial, chunk=15), runs=runs, eval_count=150,
        token_budget=16384, extra_input_tokens=0, pair_lane=1,
        devices={"53": [1, 2], "55": [3, 4]}, vnpu55=[3, 4],
        vnpu_baseline="17,16,11,4", hbm_gbps=[1000, 950, 900],
        source_sha256="a" * 64, measure_only=True,
    )
    job = dict(id="job-plan-vnpu-pp4", commit="a" * 40, parameters=spec)
    assert v.validate_job(job) == spec
    compact = dict(
        spec,
        token_budget=4096,
        pp4=dict(cfg, max_output_tokens=180),
        length_trial=dict(trial, chunk=512),
        runs=[runs[0], dict(layers=[21, 25, 1, 1], parallel=[12, 24, 48, 96])],
    )
    assert v.validate_job(dict(job, parameters=compact)) == compact
    retry = dict(
        compact,
        pp4=dict(cfg, max_output_tokens=376),
        length_trial=trial,
        runs=[
            dict(layers=[17, 16, 11, 4], parallel=[16]),
            dict(layers=[18, 17, 9, 4], parallel=[24]),
        ],
    )
    assert v.validate_job(dict(job, parameters=retry)) == retry
    recalibrated = dict(
        retry,
        pp4=dict(cfg, max_output_tokens=377),
        length_trial=dict(trial, chunk=105),
        runs=[
            dict(layers=[17, 16, 11, 4], parallel=[32]),
            dict(layers=[18, 17, 9, 4], parallel=[48]),
        ],
    )
    assert v.validate_job(dict(job, parameters=recalibrated)) == recalibrated
    shared = dict(
        recalibrated,
        token_budget=8192,
        length_trial=dict(trial, chunk=4096),
        pp4=dict(cfg, max_output_tokens=80),
    )
    pinned = json.dumps([shared["length_trial"], [10]], sort_keys=True, separators=(",", ":"))
    monkeypatch.setattr(v, "PP4_INPUT_8192", hashlib.sha256(pinned.encode()).hexdigest())
    assert v.validate_job(dict(job, parameters=shared)) == shared
    for patch in (
        dict(token_budget=4096),
        dict(pp4=dict(cfg, max_output_tokens=512)),
        dict(length_trial=trial),
        dict(length_trial=dict(trial, chunk=4096, eval_indices=[12, 9])),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=shared | patch))
    for delta in (
        dict(length_trial=trial),
        dict(pp4=dict(cfg, max_output_tokens=376)),
        dict(length_trial=dict(trial, chunk=105, eval_indices=[12, 9])),
        dict(token_budget=16384),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=recalibrated | delta))
    for patch in (
        dict(token_budget=16384),
        dict(length_trial=dict(trial, chunk=512)),
        dict(pp4=dict(cfg, max_output_tokens=375)),
        dict(length_trial=dict(trial, eval_indices=[12, 9])),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=retry | patch))
    for patch in (
        dict(token_budget=16384),
        dict(length_trial=trial),
        dict(pp4=cfg),
        dict(measure_only=False),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=compact | patch))
    for change in (
        dict(length_trial=dict(trial, eval_indices=[12, 9])),
        dict(length_trial=dict(trial, chunk=-1)),
        dict(runs=[]),
        dict(runs=[runs[1], runs[1]]),
        dict(runs=[dict(layers=[17, 16, 11, 4], parallel=[12])]),
        dict(runs=[dict(layers=[17, 17, 13, 1], parallel=[12])]),
        dict(runs=[dict(layers=[17, 17, 14], parallel=[12])]),
        dict(measure_only=False),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(spec, **change)))


def test_shared_qwen_single_token_padding():
    sample = json.dumps(
        dict(id="example", source="test", split="eval", question="Question?")
    ).encode()
    shared = v.extended_rows(sample, [1], tokens=True, shared_qwen=True)
    assert json.loads(shared)["question"] == "- Question?"
    assert json.loads(v.extended_rows(sample, [1], tokens=True))["question"] == "\nQuestion?"
    for n in (0, 2, 65):
        assert v.extended_rows(sample, [n], tokens=True) == v.extended_rows(
            sample, [n], tokens=True, shared_qwen=True
        )


def test_pp4_rpc_diagnostics_preserve_failure_and_cleanup(capsys):
    import time
    from contextlib import suppress
    from types import SimpleNamespace
    from unittest.mock import Mock

    key = "vllm/v1/executor/hetero_pp_executor.py"
    raw = b"""class Handler:
    def collect(self, refs, deadline):
        try:
            return self.ray.get(refs, timeout=max(0, deadline - time.monotonic()))
        except BaseException:
            self._kill_owned()
            raise
"""
    bundle = v.canonical_source({key: ("100644", raw)})
    result, digest = v.pp4_rpc_diagnostics(bundle)
    files = v.source_entries(result)
    assert v.source_digest(files) == digest
    ns = {"time": time, "suppress": suppress}
    exec(compile(files[key][1], key, "exec"), ns)
    obj = ns["Handler"]()
    obj._kill_owned = Mock()
    obj.ray = SimpleNamespace(get=Mock(return_value=[42]))
    assert obj.collect([0], time.monotonic() + 1) == [42]
    assert not capsys.readouterr().err
    obj._kill_owned.assert_not_called()
    error = RuntimeError("first RPC failed")
    obj.ray.get.side_effect = error
    with pytest.raises(RuntimeError) as exc:
        obj.collect([0], time.monotonic() + 1)
    assert exc.value is error
    assert "first RPC failed" in capsys.readouterr().err
    obj._kill_owned.assert_called_once()
    with pytest.raises(ValueError, match="Unknown PP4 RPC"):
        v.pp4_rpc_diagnostics(result)


def test_distributed_vnpu_only_profiles_pinned_idle_cards(monkeypatch):
    params = dict(
        action="vlm_edgeshard", topology="pair", stage="profile",
        source_sha256="0" * 64, vnpu_nodes={"53": 5, "55": 5},
    )
    job = dict(id="job-plan-vnpu-pair", commit="a" * 40, parameters=params)
    assert v.validate_job(job) == params
    mixed = dict(params, mixed_profile=True)
    assert v.validate_job(dict(job, parameters=mixed)) == mixed
    for invalid in (1, False, "true"):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(params, mixed_profile=invalid)))
    with pytest.raises(ValueError):
        v.validate_job(dict(job, parameters=dict(mixed, recover_peer="job-plan-old")))
    for patch in (
        dict(stage="matrix"), dict(vnpu_nodes={"53": 0}),
        dict(vnpu_nodes={"53": 3, "55": True}), dict(topology="local"),
        dict(vnpu_nodes={"53": 7, "55": 8}), dict(core_fractions="1/7,1/14"),
    ):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=params | patch))

    exp = object.__new__(v.Experiment)
    exp.workload = params
    exp.head, exp.devices, exp.plans = "53", {}, {}
    monkeypatch.setattr(exp, "status", lambda *args, **kwargs: None)
    plan = b'{"stages":[{"layers":26},{"layers":2}]}'
    monkeypatch.setattr(exp, "node", lambda *a, **kw: plan)
    monkeypatch.setattr(exp, "archive", lambda *a: None)
    monkeypatch.setattr(exp, "select_devices", lambda h, mode, required: required)

    @contextmanager
    def run(mode, action, split):
        assert split == "14,14"
        assert exp.devices == {"pair": {"53": "5", "55": "5"}}
        assert action == "profile"
        yield

    monkeypatch.setattr(exp, "running", run)
    exp.profile("pair")
    assert exp.plans == {"pair": "26,2"}


def test_peer_recovery_checks_failed_owner_and_card(tmp_path, monkeypatch):
    job = "job-plan-previous-001"
    run = "vlm-0123456789ab"
    cards = {"53": 5, "55": 5}
    record = dict(
        job_id=job, phase="failed", failed_step="pair-profile-14-14-profiling",
        run=run, vnpu_nodes=cards, npus={"pair": {"53": "5", "55": "5"}},
    )
    (tmp_path / job).mkdir()
    (tmp_path / run).mkdir()
    (tmp_path / job / "experiment.json").write_text(json.dumps(record))
    log = tmp_path / run / "pair-profile-14-14-55.log"
    log.write_text("not created")
    exp = v.Experiment(tmp_path, "head", "peer")
    calls = []
    monkeypatch.setattr(exp, "node", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError):
        exp.recover_peer(job, cards)
    log.write_text("已创建并核对本轮 vNPU 180 (vir05_1c_16g)", encoding="utf-8")
    with pytest.raises(ValueError):
        exp.recover_peer(job, dict(cards, **{"55": 4}))
    assert not calls
    exp.recover_peer(job, cards)
    assert calls == [("55", "pair", "recover-peer", f"{run} 5")]


def test_vnpu_triple_profile_only():
    params = dict(
        action="vlm_edgeshard", topology="triple", stage="profile",
        source_sha256="c" * 64, vnpu_nodes={"53": 5, "55": 5, "63": 7},
    )
    job = dict(id="job-plan-vnpu-triple", commit="a" * 40, parameters=params)
    assert v.validate_job(job) == params
    mixed = dict(params, mixed_profile=True)
    assert v.validate_job(dict(job, parameters=mixed)) == mixed
    for invalid in (1, False, "true"):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(params, mixed_profile=invalid)))
    with pytest.raises(ValueError):
        v.validate_job(dict(job, parameters=dict(mixed, recover_peer="job-plan-old")))
    for patch in (dict(stage="matrix"), dict(vnpu_nodes={"53": 5, "55": 5}),
                  dict(recover_peer="job-plan-previous-001")):
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=params | patch))


@pytest.mark.parametrize("mode, candidates", [
    ("local", {"55": [2, 5]}),
    ("pair", {"53": [6, 5], "55": [2]}),
    ("triple", {"55": [2], "53": [6], "63": [7, 5]}),
])
def test_physical_qwen_profiles(mode, candidates):
    p = dict(action="vlm_edgeshard", stage="profile", topology=mode,
             source_sha256="a"*64, cann_nodes=candidates)
    j = dict(id="job-plan-cann-qwen", commit="a"*40, parameters=p)
    assert v.validate_job(j) == p
    for bad in [
        dict(vnpu_nodes={}), dict(vnpu55=[2, 5]), dict(stage="matrix"),
        dict(cann_nodes={}), dict(cann_nodes={**candidates, "55": [5, 5]}),
        dict(cann_nodes={**candidates, "55": [True, 8]}),
        dict(cann_nodes={**candidates, "55": [2] if mode=="local" else []}),
    ]:
        with pytest.raises(ValueError):
            v.validate_job(dict(j, parameters={**p, **bad}))

    with pytest.raises(ValueError):
        v.validate_job(dict(j, parameters={**p, "local_host": "53"}))
    explicit = dict(j, parameters={**p, "local_host": "55"})
    if mode == "local":
        assert v.validate_job(explicit)["local_host"] == "55"
    else:
        with pytest.raises(ValueError):
            v.validate_job(explicit)


def test_hybrid_pp4_measurement_uses_pinned_schedule(monkeypatch):
    trial = dict(chunk=768, eval_indices=[1, 2])
    cfg = dict(transport="gloo", max_output_tokens=256, lengths=[12, 10], checkpoint=None)
    frozen = json.dumps([trial, cfg["lengths"]], sort_keys=True, separators=(",", ":"))
    monkeypatch.setattr(v, "HYBRID_TRIAL", hashlib.sha256(frozen.encode()).hexdigest())
    baseline = dict(layers=[12] * 4, parallel=[32, 64])
    chosen = dict(layers=[18, 16, 9, 5], parallel=[48, 96])
    spec = dict(
        action="vlm_edgeshard", stage="matrix", topology="pair",
        pp4=cfg, length_trial=trial, runs=[baseline, chosen], eval_count=150,
        token_budget=4096, extra_input_tokens=0, pair_lane=2,
        devices={"53": [6, 5], "55": [2, 5]}, source_sha256="a" * 64,
        hybrid_pp4=True, cann_hbm=True, measure_only=True,
        core_fractions=v.HYBRID_CORES, hbm_gbps=v.HYBRID_HBM,
    )
    job = dict(id="job-plan-hybrid-bench", commit="a" * 40, parameters=spec)
    assert v.validate_job(job) == spec
    v.validate_pp4(dict(spec, runs=[dict(chosen, parallel=[96])]))
    trial2 = dict(trial, chunk=528)
    key = v.slo_key(trial2, cfg["lengths"])
    monkeypatch.setitem(v.SLO_TRIALS, key, (2048, 528, 22, "f" * 64, "a" * 64))
    check = dict(spec, length_trial=trial2, token_budget=2048, runs=[
        dict(baseline, parallel=[8, 16]), dict(chosen, parallel=[12, 24]),
    ])
    assert v.validate_job(dict(job, parameters=check)) == check
    for patch in [
        dict(token_budget=4096), dict(length_trial=dict(trial2, chunk=512)),
        dict(scheduler_trace=True), dict(pp4=dict(cfg, lengths=[10, 12])),
        dict(runs=[dict(baseline, parallel=[12])]),
    ]:
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(check, **patch)))
    traced = dict(spec, scheduler_trace=True, runs=[
        dict(baseline, parallel=[32]), dict(chosen, parallel=[48]),
    ])
    assert v.validate_job(dict(job, parameters=traced)) == traced
    fill = dict(traced, scheduler_fill_rounds=10, runs=[
        dict(baseline, parallel=[32, 48]),
    ])
    assert v.validate_job(dict(job, parameters=fill)) == fill
    for patch in [
        dict(scheduler_trace=False), dict(runs=traced["runs"]),
        dict(scheduler_fill_rounds=True), dict(scheduler_fill_rounds=11),
        dict(scheduler_fill_rounds=0),
    ]:
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(fill, **patch)))
    with pytest.raises(ValueError):
        v.validate_pp4(dict(spec, scheduler_trace="true"))

    for change in [
        dict(runs=[dict(chosen, parallel=[64])]), dict(runs=[baseline, baseline]),
        dict(runs=[dict(chosen, layers=[17, 17, 13, 1])]),
        dict(runs=[dict(baseline, parallel=[32, 32])]),
        dict(length_trial=dict(trial, eval_indices=[2, 1])),
        dict(length_trial=dict(trial, chunk=512)), dict(pp4=dict(cfg, lengths=[10, 12])),
        dict(pp4=dict(cfg, max_output_tokens=180)), dict(measure_only=False),
        dict(hybrid_pp4=False), dict(token_budget=8192), dict(core_fractions=v.CANN_PP4),
    ]:
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(spec, **change)))


def test_scheduler_trace_round_trip(tmp_path):
    from types import SimpleNamespace

    # Apply the trace to a tiny scheduler with the same patch points.
    key = "vllm/v1/core/sched/scheduler.py"
    fixture = b'''import time
from contextlib import nullcontext as record_function_or_nullcontext
class Scheduler:
    def __init__(self):
        self.current_step = 0
        self.requests = {}
        self.running, self.waiting, self.skipped_waiting = [], [], []
    def add(self, request):
        if request:
            self.requests[request.request_id] = request
    def schedule(self, scheduled_new_reqs, num_scheduled_tokens, scheduler_output):
        self.current_step += 1
        preempted_reqs = []
        with record_function_or_nullcontext("schedule: update_after_schedule"):
            pass
        return scheduler_output
    def finish(self, scheduler_output, model_runner_output, outputs):
        sampled_token_ids = model_runner_output.sampled_token_ids
        engine_core_outputs = outputs
        self.requests.clear()
        return engine_core_outputs
'''
    raw = v.canonical_source({key: ("100644", fixture)})
    new, sha = v.pp4_scheduler_trace_source(raw)
    assert v.source_digest(v.source_entries(new)) == sha
    target = tmp_path / "pp4_scheduler.jsonl"
    src = v.source_entries(new)[key][1].decode()
    ns = {}
    exec(src.replace('"/work/hetero_logs/start/pp4_scheduler.jsonl"', repr(str(target))), ns)
    s = ns["Scheduler"]()
    r = SimpleNamespace(request_id="id", num_prompt_tokens=13)
    s.add(r)
    reqs = {"id": 13}
    out = s.schedule([r], reqs, object())
    reqs.clear()
    assert not target.exists()
    r.new_token_ids = [9999]
    r.finish_reason = 1
    s.finish(out, SimpleNamespace(sampled_token_ids=[]), {0: [r]})
    add, dispatch, done = json.loads(target.read_text())
    assert add[2:] == ["id", 13]
    assert dispatch[5:] == [{"id": 13}, ["id"], []]
    assert done[1] == dispatch[1] == 1
    assert done[-1] == [["id", 1, True]]
    assert s._pp4_events == [] and s._pp4_steps == {}
    with pytest.raises(ValueError):
        v.pp4_scheduler_trace_source(new.replace(b"self.current_step = 0", b"self.current_step = 1"))

def test_fill_probes_alternate_on_equal_service(tmp_path):
    exp = object.__new__(v.Experiment)
    exp.workload, exp.work, exp.head, exp.service_logs = {}, tmp_path, "53", []
    calls = []
    exp.check_cancel = lambda: None
    exp.status = lambda *args, **kwargs: None
    exp.archive = lambda *args: None

    def node(host, mode, action, args, **kwargs):
        assert (host, mode, action) == ("53", "pair", "bench")
        calls.append(args)
        _, width, label = args.split()
        count = "100" if label == "fill-00" else width
        return f"Verified fixed output on {count} requests, 1 tokens each".encode()

    exp.node = node
    exp.fill_probes(2)
    assert calls == [
        "split-12-12-12-12 " + x for x in (
            "32 fill-00", "32 fill-01", "48 fill-01", "48 fill-02", "32 fill-02"
        )
    ]
    exp.node = lambda *args, **kwargs: b"no verification"
    with pytest.raises(ValueError, match="missing one-token"):
        exp.fill_probes(2)


@pytest.mark.parametrize("mode", ["local", "pair", "triple"])
def test_qwen_slo_requires_matching_workload_and_cards(mode, monkeypatch):
    trial = dict(chunk=528, eval_indices=[1, 2])
    lengths = [100, 200]
    key = v.slo_key(trial, lengths)
    monkeypatch.setitem(v.SLO_TRIALS, key, (2048, 528, 300, "b" * 64, "c" * 64))
    cards = {"55": [2, 5]} if mode == "local" else {"53": [5], "55": [5]}
    if mode == "triple":
        cards["63"] = [7]
    eq, tp = ([10, 9, 9], [16, 9, 3]) if mode == "triple" else ([14, 14], [19, 9])
    spec = dict(
        action="vlm_edgeshard", topology=mode, stage="matrix",
        devices=cards, length_trial=trial, slo_qwen=lengths, source_sha256="1" * 64,
        runs=[dict(layers=eq, parallel=[8]), dict(layers=tp, parallel=[12])],
        eval_count=150, fixed_output_tokens=32, token_budget=2048,
        extra_input_tokens=0, hbm_gbps=[1233.8, 1118.1, 801.8],
    )
    if mode == "local":
        spec.update(local_host="55", vnpu55=cards["55"])
    else:
        spec.update(vnpu_nodes={h: c[0] for h, c in cards.items()})
    job = dict(id="job-plan-qwen-slo", commit="a" * 40, parameters=spec)
    assert v.validate_job(job) == spec
    v.validate_matrix(spec)
    for patch in [
        dict(token_budget=1024), dict(extra_input_tokens=2048),
        dict(length_trial=dict(trial, eval_indices=[2, 1])),
        dict(slo_qwen=[200, 100]), dict(devices={"55": [2, 2]}),
        dict(fixed_output_tokens=31), dict(hbm_gbps=[1, 2, 3]),
        dict(runs=[dict(layers=eq, parallel=[12])]),
        dict(runs=[dict(layers=tp, parallel=[8])]), dict(vnpu_nodes={}),
    ]:
        with pytest.raises(ValueError):
            v.validate_job(dict(job, parameters=dict(spec, **patch)))


def test_triple_slo_allows_serving_in_both_launchers():
    launcher = f"{v.ENTRY}/start_hetero_pp.py"
    shell = f"{v.ENTRY}/start_hetero_pp_docker.sh"
    py_guard = b"            args.profile\n            and not args.two_plus_one\n"
    sh_guard = (
        b'[[ "$profile" == true && "$two_plus_one" == false && "$head_soc" == 910b &&\n'
        b'   "$middle_soc" == 910b && "$peer_soc" == 310p && '
        b'"$vnpu_fractions" == 1,1/2,1 ]] || exit 2'
    )
    files = {launcher: ("100644", py_guard), shell: ("100755", sh_guard)}
    result = v.source_entries(v.qwen_triple_serve(v.canonical_source(files)))
    assert result[launcher] == ("100644", b"            not args.two_plus_one\n")
    perm, script = result[shell]
    assert perm == "100755"
    inputs = dict(
        profile="false", two_plus_one="false", head_soc="910b",
        middle_soc="910b", peer_soc="310p", vnpu_fractions="1,1/2,1",
    )

    def accepts(**changes):
        return subprocess.run(
            ["bash", "-c", script.decode()], env={**inputs, **changes}
        ).returncode == 0

    assert accepts()
    assert accepts(profile="true")
    assert not accepts(two_plus_one="true")
    assert not accepts(middle_soc="310p")
    assert not accepts(peer_soc="910b")
    assert not accepts(vnpu_fractions="1,1/4,1")
    for variant in (b"", sh_guard + b"\n" + sh_guard):
        files[shell] = ("100755", variant)
        with pytest.raises(ValueError, match="Docker launcher"):
            v.qwen_triple_serve(v.canonical_source(files))


def test_recover_slo_verifies_both_sides_before_stopping(tmp_path):
    parent = "job-plan-qwen-slo-failed"
    run = "vlm-123456abcdef"
    exp = v.Experiment(tmp_path, "53", "55")
    folder = tmp_path / parent
    folder.mkdir()
    logs = tmp_path / run
    logs.mkdir()
    cards = {"53": 5, "55": 4}
    spec = dict(vnpu_nodes=cards, token_budget=2048)
    record = dict(
        job_id=parent, phase="failed", failed_step="pair-serve-14-14-starting",
        run=run, vnpu_nodes=cards, npus={"pair": {"53": "5", "55": "4"}},
    )
    status = dict(
        id=parent, status="failed", commit=exp.source,
        experiment=record, parameters=spec,
    )
    (folder / "status.json").write_text(json.dumps(status))
    (folder / "experiment.json").write_text(json.dumps(record))
    prior = {"parent": parent, "53": "a" * 12, "55": "b" * 12}
    retry = dict(spec, recover_slo=prior)
    calls = []

    def fake(host, mode, action, args, **kwargs):
        calls.append((host, action))
        assert mode == "pair" and args == f"{run} {cards[host]} {prior[host]}"
        return b"OK"

    exp.node = fake
    with pytest.raises(ValueError, match="Unverified"):
        exp.recover_slo(dict(retry, token_budget=4096))
    for host, template in (("53", "vir10_3c_16g"), ("55", "vir05_1c_16g")):
        log = logs / f"pair-serve-14-14-{host}.log"
        vid = 100 + cards[host] * 16
        log.write_bytes(f"已创建并核对本轮 vNPU {vid} ({template})".encode())
    log.write_bytes(log.read_bytes() + "\n已回收本轮".encode())
    with pytest.raises(ValueError, match="creation"):
        exp.recover_slo(retry)
    assert not calls
    log.write_bytes(log.read_bytes().splitlines()[0])
    exp.recover_slo(retry)
    assert calls == [
        ("53", "check-slo"), ("55", "check-slo"),
        ("53", "recover-slo"), ("55", "recover-slo"),
    ]
