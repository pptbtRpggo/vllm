# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise independent lanes without contacting GitHub or the jump host."""

import json
import os
import shutil
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from tests.tools.test_experiment_api import JOB, Immediate, Repo, edge_repo
from tools import experiment_api as w


@pytest.fixture
def state(tmp_path):
    for sub in ("outbox", "verified-files"):
        (tmp_path / sub).mkdir()
    return tmp_path


def query(host):
    return dict(
        JOB, id=f"job-query-{host}", parameters={"action": "live_status", "host": host}
    )


def test_installed_query_argument_binding(tmp_path):
    """Exercise the real -File positional binding, stopping before SSH."""
    shell = shutil.which("powershell.exe") or shutil.which("pwsh") or ""
    if not shell:
        pytest.skip("PowerShell is not installed")
    handler = Path(w.__file__).with_name("experiment_worker_handler.ps1")
    request = tmp_path / "request.json"
    request.write_text(json.dumps(query("invalid")), encoding="ascii")
    (tmp_path / "live.json").write_text('{"run":"vlm-abcdef012345"}', encoding="ascii")
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(handler),
            str(tmp_path),
            str(request),
            str(tmp_path),
        ],
        capture_output=True,
        timeout=15,
    )
    assert result.returncode != 0
    assert b"Unknown status host" in result.stderr, result.stderr


def poll(m):
    if not m.poll():
        m.checking.result(timeout=5)
        assert m.poll()


def test_simultaneous_experiment_queries_upload_poll_and_heartbeat(state, monkeypatch):
    api = edge_repo("full")
    api.edge_jobs.append(dict(api.edge_jobs[0], id="job-next-experiment"))
    release = Event()
    entered = {name: Event() for name in ("experiment", "53", "55", "upload", "poll")}

    def hold(name):
        entered[name].set()
        assert release.wait(10)

    def handler(cmd, folder, log):
        if "-EdgeShard" in cmd:
            exp = w.vlm.Experiment(state, "53", "55", job_dir=folder)
            exp.status(
                "local-equal-8-eval", logs=["local-equal-8-eval.log"], expected=400
            )
            (exp.work / "local-equal-8-eval.log").write_bytes(b"15%| 60/400 [00:01]")
            hold("experiment")
            exp.status("finished")
        else:
            run = json.loads((folder / "live.json").read_bytes())["run"]
            assert json.loads(log.read_bytes())["run"] == run
            node = json.loads((folder / "request.json").read_bytes())["parameters"][
                "host"
            ]
            with log.open("ab") as output:
                output.write(f"container={run}-pair-{node} running\n".encode())
            hold(node)
        return 0

    def send(*args):
        hold("upload")
        return "outbox", "abcdef"

    monkeypatch.setattr(w.worker, "stream_handler", handler)
    monkeypatch.setattr(w, "send_manual", send)
    with ThreadPoolExecutor(max_workers=w.WORKERS) as pool:
        m = w.Monitor(api, state, pool)
        try:
            poll(m)
            assert entered["experiment"].wait(3)
            api.jobs = [query("53"), query("55"), JOB]
            m.etag = ""
            poll(m)
            for node in ("53", "55"):
                assert entered[node].wait(3)
            assert len(m.queries) == 2
            assert not (state / JOB["id"]).exists()
            assert not (state / "job-next-experiment").exists()
            m.send()
            m.send()
            assert entered["upload"].wait(3)
            m.send()
            assert not list(w.pending_jobs(state))
            original = api.contents

            def slow_poll(*args):
                hold("poll")
                return original(*args)

            monkeypatch.setattr(api, "contents", slow_poll)
            assert not m.poll()
            assert entered["poll"].wait(3)
            if not m.heartbeat():
                m.beating.result(timeout=3)
                assert m.heartbeat()
            hb = api.beats[-1]
            assert hb["current_task"] == hb["experiment"] == "job-vlm-test"
            assert hb["active_queries"] == ["job-query-53", "job-query-55"]
            assert hb["uploading"] == "outbox"
            assert hb["live"]["progress"] == {"completed": 60, "source": "progress_bar"}
        finally:
            release.set()
        for f in [m.running, *m.queries.values()]:
            assert f.result(timeout=5)["status"] == "passed"
        m.checking.result(timeout=5)
        m.upload.result(timeout=5)
        m.tick()
        assert m.last["id"] == "job-vlm-test"
        assert not m.queries
        assert all(len(result["containers"]) == 1 for result in m.last_queries)
        poll(m)
        assert m.current == "job-next-experiment"
        assert list(m.queries) == [JOB["id"]]


def test_query_crash_does_not_interrupt_siblings(state):
    m = w.Monitor(Repo(), state, Immediate())
    m.current, m.running = "job-experiment", Future()
    m.queries = {"job-bad": Future(), "job-good": Future()}
    for name in [m.current, *m.queries]:
        (state / name).mkdir()
        w.worker.write_json(
            state / name / "status.json",
            {
                "id": name,
                "status": "running",
                "worker_version": w.VERSION,
            },
        )
    m.queries["job-bad"].set_exception(RuntimeError())
    m.due = dict.fromkeys(m.due, float("inf"))
    m.tick()
    statuses = {s["id"]: s["status"] for _, s in w.worker.local_statuses(state)}
    assert statuses == {
        "job-bad": "interrupted",
        "job-good": "running",
        "job-experiment": "running",
    }
    assert m.current == "job-experiment" and list(m.queries) == ["job-good"]


def test_heartbeat_reports_fresh_tails_every_30s_only_while_active(state, monkeypatch):
    api = Repo()
    api.jobs = []
    m = w.Monitor(api, state, Immediate())
    m.current, m.running = "job-test", Future()
    folder = state / m.current
    folder.mkdir()
    run = w.vlm.Experiment(state, "53", "55", job_dir=folder)
    path = run.work / "local-equal-8-warmup.log"
    run.status("local-equal-8-warmup", logs=[path.name, "../secret.log"], expected=100)
    now = 1000
    monkeypatch.setattr(w.time, "monotonic", lambda: now)
    monkeypatch.setattr(m, "send", lambda: None)
    path.write_bytes(b"password=hidden\nloading\n")
    m.tick()
    assert api.beats[-1]["live"]["progress"] is None
    assert api.beats[-1]["live"]["logs"][path.name]["tail"] == "loading"
    path.write_bytes(b"10% 10/100\r90% 90/100\r| 100 / 99 / 1 |")
    now += 29
    m.tick()
    assert len(api.beats) == 1
    now += 1
    m.tick()
    assert len(api.beats) == 2
    payload = api.beats[-1]["live"]
    assert list(payload["logs"]) == [path.name]
    assert payload["progress"] == dict(
        source="summary", completed=100, success=99, failed=1
    )
    assert not list(w.pending_jobs(state))


@pytest.mark.parametrize("host", [53, "63", "53;exit", "53\n", None])
def test_live_query_only_accepts_installed_hosts(host):
    api = Repo()
    api.jobs = [dict(query("53"), parameters={"action": "live_status", "host": host})]
    with pytest.raises(w.ApiError):
        w.load_queue(api)
    api.jobs = [
        dict(
            query("53"),
            parameters={
                "action": "live_status",
                "host": "53",
                "run": "vlm-abcdefabcdef",
            },
        )
    ]
    with pytest.raises(w.ApiError):
        w.load_queue(api)


def test_no_stale_or_unrelated_status_probe(state, monkeypatch):
    api = Repo()
    api.jobs = [query("53")]
    monkeypatch.setattr(
        w.worker, "stream_handler", lambda *_: pytest.fail("unexpected SSH")
    )
    m = w.Monitor(api, state, Immediate())
    m.poll()
    assert m.queries["job-query-53"].result()["status"] == "failed"
    assert not (state / "job-query-53" / "live.json").exists()


@pytest.mark.parametrize("host", ["53", "55"])
def test_status_probe_reads_only_the_selected_run_and_host(tmp_path, host):
    run = "vlm-abcdef012345"
    script = Path(w.__file__).with_name("experiment_status.sh").read_text("ascii")
    for name, body in {
        "npu-smi": "echo npu-info",
        "timeout": 'shift; exec "$@"',
        "docker": """
echo "$@" >> calls
case "$1" in
    ps) printf '%s\\n' vlm-abcdef012345-{local-53,pair-55,eval}
        printf '%s\\n' vlm-abcdef012345-local-53-foreign unrelated ;;
    top) echo 123-vllm ;;
    logs) printf '%s\\n' ok 'password=secret' ;;
    *) exit 10 ;;
esac""",
    }.items():
        path = tmp_path / name
        path.write_text("#!/usr/bin/env bash\n" + body + "\n")
        path.chmod(0o755)

    def call(run_id):
        return subprocess.run(
            ["bash", "-s", "--", run_id, host],
            input=script,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=5,
            env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        )

    assert call("other").returncode != 0 and not (tmp_path / "calls").exists()
    result = call(run)
    assert (
        result.returncode == 0
        and "npu-info" in result.stdout
        and "secret" not in result.stdout
    )
    actions = (tmp_path / "calls").read_text()
    assert "unrelated" not in actions and "foreign" not in actions
    assert all(
        line.split()[0] in ("ps", "top", "logs") for line in actions.splitlines()
    )
    assert ("local-53" in actions) == ("-eval" in actions) == (host == "53")
    assert ("pair-55" in actions) == (host == "55")
