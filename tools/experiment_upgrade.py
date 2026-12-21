# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-time, locally armed api-6 to api-7 handover after an entire VLM job."""

import json
import os
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from . import experiment_api as api
    from . import experiment_progress as progress
else:
    import experiment_api as api
    import experiment_progress as progress

FILES = (
    "experiment_api.py",
    "experiment_github.py",
    "vlm_edgeshard.py",
    "experiment_worker_handler.ps1",
    "experiment_status.sh",
    "recent_experiments.sh",
    "run_experiment_queue.py",
    "experiment_progress.sh",
)

CHECK = r"""
$ErrorActionPreference='Stop'
$t=Get-ScheduledTask -TaskPath '\' -TaskName 'vLLM Experiment Worker'
$p=Join-Path $env:LOCALAPPDATA 'vllm-experiment-worker\run_experiment_task.ps1'
$argsLine='-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File '
if (@($t.Actions).Count -ne 1 -or
    $t.Actions[0].Arguments -ne ($argsLine+[char]34+$p+[char]34) -or
    (Split-Path ($t.Actions[0].Execute) -Leaf) -ne 'powershell.exe') {
    throw 'Unexpected launcher'
}
"""


def task(action):
    commands = {
        "check": "if ($t.State -ne 'Running') {throw 'Worker is not running'}",
        "stop": "if ($t.State -ne 'Running') {throw 'Not running'}\n"
        "Stop-ScheduledTask -InputObject $t",
        "start": "Start-ScheduledTask -InputObject $t",
    }
    subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            CHECK + commands[action],
        ],
        check=True,
        timeout=30,
    )


@contextmanager
def exclusive(path):
    with path.open("a+b") as handle:
        api.worker.lock_worker(handle)
        yield


def prepare(state, original):
    cfg = json.loads(original)
    old = state / "api-worker"
    if (
        api.VERSION != "api-7"
        or Path(cfg["repo"]) != old
        or cfg["arguments"]
        != ["-3", "-u", str(old / "experiment_api.py"), "--state-dir", str(state)]
    ):
        raise SystemExit("Unexpected worker configuration. Nothing changed.")
    dest = Path(tempfile.mkdtemp(dir=state, prefix="api-7-"))
    for name in FILES:
        shutil.copyfile(Path(__file__).with_name(name), dest / name)
    api.vlm.prepare(dest)
    api.vlm.installed(dest)
    (dest / "previous-launch.json").write_bytes(original)
    cfg["repo"] = str(dest)
    cfg["arguments"][2] = str(dest / "experiment_api.py")
    return json.dumps(cfg).encode("ascii")


def ready(state, run, job, *, retiring=False):
    folder = state / job
    if not retiring and not (folder / "verified.json").is_file():
        return False
    status = json.loads((folder / "status.json").read_bytes())
    if status.get("status") == "running":
        return False
    report = status.get("experiment", {})
    allowed = {("passed", "finished"), ("needs-review", "needs-review")}
    if retiring:
        marker = json.loads((state / "outbox" / f"{run}-retired.json").read_bytes())
        if (
            job != "job-vlm-edge-015"
            or marker.get("job_id") != job
            or marker.get("run") != run
            or marker.get("replacement") != "job-vlm-edge-016"
            or marker.get("eval_sha256") != api.vlm.SAMPLE_SHA
            or marker.get("reason") != "replaced-by-fixed-150"
            or report.get("error") != "CalledProcessError"
            or not report.get("failed_step", "").endswith("-started")
        ):
            raise SystemExit("Expected a deliberate EvalScope stop after cleanup.")
        allowed = {("failed", "failed")}
    if (
        status.get("id") != job
        or status.get("worker_version") != "api-6"
        or report.get("run") != run
        or report.get("job_id") != job
        or (status.get("status"), report.get("phase")) not in allowed
    ):
        raise SystemExit("No completed matching experiment. Kept current worker.")
    if any(s["status"] == "running" for _, s in api.worker.local_statuses(state)):
        return False
    if retiring:
        # api-7 uses the same durable outbox and resumes any incomplete archives.
        # A legacy n.cmd also waits here but can never switch a failed job.
        return True
    if any(api.pending_jobs(state)):
        return False
    # Check every existing upload marker, including the last service archive.
    seen: dict = {}
    list(api.manual_files(state, seen))
    return not any(api.manual_files(state, seen))


def replace(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        file = Path(tmp) / "launch.json"
        file.write_bytes(data)
        file.replace(path)


def worker_running(state):
    try:
        with exclusive(state / "worker.lock"):
            return False
    except (PermissionError, BlockingIOError):
        return True


def wait_worker(state, running):
    for _ in range(30):
        time.sleep(1)
        if worker_running(state) == running:
            return
    raise TimeoutError("Worker transition timed out")


def switch(state, original, updated):
    launch = state / "task-launch.json"
    if launch.read_bytes() != original or not worker_running(state):
        raise SystemExit("Worker configuration changed. Cancelled.")
    task("stop")
    try:
        wait_worker(state, False)
        with exclusive(state / "worker.lock"):
            if launch.read_bytes() != original:
                raise RuntimeError("Launcher changed")
            replace(launch, updated)
        task("start")
        wait_worker(state, True)
    except Exception:
        if not worker_running(state):
            with exclusive(state / "worker.lock"):
                if launch.read_bytes() == updated:
                    replace(launch, original)
            task("start")
        raise


def wait_and_switch(state, run, job, original, updated, *, retiring=False):
    while True:
        with ExitStack() as guard:
            drained = False
            try:
                if ready(state, run, job, retiring=retiring):
                    if retiring:
                        guard.enter_context(exclusive(state / "retire-switch.lock"))
                    guard.enter_context(exclusive(state / "vlm.lock"))
                    guard.enter_context(exclusive(state / "backfill.lock"))
                    drained = ready(state, run, job, retiring=retiring)
            except OSError:
                pass
            if drained:
                print("Cleanup verified. Switching worker.")
                switch(state, original, updated)
                print("Started new worker. Check api-7 heartbeat.")
                return
        time.sleep(3 if retiring else 20)


def main():
    state = Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker"
    with exclusive(state / "upgrade.lock"):
        run, job = progress.active_run(state / "outbox")
        task("check")
        original = (state / "task-launch.json").read_bytes()
        updated = prepare(state, original)
        print("ARMED", job, run, "- waiting for all groups and uploads. Keep open.")
        wait_and_switch(state, run, job, original, updated)


if __name__ == "__main__":
    main()
