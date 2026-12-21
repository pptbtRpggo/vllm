# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Locally replace the 400-request job with a fresh run over a frozen subset."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import experiment_upgrade as upgrade
else:
    import experiment_upgrade as upgrade

api = upgrade.api
OLD = "job-vlm-edge-015"
NEW = "job-vlm-edge-016"


def read(path):
    return json.loads(path.read_bytes())


def preset(state, run, *, stopped=False):
    folder = state / OLD
    job = read(folder / "request.json")
    params = api.vlm.validate_job(job)
    status = read(folder / "status.json")
    record = read(state / "outbox" / f"{run}-profiles-reused.json")
    if (
        job["id"] != OLD
        or status["id"] != OLD
        or status["status"] != ("failed" if stopped else "running")
        or status["worker_version"] != "api-6"
        or (state / NEW).exists()
        or params.get("resume_from") != "job-vlm-edge-014"
        or record["job_id"] != OLD
        or record["run"] != run
        or record["archives"] != params["archives"]
        or record["plans"] != {"local": "27,1", "pair": "27,1"}
        or record["npus"] != {"local": {"53": "3,5"}, "pair": {"53": "3", "55": "3"}}
    ):
        raise SystemExit("Unexpected previous job. Nothing stopped.")
    parent = read(state / params["resume_from"] / "experiment.json")
    for mode, label in (("local", "profile"), ("pair", "diagnostics")):
        name = f"{parent['run']}-{mode}-{label}-53.tar.gz"
        plan, _ = api.vlm.read_profile(
            state / "outbox" / name, mode, params["archives"][mode]
        )
        if plan != record["plans"][mode]:
            raise SystemExit("Profile mismatch. Nothing stopped.")
    job["id"] = NEW
    params["eval_count"] = 150
    api.vlm.validate_job(job)
    return job


def wait_first(box, run):
    key = box / f"{run}-local-equal-8-recorded.json"
    while not key.exists():
        if upgrade.progress.finished(box, run):
            raise SystemExit("Old experiment ended before the first archive.")
        time.sleep(5)
    receipt = read(key)
    if (
        receipt["run"] != run
        or receipt["job_id"] != OLD
        or receipt["phase"] != "local-equal-8-recorded"
        or not (box / f"{run}-local-equal-8-53.tar.gz").is_file()
        or not (box / f"{run}-local-equal-8.log").is_file()
    ):
        raise SystemExit("Missing first archive. Nothing stopped.")


def recover(state):
    """Run a foreground worker only after the old benchmark has exited."""
    if (state / NEW).exists():
        raise SystemExit("016 already claimed. No second launch.")
    launch = state / "task-launch.json"
    original = launch.read_bytes()
    record = read(state / OLD / "experiment.json")
    run = record["run"]
    if not run.startswith("vlm-") or not api.vlm.lower_hex(run[4:], 12):
        raise SystemExit("Invalid retired run")
    if not upgrade.ready(state, run, OLD, retiring=True):
        raise SystemExit("A job is still active. Nothing stopped.")
    job = preset(state, run, stopped=True)
    config = read(launch)
    if Path(config["repo"]) == state / "api-worker":
        updated = upgrade.prepare(state, original)
    else:
        existing = Path(config["repo"])
        if existing.parent != state or not existing.name.startswith("api-7-"):
            raise SystemExit("Unknown installation")
        updated = upgrade.prepare(
            state, (existing / "previous-launch.json").read_bytes()
        )
    dest = Path(json.loads(updated)["repo"])
    api.worker.write_json(dest / "once-150.json", [job])
    with upgrade.exclusive(state / "vlm.lock"):
        if launch.read_bytes() != original or not upgrade.ready(
            state, run, OLD, retiring=True
        ):
            raise SystemExit("Worker changed. No action.")
        if upgrade.worker_running(state):
            print("Waiting for the idle worker to exit. Ctrl+C in OLD window only.")
            try:
                upgrade.task("stop")
            except subprocess.SubprocessError:
                print("Close old idle worker window. Keep this one open.")
            while upgrade.worker_running(state):
                if (state / NEW).exists():
                    raise SystemExit("016 already running.")
                time.sleep(1)
        with upgrade.exclusive(state / "worker.lock"):
            if (state / NEW).exists() or launch.read_bytes() != original:
                raise SystemExit("Already switched.")
            upgrade.replace(launch, updated)
    print("Starting api-7 with 016, 150 samples. Keep this window open.")
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-u",
                str(dest / "experiment_api.py"),
                "--state-dir",
                str(state),
            ],
            cwd=dest,
        )
    )


def main():
    state = Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker"
    if sys.argv[1:] == ["--recover"]:
        with upgrade.exclusive(state / "fixed150-recovery.lock"):
            recover(state)
        return
    box = state / "outbox"
    with upgrade.exclusive(state / "fixed150.lock"):
        run, job = upgrade.progress.active_run(box)
        if job != OLD:
            raise SystemExit("Expected active 015 only. Nothing stopped.")
        upgrade.task("check")
        request = preset(state, run)
        original = (state / "task-launch.json").read_bytes()
        updated = upgrade.prepare(state, original)
        dest = Path(json.loads(updated)["repo"])
        api.worker.write_json(dest / "once-150.json", [request])
        print("ARMED 150 - preserving first archive, then restarting. Keep open.")
        wait_first(box, run)
        if upgrade.progress.active_run(box) != (run, OLD):
            raise SystemExit("Run changed. Nothing stopped.")
        print("First archive saved. Retiring only the old EvalScope client.")
        handler = Path(__file__).with_name("experiment_worker_handler.ps1")
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "RemoteSigned",
                "-File",
                str(handler),
                "-RetireClient",
                run,
            ],
            timeout=120,
            check=True,
        )
        api.worker.write_json(
            box / f"{run}-retired.json",
            {
                "run": run,
                "job_id": OLD,
                "reason": "replaced-by-fixed-150",
                "replacement": NEW,
                "eval_sha256": api.vlm.SAMPLE_SHA,
            },
        )
        print("Waiting for old service cleanup. Uploads continue on api-7. Keep open.")
        upgrade.wait_and_switch(state, run, OLD, original, updated, retiring=True)


if __name__ == "__main__":
    main()
