# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local, one-time v2 installer for the 017 and throughput campaign."""

import hashlib
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

if __package__:
    from . import experiment_release as release
    from . import experiment_upgrade as upgrade
else:
    import experiment_release as release
    import experiment_upgrade as upgrade

JOBS = (
    "job-vlm-edge-017",
    "job-plan-throughput-local-001",
    "job-plan-throughput-pair-001",
)


def confirmed(state, job):
    """Match the current terminal status to a verified GitHub upload."""
    folder = state / job
    try:
        raw = (folder / "status.json").read_bytes()
        status = json.loads(raw)
        receipt = json.loads((folder / "verified.json").read_bytes())
        entry = receipt["manifest"]["files"][f"results/{job}.json"]
        return (
            status["id"] == job
            and status["status"] in ("passed", "needs-review", "failed", "interrupted")
            and entry["sha256"] == hashlib.sha256(raw).hexdigest()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def config(state, original, dest):
    cfg = json.loads(original)
    old = Path(cfg["repo"])
    if (
        old.parent != state
        or not old.name.startswith("api-managed-")
        or cfg["arguments"]
        != ["-3", "-u", str(old / release.MANAGER), "--state-dir", str(state)]
        or dest.parent != state
        or not dest.name.startswith("api-managed-")
    ):
        raise ValueError("Expected a managed local API worker")
    cfg["repo"] = str(dest)
    cfg["arguments"][2] = str(dest / release.MANAGER)
    return json.dumps(cfg).encode("ascii")


def task_ready():
    # Task Scheduler may need a few seconds after both Python processes exit.
    return (
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                upgrade.CHECK + "if ($t.State -ne 'Ready') {exit 1}",
            ],
            timeout=30,
        ).returncode
        == 0
    )


def activate(state, original, updated, dest, record):
    path = state / "task-launch.json"
    while not task_ready():
        time.sleep(2)
    try:
        with (
            upgrade.exclusive(state / "supervisor.lock"),
            upgrade.exclusive(state / "worker.lock"),
        ):
            if path.read_bytes() != original:
                raise RuntimeError("Launch configuration changed")
            release.verify(dest, record)
            if json.loads((dest / "active.json").read_bytes()) != record:
                raise RuntimeError("Prepared release changed")
            upgrade.replace(path, updated)
        upgrade.task("start")
        # Only the new supervisor writes this local marker after child readiness.
        for _ in range(90):
            marker = dest / "started.json"
            if marker.is_file() and json.loads(marker.read_bytes()) == record:
                return
            time.sleep(1)
        raise TimeoutError("Check the v2 heartbeat")
    except Exception:
        # Never replace the configuration of a live worker, even on timeout.
        if task_ready():
            with (
                upgrade.exclusive(state / "supervisor.lock"),
                upgrade.exclusive(state / "worker.lock"),
            ):
                if path.read_bytes() == updated:
                    upgrade.replace(path, original)
            if path.read_bytes() == original:
                upgrade.task("start")
        raise


def arm(state):
    launch = state / "task-launch.json"
    original = launch.read_bytes()
    old = Path(json.loads(original)["repo"])
    config(state, original, old)
    if b"worker_release_v2.json" in (old / release.MANAGER).read_bytes():
        print("Already installed: v2.")
        return
    upgrade.task("check")
    dest = release.install(state)
    record = json.loads((dest / "base.json").read_bytes())
    updated = config(state, original, dest)
    (dest / "previous-launch.json").write_bytes(original)
    ticket = {
        "commit": record["commit"],
        "launch": hashlib.sha256(original).hexdigest(),
        "id": uuid.uuid4().hex,
    }
    print("ARMED V2 - keep both windows open. Waiting for jobs and uploads.")
    previous = None
    while True:
        pending = [job for job in JOBS if not confirmed(state, job)]
        if not pending:
            break
        if pending != previous:
            print("Waiting:", ", ".join(pending))
            previous = pending
        time.sleep(10)
    if launch.read_bytes() != original:
        raise RuntimeError("Launcher changed. Kept existing worker.")
    release.verify(dest, record)
    request = state / "v2-request.json"
    ack = state / "v2-idle.json"
    print("Receipts matched. Waiting for the worker to finish all uploads.")
    with upgrade.exclusive(state / ("v2-" + ticket["id"] + ".lock")):
        release.app.save_verification(request, ticket)
        try:
            while not ack.is_file() or json.loads(ack.read_bytes()) != ticket:
                time.sleep(2)
        finally:
            request.unlink(missing_ok=True)
    activate(state, original, updated, dest, record)
    print("STARTED V2", record["commit"], "- check the next heartbeat.")


def main():
    state = (Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker").resolve()
    with upgrade.exclusive(state / "upgrade.lock"):
        arm(state)


if __name__ == "__main__":
    main()
