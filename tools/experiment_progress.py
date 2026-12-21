# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Watch the active legacy benchmark without loading or restarting the worker."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

if __package__:
    from . import experiment_api as api
else:
    import experiment_api as api


def finished(box, run):
    return any(
        (box / f"{run}-{phase}.json").exists()
        for phase in ("finished", "failed", "needs-review", "profile-complete")
    )


def active_run(box):
    # Read immutable outbox events only. api-6 replaces experiment.json on
    # Windows and a concurrent reader could briefly prevent that replacement.
    events = sorted(
        box.glob("vlm-????????????-started.json"),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    for path in events:
        if not api.regular(path):
            continue
        data = json.loads(path.read_bytes())
        run = path.name[:16]
        if (
            api.vlm.lower_hex(run[4:], 12)
            and data.get("run") == run
            and data.get("phase") == "started"
            and data.get("source") == api.vlm.SOURCE
            and data.get("stage") in ("resume", "full")
            and api.safe_label(data.get("job_id"))
        ):
            if not finished(box, run):
                return run, data["job_id"]
            break
    raise api.ApiError("No active queued benchmark. Original worker unchanged.")


def summarize(raw):
    """Publish only numerical observations from the current client log."""
    lines = raw.splitlines()
    if lines == ["no-client-directory"]:
        return {"group": None}
    groups = {
        f"{mode}-{label}-{width}"
        for mode in api.vlm.PAIRS
        for label, _, widths in api.vlm.cases(mode, "27,1")
        for width in widths
    }
    result = {}
    part = None
    for line in lines:
        if line.startswith("group=") and line[6:] in groups:
            result["group"] = line[6:]
        elif line in ("phase=warmup", "phase=eval"):
            part = line[6:]
            result[part] = {"expected": 100 if part == "warmup" else 400}
        elif line == "service":
            part = None
        elif part and line.startswith("bytes="):
            for item in line.split():
                key, _, value = item.partition("=")
                if key in ("bytes", "mtime") and value.isdecimal():
                    result[part][key] = int(value)
        elif part:
            progress = api.vlm.benchmark_progress(line, result[part]["expected"])
            if progress and "success" not in result[part]:
                result[part].update(progress)
        else:
            key, _, value = line.partition(": ")
            if (
                key
                in (
                    "Avg prompt throughput",
                    "Avg generation throughput",
                    "Running",
                    "Waiting",
                )
                and value.replace(".", "", 1).isdecimal()
            ):
                result.setdefault("service", {})[key] = float(value)
    if "group" not in result or "service" not in lines:
        raise ValueError("No complete observation")
    return result


def sample(run):
    handler = Path(__file__).with_name("experiment_worker_handler.ps1")
    result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "RemoteSigned",
            "-File",
            str(handler),
            "-ProgressRun",
            run,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=55,
        check=True,
    )
    return summarize(result.stdout.decode("utf-8", "replace"))


def watch(state):
    box = state / "outbox"
    api.check_outbox(box)
    run, job = active_run(box)
    print("Read-only watcher:", job, run, "on 53. Ctrl+C closes only this window.")
    last = marker = None
    due = 0
    while not finished(box, run):
        try:
            observation = sample(run)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            observation = {
                "query_error": type(exc).__name__,
                "code": getattr(exc, "returncode", None),
            }
        print(api.worker.now(), observation)
        # Leave delivery to the existing uploader. Keep at most one outstanding
        # snapshot, and do not modify a published or currently uploading file.
        if (
            observation != last
            and time.monotonic() >= due
            and (not marker or marker.is_file())
            and not finished(box, run)
        ):
            name = f"{run}-progress-{time.time_ns()}.log"
            tmp = box / (name + ".part")
            record = dict(
                run=run, job_id=job, sampled_at=api.worker.now(), **observation
            )
            tmp.write_text(json.dumps(record), "utf-8")
            tmp.rename(box / name)
            marker = (
                state
                / "verified-files"
                / (hashlib.sha256(name.encode()).hexdigest() + ".json")
            )
            last = observation
            due = time.monotonic() + 90
        time.sleep(30)
    print("Experiment ended. Watcher exiting.")


def main():
    state = Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker"
    with (state / "progress.lock").open("a+b") as lock:
        try:
            api.worker.lock_worker(lock)
        except (PermissionError, BlockingIOError):
            raise SystemExit("Progress watcher already active.") from None
        try:
            watch(state)
        except api.ApiError as exc:
            raise SystemExit(str(exc)) from None
        except KeyboardInterrupt:
            print("Stopped watcher only.")


if __name__ == "__main__":
    main()
