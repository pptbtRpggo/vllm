# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load the verified update manager for each generation after an idle handoff."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from . import experiment_api as app
else:
    import experiment_api as app

BRANCH = "ysy/experiment-queue"
RELEASE = "worker_release_v2.json"
CHECK_SECONDS = 300
LEGACY_FILES = (
    "experiment_api.py",
    "experiment_github.py",
    "run_experiment_queue.py",
    "vlm_edgeshard.py",
    "vlm_edge_node.sh",
    "experiment_worker_handler.ps1",
    "experiment_status.sh",
    "recent_experiments.sh",
)
MANAGER = "experiment_release.py"
FILES = (*LEGACY_FILES, MANAGER)
PROTOCOL = 2
ROOT = Path(__file__).resolve().parent
BUNDLE = f"vlm-{app.vlm.SOURCE}"
PINS = {"source": app.vlm.SOURCE, "data": app.vlm.DATA, "sample": app.vlm.SAMPLE_SHA}


def digest(files, names=FILES):
    hashes = {
        name: hashlib.sha256(files[name].replace(b"\r\n", b"\n")).hexdigest()
        for name in names
    }
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def manifest(*, legacy=False):
    """Compute the release identifier from Git objects, not working-tree edits."""
    rev = app.vlm.git(ROOT, "rev-parse", "HEAD").decode().strip()
    names = LEGACY_FILES if legacy else FILES
    files = {n: app.vlm.git(ROOT, "show", f"{rev}:tools/{n}") for n in names}
    return {"commit": rev, "sha256": digest(files, names)}


def validate(record):
    if (
        not isinstance(record, dict)
        or record.keys() != {"commit", "sha256"}
        or not app.vlm.lower_hex(record["commit"], 40)
        or not app.vlm.lower_hex(record["sha256"])
    ):
        raise ValueError("Bad release record")
    return record


def approved(api):
    api.check_private()
    try:
        obj, _ = api.contents(app.QUEUE, RELEASE)
    except app.ApiError as exc:
        if exc.status == 404:
            return None
        raise
    return validate(json.loads(app.decode_blob(obj)))


def verify(directory, record):
    files = {}
    for name in FILES:
        path = directory / name
        if not app.regular(path):
            raise ValueError("Unexpected worker file")
        files[name] = path.read_bytes()
    if digest(files) != record["sha256"]:
        raise ValueError("Worker file digest mismatch")
    for name in FILES:
        if name.endswith(".py"):
            compile(files[name], name, "exec")
    app.vlm.installed(directory)


def copy_bundle(source, dest):
    # Keep model code and workload local. A worker release cannot supply a bundle.
    for suffix in (".tgz", ".sha256"):
        shutil.copyfile(source / (BUNDLE + suffix), dest / (BUNDLE + suffix))


def install(state):
    """Install in a fresh directory before changing the scheduled task."""
    record = manifest()
    with tempfile.TemporaryDirectory(dir=state) as temp:
        dest = Path(temp)
        for name in FILES:
            shutil.copyfile(ROOT / name, dest / name)
        copy_bundle(state / "api-worker", dest)
        verify(dest, record)
        with tempfile.TemporaryDirectory(dir=dest) as probe:
            test_binding(dest, Path(probe))
        app.worker.write_json(dest / "base.json", record)
        app.worker.write_json(dest / "active.json", record)
        folder = state / ("api-managed-" + dest.name)
        dest.rename(folder)
        return folder


def location(home, record):
    if record == json.loads((home / "base.json").read_bytes()):
        return home
    return home / ("worker-" + validate(record)["commit"])


def stage(api, home, current, candidate):
    """Require private approval and a forward revision on the public worker branch."""
    revision = validate(candidate)["commit"]
    for base, head in (
        (current["commit"], revision),
        (revision, BRANCH.replace("/", "%2F")),
    ):
        result = api.call(f"repos/{app.CODE}/compare/{base}...{head}?per_page=1")[0]
        if result["behind_by"] or result["status"] not in ("ahead", "identical"):
            raise ValueError("Release outside the approved branch or rollback")
    folder = location(home, candidate)
    if folder.exists():
        verify(folder, candidate)
        return
    with tempfile.TemporaryDirectory(dir=home) as temp:
        dest = Path(temp)
        for name in FILES:
            path = f"repos/{app.CODE}/contents/tools/{name}?ref={revision}"
            obj = api.call(path)[0]
            if obj.get("type") != "file" or not 0 < obj["size"] <= 512 * 1024:
                raise ValueError("Unexpected release file")
            (dest / name).write_bytes(app.decode_blob(obj))
        copy_bundle(home, dest)
        verify(dest, candidate)
        dest.rename(folder)


def report(session, current, status, target=None):
    payload = {
        "commit": current["commit"],
        "updater_commit": current["commit"],
        "protocol": PROTOCOL,
        "state": status,
    }
    if target:
        payload["target"] = target["commit"]
    try:
        app.save_verification(session / "release.json", payload)
    except OSError:
        # An open reader on Windows must not take down the supervisor.
        print("Could not update the release display; will retry.", flush=True)
    print("Worker release", payload, flush=True)


def start(home, state, session, record):
    """Boot without dispatch. Accept only a ready worker with the same VLM pins."""
    directory = location(home, record)
    verify(directory, record)
    test_binding(directory, session)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(directory / "experiment_api.py"),
            "--state-dir",
            str(state),
            "--managed",
            str(session),
        ],
        cwd=directory,
    )
    try:
        for _ in range(450):
            if proc.poll() is not None:
                raise RuntimeError("Worker failed to start")
            ready = session / "ready.json"
            if ready.is_file():
                if json.loads(ready.read_bytes()) != PINS:
                    raise ValueError("Changed VLM pins")
                return proc
            time.sleep(0.1)
        raise TimeoutError("Worker readiness timed out")
    except BaseException:
        # Only the unaccepted child we created. It has no permission to take jobs.
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
        raise


def test_binding(directory, session):
    """Exercise PowerShell argument binding without reaching SSH."""
    handler = directory / "experiment_worker_handler.ps1"
    request = session / "request.json"
    app.worker.write_json(
        request, {"parameters": {"action": "live_status", "host": "invalid"}}
    )
    app.worker.write_json(session / "live.json", {"run": "vlm-abcdef012345"})
    probe = subprocess.run(
        [
            shutil.which("powershell.exe") or "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "RemoteSigned",
            "-File",
            str(handler),
            str(session),
            str(request),
            str(session),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=20,
    )
    if probe.returncode == 0 or b"Unknownstatushost" not in b"".join(
        probe.stdout.split()
    ):
        raise RuntimeError("PowerShell query binding check failed")


def monitor(api, home, session, proc, current):
    """Network requests run in this supervisor, never on the dispatch thread."""
    pending = None
    rejected = home / "rejected.json"
    while proc.poll() is None:
        try:
            candidate = approved(api)
            if candidate and candidate != current:
                if rejected.exists() and json.loads(rejected.read_bytes()) == candidate:
                    report(session, current, "rolled-back", candidate)
                elif pending is None:
                    stage(api, home, current, candidate)
                    report(session, current, "waiting-for-idle", candidate)
                    (session / "switch").touch()
                    pending = candidate
            elif not pending:
                report(session, current, "current")
        except Exception as exc:
            print("Update deferred:", app.safe_error(exc), flush=True)
            report(session, current, "check-failed", pending)
        try:
            proc.wait(timeout=CHECK_SECONDS)
        except subprocess.TimeoutExpired:
            continue
    if proc.returncode == 42 and pending:
        # Approval may have been withdrawn during a long benchmark.
        try:
            if approved(api) == pending:
                return pending
        except Exception as exc:
            print("Release confirmation deferred:", app.safe_error(exc), flush=True)
        return current
    if proc.returncode:
        raise RuntimeError("Worker exited unexpectedly")
    return None


def load_manager(home, record):
    """Only select a verified sibling updater, never a queue-specified path."""
    directory = location(home, record)
    verify(directory, record)
    path = directory / MANAGER
    if path.read_bytes() == (ROOT / MANAGER).read_bytes():
        return sys.modules[__name__]
    name = "pp_manager_" + record["commit"]
    if __package__:
        name = __package__ + "." + name
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the approved update manager")
    manager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(manager)
    if (
        manager.PROTOCOL != PROTOCOL
        or manager.PINS != PINS
        or manager.BRANCH != BRANCH
        or manager.RELEASE != RELEASE
        or manager.FILES != FILES
        or not all(
            callable(getattr(manager, n)) for n in ("start", "monitor", "report")
        )
    ):
        raise ValueError("Incompatible update manager")
    return manager


def supervise(api, home, state):
    """Keep the launch path and recovery protocol stable across generations."""
    current = validate(json.loads((home / "active.json").read_bytes()))
    target = current
    while target:
        with tempfile.TemporaryDirectory(dir=home) as temp:
            session = Path(temp)
            try:
                manager = load_manager(home, target)
                proc = manager.start(home, state, session, target)
            except Exception as exc:
                if target == current:
                    raise
                print("Restoring previous worker:", app.safe_error(exc), flush=True)
                app.save_verification(home / "rejected.json", target)
                target = current
                continue
            if target != current:
                app.save_verification(home / "active.json", target)
                current = target
            manager.report(session, current, "running")
            (session / "go").touch()
            if (home / "previous-launch.json").is_file():
                try:
                    app.save_verification(home / "started.json", current)
                except OSError:
                    print("Startup receipt unavailable. Check heartbeat.", flush=True)
            target = manager.monitor(api, home, session, proc, current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--manifest", action="store_true")
    modes.add_argument("--legacy-manifest", action="store_true")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    if args.manifest or args.legacy_manifest:
        print(json.dumps(manifest(legacy=args.legacy_manifest)))
        return
    if not args.state_dir:
        parser.error("Missing worker state directory")
    state = args.state_dir.resolve()
    if args.install:
        print(install(state).name)
        return
    with (state / "supervisor.lock").open("a+b") as lock:
        app.worker.lock_worker(lock)
        supervise(app.configure(state, False, ""), ROOT, state)


if __name__ == "__main__":
    main()
