# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Windows experiment worker with separate experiment, control and query lanes."""

import argparse
import ctypes
import getpass
import hashlib
import json
import logging
import os
import stat
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import quote

if __package__:
    from . import run_experiment_queue as worker
    from . import vlm_edgeshard as vlm
    from .experiment_github import (
        CODE,
        PART_SIZE,
        QUEUE,
        RESULTS,
        ApiError,
        GitHub,
        decode_blob,
        fingerprint,
        publish,
    )
else:
    import run_experiment_queue as worker
    import vlm_edgeshard as vlm
    from experiment_github import (
        CODE,
        PART_SIZE,
        QUEUE,
        RESULTS,
        ApiError,
        GitHub,
        decode_blob,
        fingerprint,
        publish,
    )

VERSION = "api-7"
POLL = 15
HEARTBEAT = 60
LIVE_INTERVAL = 30
QUERY_LIMIT = 2
# PP2 experiments, read-only queries, uploader, queue, control and heartbeat.
WORKERS = QUERY_LIMIT + len(vlm.PAIR_PORTS) + 4
TASKS = "tasks/current.json"
PAIR_TASKS = "tasks/parallel.json"
COMPARISONS = "tasks/comparisons.json"
LINK_TASKS = "tasks/hccn_links.json"
UP_TASKS = "tasks/hccn_up.json"
LOG = worker.logger
ACTIONS = {
    "smoke",
    "inventory",
    "recent_experiments",
    "live_status",
    "hccn_links",
    "pp4_archive",
    "service_pair",
}


def protect(value, decrypt=False):
    """Current Windows user DPAPI, no plaintext credentials in task arguments."""
    if os.name != "nt":
        raise ApiError("Install this worker on Windows")
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]

    buf = ctypes.create_string_buffer(value)
    src, dst = Blob(len(value), ctypes.addressof(buf)), Blob()
    dll = ctypes.WinDLL("crypt32", use_last_error=True)
    fn = dll.CryptUnprotectData if decrypt else dll.CryptProtectData
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
        raise ApiError("Windows credential storage failed. Check the Windows account.")
    try:
        return ctypes.string_at(dst.data, dst.size)
    finally:
        ctypes.memset(dst.data, 0, dst.size)
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dst.data))


def validate_replica(params):
    """Allow one time-limited stop, tied to a freshly inspected replica pair."""
    if (
        set(params) != {"action", "host", "card", "pin", "expires"}
        or params["action"] != "release_replica"
        or params["host"] != "55"
        or type(params["card"]) is not int
        or params["card"] not in (0, 1)
        or type(params["expires"]) is not int
        or not vlm.lower_hex(params["pin"], 64)
    ):
        raise ValueError("Invalid replica maintenance request")


def validate_link_up(params):
    """Only an explicit, expiring request can start a port on the PP head."""
    cards = params.get("cards")
    if (
        set(params) != {"action", "host", "cards", "expires"}
        or params["action"] != "hccn_up"
        or params["host"] != "53"
        or type(params["expires"]) is not int
        or not isinstance(cards, list)
        or not 1 <= len(cards) <= 3
        or any(type(i) is not int or i not in (2, 3, 7) for i in cards)
        or len(cards) != len(set(cards))
    ):
        raise ValueError("Link up requires distinct cards from 2, 3, 7 on host 53")


def parse_tasks(raw):
    """Validate the controller's explicit experiment list before dispatch."""
    spec = json.loads(raw)
    if not isinstance(spec, dict) or spec.keys() != {"jobs", "cancel"}:
        raise ValueError("Expected jobs and cancel")
    jobs = worker.parse_jobs(json.dumps(spec["jobs"]))
    for job in jobs:
        if not job["id"].startswith("job-plan-"):
            raise ValueError("Plan IDs must use a separate namespace")
        params = job["parameters"]
        if params.get("action") == "hccn_up":
            if job["commit"] != vlm.SOURCE:
                raise ValueError("Link up cannot select source code")
            validate_link_up(params)
        elif params.get("action") == "release_replica":
            if job["commit"] != vlm.SOURCE:
                raise ValueError("Replica maintenance cannot select source code")
            validate_replica(params)
        elif params.get("action") == "pp4_network":
            # The test needs the actual PP4 Ray port. Run it on the serial
            # lane when no experiment owns the port, never in a query slot.
            if job["commit"] != vlm.SOURCE or params != {"action": "pp4_network"}:
                raise ValueError("PP4 network check accepts no parameters")
        elif params.get("action") in ACTIONS:
            if job["commit"] != vlm.SOURCE:
                raise ValueError("Queries cannot select a different source")
            validate_query(params)
        elif vlm.validate_job(job)["stage"] not in ("matrix", "profile"):
            raise ValueError("Expected a matrix or profile")
    cancel = spec["cancel"]
    if not isinstance(cancel, list) or any(not vlm.valid_parent(j) for j in cancel):
        raise ValueError("Cancellation requires explicit job IDs")
    return jobs, frozenset(cancel)


def read_tasks(api, tag, path=TASKS):
    try:
        obj, new_tag = api.contents(QUEUE, path, tag)
    except ApiError as exc:
        if exc.status == 404:
            return ([], frozenset()), ""
        raise
    if obj is None:
        return None, tag
    api.check_private()
    return parse_tasks(decode_blob(obj)), new_tag


def read_managed_tasks(api, cache):
    """Keep staged comparisons and link probes invisible to older workers."""
    previous = cache if isinstance(cache, dict) else {}
    fresh = {}
    changed = False
    jobs = []
    cancelled = set()
    for path in (TASKS, PAIR_TASKS, COMPARISONS, LINK_TASKS, UP_TASKS):
        prior, etag = previous.get(path, (None, ""))
        data, tag = read_tasks(api, etag, path)
        if data is None:
            if prior is None:
                raise ValueError("Missing experiment queue snapshot")
            data = prior
        elif data != prior:
            changed = True
        entries, stops = data
        if any(
            (j["parameters"]["action"] in ("hccn_up", "release_replica"))
            != (path == UP_TASKS)
            for j in entries
        ) or (path == UP_TASKS and stops):
            raise ValueError("Link up requires the dedicated maintenance queue")
        if path == LINK_TASKS and (
            stops or any(j["parameters"]["action"] != "hccn_links" for j in entries)
        ):
            raise ValueError("Link queue accepts only read-only link probes")
        if path == COMPARISONS and any(
            not j["parameters"].get("compare_edgeshard") for j in entries
        ):
            raise ValueError("Expected a matched EdgeShard comparison")
        if path == PAIR_TASKS and any(
            "pair_lane" not in j["parameters"] for j in entries
        ):
            raise ValueError("Parallel queue requires explicit PP2 lanes")
        jobs.extend(entries)
        cancelled.update(stops)
        fresh[path] = data, tag
    if len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate ID across experiment queues")
    result = (jobs, frozenset(cancelled)) if changed else None
    return result, fresh


def compatible(params, reserved):
    """Serial jobs run alone. Each lane reserves every card on both hosts."""
    if not reserved:
        return True
    lane = params.get("pair_lane")
    return bool(lane) and all(
        lane != other["pair_lane"]
        and all(
            set(params["devices"].get(host, [])).isdisjoint(
                other["devices"].get(host, [])
            )
            for host in ("53", "55")
        )
        for other in reserved
    )


def validate_query(params):
    action = params.get("action")
    if action == "service_pair":
        if params != {"action": "service_pair", "host": "55"}:
            raise ApiError("Replica check requires host 55 and no options")
        return
    if action == "pp4_archive":
        if params != {"action": "pp4_archive", "host": "53"}:
            raise ApiError("PP4 archive scan requires host 53 and no options")
        return
    if action == "hccn_links":
        cards = params.get("cards")
        if (
            set(params) != {"action", "host", "cards"}
            or params["host"] not in ("53", "55")
            or not isinstance(cards, list)
            or not 1 <= len(cards) <= 8
            or any(type(n) is not int or not 0 <= n <= 7 for n in cards)
            or len(set(cards)) != len(cards)
        ):
            raise ApiError("Expected a PP host and distinct NPU IDs from 0 to 7")
        return
    if action == "inventory" and set(params) == {"action", "host"}:
        if params["host"] not in ("53", "55", "63"):
            raise ApiError("Unknown inventory host")
        return
    if action == "live_status":
        if set(params) != {"action", "host"} or params["host"] not in ("53", "55"):
            raise ApiError("Invalid job. Select 53 or 55 for live status")
        return
    allowed = {"action", "include_55"} if action == "inventory" else {"action"}
    if (
        not isinstance(action, str)
        or action not in ACTIONS
        or set(params) - allowed
        or type(params.get("include_55", False)) is not bool
    ):
        raise ApiError("Invalid job. Only installed actions are supported")


def load_queue(api, etag="", *, edge=False, resume=False, continuation=False):
    # Keep older workers polling their original queue during rollout.
    path = "edgeshard_queue.json" if edge else "experiment_queue.json"
    if resume:
        path = "edgeshard_resume_queue.json"
    if continuation:
        path = "edgeshard_continue_queue.json"
    try:
        obj, new_tag = api.contents(QUEUE, path, etag)
    except ApiError as exc:
        if not (edge or resume or continuation) or exc.status != 404:
            raise
        return [], ""
    if obj is None:
        return None, etag
    api.check_private()
    jobs = worker.parse_jobs(decode_blob(obj))
    for job in jobs:
        params = job["parameters"]
        if edge or resume or continuation:
            try:
                vlm.validate_job(job)
                if "source_sha256" in params or params["stage"] == "matrix":
                    raise ValueError("Use the project task queue")
                if (params["stage"] == "resume") != (resume or continuation) or (
                    ("completed" in params) != continuation
                ):
                    raise ValueError("Wrong EdgeShard queue")
            except ValueError as exc:
                raise ApiError(
                    "Invalid job. Use the installed EdgeShard preset"
                ) from exc
            continue
        validate_query(params)
    return jobs, new_tag


def configure(state, setup, proxy, renew=False):
    path = state / "api-settings.json"
    cfg = json.loads(path.read_text("utf-8")) if path.exists() else {}
    if not cfg and not setup:
        raise ApiError("Run tools\\a.cmd first")
    if not cfg or renew:
        if not sys.stdin.isatty():
            raise ApiError("Use a local terminal for setup")
        token = getpass.getpass(
            "GitHub PAT for the private results repo (hidden): "
        ).strip()
    else:
        token = protect(bytes.fromhex(cfg["protected"]), decrypt=True).decode()
    proxy = proxy or cfg.get("proxy", "")
    api = GitHub(token, proxy)
    if setup:
        api.connect()
        if cfg and api.repo != cfg["repo"]:
            raise ApiError("Results account changed")
        load_queue(api)
        api.head()
        api.heartbeat(
            {
                "worker_version": VERSION,
                "state": "installing",
                "updated_at": worker.now(),
            }
        )
        worker.write_json(
            path,
            {
                "repo": api.repo,
                "proxy": proxy,
                "protected": protect(token.encode()).hex(),
            },
        )
        print("API CHECK OK. Results repository is private.")
    else:
        api.repo = cfg["repo"]
    return api


def preflight(api, job):
    # Never execute downloaded code. Only check the pinned public revision.
    sha = job["commit"]
    branch = quote("ysy/hetero-pp-v023", safe="")
    result = api.call(f"repos/{CODE}/compare/{sha}...{branch}?per_page=1")[0]
    if result["status"] not in ("ahead", "identical") or result["behind_by"] != 0:
        raise ApiError("Revision is outside the approved code branch")
    if job["parameters"]["action"] == "smoke":
        for script in ("start_hetero_pp_docker.sh", "benchmark_gsm8k.sh"):
            obj = api.call(
                f"repos/{CODE}/contents/examples/online_serving/"
                f"hetero_pp/{script}?ref={sha}"
            )[0]
            if obj.get("type") != "file" or not decode_blob(obj):
                raise ApiError("Script availability check failed")


def run_job(folder, job, experiment=None):
    state = folder / "status.json"
    log = folder / "run.log"
    status = json.loads(state.read_text("utf-8"))
    try:
        if job["parameters"]["action"] == "vlm_edgeshard":
            params = vlm.validate_job(job)
            status["parameters"] = params
            if params["stage"] == "check":
                blob = vlm.installed(Path(__file__).parent)
                status["bundle_sha256"] = hashlib.sha256(blob).hexdigest()
                log.write_text(
                    "Installed EdgeShard bundle verified. No SSH or NPU use.\n", "utf-8"
                )
                code = 0
            else:
                handler = Path(__file__).with_name("experiment_worker_handler.ps1")
                cmd = [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "RemoteSigned",
                    "-File",
                    str(handler),
                    "-EdgeShard",
                    "-QueuedRequest",
                    str(folder / "request.json"),
                ]
                code = worker.stream_handler(cmd, folder, log)
                receipt = folder / "experiment.json"
                if receipt.exists():
                    report = json.loads(receipt.read_text("utf-8"))
                    if (
                        report.get("job_id") != job["id"]
                        or report.get("source") != job["commit"]
                        or report.get("source_sha256") != params.get("source_sha256")
                    ):
                        raise ValueError("Wrong experiment receipt")
                    status["experiment"] = report
                expected = (
                    "profile-complete" if params["stage"] == "profile" else "finished"
                )
                if code == 0 and status.get("experiment", {}).get("phase") != expected:
                    raise ValueError("Missing completed experiment receipt")
        elif job["parameters"]["action"] == "smoke":
            log.write_text(
                f"Experiment scripts verified via API at {job['commit']}\n",
                encoding="utf-8",
            )
            code = 0
        else:
            # This is a fixed local script, never a path or command from GitHub.
            if job["parameters"]["action"] == "hccn_links":
                validate_query(job["parameters"])
                status["parameters"] = job["parameters"]
            if job["parameters"]["action"] == "service_pair":
                validate_query(job["parameters"])
                status["parameters"] = job["parameters"]
            if job["parameters"]["action"] == "pp4_network":
                status["parameters"] = job["parameters"]
            if job["parameters"]["action"] == "live_status":
                status["host"] = job["parameters"]["host"]
                live = live_snapshot(folder.parent, experiment)
                if not live:
                    log.write_text("No active queued experiment with a run ID.\n")
                    raise ValueError("No active run")
                status["observed_job"] = experiment
                status["observed_run"] = live["run"]
                worker.write_json(folder / "live.json", {"run": live["run"]})
                log.write_bytes((json.dumps(live, ensure_ascii=False) + "\n").encode())
            handler = Path(__file__).with_name("experiment_worker_handler.ps1")
            cmd = [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "RemoteSigned",
                "-File",
                str(handler),
                str(folder),
                str(folder / "request.json"),
                str(folder),
            ]
            if job["parameters"]["action"] == "recent_experiments":
                cmd.append("-ModelPaths")
            params = job["parameters"]
            if params["action"] in ("hccn_up", "release_replica"):
                if params["action"] == "release_replica":
                    validate_replica(params)
                    limit = 600
                else:
                    validate_link_up(params)
                    limit = 7200
                status["parameters"] = params
                with (folder.parent / "vlm.lock").open("a+b") as lock:
                    worker.lock_worker(lock)
                    if not 0 < params["expires"] - time.time() <= limit:
                        log.write_text("Expired maintenance request. No SSH attempted.\n")
                        raise ValueError("Invalid maintenance window")
                    code = worker.stream_handler(cmd, folder, log)
            else:
                code = worker.stream_handler(cmd, folder, log)
            if job["parameters"]["action"] == "live_status":
                suffixes = [f"pair-{status['host']}"]
                suffixes.extend((f"local-{status['host']}", "eval"))
                lines = log.read_text("utf-8", errors="replace").splitlines()
                status["containers"] = [
                    f"{live['run']}-{suffix}"
                    for suffix in suffixes
                    if f"container={live['run']}-{suffix} running" in lines
                ]
        outcome = "passed" if code == 0 else "failed"
        if code == 3 and status.get("experiment", {}).get("phase") == "needs-review":
            outcome = "needs-review"
        if code == 4 and status.get("experiment", {}).get("phase") == "cancelled":
            # Older uploaders also recognize interrupted receipts.
            outcome = "interrupted"
            status["cancelled"] = True
        status.update(status=outcome, exit_code=code)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__)
    status["finished_at"] = worker.now()
    worker.write_json(state, status)
    LOG.info("%s %s. Receipt pending.", job["id"], status["status"])
    return status


def regular(path):
    info = path.lstat()
    return stat.S_ISREG(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def safe_label(value):
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 80
        and not set(value).difference("abcdefghijklmnopqrstuvwxyz0123456789-")
    )


def live_snapshot(state, name):
    """Read the current run's local SSH log tails without waiting for uploads."""
    if not safe_label(name) or not name.startswith("job-"):
        return None
    try:
        receipt = json.loads((state / name / "experiment.json").read_bytes())
        run = receipt["run"]
        if receipt.get("source_sha256") is not None or receipt["source"] != vlm.SOURCE:
            job = json.loads((state / name / "request.json").read_bytes())
            expected = vlm.validate_job(job)["source_sha256"]
            if (
                name != job["id"]
                or job["commit"] != receipt["source"]
                or expected != receipt.get("source_sha256")
            ):
                return None
        if (
            receipt["job_id"] != name
            or not isinstance(run, str)
            or not run.startswith("vlm-")
            or not vlm.lower_hex(run[4:], 12)
            or not (state / run).is_dir()
            or (state / run).is_symlink()
            or getattr((state / run).lstat(), "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not isinstance(receipt.get("phase"), str)
            or not isinstance(receipt.get("timestamp"), (float, int))
            or not isinstance(receipt.get("logs", []), list)
        ):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    result = {
        "job_id": name,
        "source": receipt["source"],
        "source_sha256": receipt.get("source_sha256"),
        "run": run,
        "phase": receipt["phase"],
        "phase_started_at": receipt["timestamp"],
        "sampled_at": worker.now(),
        "logs": {},
    }
    for key in (
        "plans",
        "npus",
        "pair_lane",
        "api_port",
        "master_port",
        "layers",
        "expected",
        "counts_verified",
        "progress",
        "recommendations",
    ):
        if key in receipt:
            result[key] = receipt[key]
    for filename in receipt.get("logs", [])[:3]:
        if (
            not isinstance(filename, str)
            or not filename.endswith(".log")
            or not safe_label(filename[:-4])
        ):
            continue
        path = state / run / filename
        try:
            if not regular(path):
                continue
            with path.open("rb") as stream:
                info = os.fstat(stream.fileno())
                stream.seek(max(0, info.st_size - 8192))
                tail = stream.read(8192).decode("utf-8", "replace")
        except OSError:
            continue
        result["logs"][filename] = {
            "bytes": info.st_size,
            "mtime": info.st_mtime,
            "tail": vlm.clean_tail(tail),
        }
        if result.get("expected") in (100, 150, 400) and filename.endswith(
            ("-warmup.log", "-eval.log")
        ):
            result["progress"] = vlm.benchmark_progress(tail, result["expected"])
    return result


def model_snapshot(state):
    """Run the installed read-only probe once, independent of the poller."""
    outbox = state / "outbox"
    if not (state / "api-settings.json").is_file() or not outbox.is_dir():
        raise ApiError("Install the private API worker first")
    check_outbox(outbox)
    with tempfile.TemporaryDirectory(prefix="models-", dir=state) as tmp:
        folder = Path(tmp)
        job = {"id": folder.name, "parameters": {"action": "recent_experiments"}}
        worker.write_json(folder / "request.json", job)
        worker.write_json(folder / "status.json", {"id": folder.name})
        status = run_job(folder, job)
        log = folder / "run.log"
        if not log.is_file() or not log.stat().st_size:
            raise ApiError("No model report. Check PowerShell and OpenSSH.")
        report = outbox / (folder.name + ".log")
        log.rename(report)
        print("Report queued for private upload:", report)
        if status["status"] != "passed":
            print("Incomplete report. Check each host's result.")
            return 1
        return 0


def pending_jobs(state):
    for status_file, status in worker.local_statuses(state):
        folder = status_file.parent
        if (
            status.get("worker_version", "").startswith("api-")
            and status["status"] != "running"
            and not (folder / "verified.json").exists()
        ):
            yield folder


def save_verification(path, receipt):
    # The running api-3 worker uses a fixed .tmp name. Never share that file
    # with a concurrent repair. Either writer must have verified its own bytes.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / "marker.json"
        worker.write_json(staging, receipt)
        staging.replace(path)


def send_job(api, folder):
    job = folder.name
    files = {f"results/{job}.json": folder / "status.json"}
    for filename, suffix in (("run.log", ".log"), ("ttft_ms.json", ".ttft_ms.json")):
        path = folder / filename
        if path.exists():
            files[f"results/{job}{suffix}"] = path
    if not all(regular(path) for path in files.values()):
        raise ApiError("Expected regular report files")
    rev, manifest = publish(api, files, f"results/{job}.manifest.json")
    save_verification(
        folder / "verified.json",
        {"commit": rev, "manifest": manifest, "verified_at": worker.now()},
    )
    return job, rev


def send_manual(api, path, marker, signature, backfill=False):
    if not regular(path) or fingerprint(path) != signature:
        raise ApiError("File changed before upload")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if fingerprint(path) != signature:
        raise ApiError("File changed while hashing")
    content = digest.hexdigest()
    name = f"data/{content}/{path.name}"
    rev, manifest = publish(
        api,
        {name: path},
        f"manifests/{marker.stem}-{content}.json",
        {name: content},
        resumable=signature[0] > PART_SIZE
        and (backfill or path.name.lower().endswith(".tar.gz")),
    )
    if manifest["files"][name]["sha256"] != content or fingerprint(path) != signature:
        raise ApiError("Local file changed. Will recheck.")
    save_verification(
        marker,
        {
            "signature": signature,
            "sha256": content,
            "commit": rev,
            "verified_at": worker.now(),
        },
    )
    return path.name, rev


def check_outbox(outbox):
    if (
        getattr(outbox.lstat(), "st_file_attributes", 0)
        & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or outbox.is_symlink()
    ):
        raise ApiError("Outbox must be a local directory")


def manual_files(state, seen):
    # No queued path, recursion, links, automatic walk of old repositories,
    # or deletion after upload.
    outbox = state / "outbox"
    check_outbox(outbox)

    def priority(path):
        if path.name.endswith(("-recommendation.json", "-failed.json")):
            return 0, path.name
        if path.suffix.lower() == ".json":
            return 1, path.name
        return (2 if path.suffix.lower() == ".log" else 3), path.name

    for path in sorted(outbox.iterdir(), key=priority):
        if (
            path.name.startswith((".", "~"))
            or path.suffix.lower() in (".part", ".tmp", ".crdownload")
            or not regular(path)
        ):
            continue
        key = hashlib.sha256(path.name.encode()).hexdigest()
        marker = state / "verified-files" / (key + ".json")
        signature = fingerprint(path)
        if (
            marker.exists()
            and tuple(json.loads(marker.read_text("utf-8"))["signature"]) == signature
        ):
            continue
        if seen.get(path) != signature:
            seen[path] = signature
            continue
        yield path, marker, signature


def safe_error(error):
    return str(error) if isinstance(error, ApiError) else type(error).__name__


def local_handoff(monitor):
    """Only a live local installer can request a clean legacy supervisor exit."""
    state = monitor.state
    request = state / "v2-request.json"
    if monitor.release.get("protocol") or not request.is_file():
        return False
    try:
        ticket = json.loads(request.read_bytes())
        if (
            not monitor.release.get("commit")
            or not vlm.lower_hex(ticket["id"], 32)
            or ticket["commit"] != monitor.release["commit"]
            or ticket["launch"]
            != hashlib.sha256((state / "task-launch.json").read_bytes()).hexdigest()
            or not monitor.can_switch()
        ):
            return False
        with (state / ("v2-" + ticket["id"] + ".lock")).open("r+b") as handle:
            try:
                worker.lock_worker(handle)
            except (PermissionError, BlockingIOError):
                if json.loads(request.read_bytes()) == ticket:
                    save_verification(state / "v2-idle.json", ticket)
                    return True
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return False


class Monitor:
    """Own dispatch state on the tick thread. All network I/O runs in the pool."""

    def __init__(self, api, state, pool, *, upload_only=False):
        self.api, self.state, self.pool = api, state, pool
        self.upload_only = upload_only
        self.deferred_markers = {}
        self.upload_marker = None
        self.etag = ""
        self.jobs = []
        self.edge_tag = ""
        self.edge_jobs = []
        self.resume_tag = ""
        self.resume_jobs = []
        self.continue_tag = ""
        self.continue_jobs = []
        self.task_tag = ""
        self.control = None
        self.plan_jobs = []
        self.cancelled = frozenset()
        self.local_jobs = []
        self.release: dict = {}
        preset = Path(__file__).with_name("once-150.json")
        if not upload_only and preset.is_file():
            (job,) = worker.parse_jobs(preset.read_bytes())
            if (
                job["id"] != "job-vlm-edge-016"
                or vlm.validate_job(job).get("eval_count") != 150
            ):
                raise ValueError("Invalid local 150 preset")
            self.local_jobs.append(job)
        saved = list(worker.local_statuses(state))
        self.done = {path.parent.name for path, _ in saved}
        self.seen = {}
        self.running = self.upload = None
        self.current = self.sending = None
        self.paired = {}
        self.pair_lock = None
        self.queries = {}
        self.last_queries = []
        self.checking = self.beating = None
        self.last = max(
            (s for _, s in saved if s.get("worker_version") == VERSION),
            key=lambda s: s.get("started_at", ""),
            default=None,
        )
        self.last_upload = None
        self.upload_key = None
        self.deferred = {}
        self.errors = {}
        self.attempts = {}
        self.due = {"queue": 0, "status": 0, "upload": 0, "control": 0}
        self.last_poll = None
        self.dirty = True
        self.last_beat = 0

    def failed(self, lane, error):
        attempt = min(5, self.attempts.get(lane, 0) + 1)
        self.attempts[lane] = attempt
        reason = safe_error(error)
        delay = max(getattr(error, "retry", 0), min(300, 20 * 2 ** (attempt - 1)))
        self.due[lane] = time.monotonic() + delay
        self.dirty |= self.errors.get(lane) != reason
        self.errors[lane] = reason
        LOG.warning("%s: %s. Retry in %d s.", lane, reason, delay)

    def recovered(self, lane):
        if lane in self.errors:
            self.errors.pop(lane)
            self.attempts.pop(lane, None)
            LOG.info("%s recovered.", lane)
            self.dirty = True

    def experiments(self):
        return [self.current] if self.current else list(self.paired)

    def process_control(self):
        """Never block an existing experiment or its heartbeat on a new task."""
        if self.control is None:
            reader = read_managed_tasks if self.release.get("protocol") else read_tasks
            self.control = self.pool.submit(reader, self.api, self.task_tag)
        if not self.control.done():
            return False
        future, self.control = self.control, None
        try:
            data, tag = future.result()
        except Exception:
            # Do not start a stale plan if its cancellation cannot be checked.
            self.plan_jobs = []
            self.task_tag = ""
            raise
        if data is not None:
            self.plan_jobs, self.cancelled = data
            self.task_tag = tag
            if self.plan_jobs and not self.errors.get("queue"):
                self.due["queue"] = 0
        for name in self.experiments():
            if name not in self.cancelled:
                continue
            marker = self.state / name / "cancel.json"
            if not marker.exists():
                worker.write_json(marker, {"id": name, "at": worker.now()})
                LOG.info("Requested cleanup for %s.", name)
                self.dirty = True
        return True

    def ready_jobs(self, free_queries, free_experiment, active=()):
        """Fetch and validate, but never claim a job from a background thread."""
        jobs, tag = load_queue(self.api, self.etag)
        if jobs is not None:
            self.jobs = jobs
            self.etag = tag
        edge_jobs, edge_tag = load_queue(self.api, self.edge_tag, edge=True)
        if edge_jobs is not None:
            self.edge_jobs = edge_jobs
            self.edge_tag = edge_tag
        resume_jobs, resume_tag = load_queue(self.api, self.resume_tag, resume=True)
        if resume_jobs is not None:
            self.resume_jobs = resume_jobs
            self.resume_tag = resume_tag
        if free_experiment:
            jobs, tag = load_queue(self.api, self.continue_tag, continuation=True)
            if jobs is not None:
                self.continue_jobs = jobs
                self.continue_tag = tag
        ready = []
        reserved = list(active)
        for job in (
            self.local_jobs
            + self.jobs
            + self.continue_jobs
            + self.plan_jobs
            + self.resume_jobs
            + self.edge_jobs
        ):
            query = job["parameters"]["action"] in ACTIONS
            if not (free_queries if query else free_experiment):
                continue
            if not query and not compatible(job["parameters"], reserved):
                continue
            name = job["id"]
            folder = self.state / name
            if name in self.done or folder.exists() or name in self.cancelled:
                continue
            try:
                self.api.contents(RESULTS, f"results/{name}.json")
            except ApiError as exc:
                if exc.status != 404:
                    raise
                # Distinguish a missing receipt from a missing branch.
                self.api.head()
            else:
                self.done.add(name)
                continue
            if not query and not active:
                # Leave the job unclaimed while a manually launched run is active.
                with (self.state / "vlm.lock").open("a+b") as lock:
                    try:
                        worker.lock_worker(lock)
                    except (PermissionError, BlockingIOError):
                        continue
            preflight(self.api, job)
            ready.append(job)
            if query:
                free_queries -= 1
            elif "pair_lane" in job["parameters"]:
                reserved.append(job["parameters"])
                free_experiment = len(reserved) < len(vlm.PAIR_PORTS)
            else:
                free_experiment = False
        return ready

    def reserve_pair(self, params):
        if self.running or not compatible(params, [p for p, _ in self.paired.values()]):
            return False
        if self.pair_lock is None:
            lock = (self.state / "vlm.lock").open("a+b")
            try:
                worker.lock_worker(lock)
            except (PermissionError, BlockingIOError):
                lock.close()
                return False
            self.pair_lock = lock
        return True

    def poll(self):
        if self.checking is None:
            self.checking = self.pool.submit(
                self.ready_jobs,
                QUERY_LIMIT - len(self.queries),
                self.running is None and len(self.paired) < len(vlm.PAIR_PORTS),
                tuple(p for p, _ in self.paired.values()),
            )
        if not self.checking.done():
            return False
        future, self.checking = self.checking, None
        ready = future.result()
        if not self.last_poll:
            LOG.info("Queue online. Version %s.", VERSION)
        self.last_poll = worker.now()
        for job in ready:
            name = job["id"]
            folder = self.state / name
            if folder.exists() or name in self.cancelled:
                continue
            if name.startswith("job-plan-") and job not in self.plan_jobs:
                continue
            query = job["parameters"]["action"] in ACTIONS
            paired = "pair_lane" in job["parameters"]
            if paired and not self.reserve_pair(job["parameters"]):
                continue
            if not query and not paired and (self.running or self.paired):
                continue
            folder.mkdir()
            worker.write_json(folder / "request.json", job)
            worker.write_json(
                folder / "status.json",
                {
                    "id": name,
                    "commit": job["commit"],
                    "worker_version": VERSION,
                    "lane": "query" if query else "experiment",
                    "status": "running",
                    "started_at": worker.now(),
                },
            )
            self.dirty = True
            if query:
                self.queries[name] = self.pool.submit(
                    run_job, folder, job, next(iter(self.experiments()), None)
                )
            elif paired:
                self.paired[name] = (
                    job["parameters"],
                    self.pool.submit(run_job, folder, job),
                )
            else:
                self.current = name
                self.running = self.pool.submit(run_job, folder, job)
            LOG.info("Starting %s.", name)
        return True

    def send(self):
        if self.upload:
            return
        now = time.monotonic()
        # The original worker can finish a file while this uploader backs off.
        for key, (marker, signature) in list(self.deferred_markers.items()):
            if not marker.is_file():
                continue
            if (
                signature
                and tuple(json.loads(marker.read_text("utf-8"))["signature"])
                != signature
            ):
                continue
            self.deferred.pop(key, None)
            self.deferred_markers.pop(key)
        for folder in pending_jobs(self.state):
            if (
                folder.name in self.experiments()
                or folder.name in self.queries
                or now < self.deferred.get(folder.name, 0)
            ):
                continue
            self.upload_key = folder.name
            self.upload_marker = (folder / "verified.json", None)
            self.sending = folder.name
            self.upload = self.pool.submit(send_job, self.api, folder)
            break
        else:
            for item in manual_files(self.state, self.seen):
                if now < self.deferred.get(item[1].stem, 0):
                    continue
                self.upload_key = item[1].stem
                self.upload_marker = (item[1], item[2])
                self.sending = "outbox"
                LOG.info("Uploading %s (%d bytes).", item[0].name, item[2][0])
                self.upload = self.pool.submit(
                    send_manual, self.api, *item, self.upload_only
                )
                break
        self.dirty |= self.upload is not None

    def heartbeat(self):
        if self.beating is None:
            payload = self.snapshot()
            self.beating = self.pool.submit(self.api.heartbeat, payload)
            self.last_beat = time.monotonic()
            self.dirty = False
            LOG.info(
                "Sending heartbeat. State %s. Pending jobs %d.",
                payload["state"],
                len(payload["pending_jobs"]),
            )
        if not self.beating.done():
            return False
        future, self.beating = self.beating, None
        future.result()
        LOG.info("Heartbeat OK.")
        return True

    def snapshot(self):
        experiments = self.experiments()
        first = next(iter(experiments), None)
        live = {name: live_snapshot(self.state, name) for name in experiments}
        active = first or next(iter(self.queries), None)
        phase = "running" if active else "uploading" if self.sending else "idle"
        payload = {
            "worker_version": VERSION,
            "fixed_sample_resume": True,
            "project_tasks": 1,
            "worker_build": "pp-edge-core-2",
            "source_updates": 1,
            "hccn_links": 1,
            "hccn_up": 1,
            "service_pair": 1,
            "pp4_archive": 1,
            "pp4_network": 1,
            "plans_waiting": [
                j["id"]
                for j in self.plan_jobs
                if j["id"] not in self.cancelled
                and j["id"] not in self.done
                and not (self.state / j["id"]).exists()
            ][:20],
            "cancel_requested": any(n in self.cancelled for n in experiments),
            "vlm_source": vlm.SOURCE,
            "state": phase,
            "updated_at": worker.now(),
            "last_poll_ok": self.last_poll,
            "current_task": active,
            "experiment": first,
            "pair_lanes": len(vlm.PAIR_PORTS),
            "active_experiments": experiments,
            "live_experiments": live,
            "active_queries": list(self.queries),
            "last_queries": list(self.last_queries),
            "live": live.get(first),
            "uploading": self.sending,
            "last_task": self.last,
            "last_verified": self.last_upload,
            "deferred_uploads": len(self.deferred),
            "errors": {k: v for k, v in self.errors.items() if k != "status"},
            "pending_jobs": [p.name for p in pending_jobs(self.state)],
        }
        if self.release:
            payload["release"] = self.release
        return payload

    def can_switch(self):
        """Only the dispatch thread may decide to leave between jobs."""
        if (
            self.current
            or self.paired
            or self.pair_lock
            or self.running
            or self.queries
            or self.checking
            or self.control
            or self.upload
            or self.beating
            or self.deferred
            or any(pending_jobs(self.state))
            or any(
                s["status"] == "running" for _, s in worker.local_statuses(self.state)
            )
        ):
            return False
        try:
            with (
                (self.state / "vlm.lock").open("a+b") as vlm_lock,
                (self.state / "backfill.lock").open("a+b") as backfill_lock,
            ):
                worker.lock_worker(vlm_lock)
                worker.lock_worker(backfill_lock)
                # manual_files requires two sightings. Even a *new* file must
                # block this switch until the verified marker matches it.
                seen: dict = {}
                list(manual_files(self.state, seen))
                return not seen
        except (OSError, ValueError, KeyError, ApiError):
            return False

    def finish(self, name, future):
        try:
            return future.result()
        except Exception:
            LOG.warning("Failed to collect %s.", name)
            # Other workers may still be writing their own status files.
            path = self.state / name / "status.json"
            result = {"id": name, "status": "interrupted"}
            try:
                status = json.loads(path.read_bytes())
                if status["status"] != "running":
                    return status
                status.update(result, detected_at=worker.now())
                worker.write_json(path, status)
            except (OSError, ValueError, KeyError, TypeError):
                LOG.warning("Could not save interrupted status for %s.", name)
            return result

    def tick(self):
        for name, (_, future) in list(self.paired.items()):
            if future.done():
                self.last = self.finish(name, future)
                del self.paired[name]
                self.dirty = True
                self.due["queue"] = 0
        if self.pair_lock is not None and not self.paired:
            self.pair_lock.close()
            self.pair_lock = None
        if self.running and self.running.done():
            self.last = self.finish(self.current, self.running)
            self.running = self.current = None
            self.dirty = True
        for name, future in list(self.queries.items()):
            if future.done():
                result = self.finish(name, future)
                self.last_queries = [result, *self.last_queries[: QUERY_LIMIT - 1]]
                if not self.experiments() and (
                    not self.last or self.last.get("lane") != "experiment"
                ):
                    self.last = result
                del self.queries[name]
                self.dirty = True
        if self.upload and self.upload.done():
            try:
                name, rev = self.upload.result()
                LOG.info("Verified %s at %s.", name, rev[:12])
                self.last_upload = {
                    "commit": rev,
                    "at": worker.now(),
                    "source": self.sending,
                }
                self.deferred.pop(self.upload_key, None)
                self.deferred_markers.pop(self.upload_key, None)
                if not self.deferred:
                    self.recovered("upload")
                self.due["upload"] = 0
            except Exception as exc:
                self.failed("upload", exc)
                # A conflict on one immutable file must not block other reports.
                self.deferred[self.upload_key] = self.due["upload"]
                self.deferred_markers[self.upload_key] = self.upload_marker
                # Only the failed file waits. Respect server-wide limits and
                # explicit Retry-After before submitting any other uploads.
                if not (
                    getattr(exc, "shared", False)
                    or getattr(exc, "status", None) == 429
                    or str(exc).endswith("API-RATE-LIMIT")
                ):
                    self.due["upload"] = time.monotonic() + 2
            self.upload = self.sending = None
            self.dirty = True
        for lane, action, interval in (
            ("control", self.process_control, 10 if self.experiments() else 30),
            ("queue", self.poll, POLL),
            ("upload", self.send, POLL),
            (
                "status",
                self.heartbeat,
                LIVE_INTERVAL if self.experiments() else HEARTBEAT,
            ),
        ):
            if self.upload_only and lane != "upload":
                continue
            now = time.monotonic()
            changed = (
                lane == "status"
                and self.dirty
                and lane not in self.errors
                and now - self.last_beat >= 10
            )
            if (
                now < self.due[lane]
                and not changed
                and not (lane == "status" and self.beating is not None)
            ):
                continue
            try:
                if action() is False:
                    continue
                if lane != "upload" or (not self.upload and not self.deferred):
                    self.recovered(lane)
                start = self.last_beat if lane == "status" else time.monotonic()
                self.due[lane] = start + interval
            except Exception as exc:
                self.failed(lane, exc)


def drain_uploads(api, state):
    """Backfill only completed files. Never claim jobs or change worker status."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        monitor = Monitor(api, state, pool, upload_only=True)
        quiet = 0
        while True:
            monitor.tick()
            if (
                monitor.upload
                or monitor.deferred
                or monitor.errors
                or (
                    any(
                        s["status"] == "running"
                        for _, s in worker.local_statuses(state)
                    )
                    or any(pending_jobs(state))
                    or any(manual_files(state, monitor.seen))
                )
            ):
                quiet = 0
            else:
                # manual_files needs two observations. A new output may have
                # arrived between the last upload and the terminal job receipt.
                quiet += 1
                if quiet >= 3:
                    LOG.info("Backfill complete. All finished files verified.")
                    return 0
            time.sleep(2)


def backfill(state):
    check_outbox(state / "outbox")
    with (state / "backfill.lock").open("a+b") as lock:
        try:
            worker.lock_worker(lock)
        except (PermissionError, BlockingIOError):
            print("Backfill already running.")
            return 0
        api = configure(state, False, "", False)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s  %(message)s",
            handlers=[
                logging.StreamHandler(sys.stdout),
                RotatingFileHandler(
                    state / "backfill.log",
                    maxBytes=2000000,
                    backupCount=2,
                    encoding="utf-8",
                ),
            ],
        )
        LOG.info(
            "Upload only. %s, part size %d KiB. Leave the experiment window running.",
            VERSION,
            PART_SIZE // 1024,
        )
        return drain_uploads(api, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--upload-only", action="store_true")
    parser.add_argument("--models-once", action="store_true")
    parser.add_argument("--renew", action="store_true")
    parser.add_argument("--proxy", default="")
    parser.add_argument("--managed", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    state = args.state_dir.resolve()
    if args.upload_only:
        return backfill(state)
    if args.models_once:
        return model_snapshot(state)
    state.mkdir(parents=True, exist_ok=True)
    with (state / "worker.lock").open("a+b") as lock:
        try:
            worker.lock_worker(lock)
        except (PermissionError, BlockingIOError):
            print("Worker is already running. Stop the idle window first.")
            return 1 if args.setup else 0
        for sub in ("outbox", "verified-files"):
            (state / sub).mkdir(exist_ok=True)
        if args.setup:
            vlm.prepare(state / "api-worker")
        api = configure(state, args.setup, args.proxy, args.renew)
        print("Manual experiment files:", state / "outbox")
        if args.setup:
            return 0
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s  %(message)s",
            handlers=[
                logging.StreamHandler(sys.stdout),
                RotatingFileHandler(
                    state / "worker.log",
                    maxBytes=2000000,
                    backupCount=2,
                    encoding="utf-8",
                ),
            ],
        )
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            if args.managed:
                # A trial process must never claim work before acceptance.
                vlm.installed(Path(__file__).parent)
                Monitor(api, state, pool)
                worker.write_json(
                    args.managed / "ready.json",
                    {
                        "source": vlm.SOURCE,
                        "data": vlm.DATA,
                        "sample": vlm.SAMPLE_SHA,
                    },
                )
                for _ in range(600):
                    if (args.managed / "go").is_file():
                        break
                    time.sleep(0.1)
                else:
                    return 1
            worker.recover_interrupted(state)
            monitor = Monitor(api, state, pool)
            LOG.info("API worker %s started. Ctrl+C to stop when idle.", VERSION)
            try:
                while True:
                    if args.managed:
                        status = args.managed / "release.json"
                        with suppress(OSError, ValueError):
                            monitor.release = json.loads(status.read_bytes())
                        if local_handoff(monitor):
                            LOG.info("Idle. Returning to the local v2 installer.")
                            return 0
                        if (args.managed / "switch").is_file() and monitor.can_switch():
                            LOG.info("All jobs and uploads complete. Handing over.")
                            return 42
                    monitor.tick()
                    time.sleep(1)
            except KeyboardInterrupt:
                LOG.info("Stopping after outstanding operations finish.")
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("API ERROR:", safe_error(exc))
        sys.exit(1)
