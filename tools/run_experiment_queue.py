# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run queued experiments once or continuously with a local handler."""

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

logger = logging.getLogger("experiment-worker")
WORKER_VERSION = "2026.12.21.1"


def lock_worker(handle):
    """Hold one OS lock for the process lifetime, including idle time."""
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def git_failure(stderr):
    """Keep credentials, proxy addresses and command lines out of receipts."""
    message = stderr.decode("utf-8", "replace").lower()
    if re.search(
        r"(?:connect tunnel failed, response |from proxy after connect: )403", message
    ):
        return "PROXY-403"
    if "proxy authentication required" in message:
        return "PROXY-407"
    for code in ("407", "403", "401", "429", "500", "502", "503", "504"):
        if re.search(rf"(?:http(?:/\S+)?|error:|response|code)\s+{code}\b", message):
            return f"HTTP-{code}"
    if "authentication failed" in message or "terminal prompts disabled" in message:
        return "AUTH-FAILED"
    if "could not resolve proxy" in message:
        return "PROXY-DNS"
    if "non-fast-forward" in message or "fetch first" in message:
        return "REMOTE-CHANGED"
    if "index.lock" in message:
        return "INDEX-LOCKED"
    if any(
        phrase in message
        for phrase in (
            "could not resolve",
            "failed to connect",
            "timed out",
            "connection reset",
            "connection was aborted",
            "unexpected disconnect",
            "early eof",
            "connection refused",
            "couldn't connect",
            "empty reply",
            "curl 56",
        )
    ):
        return "NETWORK-ERROR"
    return "GIT-FAILED"


def git(repo, *args, capture=False, timeout=180):
    # Apply only to the worker's children. Keep Git's configured proxy and helper.
    env = dict(
        os.environ,
        GIT_TERMINAL_PROMPT="0",
        GCM_INTERACTIVE="never",
        GCM_AUTODETECT_TIMEOUT="0",
    )
    action = args[0]
    for attempt in range(2):
        try:
            result = subprocess.run(
                ["git", "-C", str(repo), *args],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60 if action == "push" else timeout,
            )
        except subprocess.TimeoutExpired:
            reason = "TIMEOUT"
        else:
            if result.returncode == 0:
                return result.stdout.decode("utf-8") if capture else None
            reason = git_failure(result.stderr)
        # Never retry a handler, a rejected push or a credentials failure here.
        if (
            attempt
            or action != "fetch"
            or reason
            not in {"NETWORK-ERROR", "PROXY-DNS", "HTTP-502", "HTTP-503", "HTTP-504"}
        ):
            raise OSError(f"git {action}: {reason}")
        logger.warning("Fetch %s. Retrying once in 3 s.", reason)
        time.sleep(3)


def fetch_ref(repo, remote, ref, slot):
    # A simultaneous manual pull can overwrite FETCH_HEAD.
    target = f"refs/experiment-worker/{slot}"
    git(
        repo,
        "fetch",
        "--quiet",
        "--no-tags",
        "--no-write-fetch-head",
        "--",
        remote,
        f"{ref}:{target}",
        timeout=60 if slot == "queue" else 180,
    )
    return git(
        repo, "rev-parse", "--verify", f"{target}^{{commit}}", capture=True
    ).strip()


def read_jobs(repo, remote, branch):
    revision = fetch_ref(repo, remote, f"refs/heads/{branch}", "queue")
    raw = git(repo, "show", f"{revision}:experiment_queue.json", capture=True)
    return parse_jobs(raw)


def parse_jobs(raw):
    jobs = json.loads(raw)
    if not isinstance(jobs, list):
        raise ValueError("experiment_queue.json must contain a list of jobs")
    seen = set()
    for job in jobs:
        if not isinstance(job, dict) or job.keys() != {"id", "commit", "parameters"}:
            raise ValueError("each job requires id, commit and parameters")
        name = job["id"]
        if not isinstance(name, str) or not re.fullmatch(r"job-[a-z0-9-]{1,62}", name):
            raise ValueError("invalid job ID")
        if name in seen:
            raise ValueError(f"duplicate job ID {name}")
        seen.add(name)
        commit = job["commit"]
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError(f"{name} must pin a full Git commit SHA")
        if not isinstance(job["parameters"], dict):
            raise ValueError(f"{name} parameters must be a JSON object")
    return jobs


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), "utf-8")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def local_statuses(state):
    for path in sorted(state.glob("job-*/status.json")):
        if not re.fullmatch(r"job-[a-z0-9-]{1,62}", path.parent.name):
            continue
        try:
            status = json.loads(path.read_text("utf-8"))
            if (
                not isinstance(status, dict)
                or status.get("id") != path.parent.name
                or status.get("status")
                not in ("running", "passed", "failed", "interrupted", "needs-review")
            ):
                raise ValueError
        except (OSError, ValueError):
            logger.warning("Unreadable status left intact for %s.", path.parent.name)
            continue
        yield path, status


def recover_interrupted(state):
    """Only under worker.lock. An interrupted handler may have had side effects."""
    for path, status in local_statuses(state):
        if status["status"] == "running":
            status.update(
                status="interrupted",
                detected_at=now(),
                error="Worker stopped before saving the outcome. Check manually.",
            )
            write_json(path, status)
            logger.warning("%s interrupted. No automatic rerun.", path.parent.name)


def sync_reports(state, destination):
    """Copy final logs and status to a shared folder configured by the operator."""
    managed = set()
    if destination is None:
        return managed
    if not destination.is_dir():
        logger.warning("Shared reports unavailable. Retained locally in %s", state)
        return managed
    for path, status in local_statuses(state):
        metrics_file = path.with_name("ttft_ms.json")
        if status["status"] == "passed" and metrics_file.is_file():
            try:
                metrics = json.loads(metrics_file.read_text("utf-8"))
            except (OSError, ValueError):
                metrics = None
            if (
                isinstance(metrics, dict)
                and metrics.keys() == {"mean", "p90", "p99"}
                and all(
                    type(value) in (int, float) and math.isfinite(value) and value >= 0
                    for value in metrics.values()
                )
            ):
                status["ttft_ms"] = metrics
        log = path.with_name("run.log")
        if status["status"] in {"passed", "failed"} and log.is_file():
            target_log = destination / f"{path.parent.name}.log"
            if (
                not target_log.is_file()
                or target_log.stat().st_size != log.stat().st_size
            ):
                temporary_log = target_log.with_suffix(".log.part")
                shutil.copyfile(log, temporary_log)
                temporary_log.replace(target_log)
            status["log_file"] = target_log.name
            managed.add(target_log.name)
        target = destination / f"{path.parent.name}.json"
        try:
            published = json.loads(target.read_text("utf-8"))
        except (FileNotFoundError, ValueError):
            published = None
        if published != status:
            write_json(target, status)
        managed.add(target.name)
    return managed


def publish_reports(args):
    # One failed upload must not hold up every subsequent job or prompt for a PAT.
    if getattr(
        args, "failed_report_repo", None
    ) == args.report_git_repo and time.monotonic() < getattr(
        args, "next_report_attempt", 0
    ):
        return
    try:
        if args.report_git_repo is None:
            sync_reports(args.state_dir, args.report_dir)
            return
        repo = args.report_git_repo
        receipts = repo.parent == args.state_dir and re.fullmatch(
            r"worker-receipts(?:-[0-9]+)?", repo.name
        )
        if receipts and (
            git(repo, "symbolic-ref", "--short", "HEAD", capture=True).strip()
            != repo.name
            or git(repo, "rev-parse", "--abbrev-ref", "@{u}", capture=True).strip()
            != "origin/worker-receipts"
        ):
            raise OSError("Unexpected receipt branch or upstream")
        # The results checkout belongs to one worker and uses its own branch.
        if git(
            repo, "status", "--porcelain", "--", ".", ":(exclude)results", capture=True
        ).strip():
            raise OSError("Unexpected changes outside results in the report checkout")
        results = repo / "results"
        results.mkdir(exist_ok=True)
        managed = {f"results/{p}" for p in sync_reports(args.state_dir, results)}
        if receipts:
            # One receipt after the first successful poll of this process.
            # Idle polling produces no further commits.
            online = getattr(args, "online", None)
            if online:
                target = results / "worker-online.json"
                managed.add("results/worker-online.json")
                if not getattr(args, "online_written", False):
                    write_json(target, online)
                    args.online_written = True
            # Only generated receipts belong here. Bound the Windows command length.
            names = sorted(managed)
            for start in range(0, len(names), 100):
                git(repo, "add", "--", *names[start : start + 100])
        else:
            git(repo, "add", "--", "results")
        # Use literal paths. Git otherwise quotes non-ASCII names such as
        # results/实验数据.csv, which breaks the directory check below.
        paths = git(
            repo, "diff", "--cached", "--name-only", "--no-renames", "-z", capture=True
        )
        staged = paths.rstrip("\0").split("\0") if paths else []
        if (receipts and set(staged) - managed) or any(
            not name.startswith("results/") for name in staged
        ):
            raise OSError("Unexpected staged files in the report checkout")
        if staged:
            git(repo, "commit", "--quiet", "-m", "Update experiment results")
        pending = git(repo, "rev-list", "--count", "@{upstream}..HEAD", capture=True)
        if int(pending):
            if receipts:
                changed = git(
                    repo,
                    "log",
                    "--format=",
                    "--no-renames",
                    "--name-only",
                    "-z",
                    "@{upstream}..HEAD",
                    capture=True,
                )
                if any(p and p not in managed for p in changed.split("\0")):
                    raise OSError("Manual commits in receipt checkout. Run r.cmd.")
                git(
                    repo, "push", "--quiet", "origin", "HEAD:refs/heads/worker-receipts"
                )
            else:
                git(repo, "push", "--quiet")
            logger.info("Results pushed.")
        if getattr(args, "report_failures", 0):
            logger.info("Report transfer recovered.")
        args.report_failures = 0
        args.next_report_attempt = 0
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        args.failed_report_repo = args.report_git_repo
        args.report_failures = min(4, getattr(args, "report_failures", 0) + 1)
        delay = min(
            300, getattr(args, "poll_seconds", 60) * 2 ** (args.report_failures - 1)
        )
        args.next_report_attempt = time.monotonic() + delay
        logger.warning("Upload pending locally. Retry in %d s. %s", delay, error)


def stream_handler(command, source, log_path):
    """Preserve raw output for the report and display each line immediately."""
    with (
        log_path.open("ab") as log,
        subprocess.Popen(
            command,
            cwd=source,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as child,
    ):
        try:
            for line in child.stdout:
                log.write(line)
                log.flush()
                print(line.decode("utf-8", errors="replace").rstrip("\r\n"), flush=True)
            return child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
            raise


def run_job(args, job, job_dir, code_revision):
    commit = job["commit"]
    started = now()
    requested = job_dir / "request.json"
    state = job_dir / "status.json"
    write_json(requested, job)
    status = {
        "id": job["id"],
        "commit": commit,
        "started_at": started,
        "worker_version": WORKER_VERSION,
    }
    write_json(state, {**status, "status": "running"})
    logger.info("Starting %s", job["id"])
    publish_reports(args)
    source = job_dir / "source"
    log_path = job_dir / "run.log"
    try:
        # Only run revisions present in the locally configured code branch.
        git(args.repo, "merge-base", "--is-ancestor", commit, code_revision)
        git(args.repo, "worktree", "add", "--quiet", "--detach", str(source), commit)
        if args.handler.suffix.lower() == ".ps1":
            command = [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "RemoteSigned",
                "-File",
                str(args.handler),
            ]
        else:
            command = [str(args.handler)]
        code = stream_handler(
            [*command, str(source), str(requested), str(job_dir)], source, log_path
        )
        status.update(
            status="passed" if code == 0 else "failed",
            exit_code=code,
        )
    except KeyboardInterrupt:
        write_json(
            state,
            {
                **status,
                "status": "failed",
                "exit_code": 130,
                "finished_at": now(),
                "error": "Interrupted by operator",
            },
        )
        raise
    except (OSError, subprocess.SubprocessError) as error:
        status.update(status="failed", error=str(error))
        with log_path.open("a", encoding="utf-8") as log:
            print(error, file=log)
        logger.error("%s failed: %s", job["id"], error)
    write_json(state, {**status, "finished_at": now()})
    logger.info("%s %s. Log: %s", job["id"], status["status"], log_path)
    return status["status"] == "passed"


def poll_once(args):
    try:
        jobs = read_jobs(args.repo, args.remote, args.queue_branch)
    except (OSError, ValueError, subprocess.SubprocessError):
        # A public queue outage must not suppress pending private receipts.
        publish_reports(args)
        raise
    if not hasattr(args, "online"):
        args.online = {"worker_version": WORKER_VERSION, "first_poll_at": now()}
    for job in jobs:
        job_dir = args.state_dir / job["id"]
        if job_dir.exists():
            continue
        # A fetch failure before the handler starts is safe to retry on the
        # next poll. Never record it as a completed or failed experiment.
        try:
            revision = fetch_ref(args.repo, args.remote, args.code_ref, "code")
        except OSError as error:
            publish_reports(args)
            raise OSError(f"{job['id']} code download pending. {error}") from error
        try:
            job_dir.mkdir()
        except FileExistsError:
            continue
        succeeded = run_job(args, job, job_dir, revision)
        publish_reports(args)
        return 0 if succeeded else 1
    publish_reports(args)
    return None


def watch(args):
    logger.info(
        "Worker %s started. Ctrl+C to stop. Logs: %s", WORKER_VERSION, args.state_dir
    )
    idle = False
    next_check = 0
    failures = 0
    while True:
        delay = args.poll_seconds
        try:
            outcome = poll_once(args)
            if failures:
                logger.info("Polling recovered after %d failed attempts.", failures)
            failures = 0
            if outcome is not None:
                idle = False
                continue  # Pick up the next job even after a failed run.
            if not idle or time.monotonic() >= next_check:
                reports = (
                    "pending" if getattr(args, "report_failures", 0) else "no backlog"
                )
                logger.info(
                    "Queue OK. Reports: %s. Waiting for jobs. Checking every %d s.",
                    reports,
                    args.poll_seconds,
                )
                idle = True
                next_check = time.monotonic() + 600
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            failures += 1
            delay = min(
                max(args.poll_seconds, 300),
                args.poll_seconds * 2 ** min(3, failures - 1),
            )
            logger.warning("Poll failed. Retrying in %d s. %s", delay, error)
            idle = False
        time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--handler", type=Path, required=True)
    parser.add_argument(
        "--watch", action="store_true", help="keep polling until stopped"
    )
    parser.add_argument("--poll-seconds", type=int, default=60)
    report = parser.add_mutually_exclusive_group()
    report.add_argument(
        "--report-dir", type=Path, help="existing shared result directory"
    )
    report.add_argument(
        "--report-git-repo",
        type=Path,
        help="dedicated checkout of a private Git results branch with push access",
    )
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--queue-branch", default="ysy/experiment-queue")
    parser.add_argument("--code-ref", default="refs/heads/ysy/hetero-pp-v023")
    args = parser.parse_args()
    if args.poll_seconds < 1:
        parser.error("--poll-seconds must be positive")
    args.repo = args.repo.resolve(strict=True)
    args.handler = args.handler.resolve(strict=True)
    if args.report_git_repo is not None:
        args.report_git_repo = args.report_git_repo.resolve(strict=True)
        if (
            args.report_git_repo == args.repo
            or not (args.report_git_repo / ".git").exists()
        ):
            parser.error("--report-git-repo needs a separate Git checkout")
    if not args.handler.is_file():
        parser.error("--handler must point to a local script")
    state = args.state_dir.resolve()
    state.mkdir(parents=True, exist_ok=True)
    args.state_dir = state
    with (state / "worker.lock").open("a+b") as lock:
        try:
            lock_worker(lock)
        except (BlockingIOError, PermissionError):
            print("Worker already running. See the existing window.")
            return 0
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s  %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.StreamHandler(sys.stdout),
                RotatingFileHandler(
                    state / "worker.log",
                    maxBytes=2_000_000,
                    backupCount=2,
                    encoding="utf-8",
                ),
            ],
        )
        recover_interrupted(state)
        if not args.watch:
            return poll_once(args) or 0
        try:
            watch(args)
        except KeyboardInterrupt:
            logger.info("Worker stopped.")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
