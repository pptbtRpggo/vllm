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


def lock_worker(handle):
    """Hold one OS lock for the process lifetime, including idle time."""
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def git(repo, *args, capture=False):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        check=True,
        stdout=subprocess.PIPE if capture else None,
        text=True,
        encoding="utf-8",
        timeout=180,
    ).stdout


def read_jobs(repo, remote, branch):
    git(repo, "fetch", "--quiet", "--no-tags", "--", remote, f"refs/heads/{branch}")
    raw = git(repo, "show", "FETCH_HEAD:experiment_queue.json", capture=True)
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


def sync_reports(state, destination):
    """Copy final logs and status to a shared folder configured by the operator."""
    managed = set()
    if destination is None:
        return managed
    if not destination.is_dir():
        logger.warning("Shared reports unavailable. Retained locally in %s", state)
        return managed
    for path in sorted(state.glob("job-*/status.json")):
        if not re.fullmatch(r"job-[a-z0-9-]{1,62}", path.parent.name):
            continue
        status = json.loads(path.read_text("utf-8"))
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
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Report transfer will retry on the next poll: %s", error)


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


def run_job(args, job, job_dir):
    commit = job["commit"]
    started = now()
    requested = job_dir / "request.json"
    state = job_dir / "status.json"
    write_json(requested, job)
    status = {"id": job["id"], "commit": commit, "started_at": started}
    write_json(state, {**status, "status": "running"})
    logger.info("Starting %s", job["id"])
    publish_reports(args)
    source = job_dir / "source"
    log_path = job_dir / "run.log"
    try:
        # Only run revisions present in the locally configured code branch.
        git(
            args.repo, "fetch", "--quiet", "--no-tags", "--", args.remote, args.code_ref
        )
        git(args.repo, "merge-base", "--is-ancestor", commit, "FETCH_HEAD")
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
    publish_reports(args)
    for job in read_jobs(args.repo, args.remote, args.queue_branch):
        job_dir = args.state_dir / job["id"]
        try:
            job_dir.mkdir()
        except FileExistsError:
            continue
        succeeded = run_job(args, job, job_dir)
        publish_reports(args)
        return 0 if succeeded else 1
    return None


def watch(args):
    logger.info("Worker started. Ctrl+C to stop. Logs: %s", args.state_dir)
    idle = False
    while True:
        try:
            if poll_once(args) is not None:
                idle = False
                continue  # Pick up the next job even after a failed run.
            if not idle:
                logger.info("Waiting for jobs. Checking every %d s.", args.poll_seconds)
                idle = True
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            logger.warning(
                "Poll failed. Retrying in %d s. %s", args.poll_seconds, error
            )
            idle = False
        time.sleep(args.poll_seconds)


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
        if not args.watch:
            return poll_once(args) or 0
        try:
            watch(args)
        except KeyboardInterrupt:
            logger.info("Worker stopped.")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
