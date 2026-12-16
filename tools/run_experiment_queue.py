# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Poll Git for one experiment and invoke a locally installed experiment script."""

import argparse
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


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
    git(repo, "fetch", "--no-tags", "--", remote, f"refs/heads/{branch}")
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
    """Copy status and optional TTFT aggregates to a preconfigured shared folder."""
    if destination is None:
        return
    if not destination.is_dir():
        print(f"Shared reports unavailable; retained locally in {state}", flush=True)
        return
    for path in sorted(state.glob("job-*/status.json")):
        status = json.loads(path.read_text("utf-8"))
        # Local diagnostics can contain paths and command arguments.
        status.pop("error", None)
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
        target = destination / f"{path.parent.name}.json"
        if not target.is_file() or json.loads(target.read_text("utf-8")) != status:
            write_json(target, status)


def run_job(args, job, job_dir):
    commit = job["commit"]
    started = now()
    requested = job_dir / "request.json"
    state = job_dir / "status.json"
    write_json(requested, job)
    status = {"id": job["id"], "commit": commit, "started_at": started}
    write_json(state, {**status, "status": "running"})
    source = job_dir / "source"
    try:
        # Only run revisions present in the locally configured code branch.
        git(args.repo, "fetch", "--no-tags", "--", args.remote, args.code_ref)
        git(args.repo, "merge-base", "--is-ancestor", commit, "FETCH_HEAD")
        git(args.repo, "worktree", "add", "--detach", str(source), commit)
        if args.handler.suffix.lower() == ".ps1":
            command = [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(args.handler),
            ]
        else:
            command = [str(args.handler)]
        with (job_dir / "run.log").open("ab") as log:
            result = subprocess.run(
                [*command, str(source), str(requested), str(job_dir)],
                cwd=source,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        status.update(
            status="passed" if result.returncode == 0 else "failed",
            exit_code=result.returncode,
        )
    except (OSError, subprocess.SubprocessError) as error:
        status.update(status="failed", error=str(error))
        print(f"{job['id']} failed: {error}", flush=True)
    write_json(state, {**status, "finished_at": now()})
    return status["status"] == "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--handler", type=Path, required=True)
    parser.add_argument(
        "--report-dir", type=Path, help="existing shared result directory"
    )
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--queue-branch", default="ysy/experiment-queue")
    parser.add_argument("--code-ref", default="refs/heads/ysy/hetero-pp-v023")
    args = parser.parse_args()
    args.repo = args.repo.resolve(strict=True)
    args.handler = args.handler.resolve(strict=True)
    if not args.handler.is_file():
        parser.error("--handler must point to a local script")
    state = args.state_dir.resolve()
    state.mkdir(parents=True, exist_ok=True)
    lock = state / ".worker-running"
    try:
        lock.mkdir()
    except FileExistsError:
        return 0
    try:
        sync_reports(state, args.report_dir)
        for job in read_jobs(args.repo, args.remote, args.queue_branch):
            job_dir = state / job["id"]
            try:
                job_dir.mkdir()
            except FileExistsError:
                continue
            succeeded = run_job(args, job, job_dir)
            sync_reports(state, args.report_dir)
            return 0 if succeeded else 1
        return 0
    finally:
        lock.rmdir()


if __name__ == "__main__":
    raise SystemExit(main())
