# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retry the Windows worker's pending results and verify the remote commit."""

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

MAIN = "refs/heads/main"
RECEIPTS = "worker-receipts"


def results_checkout():
    config = (
        Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker/task-launch.json"
    )
    if config.is_file():
        args = json.loads(config.read_text("utf-8-sig"))["arguments"]
        if "--report-git-repo" in args:
            repo = Path(args[args.index("--report-git-repo") + 1])
            if repo.parent == config.parent and re.fullmatch(
                r"worker-receipts(?:-[0-9]+)?", repo.name
            ):
                # The original results checkout remains the manual upload source.
                common = git(
                    repo, "rev-parse", "--path-format=absolute", "--git-common-dir"
                )
                return Path(common).parent
            return repo
    parent = Path(__file__).resolve().parents[2]
    for name in ("vllm-experiment-results", "r"):
        if (parent / name / ".git").is_dir():
            return parent / name
    raise ValueError("NO-RESULTS-CHECKOUT")


def failure_code(stderr):
    """Return only fixed labels. Never echo Git traces, headers or URLs."""
    message = stderr.lower()
    method, status = "HTTP", ""
    github = proxy = False
    for line in message.splitlines():
        request = re.search(r"=> send header: (connect|get|post) ", line)
        if request:
            method = request[1].upper()
            status, github, proxy = "", False, False
        response = re.search(r"<= recv header: http/\S+ (\d{3})", line)
        if response:
            status, github, proxy = response[1], False, False
        if "<= recv header: x-github-request-id:" in line:
            github = True
        if "<= recv header: x-squid-error:" in line:
            proxy = True
    if status == "407":
        return "PROXY-407"
    if status == "403" or "http 403" in message:
        if method == "CONNECT" or proxy:
            return "PROXY-403"
        return ("GITHUB-" if github else "") + method + "-403"
    if status == "401" or "authentication failed" in message:
        return "AUTH-FAILED"
    if "non-fast-forward" in message or "fetch first" in message:
        return "REMOTE-CHANGED"
    if "gh013" in message or "gh006" in message:
        return "REPO-RULE"
    if "could not resolve" in message or "failed to connect" in message:
        return "NETWORK-ERROR"
    return "GIT-FAILED"


def git(repo, *args, network=False):
    env = dict(
        os.environ,
        GIT_TERMINAL_PROMPT="0",
        GCM_INTERACTIVE="never",
        GCM_AUTODETECT_TIMEOUT="0",
    )
    if network:
        env.update(GIT_TRACE_CURL="1", GIT_TRACE_CURL_NO_DATA="1", GIT_TRACE_REDACT="1")
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=120 if network else 20,
        env=env,
    )
    if result.returncode:
        raise RuntimeError(failure_code(result.stderr.decode("utf-8", "replace")))
    return result.stdout.decode("utf-8", "replace").rstrip("\r\n")


def checked_origin(repo):
    fetch = git(repo, "remote", "get-url", "--all", "origin")
    push = git(repo, "remote", "get-url", "--push", "--all", "origin")
    if fetch != push or not re.fullmatch(
        r"https://(?:[a-z0-9-]+@)?github\.com/[a-z0-9-]+/vllm-experiment-results(?:\.git)?/?",
        fetch,
        re.I,
    ):
        raise ValueError("CHECK-RESULTS-ORIGIN")


def remote_head(repo, branch=MAIN):
    ref = git(repo, "ls-remote", "--exit-code", "origin", branch, network=True)
    return ref.split("\t")[0]


def receipt_worktree(repo, state, base):
    """Reuse a clean checkout or preserve it and start at the published commit."""
    common = git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
    branches = set(git(repo, "branch", "--format=%(refname:short)").splitlines())
    for n in range(1, len(branches) + len(list(state.glob("worker-receipts*"))) + 2):
        name = RECEIPTS if n == 1 else f"{RECEIPTS}-{n}"
        dest = state / name
        if dest.exists():
            if (
                not dest.is_symlink()
                and (dest / ".git").is_file()
                and git(dest, "rev-parse", "--path-format=absolute", "--git-common-dir")
                == common
                and git(dest, "rev-parse", "--abbrev-ref", "HEAD") == name
                and git(dest, "rev-parse", "HEAD") == base
                and not git(dest, "status", "--porcelain", "--untracked-files=all")
            ):
                return dest
            continue
        if name not in branches:
            git(repo, "worktree", "add", "-b", name, str(dest), base)
            return dest
    raise ValueError("CHECK-RECEIPT-WORKTREE")


def separate_receipts(repo, state):
    """Check actual delivery from a clean worktree without replaying old files."""
    checked_origin(repo)
    branch = f"refs/heads/{RECEIPTS}"
    refs = git(repo, "ls-remote", "--heads", "origin", MAIN, branch, network=True)
    heads = {ref: sha for sha, ref in (line.split() for line in refs.splitlines())}
    source = branch if branch in heads else MAIN
    base = heads[source]
    git(
        repo,
        "fetch",
        "--no-tags",
        "--no-write-fetch-head",
        "origin",
        source,
        network=True,
    )
    dest = receipt_worktree(repo, state, base)
    checked_origin(dest)
    if git(dest, "remote", "get-url", "origin") != git(
        repo, "remote", "get-url", "origin"
    ):
        raise ValueError("CHECK-RESULTS-ORIGIN")

    # A no-op push cannot test POST. Never overwrite a real job receipt.
    name = "results/worker-check.json"
    receipt = {"checked_at": datetime.now(timezone.utc).isoformat()}
    if source == MAIN:
        job = "job-smoke-005"
        status = state / job / "status.json"
        if status.is_file() and not (dest / f"results/{job}.json").exists():
            data = json.loads(status.read_text("utf-8"))
            if data.get("id") == job and data.get("status") in ("passed", "failed"):
                name = f"results/{job}.json"
                receipt = {"id": job, "status": data["status"]}
    target = dest / name
    if target.is_symlink() or target.parent.is_symlink():
        raise ValueError("CHECK-RECEIPT-WORKTREE")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    git(dest, "add", "--", name)
    git(dest, "commit", "-qm", "Check worker receipt delivery", "--", name)
    head = git(dest, "rev-parse", "HEAD")
    if (
        git(dest, "rev-list", "--parents", "-1", head) != f"{head} {base}"
        or git(dest, "diff", "--no-renames", "--name-only", base, head) != name
        or json.loads(git(dest, "show", f"{head}:{name}")) != receipt
    ):
        raise ValueError("CHECK-RECEIPT-WORKTREE")
    try:
        git(dest, "push", "--quiet", "origin", f"{head}:{branch}", network=True)
    except RuntimeError as error:
        # A dropped response can follow a successful write.
        try:
            accepted = remote_head(dest, branch) == head
        except RuntimeError:
            accepted = False
        if not accepted:
            raise error
        git(dest, "fetch", "--no-tags", "origin", branch, network=True)
    if remote_head(dest, branch) != head:
        raise RuntimeError("CHECK-REMOTE-HEAD")
    git(dest, "branch", "--set-upstream-to", f"origin/{RECEIPTS}")
    marker = state / "receipt-folder.txt"
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(dest.name + "\n", encoding="ascii")
    temporary.replace(marker)
    return "VERIFIED-RECEIPTS " + head[:12]


def repair(repo):
    checked_origin(repo)
    if git(repo, "symbolic-ref", "HEAD") != MAIN:
        raise ValueError("CHECK-BRANCH")
    head = git(repo, "rev-parse", "HEAD")
    base = remote_head(repo)
    if base == head:
        if git(repo, "status", "--porcelain", "--", "results"):
            raise ValueError("FILES-NOT-COMMITTED")
        return "UP-TO-DATE " + head[:12]

    # Only retry an existing, linear, results-only range. Never stage any files,
    # rewrite commits, or move the user's branch while the worker is running.
    span = f"{base}..{head}"
    if git(repo, "merge-base", base, head) != base or git(
        repo, "rev-list", "--merges", span
    ):
        raise ValueError("REMOTE-CHANGED")
    changes = git(repo, "log", "--format=", "--no-renames", "--name-only", "-z", span)
    paths = [p for p in changes.split("\0") if p]
    if not paths or any(not name.startswith("results/") for name in paths):
        raise ValueError("CHECK-PENDING-PATHS")
    print(f"Pending: {len(set(paths))} result paths. Commit: {head[:12]}")
    # Use the credentials installed specifically for this checkout if available.
    settings = ["-c", "http.version=HTTP/1.1", "-c", "http.postBuffer=8m"]
    if (
        os.name == "nt"
        and git(
            repo, "config", "--local", "--get", "--default", "", "credential.helper"
        )
        == "manager"
    ):
        settings.extend(["-c", "credential.helper=", "-c", "credential.helper=manager"])
    error = None
    try:
        git(
            repo, *settings, "push", "--quiet", "origin", f"{head}:{MAIN}", network=True
        )
    except RuntimeError as exc:
        error = exc
    # A disconnected response may follow an accepted update.
    actual = remote_head(repo)
    if actual == head:
        return "VERIFIED " + head[:12]
    if error:
        raise error
    raise RuntimeError("CHECK-REMOTE-HEAD")


def main():
    try:
        if sys.argv[1:] == ["--receipts"]:
            if __package__:
                from .run_experiment_queue import lock_worker
            else:
                from run_experiment_queue import lock_worker

            state = Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker"
            state.mkdir(parents=True, exist_ok=True)
            with (state / "worker.lock").open("a+b") as lock:
                try:
                    lock_worker(lock)
                except (BlockingIOError, PermissionError) as error:
                    raise ValueError("STOP-IDLE-WORKER-FIRST") from error
                result = separate_receipts(results_checkout(), state)
        else:
            result = repair(results_checkout())
    except (RuntimeError, ValueError) as error:
        code = str(error)
        result = code if re.fullmatch("[A-Z0-9-]+", code) else "CHECK-CONFIG"
    except subprocess.TimeoutExpired:
        result = "TIMEOUT"
    except (OSError, KeyError, IndexError, TypeError):
        result = "CHECK-CONFIG"
    print("RESULT " + result)
    return (
        0
        if result.startswith(("VERIFIED ", "VERIFIED-RECEIPTS ", "UP-TO-DATE "))
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
