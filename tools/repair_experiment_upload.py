# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retry the Windows worker's pending results and verify the remote commit."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

MAIN = "refs/heads/main"


def results_checkout():
    config = (
        Path(os.environ["LOCALAPPDATA"]) / "vllm-experiment-worker/task-launch.json"
    )
    if config.is_file():
        args = json.loads(config.read_text("utf-8-sig"))["arguments"]
        if "--report-git-repo" in args:
            return Path(args[args.index("--report-git-repo") + 1])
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
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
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


def remote_head(repo):
    ref = git(repo, "ls-remote", "--exit-code", "origin", MAIN, network=True)
    return ref.split("\t")[0]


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
        result = repair(results_checkout())
    except (RuntimeError, ValueError) as error:
        code = str(error)
        result = code if re.fullmatch("[A-Z0-9-]+", code) else "CHECK-CONFIG"
    except subprocess.TimeoutExpired:
        result = "TIMEOUT"
    except (OSError, KeyError, IndexError, TypeError):
        result = "CHECK-CONFIG"
    print("RESULT " + result)
    return 0 if result.startswith(("VERIFIED ", "UP-TO-DATE ")) else 1


if __name__ == "__main__":
    sys.exit(main())
