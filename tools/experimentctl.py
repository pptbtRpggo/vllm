# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Controller for project experiments. Preview locally, publish with --apply."""

import argparse
import binascii
import json
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import experiment_api as app
else:
    import experiment_api as app


def api(repo, path="", body=None, missing=False):
    cmd = ["gh", "api", f"repos/{repo}{path}"]
    if body is not None:
        cmd += ["--method", "PUT", "--input", "-"]
    proc = subprocess.run(
        cmd,
        input=json.dumps(body).encode() if body is not None else b"",
        capture_output=True,
        timeout=45,
    )
    if proc.returncode:
        if missing and b"HTTP 404" in proc.stderr:
            return None
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip())
    return json.loads(proc.stdout)


def read_status(repo):
    data = api(repo)
    if not data["private"] or data["full_name"].lower() != repo.lower():
        raise ValueError("Expected a private results repository")
    response = api(repo, "/contents/worker.json?ref=worker-status")
    return json.loads(app.decode_blob(response))


def job(name, params, source=None):
    if "source_sha256" in params:
        raise ValueError("Use --source to calculate the digest of a committed tree")
    if source is not None:
        if not app.vlm.lower_hex(source, 40):
            raise ValueError("Expected the full vLLM commit SHA")
        directory = Path.cwd()
        app.vlm.git(directory, "merge-base", "--is-ancestor", app.vlm.SOURCE, source)
        data = app.vlm.git(
            directory,
            "-c",
            "core.autocrlf=false",
            "archive",
            "--format=tar",
            source,
            "vllm",
            app.vlm.ENTRY,
        )
        app.vlm.validate_data(data)
        digest = app.vlm.source_digest(app.vlm.source_entries(data))
        params = dict(params, source_sha256=digest)
    item = {"id": name, "commit": source or app.vlm.SOURCE, "parameters": params}
    app.parse_tasks(json.dumps({"jobs": [item], "cancel": []}))
    return item


def change(repo, *, item=None, cancel=None):
    """Append one immutable plan or cancel an exact ID. Never force a write."""
    status = read_status(repo)
    if status.get("project_tasks") != 1:
        raise ValueError("Waiting for a compatible worker heartbeat")
    if item and item["parameters"].get("action") == "pp4_network":
        if status.get("pp4_network") != 1:
            raise ValueError("Wait for the PP4 network worker before submitting")
    if (
        item
        and item["parameters"].get("action") == "hccn_links"
        and status.get("hccn_links") != 1
    ):
        raise ValueError("Wait for the link query worker before submitting")
    if item and "source_sha256" in item["parameters"]:
        if status.get("source_updates") != 1:
            raise ValueError("Wait for the versioned source worker before submitting")
        sha = item["commit"]
        if not app.vlm.lower_hex(sha, 40):
            raise ValueError("Invalid project source")
        branch = "ysy%2Fhetero-pp-v023"
        compare = api(app.CODE, f"/compare/{sha}...{branch}?per_page=1")
        if compare["behind_by"] or compare["status"] not in ("ahead", "identical"):
            raise ValueError("Publish the project revision to ysy/hetero-pp-v023 first")
    link_up = item and item["parameters"].get("action") == "hccn_up"
    if link_up:
        app.validate_link_up(item["parameters"])
        if status.get("hccn_up") != 1 or status.get("release", {}).get("protocol") != 2:
            raise ValueError("Wait for the managed link-up worker")
    release = item and item["parameters"].get("action") == "release_replica"
    if release or (item and item["parameters"].get("action") == "service_pair"):
        if status.get("service_pair") != 1 or status["release"]["protocol"] != 2:
            raise ValueError("Wait for the managed replica worker")
    path = "/contents/" + (app.UP_TASKS if link_up or release else app.TASKS)
    prior = api(repo, f"{path}?ref={app.QUEUE}", missing=True)
    spec = json.loads(app.decode_blob(prior)) if prior else {"jobs": [], "cancel": []}
    payload = {"branch": app.QUEUE}
    if prior:
        payload["sha"] = prior["sha"]
    if cancel:
        if cancel in spec["cancel"]:
            return "Cancellation already requested"
        if (
            cancel != status.get("experiment")
            and cancel not in status.get("active_experiments", [])
            and cancel not in status.get("plans_waiting", [])
            and not any(j["id"] == cancel for j in spec["jobs"])
        ):
            raise ValueError("Expected the active experiment or a queued plan ID")
        spec["cancel"].append(cancel)
        payload["message"] = f"Request cancellation of {cancel}"
    else:
        name = item["id"]
        if name in spec["cancel"]:
            raise ValueError("Cancelled ID, choose a new name")
        for prior_job in spec["jobs"]:
            if prior_job["id"] == name:
                if prior_job == item:
                    return "Already submitted"
                raise ValueError("This ID already has a different task")
        if api(repo, f"/contents/results/{name}.json?ref={app.RESULTS}", missing=True):
            raise ValueError("This ID already has a receipt")
        spec["jobs"].append(item)
        payload["message"] = f"Submit experiment {name}"
    raw = (json.dumps(spec, indent=2) + "\n").encode()
    app.parse_tasks(raw)
    payload["content"] = binascii.b2a_base64(raw, newline=False).decode("ascii")
    published = api(repo, path, payload)
    if app.decode_blob(api(repo, f"{path}?ref={published['commit']['sha']}")) != raw:
        raise ValueError("Read-back mismatch")
    return payload["message"] + " (queue change verified)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="Owner/vllm-experiment-results")
    parser.add_argument("--apply", action="store_true", help="Publish the change")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")
    submit = commands.add_parser("submit")
    submit.add_argument("id")
    submit.add_argument("--source", help="Pin a full ysy/hetero-pp-v023 commit")
    submit.add_argument("plan", help="JSON file or - for a generated plan from stdin")
    query = commands.add_parser("query")
    query.add_argument("id")
    query.add_argument("probe", choices=["inventory", "live_status", "hccn_links"])
    query.add_argument("host", choices=["53", "55", "63"])
    query.add_argument("--cards", type=int, nargs="+")
    up = commands.add_parser("link-up", help="Bring up idle DOWN ports on host 53")
    up.add_argument("id")
    up.add_argument("--cards", type=int, nargs="+", required=True, choices=[2, 3, 7])
    commands.add_parser("cancel").add_argument("id")
    args = parser.parse_args()
    if (args.action == "status" or args.apply) and (
        not args.repo or args.repo.split("/")[1:] != ["vllm-experiment-results"]
    ):
        parser.error("Specify --repo OWNER/vllm-experiment-results")
    if args.action == "status":
        print(json.dumps(read_status(args.repo), ensure_ascii=False, indent=2))
        return
    if args.action == "cancel":
        if not app.vlm.valid_parent(args.id):
            parser.error("Expected an exact job ID")
        request = {"cancel": args.id}
    else:
        if args.action == "link-up":
            params = dict(
                action="hccn_up",
                host="53",
                cards=args.cards,
                expires=int(time.time()) + 7200,
            )
        elif args.action == "query":
            params = {"action": args.probe, "host": args.host}
            if args.cards is not None:
                params["cards"] = args.cards
        else:
            params = json.loads(
                sys.stdin.read() if args.plan == "-" else Path(args.plan).read_bytes()
            )
            if params.get("action") == "hccn_up":
                parser.error("Use link-up for port maintenance")
        request = {"item": job(args.id, params, getattr(args, "source", None))}
    if args.apply:
        print(change(args.repo, **request))
    else:
        print(json.dumps(request, indent=2))


if __name__ == "__main__":
    main()
