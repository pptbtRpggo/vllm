# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Narrow GitHub REST transport for the Windows experiment worker."""

import base64
import hashlib
import json
import logging
import re
import ssl
import time
from http.client import HTTPException
from urllib import error, parse, request

CODE = "pptbtRpggo/vllm"
QUEUE = "worker-queue"
STATUS = "worker-status"
RESULTS = "worker-receipts"
# Keep ordinary experiment outputs directly readable in the repository.
# Larger objects have an ordered manifest and a local restore tool.
# Bound the encoded request body as well as the unencoded file part.
PART_SIZE = 32 * 1024
LEGACY_PART_SIZE = 16 * 1024 * 1024
LOG = logging.getLogger("experiment-worker")


class ApiError(Exception):
    def __init__(self, message, status=0, retry=0, *, shared=False):
        super().__init__(message)
        self.status = status
        self.retry = retry
        self.shared = shared


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ApiError("Unexpected API redirect")


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n").encode()


def blob_id(data):
    # Git's blob identifier. Full experiment digests below use SHA-256.
    return hashlib.sha1(
        b"blob %d\0" % len(data) + data, usedforsecurity=False
    ).hexdigest()


def decode_blob(obj):
    if obj.get("encoding") != "base64":
        raise ApiError("Expected base64 blob")
    raw = base64.b64decode("".join(obj["content"].split()), validate=True)
    if blob_id(raw) != obj["sha"] or len(raw) != obj["size"]:
        raise ApiError("Blob size or ID mismatch")
    return raw


class GitHub:
    def __init__(self, token, proxy=""):
        if not token or any(c.isspace() for c in token):
            raise ApiError("Invalid API token")
        self.token = token
        self.proxy = proxy
        if proxy:
            parts = parse.urlsplit(proxy)
            if (
                parts.scheme not in ("http", "https")
                or not parts.hostname
                or parts.username is not None
                or parts.query
                or parts.fragment
                or parts.path not in ("", "/")
            ):
                raise ApiError("Expected proxy URL without credentials")

    def call(self, path, method="GET", body=None, etag=""):
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer " + self.token,
            "User-Agent": "vllm-experiment-worker",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if etag:
            headers["If-None-Match"] = etag
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = request.Request(
            "https://api.github.com/" + path.lstrip("/"),
            data=None if body is None else encode(body),
            headers=headers,
            method=method,
        )
        try:
            # Each opener takes ownership of its handlers. Do not share them
            # between the heartbeat and the upload thread.
            handlers = [NoRedirect()]
            if self.proxy:
                handlers.append(request.ProxyHandler({"https": self.proxy}))
            with request.build_opener(*handlers).open(req, timeout=35) as resp:
                return json.load(resp), resp.headers.get("ETag", "")
        except error.HTTPError as exc:
            with exc:
                if exc.code == 304 and etag:
                    return None, etag
                retry = exc.headers.get("Retry-After", "")
                delay = int(retry) if retry.isdigit() else 0
                shared = bool(retry) or exc.code in (401, 407, 429)
                reason = f"HTTP-{exc.code}"
                if exc.code == 407:
                    reason = "PROXY-407"
                elif exc.code in (403, 429):
                    reset = exc.headers.get("X-RateLimit-Reset", "")
                    if (
                        exc.headers.get("X-RateLimit-Remaining") == "0"
                        and reset.isdigit()
                    ):
                        delay = max(delay, int(reset) - int(time.time()) + 2)
                        reason = "API-RATE-LIMIT"
                    elif exc.headers.get("X-GitHub-Request-Id"):
                        reason = f"GITHUB-{exc.code}"
                    delay = max(60, delay)
                if method in ("POST", "PUT"):
                    # Never record the URL, headers, response body or file bytes.
                    resource = (
                        "contents" if method == "PUT" else path.rsplit("/", 1)[-1]
                    )
                    if resource not in {"blobs", "trees", "commits", "contents"}:
                        resource = "other"
                    LOG.warning(
                        "%s %s, body=%d bytes, %s, retry_after=%d s",
                        method,
                        resource,
                        len(req.data or b""),
                        reason,
                        int(retry) if retry.isdigit() else 0,
                    )
                if reason == "API-RATE-LIMIT":
                    shared = True
                raise ApiError(
                    f"{method} {reason}", exc.code, delay, shared=shared
                ) from None
        except (OSError, ValueError, HTTPException) as exc:
            cause = getattr(exc, "reason", exc)
            if isinstance(cause, ssl.SSLCertVerificationError):
                reason = "TLS-VERIFY"
            elif "Tunnel connection failed:" in str(cause):
                reason = "PROXY-CONNECT"
                code = re.search(r"failed: ([0-9]{3})", str(cause))
                if code:
                    reason += "-" + code[1]
            elif isinstance(cause, TimeoutError):
                reason = "TIMEOUT"
            else:
                reason = "NETWORK-OR-INVALID-RESPONSE"
            raise ApiError(f"{method} {reason}") from None

    def connect(self):
        login = self.call("user")[0]["login"]
        if not re.fullmatch(r"[A-Za-z0-9-]+", login):
            raise ApiError("Invalid results owner")
        self.repo = f"{login}/vllm-experiment-results"
        self.check_private()

    def check_private(self):
        info = self.call(f"repos/{self.repo}")[0]
        if (
            info.get("private") is not True
            or info["full_name"].lower() != self.repo.lower()
        ):
            raise ApiError("Expected the private results repository")

    def data(self, path, method="GET", body=None):
        return self.call(f"repos/{self.repo}/{path}", method, body)[0]

    def contents(self, branch, path, etag=""):
        url = (
            f"repos/{self.repo}/contents/{parse.quote(path)}?ref={parse.quote(branch)}"
        )
        return self.call(url, etag=etag)

    def heartbeat(self, state):
        self.check_private()
        try:
            prior = self.contents(STATUS, "worker.json")[0]
        except ApiError as exc:
            if exc.status != 404:
                raise
            prior = None
        body = {
            "message": "Update experiment worker state",
            "branch": STATUS,
            "content": base64.b64encode(encode(state)).decode("ascii"),
        }
        if prior is not None:
            body["sha"] = prior["sha"]
        self.data("contents/worker.json", "PUT", body)

    def put_new(self, path, raw):
        """Create only. An existing path must be verified, never overwritten."""
        if not path.startswith(("data/", "manifests/")):
            raise ApiError("Expected an outbox result")
        payload = {
            "branch": RESULTS,
            "message": "Store experiment upload part or manifest",
            "content": base64.b64encode(raw).decode("ascii"),
        }
        # Omitting sha makes concurrent writes conflict instead of overwriting.
        obj = self.data("contents/" + parse.quote(path), "PUT", payload)
        if obj["content"]["sha"] != blob_id(raw):
            raise ApiError("Contents upload blob ID mismatch")

    def blob(self, raw):
        payload = {"encoding": "base64", "content": base64.b64encode(raw).decode()}
        sha = self.data("git/blobs", "POST", payload)["sha"]
        if sha != blob_id(raw):
            raise ApiError("Upload blob ID mismatch")
        return sha

    def tree(self, commit):
        root = self.data(f"git/commits/{commit}")["tree"]["sha"]
        listing = self.data(f"git/trees/{root}?recursive=1")
        if listing.get("truncated"):
            raise ApiError("Incomplete remote tree")
        return root, {obj["path"]: obj["sha"] for obj in listing["tree"]}

    def head(self):
        return self.data("git/ref/heads/" + RESULTS)["object"]["sha"]

    def commit(self, base, root, entries):
        objects = [
            {"path": name, "mode": "100644", "type": "blob", "sha": sha}
            for name, sha in sorted(entries.items())
        ]
        tree = self.data("git/trees", "POST", {"base_tree": root, "tree": objects})
        revision = self.data(
            "git/commits",
            "POST",
            {
                "message": "Publish verified experiment files",
                "tree": tree["sha"],
                "parents": [base],
            },
        )["sha"]
        self.data(
            "git/refs/heads/" + RESULTS, "PATCH", {"sha": revision, "force": False}
        )


def chunks(path, block_size):
    with path.open("rb") as handle:
        if path.stat().st_size == 0:
            yield b""
        while True:
            data = handle.read(block_size)
            if not data:
                break
            yield data


def fingerprint(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ino


def publish(api, files, manifest_path, expected=None, *, resumable=False):
    """Publish atomic job reports or resumable archives, then verify every byte."""
    if resumable and (
        len(files) != 1
        or not manifest_path.startswith("manifests/")
        or not expected
        or not all(
            name.startswith("data/" + expected.get(name, "") + "/") for name in files
        )
    ):
        raise ApiError("Resumable publication requires one content-addressed file")
    api.check_private()
    base = api.head()
    root, remote = api.tree(base)
    manifest = {"format": 1, "files": {}}
    entries = {}
    initial = {name: fingerprint(path) for name, path in files.items()}
    for name, path in sorted(files.items()):
        size = initial[name][0]
        digest = hashlib.sha256()
        parts = []
        count = 0
        # A concurrent uploader or an earlier version may already have
        # committed the file. Reconstruct its exact layout for verification.
        block_size = PART_SIZE
        if manifest_path in remote:
            first = f"{name}.parts/00000000"
            if name in remote:
                block_size = LEGACY_PART_SIZE
            elif first in remote:
                block_size = api.data("git/blobs/" + remote[first])["size"]
                if not 0 < block_size <= LEGACY_PART_SIZE:
                    raise ApiError("Unexpected remote part size")
            else:
                raise ApiError("Missing previously published file")
        total = max(1, (size + block_size - 1) // block_size)
        for index, data in enumerate(chunks(path, block_size)):
            digest.update(data)
            count += len(data)
            key = name if size <= block_size else f"{name}.parts/{index:08d}"
            sha = blob_id(data)
            if key in remote and remote[key] != sha:
                raise ApiError("Remote result already exists with different content")
            if key not in remote:
                if manifest_path in remote:
                    raise ApiError("Missing previously published part")
                if total > 1 and (total <= 16 or index % 16 == 0 or index == total - 1):
                    LOG.info(
                        "Uploading part %d/%d (%d bytes).", index + 1, total, len(data)
                    )
                try:
                    if resumable:
                        api.put_new(key, data)
                    else:
                        api.blob(data)
                except ApiError:
                    LOG.warning(
                        "Part %d/%d failed (%d bytes).", index + 1, total, len(data)
                    )
                    raise
            entries[key] = sha
            parts.append(key)
        if count != size or fingerprint(path) != initial[name]:
            raise ApiError("File changed during upload")
        if expected is not None and digest.hexdigest() != expected[name]:
            raise ApiError("Local content changed before publication")
        manifest["files"][name] = {
            "size": size,
            "sha256": digest.hexdigest(),
            "parts": parts,
        }
    raw = encode(manifest)
    entries[manifest_path] = blob_id(raw)
    if manifest_path in remote:
        if remote[manifest_path] != entries[manifest_path]:
            raise ApiError("Existing manifest differs. Kept both copies unchanged.")
    elif resumable:
        # Each completed part is durable. Publish the manifest last so a
        # partial archive is never announced as a completed file.
        api.put_new(manifest_path, raw)
    else:
        api.blob(raw)
        api.commit(base, root, entries)
    # A successful PATCH is insufficient. Verify the visible ref, the manifest
    # and every byte of the referenced blobs, including empty and binary files.
    revision = api.head()
    _, visible = api.tree(revision)
    if any(visible.get(key) != sha for key, sha in entries.items()):
        raise ApiError("Remote result is incomplete")
    if decode_blob(api.data("git/blobs/" + visible[manifest_path])) != raw:
        raise ApiError("Manifest verification failed")
    for name, item in manifest["files"].items():
        digest = hashlib.sha256()
        count = 0
        for key in item["parts"]:
            data = decode_blob(api.data("git/blobs/" + visible[key]))
            digest.update(data)
            count += len(data)
        if count != item["size"] or digest.hexdigest() != item["sha256"]:
            raise ApiError("Remote SHA-256 mismatch")
        if fingerprint(files[name]) != initial[name]:
            raise ApiError("Local file changed during verification")
    return revision, manifest
