# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline tests of source selection, repackaging, and version attribution."""

import hashlib
import io
import json
import tarfile

import pytest

from tests.tools.test_experiment_api import response
from tests.tools.test_experiment_tasks import ID, MATRIX
from tools import experiment_api as app
from tools import experiment_github as gh
from tools import experimentctl as ctl
from tools import vlm_edgeshard as vlm

REV = "d" * 40
BASE = {
    "vllm/keep.py": ("100644", b"a"),
    "vllm/edit.py": ("100644", b"b"),
    "vllm/drop.py": ("100644", b"c"),
}
NEW = {
    "vllm/keep.py": ("100644", b"a"),
    "vllm/edit.py": ("100644", b"d"),
    vlm.ENTRY + "/new.sh": ("100755", b"e"),
}


class SourceRepo:
    def __init__(self):
        self.fetched = []
        self.tree: dict = {"truncated": False, "tree": []}
        self.blobs = {}
        self.behind = 0
        for name, (mode, raw) in NEW.items():
            oid = gh.blob_id(raw)
            self.blobs[oid] = raw
            self.tree["tree"].append(
                dict(path=name, mode=mode, type="blob", size=len(raw), sha=oid)
            )

    def check_private(self):
        self.private_checked = True

    def call(self, path):
        assert self.private_checked and path.startswith(f"repos/{gh.CODE}/")
        if "/compare/" in path:
            return dict(behind_by=self.behind, status="ahead"), None
        if path.endswith(f"/git/trees/{REV}?recursive=1"):
            return self.tree, None
        oid = path.split("/")[-1]
        self.fetched.append(oid)
        return response(self.blobs[oid]), None


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "validate_data", lambda _: None)
    monkeypatch.setattr(vlm, "sample_150", lambda _: (b"original", [1, 2]))
    monkeypatch.setattr(vlm, "git", lambda *args: vlm.canonical_source(NEW))
    base = vlm.pack_files(
        {
            "node.sh": b"old",
            "source.tar": vlm.canonical_source(BASE),
            "eval_150.jsonl": b"original",
            "sample_ids.json": b"[1, 2]",
        }
    )
    monkeypatch.setattr(vlm, "package", lambda: base)
    vlm.prepare(tmp_path)
    (tmp_path / "vlm_edge_node.sh").write_bytes(b"node\r\n")
    return SourceRepo(), ctl.job(ID, MATRIX, REV), base


def test_repack_with_changes_preserves_old_jobs(source, tmp_path):
    api, job, base = source
    assert job["parameters"]["source_sha256"] == vlm.source_digest(NEW)
    raw = vlm.updated_bundle(tmp_path, api, job, lambda: None)
    assert set(api.fetched) == {gh.blob_id(b"d"), gh.blob_id(b"e")}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as pkg:
        source_file = pkg.extractfile("source.tar")
        sample = pkg.extractfile("eval_150.jsonl")
        node = pkg.extractfile("node.sh")
        assert source_file and vlm.source_entries(source_file.read()) == NEW
        assert sample and sample.read() == b"original"
        assert node and node.read() == b"node\n"
    assert vlm.installed(tmp_path) == base
    assert ctl.job(ID, MATRIX)["commit"] == vlm.SOURCE


def test_transient_read_retry_and_cancel(source, tmp_path, monkeypatch):
    api, job, _ = source
    fetch = api.call
    requests = []

    def flaky(path):
        requests.append(path)
        if len(requests) == 1:
            raise gh.ApiError("GET HTTP-503", 503)
        return fetch(path)

    monkeypatch.setattr(api, "call", flaky)
    monkeypatch.setattr(vlm.time, "sleep", lambda _: None)
    vlm.updated_bundle(tmp_path, api, job, lambda: None)
    assert requests[0] == requests[1]

    def cancel():
        raise vlm.Cancelled()

    requests.clear()
    with pytest.raises(vlm.Cancelled):
        vlm.updated_bundle(tmp_path, api, job, cancel)
    assert requests == []


@pytest.mark.parametrize(
    "bad", ["truncated", "link", "path", "blob", "digest", "branch", "sample"]
)
def test_reject_before_deployment(bad, source, tmp_path, monkeypatch):
    api, job, base = source
    if bad == "truncated":
        api.tree["truncated"] = True
    elif bad == "link":
        api.tree["tree"][0]["mode"] = "120000"
    elif bad == "path":
        api.tree["tree"][0]["path"] = "vllm/../invalid"
    elif bad == "blob":
        api.blobs[gh.blob_id(b"d")] = b"x"
    elif bad == "digest":
        job["parameters"]["source_sha256"] = "0" * 64
    elif bad == "branch":
        api.behind = 1
    else:
        monkeypatch.setattr(vlm, "sample_150", lambda _: (b"changed", [2, 3]))
    with pytest.raises(ValueError):
        vlm.updated_bundle(tmp_path, api, job, lambda: None)
    assert vlm.installed(tmp_path) == base


def test_source_scope_and_capability_gate(source, monkeypatch):
    _, job, _ = source
    monkeypatch.setattr(ctl, "read_status", lambda repo: {"project_tasks": 1})
    with pytest.raises(ValueError, match="versioned source worker"):
        ctl.change("test", item=job)
    bad = dict(job, id="job-vlm-edge-017")
    with pytest.raises(ValueError):
        vlm.validate_job(bad)
    with pytest.raises(ValueError):
        vlm.validate_job(dict(job, parameters=MATRIX))
    with pytest.raises(ValueError):
        ctl.job(ID, {"action": "live_status", "host": "55"}, REV)
    with pytest.raises(ValueError):
        ctl.job(ID, MATRIX, "main")
    pp = dict(action="vlm_edgeshard", stage="profile", topology="pair")
    assert vlm.validate_job(ctl.job(ID, pp, REV))["stage"] == "profile"


def test_source_in_receipt_matches_request_and_both_hosts(
    source, tmp_path, monkeypatch
):
    api, job, _ = source
    folder = tmp_path / ID
    folder.mkdir()
    request = folder / "request.json"
    request.write_text(json.dumps(job))
    exp = vlm.Experiment(tmp_path, "53", "55", job_dir=folder)
    uploads: dict[str, bytes] = {}
    monkeypatch.setattr(vlm, "__file__", str(tmp_path / "vlm_edgeshard.py"))
    monkeypatch.setattr(app, "configure", lambda *_: api)
    monkeypatch.setattr(vlm, "SAMPLE_SHA", hashlib.sha256(b"original").hexdigest())
    monkeypatch.setattr(exp, "upload", uploads.__setitem__)
    monkeypatch.setattr(exp, "matrix", lambda params: exp.status("finished"))
    exp.execute(
        topology="pair", stage="matrix", resume=job["parameters"], source_job=job
    )
    assert uploads["53"] == uploads["55"]
    assert app.live_snapshot(tmp_path, ID)["source"] == REV
    request.write_text(json.dumps(dict(job, commit="e" * 40)))
    assert app.live_snapshot(tmp_path, ID) is None
