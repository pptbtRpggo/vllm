# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local-only release tests. No tokens, GitHub writes or SSH connections."""

import hashlib
import json
import shutil

import pytest

from tests.tools.test_experiment_api import Immediate, Repo, response
from tools import experiment_release as release

app = release.app
SHELL = shutil.which("powershell.exe") or shutil.which("pwsh")


class Releases(Repo):
    def __init__(self):
        super().__init__()
        self.files = {n: (release.ROOT / n).read_bytes() for n in release.FILES}
        self.files["experiment_api.py"] += b"\n# update\n"
        self.record = {"commit": "b" * 40, "sha256": release.digest(self.files)}
        self.requests = []

    def contents(self, branch, path, etag=""):
        assert (branch, path) == (app.QUEUE, release.RELEASE)
        return response(json.dumps(self.record).encode()), ""

    def call(self, path, method="GET", body=None, etag=""):
        if "/contents/tools/" in path:
            assert method == "GET" and path.endswith("?ref=" + self.record["commit"])
            name = path.split("?")[0].split("/")[-1]
            self.requests.append(name)
            return response(self.files[name]), ""
        return super().call(path, method, body, etag)


@pytest.fixture
def state(tmp_path):
    for sub in ("outbox", "verified-files", "api-worker"):
        (tmp_path / sub).mkdir()
    raw = b"local test bundle"
    for suffix, content in (
        (".tgz", raw),
        (".sha256", hashlib.sha256(raw).hexdigest().encode()),
    ):
        (tmp_path / "api-worker" / (release.BUNDLE + suffix)).write_bytes(content)
    return tmp_path


@pytest.fixture
def base(state, monkeypatch):
    files = {n: (release.ROOT / n).read_bytes() for n in release.FILES}
    current = {"commit": "a" * 40, "sha256": release.digest(files)}
    monkeypatch.setattr(release, "manifest", lambda: current)
    with monkeypatch.context() as ctx:
        ctx.setattr(release, "test_binding", lambda *_: None)
        release.install(state)
    (home,) = state.glob("api-managed-*")
    return home, current


def test_allowlist_and_local_bundle(base):
    home, current = base
    api = Releases()
    candidate = release.approved(api)
    release.stage(api, home, current, candidate)
    folder = release.location(home, candidate)
    assert api.requests == list(release.FILES)
    assert api.preflights == 2
    assert (folder / release.MANAGER).read_bytes() == api.files[release.MANAGER]
    assert (home / release.MANAGER).read_bytes() == api.files[release.MANAGER]
    assert app.vlm.installed(folder) == b"local test bundle"
    assert json.loads((home / "active.json").read_bytes()) == current
    (folder / "experiment_api.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        release.stage(api, home, current, candidate)


@pytest.mark.parametrize("error", ["tamper", "outside", "backward", "syntax"])
def test_reject_before_switch(base, error, monkeypatch):
    home, current = base
    api = Releases()
    if error == "tamper":
        api.files["experiment_status.sh"] += b"\n"
    elif error == "syntax":
        api.files["experiment_api.py"] = b"invalid: :=!"
        api.record["sha256"] = release.digest(api.files)
    else:
        original = api.call

        def compare(path):
            if "/compare/" in path and ("%" in path) == (error == "outside"):
                return {"behind_by": 1, "status": "behind"}, ""
            return original(path)

        monkeypatch.setattr(api, "call", compare)
    with pytest.raises((ValueError, SyntaxError)):
        release.stage(api, home, current, api.record)
    assert not release.location(home, api.record).exists()
    assert json.loads((home / "active.json").read_bytes()) == current


def test_private_approval_cannot_specify_commands():
    api = Releases()
    api.record["command"] = "invalid"
    with pytest.raises(ValueError):
        release.approved(api)
    api.private = False
    with pytest.raises(app.ApiError):
        release.approved(api)


def test_versioned_manager_owns_next_update_after_idle(base, state, monkeypatch):
    home, current = base
    api = Releases()
    before = (home / release.MANAGER).read_bytes()
    api.files[release.MANAGER] += b"""
def monitor(api, home, session, proc, current):
    assert (session / "go").exists()
    (home / "new-manager-seen").write_text(current["commit"])
    return None
"""
    api.record["sha256"] = release.digest(api.files)
    release.stage(api, home, current, api.record)
    manager = release.load_manager(home, api.record)
    assert not (home / "new-manager-seen").exists()
    monkeypatch.setattr(release, "start", lambda *_: object())
    monkeypatch.setattr(manager, "start", lambda *_: object())
    original = release.load_manager
    monkeypatch.setattr(
        release,
        "load_manager",
        lambda path, r: manager if r == api.record else original(path, r),
    )
    monkeypatch.setattr(release, "monitor", lambda *_: api.record)
    release.supervise(api, home, state)
    assert (home / "new-manager-seen").read_text() == api.record["commit"]
    assert (home / release.MANAGER).read_bytes() == before
    assert json.loads((home / "active.json").read_bytes()) == api.record


def test_manager_incompatible_or_changed_is_not_activated(base, state, monkeypatch):
    home, current = base
    api = Releases()
    api.files[release.MANAGER] += b"\nPROTOCOL = 99\n"
    api.record["sha256"] = release.digest(api.files)
    release.stage(api, home, current, api.record)
    attempts = []
    monkeypatch.setattr(release, "start", lambda *args: attempts.append(args[-1]))
    monkeypatch.setattr(
        release, "monitor", lambda *_: api.record if len(attempts) == 1 else None
    )
    release.supervise(api, home, state)
    assert attempts == [current, current]
    assert json.loads((home / "active.json").read_bytes()) == current
    folder = release.location(home, api.record)
    (folder / release.MANAGER).write_bytes(b"raise AssertionError('not loaded')")
    with pytest.raises(ValueError, match="digest mismatch"):
        release.load_manager(home, api.record)


def test_idle_requires_verified_results_and_released_locks(state):
    monitor = app.Monitor(Repo(), state, Immediate())
    assert monitor.can_switch()
    for field in ("running", "queries", "checking", "upload", "beating", "deferred"):
        old = getattr(monitor, field)
        setattr(monitor, field, True)
        assert not monitor.can_switch()
        setattr(monitor, field, old)
    for name in ("vlm.lock", "backfill.lock"):
        with (state / name).open("a+b") as f:
            app.worker.lock_worker(f)
            assert not monitor.can_switch()
    folder = state / "job-016"
    folder.mkdir()
    for status in ("running", "passed"):
        app.worker.write_json(
            folder / "status.json",
            dict(id=folder.name, worker_version="api-7", status=status),
        )
        assert not monitor.can_switch()
    (folder / "verified.json").touch()
    assert monitor.can_switch()
    file = state / "outbox" / "group.tar.gz"
    file.write_bytes(b"result")
    assert not monitor.can_switch()
    marker = (
        state
        / "verified-files"
        / (hashlib.sha256(file.name.encode()).hexdigest() + ".json")
    )
    app.worker.write_json(marker, {"signature": app.fingerprint(file)})
    assert monitor.can_switch()
    file.write_bytes(b"changed result")
    assert not monitor.can_switch()


@pytest.mark.parametrize("cancelled", [False, True])
def test_confirmation_at_idle(base, tmp_path, monkeypatch, cancelled):
    home, current = base
    api = Releases()
    session = tmp_path / "session"
    session.mkdir()

    class Old:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            assert (session / "switch").exists()
            self.returncode = 42
            if cancelled:
                monkeypatch.setattr(release, "approved", lambda api: None)

    result = release.monitor(api, home, session, Old(), current)
    assert result == (current if cancelled else api.record)


def test_rollback_before_dispatch(base, state, monkeypatch):
    home, current = base
    api = Releases()
    release.stage(api, home, current, api.record)
    attempts = []

    def launch(home, state, session, record):
        attempts.append(record)
        assert not (session / "go").exists()
        if record == api.record:
            raise RuntimeError("failed readiness")
        return object()

    def monitor(api, home, session, proc, active):
        assert (session / "go").exists() and active == current
        return api.record if len(attempts) == 1 else None

    monkeypatch.setattr(release, "start", launch)
    monkeypatch.setattr(release, "monitor", monitor)
    release.supervise(api, home, state)
    assert attempts == [current, api.record, current]
    assert json.loads((home / "active.json").read_bytes()) == current
    assert json.loads((home / "rejected.json").read_bytes()) == api.record


@pytest.mark.skipif(not SHELL, reason="Requires local PowerShell")
@pytest.mark.parametrize("wrong_pin", [False, True])
def test_process_handoff_without_network(base, state, monkeypatch, wrong_pin):
    """Launch two real interpreters and exercise the readiness and idle gates."""
    home, current = base
    api = Releases()
    # Replace only the test copies' API transport. Never open a network connection.
    prefix = b"\ndef configure(*args):\n    return None\n"

    def localize(raw):
        before, main = raw.split(b'if __name__ == "__main__":')
        return before + prefix + b'\nif __name__ == "__main__":' + main

    api.files["experiment_api.py"] = localize(api.files["experiment_api.py"])
    if wrong_pin:
        api.files["vlm_edgeshard.py"] += b'\nSAMPLE_SHA = "unexpected"\n'
    api.record["sha256"] = release.digest(api.files)
    main = home / "experiment_api.py"
    main.write_bytes(localize(main.read_bytes()))
    current["sha256"] = release.digest(
        {n: (home / n).read_bytes() for n in release.FILES}
    )
    for name in ("active.json", "base.json"):
        app.worker.write_json(home / name, current)
    release.stage(api, home, current, api.record)
    seen = []

    def step(api, home, session, proc, record):
        seen.append(record)
        assert json.loads((session / "ready.json").read_bytes()) == release.PINS
        assert (session / "go").exists()
        (session / "switch").touch()
        assert proc.wait(timeout=15) == 42
        return api.record if len(seen) == 1 else None

    monkeypatch.setattr(release, "monitor", step)
    release.supervise(api, home, state)
    expected = current if wrong_pin else api.record
    assert seen == [current, expected]
    assert json.loads((home / "active.json").read_bytes()) == expected
    assert (home / "rejected.json").exists() == wrong_pin
    assert not list(state.glob("job-*"))
