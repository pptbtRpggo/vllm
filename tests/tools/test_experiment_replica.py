# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the signed-off, single-replica path with synthetic Docker data."""

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

from tools import experiment_api as app
from tools import experimentctl as ctl


def test_serial_maintenance():
    ctl.job("job-plan-check", dict(action="service_pair", host="55"))
    params = dict(
        action="release_replica", host="55", card=0, pin="a" * 64, expires=2000000000
    )
    ctl.job("job-plan-stop", params)
    assert params["action"] not in app.ACTIONS
    for edit in [
        dict(card=True),
        dict(card=2),
        dict(host="53"),
        dict(pin="a" * 63),
        dict(expires=1.0),
        dict(command="run"),
    ]:
        with pytest.raises(ValueError):
            ctl.job("job-plan-stop", params | edit)


def test_guarded_replica(tmp_path):
    left, right = "a" * 64, "b" * 64
    for name, body in {
        "timeout": 'shift; exec "$@"',
        "ps": "exit 0",
        "sha256sum": "exec shasum -a 256",
        "npu-smi": """echo '| 0       0  | 1212 | VLLMEngineCor  | 134 |'
echo '| 1       0  | 3434 | VLLMEngineCor  | 135 |'
""",
        "docker": """
case "$1" in
    ps) echo "$LEFT"; echo "$RIGHT" ;;
    inspect)
        if test "$4" = "$LEFT"; then n=0; else n=1; fi
        case "$3" in
        *ASCEND_VISIBLE_DEVICES*)
            if test "$CONFLICT" = yes; then echo ASCEND_VISIBLE_DEVICES=6; fi ;;
        *)
            echo "$4 /service 99 $START true false no" ;;
        esac ;;
    top)
        echo 'PID PPID COMMAND'
        echo '99 1 vllm'
        if test "$SHELL_JOB" = yes; then echo '123 99 bash'; fi
        if test "$2" = "$LEFT"; then
            echo '1212 99 VLLMEngineCore'
            if test "$BOTH" = yes; then echo '3434 99 VLLMEngineCore'; fi
        else
            echo '3434 99 VLLMEngineCore'
        fi ;;
    stop) echo "$@" >> stops ;;
    *) exit 2 ;;
esac
""",
    }.items():
        tool = tmp_path / name
        tool.write_text("#!/bin/sh\n" + body)
        tool.chmod(0o700)

    def run(*args, **extra):
        env = dict(os.environ, LEFT=left, RIGHT=right, START="now")
        env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
        script = Path(app.__file__).with_name("experiment_status.sh")
        return subprocess.run(
            ["bash", "-s", "--", *args],
            cwd=tmp_path,
            env=env | extra,
            input=script.read_text("ascii"),
            capture_output=True,
            text=True,
        )

    check = run("service_pair", "55")
    assert check.returncode == 0, (check.stdout, check.stderr)
    pin = re.search("candidate 0 ([a-f0-9]{64})", check.stdout)[1]
    now = int(time.time())
    args = ["release_replica", "55", "0", pin]
    valid = [*args, str(now + 240)]
    assert run(*args, str(now - 1)).returncode
    assert run(*valid, BOTH="yes").returncode
    assert run(*valid, CONFLICT="yes").returncode
    assert run(*valid, SHELL_JOB="yes").returncode
    assert run(*valid, START="replaced").returncode
    assert run(*valid[:2], "1", *valid[3:]).returncode
    stops = tmp_path / "stops"
    assert not stops.exists()
    assert run(*valid).returncode == 0
    assert stops.read_text().splitlines() == ["stop --time -1 " + left]
