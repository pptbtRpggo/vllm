# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test the installed host probe against synthetic launch records only."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools import experiment_api as api

PROBE = Path(api.__file__).with_name("recent_experiments.sh")


def inspect(home, *args):
    # Use the exact stdin protocol of the PowerShell handler. Never inspect
    # unrelated processes or actual machine model roots in the test suite.
    ps = home / "ps"
    ps.write_text("#!/bin/sh\necho '34 bash bash start_hetero_pp.sh --devices 3'\n")
    ps.chmod(0o755)
    probe = PROBE.read_text("ascii").replace(
        "/ssd1/models /home/models", '"$HOME/empty" "$HOME/empty2"'
    )
    return subprocess.check_output(
        ["sh", "-s", "--", *args],
        env=dict(os.environ, HOME=str(home), PATH=str(home) + ":" + os.environ["PATH"]),
        input=probe,
        text=True,
        timeout=10,
    )


@pytest.mark.skipif(os.name == "nt", reason="The checked script runs on Linux")
def test_sibling_models_and_history(tmp_path):
    base = tmp_path / "Models"
    txt = base / "Qwen2.5-7B"
    vl = base / "模型 VL"
    txt.mkdir(parents=True)
    vl.mkdir()
    (txt / "config.json").write_text(
        json.dumps(
            {"architectures": ["Qwen2ForCausalLM"], "num_hidden_layers": 28}, indent=2
        )
    )
    (vl / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2_5_vl",
                "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                "vision_config": {"num_hidden_layers": 32, "model_type": "secret"},
                "text_config": {"num_hidden_layers": 28},
                "auth_token": "secret",
            }
        )
    )
    (base / "link").symlink_to(vl)
    orphan = base / "not-a-model"
    orphan.mkdir()
    (orphan / "config.json").symlink_to(vl / "config.json")
    (tmp_path / ".bash_history").write_text(
        'export MODEL_DIR="$HOME/Models/Qwen2.5-7B"\n'
        'bash start_hetero_pp_docker.sh --model "$MODEL_DIR" ' + chr(92) + "\n"
        " --head 53 --peer 55 --layers 14,14 --devices 1 --api-key secret\n"
        "echo secret\n"
        f"bash start_hetero_pp.sh --model={txt} --profile-ttft 96\n"
        f'vllm serve "$(touch {tmp_path}/should-not-exist)"\n'
    )
    out = inspect(tmp_path, "--models")
    assert f"--head=53 --peer=55 --layers=14,14 --devices=1\t--model={txt}" in out
    assert f"--profile-ttft=96\t--model={txt}" in out
    assert out.count("model_dir=") == 2
    assert f'model_dir={vl} architecture="Qwen2_5_VLForConditionalGeneration"' in out
    assert "text_layers=28 vision_config=yes" in out
    assert "text_layers=28 vision_config=no" in out
    assert "elapsed_s=34 start_hetero_pp --devices=3" in out
    assert "secret" not in out
    assert not (tmp_path / "should-not-exist").exists()
    legacy = inspect(tmp_path)
    assert "--model=" not in legacy and "model_dir=" not in legacy
    assert "--layers=14,14" in legacy


@pytest.mark.skipif(os.name == "nt", reason="The checked script runs on Linux")
def test_quoted_and_unsafe_paths(tmp_path):
    (tmp_path / ".zsh_history").write_text(
        ": 1111111111:0;vllm serve '/tmp/Model With Spaces' --api-key secret\n"
        "bash start_hetero_pp.sh --model https://user:secret@example.net\n"
        "bash start_hetero_pp.sh --model /tmp/../secret\n"
        "bash start_hetero_pp.sh --model /tmp/$(secret)\n"
        "bash benchmark_gsm8k.sh --model /secret\n"
    )
    result = inspect(tmp_path, "--models")
    assert "--model=/tmp/Model With Spaces" in result
    assert "secret" not in result


@pytest.mark.parametrize("exit_code", [0, 1])
def test_local_snapshot_preserves_partial_results(tmp_path, monkeypatch, exit_code):
    box = tmp_path / "outbox"
    box.mkdir()
    (tmp_path / "api-settings.json").write_text("{}")
    log_data = b"model_dir=/tmp/qwen\r\n"

    def run(cmd, folder, log):
        assert cmd[-1] == "-ModelPaths"
        assert json.loads((folder / "request.json").read_text())["parameters"] == {
            "action": "recent_experiments"
        }
        assert not list(box.iterdir())
        log.write_bytes(log_data)
        return exit_code

    monkeypatch.setattr(api.worker, "stream_handler", run)
    assert api.model_snapshot(tmp_path) == exit_code
    [result] = box.glob("models-*.log")
    assert result.read_bytes() == log_data
    assert not list(tmp_path.glob("models-*"))
    assert not list(tmp_path.glob("job-*"))


def test_local_snapshot_requires_existing_worker(tmp_path):
    with pytest.raises(api.ApiError, match="private API worker"):
        api.model_snapshot(tmp_path)
