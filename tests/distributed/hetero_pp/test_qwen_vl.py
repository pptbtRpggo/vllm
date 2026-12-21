# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import torch

from tests.distributed.hetero_pp.test_profile_memory import config, observations
from tests.distributed.hetero_pp.test_profiling import TinyInner, TinyModel
from tests.distributed.hetero_pp.test_start_launcher import invoke
from vllm.distributed.hetero_pp.native_worker import _native_layer_range
from vllm.distributed.hetero_pp.profile_memory import build_fixed_block_memory_profile
from vllm.distributed.hetero_pp.profiling import StageProfiler
from vllm.distributed.pp_profile import chat_workload

ARCH = "Qwen2VLForConditionalGeneration"


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("ip", ["192.0.2.10", "192.0.2.20"])
def test_launcher(tmp_path, nested, ip):
    cfg: dict = {"architectures": [ARCH], "vision_config": {"depth": 32}}
    (cfg.setdefault("text_config", {}) if nested else cfg)["num_hidden_layers"] = 28
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    train = tmp_path / "train.jsonl"
    train.touch()
    base = ["--pp-size", "2", "--node-ip", ip, "--npu-core-fractions", "1/7,1/14"]
    for options in (
        [],
        ["--profile"],
        ["--profile-ttft", "96", "--profile-dataset", str(train)],
    ):
        result = invoke(tmp_path, *base, *options)
        assert result.returncode == 0, result.stderr
        launch = json.loads(result.stdout)
        assert launch["environment"]["VLLM_PP_LAYER_PARTITION"] == "14,14"
        if "--profile-ttft" in options:
            env = launch["profile_environment"]
            assert env["PROFILE_DATASET"] == str(train.resolve())
            assert env["PROFILE_OUTPUT_TOKENS"] == "1024"
    assert invoke(tmp_path, *base, "--layers", "16,16").returncode != 0


def test_decoder_only_timing_and_tower_storage(tmp_path):
    model = torch.nn.Module()
    model.visual = TinyInner()
    model.language_model = TinyModel()
    assert _native_layer_range(model, 2) == (0, 2)
    profiler = StageProfiler(tmp_path, "test", model, torch.device("cpu"), 0, 2)
    try:
        assert profiler.layers[0] is model.language_model.model.layers[0]
        assert (
            profiler.endpoints["embedding"] is model.language_model.model.embed_tokens
        )
    finally:
        profiler.close()
    cfg = config(2)
    cfg.model_config.hf_config.architectures = [ARCH]
    profile = build_fixed_block_memory_profile(observations(2), cfg, 64)
    assert profile.devices[0].first_stage_bytes == 20
    assert profile.devices[1].last_stage_bytes == 30


def test_no_eval_rows_or_truncation(tmp_path):
    source = tmp_path / "eval.jsonl"
    source.write_text('{"question":"abc","split":"eval"}\n' * 132)
    with pytest.raises(ValueError, match="training question"):
        chat_workload(
            source, None, context=64, budget=8, slots=8, width=4, cap=2, ttft=True
        )


def test_prefill_training_respects_budget(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(
        "".join(json.dumps({"question": str(i)}) + "\n" for i in range(96))
    )

    class Tokenizer:
        def apply_chat_template(self, rows, **kwargs):
            return [int(rows[0]["content"]), 2, 3]

    options = dict(context=32, budget=7, slots=10, width=4, cap=1, ttft=False)
    work = chat_workload(source, Tokenizer(), **options)
    assert work.max_tokens == 1 and not work.ttft_calibration
    assert work.num_iters_warmup == 16 and work.num_iters == 32
    assert all(len(b) == 2 for b in work.iteration_prompts)
    with pytest.raises(ValueError, match="context"):
        chat_workload(source, Tokenizer(), **dict(options, context=3))
