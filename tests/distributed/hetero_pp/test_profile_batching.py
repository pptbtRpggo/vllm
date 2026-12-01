# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from examples.online_serving.hetero_pp.profile_batching import (
    profile_blocks,
    serving_limits,
)
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.platforms import current_platform
from vllm.usage.usage_lib import UsageContext


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ([], (2048, 256)),
        (["--max-num-seqs", "1"], (2048, 1)),
        (["--max-num-batched-tokens", "128"], (128, 128)),
        (["--max-num-batched-tokens", "1024", "--max-num-seqs", "8"], (1024, 8)),
    ],
)
def test_resolve_api_batch_defaults_with_a_serving_context(
    monkeypatch, overrides, expected
):
    # Exercise the real serve parser and default/clamping logic on a fixed platform.
    api = UsageContext.OPENAI_API_SERVER
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    monkeypatch.setattr(
        AsyncEngineArgs,
        "get_batch_defaults",
        staticmethod(lambda world_size: ({api: 2048}, {api: 256})),
    )

    def configure(self, *, usage_context, headless):
        assert usage_context == api and headless
        assert self.model == "local-model" and self.max_model_len == 16384
        self._set_default_max_num_seqs_and_batched_tokens_args(
            usage_context,
            SimpleNamespace(
                max_model_len=self.max_model_len, is_multimodal_model=False
            ),
            SimpleNamespace(use_batched_dp_moe=False),
        )
        return SimpleNamespace(scheduler_config=self)

    monkeypatch.setattr(AsyncEngineArgs, "create_engine_config", configure)
    arguments = [
        "local-model",
        "--max-model-len",
        "16384",
        "--enable-chunked-prefill",
        "--headless",
    ]
    assert serving_limits("hccl", arguments + overrides) == expected


def test_allocate_profile_kv_for_effective_sequence_limit():
    assert profile_blocks(512, 128, 4, None) == 64
    assert profile_blocks(513, 128, 256, None) == 1280
    assert profile_blocks(512, 128, 256, "2048") == 2048
    with pytest.raises(ValueError, match="need at least 1024 blocks"):
        profile_blocks(512, 128, 256, "64")
