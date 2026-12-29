# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from examples.online_serving.hetero_pp.race_ttft_client import (
    load_reference,
    measure,
    workload_key,
)


def test_closed_loop_http_reference_and_exact_exclusion(tmp_path):
    prompts = [{"source": i, "ids": [i, 7], "output": i % 3 + 1} for i in range(12)]
    delay = 0.001
    completed = []

    async def serve(request):
        spec = await request.json()
        assert spec["ignore_eos"] and spec["min_tokens"] == spec["max_tokens"]
        await asyncio.sleep(delay)
        reply = web.StreamResponse()
        await reply.prepare(request)
        length = spec["max_tokens"]
        for i in range(length):
            choice = {
                "token_ids": [i],
                "finish_reason": "length" if i + 1 == length else None,
            }
            event = {"id": "stable", "choices": [choice]}
            await reply.write(("data: " + json.dumps(event) + "\n\n").encode())
        usage = {"prompt_tokens": 2, "completion_tokens": length}
        await reply.write(
            (
                "data: "
                + json.dumps({"id": "stable", "choices": [], "usage": usage})
                + "\n\ndata: [DONE]\n\n"
            ).encode()
        )
        completed.append(spec["prompt"][0])
        return reply

    async def run():
        nonlocal delay
        app = web.Application()
        app.router.add_post("/v1/completions", serve)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            url = str(server.make_url("/v1/completions"))
            a, b = tmp_path / "a", tmp_path / "b"
            first = await measure(a, session, url, "m", prompts, 2)
            assert first["status"] == "complete" and len(completed) == 12
            reference = load_reference(a, "m", prompts, 2)
            assert reference["sum_ns"] == first["sum_ns"]
            delay = max(0.04, reference["sum_ns"] / 1e9)
            second = await measure(b, session, url, "m", prompts, 2, reference)
            assert second["status"] == "excluded_on_ttft"
            assert 2 <= second["sent_requests"] < 12
            assert len(completed) == 12 + second["sent_requests"]
            assert second["certificate"]["lower_bound_ns"] > reference["sum_ns"]
            shadow = await measure(
                tmp_path / "shadow",
                session,
                url,
                "m",
                prompts,
                2,
                reference,
                shadow=True,
            )
            assert (
                shadow["status"] == "complete" and shadow["completed_responses"] == 12
            )
            assert shadow["certificate"]["issued"] < 12
            assert (
                reference["sum_ns"]
                < shadow["certificate"]["lower_bound_ns"]
                <= shadow["sum_ns"]
            )
            with pytest.raises(ValueError, match="complete"):
                load_reference(b, "m", prompts, 2)
            with pytest.raises(ValueError, match="workload"):
                load_reference(a, "m", prompts, 1)
            (a / "requests.json").write_text("[]")
            with pytest.raises(ValueError, match="SHA"):
                load_reference(a, "m", prompts, 2)

    asyncio.run(run())


def test_reject_invalid_prompt_ids_and_duplicate_sources():
    bad = {"source": 0, "ids": [1], "output": 2}
    with pytest.raises(ValueError):
        workload_key("m", [bad, bad], 2)
    with pytest.raises(ValueError):
        workload_key("m", [dict(bad, ids=[-1])], 1)
