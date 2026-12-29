# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace as NS

import pytest

from examples.online_serving.hetero_pp.profile_ttft import metrics, plan
from examples.online_serving.hetero_pp.replan_ttft import main as replan
from tests.distributed.test_pp_profile import (
    FixtureEngine,
    engine_args,
    memory_profile,
    topology,
)
from vllm.distributed.pp_batch_shape import scheduled_batch_id
from vllm.distributed.pp_profile import build_profile_workload, profile_pp_partition
from vllm.distributed.pp_profile_clock import ProfileClock


def test_calibration_covers_neighboring_wide_batches_and_separates_warmup():
    work = build_profile_workload(
        num_prompts=4,
        num_iters=16,
        num_iters_warmup=8,
        input_len=64,
        output_len=1,
        calibration_width=16,
        staggered=True,
        ttft_calibration=True,
    )
    measured = work.iteration_prompts
    assert {13, 14, 16} <= {len(g) for g in measured}

    def ids(groups):
        return {tuple(p["prompt_token_ids"]) for g in groups for p in g}

    assert len(ids(measured)) == 64 and len(ids(work.warmup_batches())) == 32
    assert not ids(measured) & ids(work.warmup_batches())
    assert {len(p) for p in ids(measured)} == {16, 32, 48, 64}


@pytest.mark.parametrize("output_tokens", [1, 3, 4])
def test_live_capture_to_tail_plan_and_offline_replan(tmp_path, output_tokens):
    natural = output_tokens == 4
    engine = FixtureEngine()
    llm = engine.llm_engine
    llm.vllm_config.scheduler_config.policy = "fcfs"
    llm.vllm_config.scheduler_config.long_prefill_token_threshold = 0
    active = {}
    sched = NS(
        add_request=lambda r: active.update({r.request_id: r}),
        update_from_output=lambda s, m: None,
    )

    def schedule():
        new = [r for r in active.values() if not r.num_computed_tokens]
        cached = [r for r in active.values() if r.num_computed_tokens]
        return NS(
            scheduled_new_reqs=[
                NS(req_id=r.request_id, num_computed_tokens=0) for r in new
            ],
            scheduled_cached_reqs=NS(
                req_ids=[r.request_id for r in cached],
                num_computed_tokens=[r.num_computed_tokens for r in cached],
            ),
            num_scheduled_tokens={
                r.request_id: len(r.prompt) if r in new else 1 for r in active.values()
            },
        )

    sched.schedule = schedule
    clock = None

    def utility(method, *args):
        nonlocal clock
        if method == "pp_calibration_clock":
            if args == (True,):
                clock = ProfileClock(sched)
            else:
                assert clock is not None
                return clock.finish()
        else:
            assert method in ("pause_scheduler", "resume_scheduler")

    llm.engine_core.call_utility = utility

    def add(key, prompt, params):
        r = NS(
            request_id=key + "-internal",
            external=key,
            prompt=prompt["prompt_token_ids"],
            num_computed_tokens=0,
            output=[],
        )
        sched.add_request(r)
        return r.request_id

    llm.add_request = add
    llm.has_unfinished_requests = lambda: bool(active)

    def step():
        s = sched.schedule()
        engine.generate([], sampling_params=None)
        shape = []
        result = []
        for k, q in s.num_scheduled_tokens.items():
            r = active[k]
            shape.append(
                dict(
                    query_tokens=q,
                    context_tokens=r.num_computed_tokens,
                    prompt_tokens=q if not r.num_computed_tokens else 0,
                )
            )
        for rows in engine.rows:
            rows[-1].update(
                batch_id=scheduled_batch_id(s),
                batch_shape=shape,
                num_reqs=len(shape),
                num_tokens=sum(s.num_scheduled_tokens.values()),
            )
        if output_tokens > 1:
            # New last-stage receipts; retain the one-token legacy fixture.
            engine.rows[-1][-1].update(
                logits_rows=len(shape),
                sampler_rows=len(shape),
                logits_compute_ms=0.1 * len(shape),
                sampler_compute_ms=0.05 * len(shape),
            )
        for k, q in s.num_scheduled_tokens.items():
            r = active[k]
            r.num_computed_tokens += q
            r.output.append(7)
            target = 1 + (r.prompt[0] % output_tokens) if natural else output_tokens
            done = len(r.output) == target
            result.append(
                NS(
                    request_id=r.external,
                    finished=done,
                    outputs=[
                        NS(
                            token_ids=r.output[:],
                            finish_reason=("stop" if natural else "length")
                            if done
                            else None,
                        )
                    ],
                )
            )
            if done:
                del active[k]
        sched.update_from_output(s, None)
        return result

    llm.step = step
    trace = tmp_path / "trace"
    work = None
    if natural:
        from vllm.distributed.pp_profile import chat_workload

        train = tmp_path / "train.jsonl"
        train.write_text(
            "".join(json.dumps({"question": str(i)}) + "\n" for i in range(132))
        )
        tokenizer = NS(
            apply_chat_template=lambda rows, **kw: [int(rows[0]["content"]), 3]
        )
        work = chat_workload(
            train, tokenizer, context=64, budget=32, slots=2, width=2, cap=4, ttft=True
        )
    profile_pp_partition(
        dump_dir=trace,
        workload=work,
        hetero_plan=topology(),
        engine_args=engine_args(),
        llm_factory=lambda: engine,
        memory_profile=memory_profile(),
        collect_only=True,
        num_prompts=4,
        num_iters=16,
        num_iters_warmup=8,
        input_len=16,
        output_len=output_tokens,
        calibration_width=2,
        staggered=True,
        ttft_calibration=True,
    )
    out = trace / "ttft_plan.json"
    report = plan(trace, out, 2, 18, "p90")
    if output_tokens > 1:
        assert report["strategy"] == "batch_shape_ridge_terminal_closed_loop_v3"
        tail = report["fit"]["prefill"]["stages"][-1]["terminal_cost"]
        assert tail["ms_per_row"] == pytest.approx(0.15)
    else:
        assert report["strategy"] == "batch_shape_ridge_closed_loop_v2"
    assert report["replay_backend"] in ("cpp", "python")
    assert (
        report["evaluated_count"] == report["feasible_count"]
        and report["evaluated_count"] > 1
    )
    assert report["optimum"]["p90_ttft_ms"] == min(
        r["p90"] for r in report["ranking_ms"]
    )
    assert metrics(report["optimum"]["request_ttft_ms"])["p90"] == pytest.approx(
        report["optimum"]["p90_ttft_ms"], abs=1e-6
    )
    assert len(report["optimum"]["request_ttft_ms"]) == 18
    assert report["measured_optimal"] is False
    if natural:
        assert report["output_tokens"] is None
        assert report["target_output_lengths"] == [1 + i % 4 for i in range(18)]
        assert work is not None
        assert report["dataset_sha256"] == work.dataset_sha256
        assert report["output_cap"] == 4
    assert all(
        r["samples_with_same_shape"] > 0
        and r["stage_error_predicted_minus_measured_ms"]
        == [
            pred - real
            for pred, real in zip(
                r["predicted_stage_ms"], r["measured_stage_ms"], strict=True
            )
        ]
        for r in report["calibration_batch_errors"]
    )
    assert all(b["samples_with_same_shape"] >= 0 for b in report["optimum"]["batches"])
    assert report["fit"].keys() == (
        {"prefill"} if output_tokens == 1 else {"prefill", "mixed", "decode"}
    )
    replan([str(trace), str(tmp_path), "2:22", "--ttft-metric", "p99"])
    replay = json.loads((tmp_path / "ttft_c2_n22_p99.json").read_text())
    assert replay["optimum"]["p99_ttft_ms"] == min(
        r["p99"] for r in replay["ranking_ms"]
    )
    lengths = tmp_path / "lengths.json"
    lengths.write_text(json.dumps([{"prompt": 5, "output": output_tokens}] * 7))
    replan(
        [
            str(trace),
            str(tmp_path),
            "3:7",
            "--ttft-metric",
            "mean",
            "--request-lengths",
            str(lengths),
        ]
    )
    (custom,) = tmp_path.glob("ttft_c3_n7_mean_lengths_*.json")
    assert json.loads(custom.read_text())["target_prompt_lengths"] == [5] * 7
    clockfile = trace / "ttft_calibration_clients.json"
    clockfile.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        plan(trace, out, 2, 18, "p90")
