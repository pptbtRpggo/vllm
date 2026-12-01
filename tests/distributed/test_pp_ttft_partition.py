# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import json

import pytest

from vllm.distributed.pp_ttft_partition import Batch, StageCost, replay, solve


def batch(n, *durations):
    return Batch(
        n,
        n * 64,
        tuple(StageCost(0, d) for d in durations),
        (0.0,) * (len(durations) - 1),
    )


def test_two_batches_overlap_and_refill():
    batches = [batch(30, 6, 4), batch(18, 4, 2), batch(30, 6, 4)]
    result = replay(batches, [1, 1], concurrency=48, inflight=2)
    assert [row["finish_ms"] for row in result["batches"]] == [10, 12, 20]
    assert result["batches"][2]["ready_ms"] == 10
    assert result["mean_ttft_ms"] == pytest.approx((30 * 10 + 18 * 12 + 30 * 10) / 78)


def test_batch_waits_for_last_arrival_and_counts_individual_ttfts():
    result = replay([batch(3, 2), batch(2, 3), batch(1, 1)], [1], 4, 1)
    assert result["batches"][1]["ready_ms"] == 2
    assert result["request_ttft_ms"] == [2, 2, 2, 5, 3, 4]
    assert result["mean_ttft_ms"] == result["tail_identity_ms"]


def test_link_is_serialized_between_batches():
    b = Batch(1, 64, (StageCost(0, 1), StageCost(0, 1)), (5,))
    assert [r["finish_ms"] for r in replay([b, b], [1, 1], 2, 2)["batches"]] == [7, 12]


def test_optimizer_matches_exhaustive_search_with_position_dependent_memory():
    batches = [batch(2, 1, 3, 2), batch(1, 5, 1, 2)] * 3

    def fits(rank, start, end):
        return rank != 1 or sum([1, 4, 2, 1, 1, 3, 2][start:end]) <= 5

    parts, value = solve(batches, 7, 3, 3, fits)
    scores = {}
    for a, b in itertools.combinations(range(1, 7), 2):
        if fits(1, a, b):
            p = (a, b - a, 7 - b)
            scores[p] = replay(batches, p, 3, 3)["mean_ttft_ms"]
    assert scores[tuple(parts)] == pytest.approx(min(scores.values()))
    assert value == pytest.approx(min(scores.values()))


def test_hand_calculated_partition():
    batches = [batch(1, 2, 3, 4)] * 7
    parts, mean = solve(batches, 6, 7, 3)
    assert parts == [3, 2, 1]
    assert mean == pytest.approx(34)


def test_impossible_closed_loop_batch_rejected():
    with pytest.raises(ValueError, match="concurrency"):
        replay([batch(5, 1)], [1], 4, 1)


def test_fixed_batch_pattern_clips_only_last_batch():
    from vllm.distributed.pp_ttft_partition import batch_schedule

    assert batch_schedule("30x64,18x64", 150) == [
        (30, 64),
        (18, 64),
        (30, 64),
        (18, 64),
        (30, 64),
        (18, 64),
        (6, 64),
    ]


def test_fit_uses_only_matching_nonwarmup_prefill():
    from tests.distributed.test_pp_layer_cost import layer_trace
    from vllm.distributed.pp_ttft_partition import calibrate

    records = layer_trace()
    for rows in records.values():
        rows[0]["is_warmup"] = False
        rows[0]["batch_id"] = "same-batch"
        warm = dict(rows[0], is_warmup=True, compute_wall_ms=99999)
        rows.append(warm)
    model, counts = calibrate(records, (1, 32))
    assert counts == [1, 1]
    # Last stage includes head (12 ms), norm (3 ms), and overhead (0.5 ms).
    assert model.stages == (StageCost(6.5, 3), StageCost(15.5, 6))
    assert model.links_ms == (3,)
    with pytest.raises(ValueError, match="no matched"):
        calibrate(records, (2, 32))


def test_server_admission_limit_delays_batch_but_not_client_arrival():
    jobs = [batch(1, 2, 3), batch(1, 2, 3)]
    # Two clients arrive at zero. Only one request may occupy the server.
    result = replay(jobs, [1, 1], 2, 2, max_active_requests=1)
    assert result["batches"][1]["ready_ms"] == 0
    assert result["batches"][1]["start_ms"] == 5
    assert result["request_ttft_ms"] == [5, 10]
    assert solve(jobs, 2, 2, 2, max_active_requests=1)[1] == pytest.approx(7.5)


def test_automatic_schedule_uses_observed_shapes_and_covers_tail_exactly():
    from vllm.distributed.pp_ttft_partition import observed_schedule

    def row(n, *, warmup=False):
        shape = dict(query_tokens=64, context_tokens=0, prompt_tokens=64)
        return dict(
            num_reqs=n,
            num_tokens=64 * n,
            num_ctx_tokens=64 * n,
            is_warmup=warmup,
            batch_shape=[shape] * n,
        )

    records = {0: [row(2), row(3), row(4, warmup=True), row(5)]}
    limits = dict(max_num_seqs=4, max_model_len=64, max_num_batched_tokens=256)
    assert observed_schedule(records, 7, 4, limits) == [(3, 64), (2, 64), (2, 64)]
    assert observed_schedule(records, 4, 2, limits) == [(2, 64)] * 2
    with pytest.raises(ValueError, match="cannot cover"):
        observed_schedule(records, 1, 4, limits)


def test_calibration_preserves_requests_and_measures_tail_singleton():
    from vllm.distributed.pp_profile import build_profile_workload

    kwargs = dict(
        num_prompts=4, input_len=64, output_len=1, num_iters=16, num_iters_warmup=8
    )
    old = build_profile_workload(**kwargs)
    new = build_profile_workload(**kwargs, calibration_width=12)
    for original, groups in (
        (old.warmup_batches(), new.warmup_batches()),
        (old.iteration_prompts, new.iteration_prompts),
    ):
        assert list(itertools.chain(*groups)) == list(itertools.chain(*original))
        assert max(map(len, groups)) == 12
        assert len(groups[-1]) == 1


def test_bound_collector_trace_to_auto_ttft_recommendation(tmp_path):
    from tests.distributed.test_pp_profile import (
        FixtureEngine,
        engine_args,
        memory_profile,
        topology,
    )
    from vllm.distributed.pp_profile import profile_pp_partition
    from vllm.distributed.pp_ttft_partition import main

    class Engine(FixtureEngine):
        def generate(self, prompts, **kwargs):
            super().generate(prompts, **kwargs)
            shape = [
                dict(query_tokens=64, context_tokens=0, prompt_tokens=64)
                for _ in prompts
            ]
            for rows in self.rows:
                rows[-1].update(
                    batch_shape=shape,
                    num_tokens=len(shape) * 64,
                    num_reqs=len(shape),
                    num_ctx_requests=len(shape),
                    num_ctx_tokens=len(shape) * 64,
                )

    engine = Engine()
    engine.llm_engine.vllm_config.scheduler_config.max_num_batched_tokens = 128
    memory = memory_profile()
    memory.serving_config["max_num_batched_tokens"] = 128
    trace = tmp_path / "trace"
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(topology()))
    profile_pp_partition(
        dump_dir=trace,
        hetero_plan=plan,
        engine_args=engine_args(),
        llm_factory=lambda: engine,
        memory_profile=memory,
        collect_only=True,
        num_prompts=4,
        input_len=64,
        output_len=1,
        calibration_width=2,
    )
    out = trace / "ttft_plan.json"
    main(
        [
            str(trace),
            "--hetero-plan",
            str(plan),
            "--requests",
            "150",
            "--concurrency",
            "48",
            "--batch-pattern",
            "auto",
            "--output",
            str(out),
        ]
    )
    result = json.loads(out.read_text())
    assert sum(result["optimum"]["partition"]) == 8
    assert len(result["optimum"]["request_ttft_ms"]) == 150
    assert result["calibration"][0]["requests"] == 2
    assert result["optimum"]["mean_ttft_ms"] <= result["comparisons"][0]["mean_ttft_ms"]

    from examples.online_serving.hetero_pp.replan_ttft import main as replan

    reports = tmp_path / "offline"
    replan([str(trace), str(reports), "12:150", "96:300", "48:600"])
    for c, n in [(12, 150), (96, 300), (48, 600)]:
        report = json.loads((reports / f"ttft_c{c}_n{n}.json").read_text())
        assert (report["concurrency"], report["requests"]) == (c, n)
        assert len(report["optimum"]["request_ttft_ms"]) == n
        assert report["max_active_requests"] == result["max_active_requests"]
        assert report["assumptions"]["live_validation"] is False
    assert not list(trace.glob("ttft_c*.json"))
    memory_path = trace / "pp_memory_profile.json"
    memory_path.write_bytes(memory_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA256"):
        replan([str(trace), str(reports), "24:300"])
    assert not (reports / "ttft_c24_n300.json").exists()
