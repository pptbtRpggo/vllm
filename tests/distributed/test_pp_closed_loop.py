# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest

from vllm.distributed.pp_closed_loop import (
    Durations,
    HostTiming,
    Limits,
    PipelineFillTiming,
    PipelineFillWindow,
    RequestSize,
    simulate,
)


class TestPipelineFill(unittest.TestCase):
    @staticmethod
    def cost(layers, shape):
        return Durations((10,) * len(layers), (1,) * (len(layers) - 1))

    def test_fit_ignores_end_of_burst_and_resists_one_stall(self):
        fit = PipelineFillTiming.fit(
            [
                PipelineFillWindow(1, 2, 1, 10),
                PipelineFillWindow(2, 4, 1, 30),
                PipelineFillWindow(3, 6, 1, 50),
                PipelineFillWindow(4, 8, 1, 70),
                PipelineFillWindow(5, 110, 1, 90),
                PipelineFillWindow(6, 12, 2, 10, burst_ended=True),
            ]
        )
        self.assertEqual(fit, PipelineFillTiming(1, 2, 2, 0.1))

    def test_inbox_drains_at_predicted_dispatch(self):
        result = simulate(
            (1, 1, 1, 1),
            [RequestSize(1, 1)] * 10,
            Limits(10, 64, 10, 4),
            HostTiming(),
            self.cost,
            fill_timing=PipelineFillTiming(1, 2, 1),
            explain_batches=True,
        )
        self.assertEqual(result.widths, [1, 2, 3, 4])
        self.assertEqual([b["dispatch_ms"] for b in result.batches], [0, 2, 5, 9])

    def test_new_prompts_compete_with_partial_prefill_for_budget(self):
        result = simulate(
            (1, 1, 1),
            [RequestSize(n, 1) for n in (4, 2, 3, 1)],
            Limits(4, 3, 4, 3, 2),
            HostTiming(),
            self.cost,
            fill_timing=PipelineFillTiming(1, 2, 0, 0.5),
            explain_batches=True,
        )
        self.assertEqual(result.batches[0]["dispatch_ms"], 2)
        self.assertEqual(result.batches[1]["request_indices"], [0, 1])
        self.assertEqual(result.batches[1]["query_tokens"], [2, 1])
        self.assertTrue(all(sum(b["query_tokens"]) <= 3 for b in result.batches))

    def test_refill_uses_normal_clock_even_for_a_long_prompt(self):
        result = simulate(
            (1, 1),
            [RequestSize(1, 1), RequestSize(1, 1), RequestSize(20, 1)],
            Limits(2, 64, 2, 2),
            HostTiming(ingress_ms=1, dispatch_ms=0.5),
            self.cost,
            fill_timing=PipelineFillTiming(1, 4, 1, 1),
            explain_batches=True,
        )
        self.assertEqual(result.batches[2]["dispatch_ms"], result.done_ms[0] + 1)

    def test_reject_invalid_windows_or_observed_clock(self):
        with self.assertRaises(ValueError):
            PipelineFillTiming.fit([PipelineFillWindow(1, 1, 1, 10, True)])
        with self.assertRaises(ValueError):
            PipelineFillTiming.fit([PipelineFillWindow(1, 0, 2, 10)])
        with self.assertRaises(ValueError):
            PipelineFillTiming(1, float("nan"), 0)
        overrides: list[dict] = [
            {"dispatch_ticks": [0.0]},
            {"observed_arrivals": [(0.0, 0.0)]},
        ]
        for override in overrides:
            with self.assertRaisesRegex(ValueError, "default event clock"):
                simulate(
                    (1,),
                    [RequestSize(1, 1)],
                    Limits(1, 1, 1, 1),
                    HostTiming(),
                    self.cost,
                    fill_timing=PipelineFillTiming(1, 1, 0),
                    **override,
                )


class TestReplay(unittest.TestCase):
    def test_request_lengths_preserve_order_without_silent_padding(self):
        from examples.online_serving.hetero_pp.replan_ttft import parse_workload

        rows = [{"prompt": 5, "output": 1}, {"prompt": 3, "output": 6}]
        self.assertEqual(
            parse_workload(rows, 2), [RequestSize(5, 1), RequestSize(3, 6)]
        )
        for invalid in (
            [],
            rows[:1],
            list(reversed(rows)) + rows,
            [{"prompt": 0, "output": 1}] * 2,
            [{"prompt": 5, "output": True}] * 2,
            [{"prompt": 5, "output": 1, "unknown": 1}] * 2,
        ):
            with self.assertRaises(ValueError):
                parse_workload(invalid, 2)

    def test_timing_model_accepts_its_serialized_null_admission(self):
        from dataclasses import asdict

        from vllm.distributed.pp_closed_loop_plan import (
            TimingScenario,
            parse_timing_scenarios,
        )

        model = TimingScenario(1.0, HostTiming(emit_ms=2))
        self.assertEqual(
            parse_timing_scenarios({"scenarios": [asdict(model)]}), (model,)
        )
        invalid_configs: tuple[dict, ...] = (
            {"emit_ms": -1},
            {"scenarios": {}},
            {"scenarios": [None]},
            {"scenarios": [{"host": {}, "weight": float("inf")}]},
        )
        for bad in invalid_configs:
            with self.assertRaises(ValueError):
                parse_timing_scenarios(bad)

    def test_timing_scenarios_normalize_weights_and_preserve_legacy_json(self):
        from vllm.distributed.pp_closed_loop_plan import parse_timing_scenarios

        self.assertEqual(
            parse_timing_scenarios({"retire_ms": 2}), HostTiming(retire_ms=2)
        )
        models = parse_timing_scenarios(
            {
                "scenarios": [
                    {"weight": 1, "host": {"retire_ms": 1}},
                    {
                        "weight": 3,
                        "host": {"retire_ms": 5},
                        "admission": {
                            "initial_ms": 3,
                            "initial_per_position_ms": 0,
                            "refill_ms": 2,
                            "refill_per_other_completion_ms": 0,
                            "refill_per_position_ms": 1,
                        },
                    },
                ]
            }
        )
        self.assertEqual([m.weight for m in models], [0.25, 0.75])
        self.assertEqual(models[1].admission.initial_ms, 3)
        for invalid in (
            [],
            [{"weight": 0, "host": {}}],
            [{"weight": 1, "host": {"emit_ms": -1}}],
        ):
            with self.assertRaises(ValueError):
                parse_timing_scenarios({"scenarios": invalid})

    def test_online_refill_uses_only_requests_finishing_in_each_batch(self):
        from vllm.distributed.pp_closed_loop import AdmissionTiming

        def replay(work, model=None, pattern=None):
            return simulate(
                (1, 2),
                work,
                Limits(3, 12, 3, 2),
                HostTiming(),
                lambda layers, shape: Durations((2, 3), (1,)),
                admission=model,
                ingress_pattern=pattern,
                explain_batches=True,
            )

        from vllm.distributed.pp_closed_loop import IngressPattern

        work = [RequestSize(1, n) for n in (2, 1, 1, 1, 1, 1)]
        # Two of the first three finish immediately, at t=6. The first request
        # finishes at t=12. The slower second refill reaches the engine after it.
        model = AdmissionTiming(0, 0, 1, 2, 5)
        result = replay(work, model)
        prescribed = replay(work, pattern=IngressPattern((0, 0, 0), (0, 0, 0, 3, 8, 1)))
        self.assertEqual(result.first_ms, prescribed.first_ms)
        self.assertEqual(result.batches, prescribed.batches)
        self.assertEqual(result.sent_ms, [0, 0, 0, 6, 6, 12])
        with self.assertRaises(ValueError):
            replay(work, model, IngressPattern((0, 0, 0), (0,) * 6))
        with self.assertRaises(ValueError):
            replay(work, AdmissionTiming(0, 0, 0, -1, 0))

    def test_prefill_mixed_and_decode_result_delays_control_successor_eligibility(self):
        timing = HostTiming(
            initial_gap_ms=1, prefill_result_ms=3, mixed_result_ms=5, decode_result_ms=7
        )
        run = simulate(
            (2,),
            [RequestSize(1, 3), RequestSize(1, 1)],
            Limits(2, 2, 2, 1),
            timing,
            lambda layers, shape: Durations((2,), ()),
            explain_batches=True,
        )
        self.assertEqual(run.first_ms, [5, 12])
        self.assertEqual(run.done_ms, [21, 12])
        self.assertEqual([b["prefill_tokens"] for b in run.batches], [[1], [0, 1], [0]])
        self.assertEqual([b["result_ready_ms"] for b in run.batches], [5, 12, 21])

    def test_result_delay_does_not_hold_the_last_stage(self):
        run = simulate(
            (1, 1),
            [RequestSize(1, 1)] * 2,
            Limits(2, 2, 2, 2),
            HostTiming(initial_gap_ms=1, prefill_result_ms=10),
            lambda layers, shape: Durations((2, 2), (0,)),
            explain_batches=True,
        )
        self.assertEqual(run.first_ms, [14, 16])
        self.assertEqual(run.batches[1]["stage_intervals_ms"][-1], (4, 6))

    def test_profile_histogram_counts_dispatched_batches_excluding_warmup(self):
        from vllm.distributed.pp_closed_loop_plan import measured_batch_widths

        def row(prompt_tokens, *, warm=False):
            shape = [
                dict(
                    query_tokens=n or 1, context_tokens=0 if n else 64, prompt_tokens=n
                )
                for n in prompt_tokens
            ]
            return dict(
                is_warmup=warm,
                num_tokens=sum(r["query_tokens"] for r in shape),
                num_reqs=len(shape),
                batch_shape=shape,
            )

        rows = [
            row([64] * 6, warm=True),
            row([64]),
            row([64]),
            row([64] * 4),
            row([64, 0]),
            row([0, 0]),
        ]
        self.assertEqual(
            measured_batch_widths(rows),
            {"prefill": {1: 2, 4: 1}, "mixed": {2: 1}, "decode": {2: 1}},
        )

    def test_closed_form_matches_event_clock_when_whole_cohort_runs_together(self):
        from vllm.distributed import pp_closed_loop_plan as planner

        def cost(layers, shape):
            return Durations(
                tuple((r + 1) * n * len(shape) + 1.5 for r, n in enumerate(layers)),
                tuple(len(shape) * 0.4 for _ in layers[1:]),
            )

        for length in (1, 8):
            work = [RequestSize(4, length)] * 11
            limits = Limits(3, 12, 3, 4)
            initial = (3, 3, 3, 3)
            contribution = planner.synchronized_cohort_cost(
                initial, work, limits, HostTiming(), cost
            )
            for c in (3, 4, 5, 9, 12):
                limits = Limits(c, 12, 3, 4)
                contribution = planner.synchronized_cohort_cost(
                    initial, work, limits, HostTiming(), cost
                )
                self.assertIsNotNone(contribution)
                for cut in (initial, (6, 2, 1, 3), (2, 1, 3, 6)):
                    analytical = sum(contribution(r, n) for r, n in enumerate(cut))
                    replay = simulate(cut, work, limits, HostTiming(), cost)
                    self.assertAlmostEqual(analytical, replay.mean_ttft_ms)
            for other, host in (
                (Limits(3, 11, 3, 4), HostTiming()),
                (limits, HostTiming(emit_gap_ms=0.2)),
            ):
                self.assertIsNone(
                    planner.synchronized_cohort_cost(initial, work, other, host, cost)
                )

    def test_calibration_ingress_pattern_refills_from_each_simulated_completion(self):
        from vllm.distributed import pp_closed_loop as model

        pattern = model.IngressPattern(initial_send_ms=(0, 1), ready_delay_ms=(5, 1, 3))
        for step, third_send in ((2, 4), (4, 6)):
            result = simulate(
                (1,),
                [RequestSize(1, 1)] * 3,
                Limits(2, 2, 2, 1),
                HostTiming(),
                lambda layers, shape, ms=step: Durations((ms,), ()),
                ingress_pattern=pattern,
                explain_batches=True,
            )
            self.assertEqual(result.sent_ms, [0, 1, third_send])
            self.assertEqual(result.batches[0]["request_indices"], [1])
            batch = next(b for b in result.batches if 2 in b["request_indices"])
            self.assertGreaterEqual(batch["dispatch_ms"], third_send + 3)
        with self.assertRaises(ValueError):
            simulate(
                (1,),
                [RequestSize(1, 1)] * 3,
                Limits(2, 2, 2, 1),
                HostTiming(),
                lambda layers, shape: Durations((1,), ()),
                ingress_pattern=pattern,
                observed_arrivals=[(0, 1)] * 3,
            )

    def test_core_drains_arrivals_before_scheduling_after_result(self):
        # The first result is visible at 5.0. The next scheduler decision is
        # available at 6.0, after two requests have entered the input queue.
        result = simulate(
            (1,),
            [RequestSize(1, 1)] * 3,
            Limits(3, 4, 4, 1),
            HostTiming(after_result_ms=1),
            lambda layers, shape: Durations((5,), ()),
            observed_arrivals=[(0, 0), (1, 4), (2, 5.8)],
            explain_batches=True,
        )
        self.assertEqual(result.widths, [1, 2])
        self.assertEqual(result.first_ms, [5, 11, 11])

    def test_early_admission_polls_only_while_waiting_with_a_free_slot(self):
        result = simulate(
            (1, 1),
            [RequestSize(1, 1)] * 3,
            Limits(3, 4, 4, 2),
            HostTiming(poll_ms=1),
            lambda layers, shape: Durations((3, 3), (0,)),
            observed_arrivals=[(0, 2), (0, 2.1), (0, 2.6)],
            explain_batches=True,
        )
        self.assertEqual(result.widths, [1, 2])
        self.assertEqual([b["dispatch_ms"] for b in result.batches], [2, 3])

    def test_closed_loop_work_bound_with_decode_delayed_refill(self):
        from vllm.distributed import pp_closed_loop_plan as planner

        bound = planner.mean_ttft_resource_floor
        # Single stage needs 10 ms per request, and only one token fits per step.
        # With C=2 and output=1, the last two first tokens arrive at 30 and 40.
        host = HostTiming()
        work = [RequestSize(1, 1)] * 4
        limits = Limits(2, 1, 2, 1)
        get_floor = lambda w, h: bound(w, limits, h, 10, 10)
        cost = lambda layers, shape: Durations((10,), ())
        self.assertEqual(simulate((1,), work, limits, host, cost).mean_ttft_ms, 17.5)
        self.assertAlmostEqual(get_floor(work, host), 17.5)
        for n in (1, 2, 4, 11):
            for output in (1, 2, 9):
                w = [RequestSize(1, output)] * n
                h = HostTiming(
                    initial_gap_ms=1,
                    ingress_ms=3,
                    retire_ms=0.7,
                    emit_ms=1.1,
                    client_done_ms=4,
                    refill_ms=2,
                )
                measured = simulate((1,), w, limits, h, cost).mean_ttft_ms
                self.assertLessEqual(get_floor(w, h), measured + 1e-9)

    def test_explained_batches_match_membership_and_stage_timeline(self):
        args = (
            (2, 2),
            [RequestSize(2, 2), RequestSize(3, 1)],
            Limits(2, 4, 2, 1),
            HostTiming(initial_gap_ms=1),
            lambda layers, shape: Durations((2, 3), (1,)),
        )
        plain = simulate(*args)
        traced = simulate(*args, explain_batches=True)
        self.assertEqual(plain.ttft_ms, traced.ttft_ms)
        self.assertIsNone(plain.batches)
        self.assertEqual(len(traced.batches), 2)
        second = traced.batches[1]
        self.assertEqual(second["request_indices"], [0, 1])
        self.assertEqual(second["query_tokens"], [1, 3])
        self.assertEqual(second["prefill_tokens"], [0, 3])
        self.assertEqual(second["context_tokens"], [2, 0])
        self.assertEqual(second["dispatch_ms"], 6)
        self.assertEqual(second["stage_intervals_ms"], [(6, 8), (9, 12)])
        self.assertEqual(second["handoff_intervals_ms"], [(8, 9)])
        self.assertEqual(traced.first_ms, [6, 12])

    def test_limits_use_effective_scheduled_token_budget_and_threshold(self):
        from vllm.distributed import pp_closed_loop_plan as planner

        fn = planner.serving_limits
        schedule = dict(
            policy="fcfs",
            scheduler_cls=None,
            long_prefill_token_threshold=3,
            max_num_batched_tokens=128,
            max_num_scheduled_tokens=32,
            max_num_seqs=16,
        )
        self.assertEqual(fn(schedule, 8, 2), Limits(8, 32, 16, 2, 3))
        self.assertEqual(
            fn(dict(schedule, max_num_scheduled_tokens=None), 8, 2).token_budget, 128
        )
        with self.assertRaises(ValueError):
            fn(dict(schedule, policy="priority"), 8, 2)

    def test_closed_loop_waits_for_final_response(self):
        def cost(layers, shape):
            return Durations((2, 3), (1,))

        result = simulate(
            (2, 2),
            [RequestSize(4, 3), RequestSize(4, 1)],
            Limits(1, 4, 1, 2),
            HostTiming(client_done_ms=2, refill_ms=1),
            cost,
        )
        self.assertEqual(result.first_ms, [6, 27])
        self.assertEqual(result.sent_ms, [0, 21])
        self.assertEqual(result.done_ms, [20, 29])
        self.assertEqual(result.ttft_ms, [6, 6])

    def test_chunking_and_slot_limit(self):
        shapes = []

        def cost(layers, shape):
            shapes.append(shape)
            return Durations((1,), ())

        result = simulate(
            (4,),
            [RequestSize(5, 2), RequestSize(3, 1)],
            Limits(2, 3, 1, 1),
            HostTiming(),
            cost,
        )
        self.assertEqual(
            shapes, [((3, 0, 3),), ((2, 3, 2),), ((1, 5, 0),), ((3, 0, 3),)]
        )
        self.assertEqual(result.first_ms, [2, 4])

    def test_two_stages_can_overlap_and_arrivals_change_shapes(self):
        def cost(layers, shape):
            return Durations((3, 5), (2,))

        workload = [RequestSize(2, 1)] * 4
        limits = Limits(4, 4, 4, 2)
        together = simulate((1, 1), workload, limits, HostTiming(), cost)
        self.assertEqual(together.widths, [2, 2])
        self.assertEqual(together.first_ms, [10, 10, 15, 15])
        spread = simulate((1, 1), workload, limits, HostTiming(initial_gap_ms=1), cost)
        self.assertEqual(spread.widths, [1, 1, 2])
        self.assertEqual(spread.first_ms, [10, 15, 20, 20])

    def test_one_long_prompt_can_pipeline_chunks_before_first_sample(self):
        def cost(layers, shape):
            return Durations((3, 5), (1,))

        workload = [RequestSize(8, 2)]
        result = simulate((2, 2), workload, Limits(1, 4, 1, 2), HostTiming(), cost)
        # Stage 0 handles the second chunk at 3--6; stage 1 handles it at 9--14.
        self.assertEqual(result.first_ms, [14])
        self.assertEqual(result.done_ms, [23])
        self.assertEqual(result.widths, [1, 1, 1])

    def test_long_prefill_threshold_is_per_request_per_step(self):
        seen = []

        def cost(layers, shape):
            seen.append(shape)
            return Durations((1,), ())

        limits = Limits(2, 8, 2, 1, long_prefill_token_threshold=2)
        result = simulate((2,), [RequestSize(5, 1)] * 2, limits, HostTiming(), cost)
        self.assertEqual(seen, [((2, 0, 2),) * 2, ((2, 2, 2),) * 2, ((1, 4, 1),) * 2])
        self.assertEqual(result.first_ms, [3, 3])

    def test_external_admit_and_dispatch_for_diagnostic_only(self):
        def cost(layers, shape):
            return Durations((1,), ())

        result = simulate(
            (1,),
            [RequestSize(1, 1)] * 3,
            Limits(3, 4, 4, 1),
            HostTiming(),
            cost,
            observed_arrivals=[(0, 1), (0, 1), (1, 4)],
            dispatch_ticks=[2, 5],
        )
        self.assertEqual(result.widths, [2, 1])
        self.assertEqual(result.ttft_ms, [3, 3, 5])

    def test_mixed_step_does_not_charge_own_decode_to_ttft(self):
        seen = []

        def cost(layers, shape):
            seen.append(shape)
            return Durations((5,), ())

        # A's first result at t=5 permits its first decode. B has arrived.
        res = simulate(
            (3,),
            [RequestSize(2, 2), RequestSize(2, 1)],
            Limits(2, 4, 2, 1),
            HostTiming(initial_gap_ms=1),
            cost,
        )
        self.assertEqual(seen, [((2, 0, 2),), ((1, 2, 0), (2, 0, 2))])
        self.assertEqual(res.first_ms, [5, 10])
        self.assertEqual(res.done_ms, [10, 10])
