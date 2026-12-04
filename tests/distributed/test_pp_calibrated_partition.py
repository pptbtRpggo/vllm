# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vllm.distributed import pp_calibrated_partition as calibration
from vllm.distributed.pp_closed_loop import (
    Durations,
    HostTiming,
    Limits,
    RequestSize,
    simulate,
)


class TestCalibration(unittest.TestCase):
    mod = calibration

    def test_same_compute_scale_recovered_with_chunked_prefill_and_overlap(self):
        for pp in (2, 4, 8):
            layers = (2,) * pp
            sizes = [RequestSize(7, 1)] * 6
            limits = Limits(3, 4, 3, pp)
            host = HostTiming(initial_gap_ms=1)

            def cost(layout, shape):
                return Durations(
                    tuple(float(k) for k in layout), (0.5,) * (len(layout) - 1)
                )

            actual = simulate(
                layers,
                sizes,
                limits,
                host,
                self.mod.scaled_cost(cost, {"prefill": 2}),
                explain_batches=True,
            )
            wave: dict = {
                "batches": [
                    dict(
                        dispatch_ms=b["dispatch_ms"],
                        return_ms=b["result_ready_ms"],
                        scheduled=list(zip(b["request_indices"], b["query_tokens"])),
                    )
                    for b in actual.batches
                ],
                "client_send_ready_first_done_ms": [
                    [a, a, f, d]
                    for a, f, d in zip(actual.sent_ms, actual.first_ms, actual.done_ms)
                ],
            }
            samples = self.mod.wave_samples(wave, layers, sizes, limits, cost)
            self.assertEqual(self.mod.fit_scales(samples, host), {"prefill": 2})
            wave["batches"][0]["scheduled"][0] = (0, 8)
            with self.assertRaises(ValueError):
                self.mod.wave_samples(wave, layers, sizes, limits, cost)

    def test_new_workload_keeps_refills_relative_to_candidate(self):
        clocks = [[0, 1, 5, 10], [2, 4, 6, 10], [10, 13, 20, 20], [11, 15, 21, 21]]
        pattern = self.mod.ingress_from_wave(clocks, 2, 3, 7)
        self.assertEqual(pattern.initial_send_ms, (0, 2, 4))
        self.assertEqual(pattern.ready_delay_ms, (1, 2, 2, 3, 4, 3, 4))
        for ms in (2, 10):
            run = simulate(
                (1,),
                [RequestSize(1, 1)] * 7,
                Limits(3, 10, 3, 1),
                HostTiming(),
                lambda _, shape, ms=ms: Durations((ms,), ()),
                ingress_pattern=pattern,
            )
            self.assertEqual(run.sent_ms[3], run.done_ms[0])
            self.assertAlmostEqual(run.sent_ms[3], 1 + ms)

    def test_no_negative_impossible_clock_or_silent_reference_completion(self):
        for clocks in (
            [[0, 2, 1, 5]],
            [[0, 1, 2, math.nan]],
            [[3, 3, 4, 5], [2, 3, 4, 5]],
        ):
            with self.assertRaises(ValueError):
                self.mod.ingress_from_wave(clocks, 2, 1, 1)
        with self.assertRaisesRegex(ValueError, "refill"):
            self.mod.ingress_from_wave([[0, 1, 2, 2]], 1, 1, 3)

    def test_rejects_send_before_a_finished_response_and_decode_before_result(self):
        with self.assertRaisesRegex(ValueError, "concurrency"):
            calibration.ingress_from_wave([[0, 0, 1, 3], [2, 2, 3, 4]], 1, 1, 2)

        wave = {
            "client_send_ready_first_done_ms": [[0, 0, 4, 8]],
            "batches": [
                {"dispatch_ms": 0, "return_ms": 4, "scheduled": [[0, 2]]},
                {"dispatch_ms": 3, "return_ms": 8, "scheduled": [[0, 1]]},
            ],
        }
        with self.assertRaisesRegex(ValueError, "previous token"):
            calibration.wave_samples(
                wave,
                (1, 1),
                [RequestSize(2, 2)],
                Limits(1, 8, 4, 2),
                lambda layers, shape: Durations((1.0, 1.0), (0.0,)),
            )

    def test_calibration_respects_configured_maximum_inflight_batches(self):
        limits = Limits(3, 8, 4, 2)
        wave = {
            "client_send_ready_first_done_ms": [[0, 0, 5, 5]] * 3,
            "batches": [
                {"dispatch_ms": i, "return_ms": 5, "scheduled": [[i, 1]]}
                for i in range(3)
            ],
        }
        with self.assertRaisesRegex(ValueError, "in-flight"):
            calibration.wave_samples(
                wave,
                (1, 1),
                [RequestSize(1, 1)] * 3,
                limits,
                lambda layers, shape: Durations((1.0, 1.0), (0.0,)),
            )


class TestLauncher(unittest.TestCase):
    def test_reference_lengths_are_saved_for_measured_confirmation(self):
        from examples.online_serving.hetero_pp import replan_ttft

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "profile_manifest.json").write_text("{}")
            table = root / "table.json"
            table.write_text("{}")
            with (
                patch.object(replan_ttft, "check_inputs"),
                patch.object(calibration, "ServingCalibration") as planner,
            ):
                planner.return_value.sizes = [RequestSize(8, 1), RequestSize(16, 3)]
                planner.return_value.predict.return_value = {"partition": [1, 1]}
                replan_ttft.main(
                    [
                        tmp,
                        str(root / "out"),
                        "2:3",
                        "--closed-loop",
                        "--calibration-table",
                        str(table),
                    ]
                )
            report = json.loads(next((root / "out").glob("*.json")).read_text())
            self.assertEqual(
                report["request_lengths"],
                [
                    {"prompt": 8, "output": 1},
                    {"prompt": 16, "output": 3},
                    {"prompt": 8, "output": 1},
                ],
            )

    def test_docker_forwards_readonly_calibration_table(self):
        import subprocess
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "clock.json")
            path.write_text("{}")
            result = subprocess.run(
                [
                    "bash",
                    "examples/online_serving/hetero_pp/start_hetero_pp_docker.sh",
                    "--replan-ttft",
                    tmp,
                    "16:64",
                    "--closed-loop",
                    "--calibration-table",
                    str(path),
                    "--exact-model",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("/work/calibration_table.json", result.stdout)


if __name__ == "__main__":
    unittest.main()
