# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

from examples.online_serving.hetero_pp.select_measured_ttft import (
    Measurement,
    measure_until_dominated,
    minimize,
    total_ns,
    validate_length,
)


class SelectionTests(unittest.TestCase):
    def test_different_lengths_verified_per_request_during_adaptive_acquisition(self):
        from examples.online_serving.hetero_pp.select_measured_ttft import confirm_files

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            sizes = [{"prompt": 8, "output": 2}, {"prompt": 6, "output": 1}]
            plan, evidence = directory / "plan.json", directory / "waves.json"
            plan.write_text(
                json.dumps(
                    dict(
                        requests=2,
                        limits={"concurrency": 2},
                        request_lengths=sizes,
                        ranking=[
                            {"partition": [1, 2], "mean_ttft_ms": 1},
                            {"partition": [2, 1], "mean_ttft_ms": 2},
                        ],
                    )
                )
            )
            data: dict = dict(
                concurrency=2,
                request_lengths=sizes,
                train_folds=["A"],
                holdout_fold="B",
                source_ids_by_fold={"A": ["a", "b"], "B": ["c", "d"]},
                runs=[],
            )

            def run():
                evidence.write_text(json.dumps(data))
                return confirm_files(
                    plan, evidence, 1, adaptive=True, next_measurement=True
                )

            asked = run()
            self.assertEqual(
                (asked["next_partition"], asked["next_fold"]), ([1, 2], "A")
            )
            files: dict[str, dict[str, str]] = {}
            data["runs"].append(dict(partition=[1, 2], waves=files))
            for fold in ("A", "B"):
                rows = [
                    dict(
                        i=i,
                        source=data["source_ids_by_fold"][fold][i],
                        a=0,
                        f=1,
                        d=2,
                        input_tokens=s["prompt"],
                        tokens=[42] * s["output"],
                    )
                    for i, s in enumerate(sizes)
                ]
                raw = directory / fold
                raw.write_text(json.dumps(rows[::-1]))
                files[fold] = dict(
                    path=fold, sha256=hashlib.sha256(raw.read_bytes()).hexdigest()
                )
                decision = run()
                if fold == "A":
                    self.assertEqual(
                        (decision["next_partition"], decision["next_fold"]),
                        ([1, 2], "B"),
                    )
                    self.assertEqual(decision["role"], "holdout")
            self.assertEqual(decision["selected_partition"], [1, 2])
            self.assertEqual(decision["holdout_mean_ms"], 1)
            rows[0]["input_tokens"] = 7
            raw.write_text(json.dumps(rows))
            files["B"]["sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "prompt"):
                run()
            rows[0]["input_tokens"] = 8
            rows[0]["tokens"], rows[1]["tokens"] = rows[1]["tokens"], rows[0]["tokens"]
            raw.write_text(json.dumps(rows))
            files["B"]["sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "length"):
                run()

    def test_adaptive_confirmation_never_uses_holdout_to_choose(self):
        from examples.online_serving.hetero_pp.select_measured_ttft import (
            confirm_adaptive,
        )

        cuts = [(1, 2, 2, 3), (2, 2, 2, 2), (3, 2, 2, 1)]
        prior = {cut: i + 1 for i, cut in enumerate(cuts)}
        for budget in (1, 2, 3):
            calls: list[tuple[tuple[int, ...], str]] = []

            def fetch(p, fold, calls=calls):
                calls.append((p, fold))
                return (4 - cuts.index(p)) * 1_000_000

            r = confirm_adaptive(prior, budget, ["A", "B"], "C", 1, fetch)
            selected = tuple(r["selected_partition"])
            self.assertEqual(len(calls), 2 * budget + 1)
            self.assertEqual(calls[-1], (selected, "C"))
            self.assertNotIn("C", [fold for _, fold in calls[:-1]])
            self.assertIn(selected, [p for p, _ in calls[:-1]])
            self.assertEqual(r["holdout_mean_ms"], 4 - cuts.index(selected))
            if budget == len(cuts):
                self.assertEqual(selected, cuts[-1])
        for invalid in (["A", "A"], [], ["A", "C"]):
            with self.assertRaises(ValueError):
                confirm_adaptive(prior, 2, invalid, "C", 1, fetch)

    def test_confirm_files_accepts_composite_input_ids_and_checks_integrity(self):
        from examples.online_serving.hetero_pp.select_measured_ttft import confirm_files

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cut = [1, 3, 1, 2]
            plan = root / "plan.json"
            manifest = root / "observed.json"
            plan.write_text(
                json.dumps(
                    dict(
                        requests=2,
                        limits={"concurrency": 2},
                        output_tokens=1,
                        input_tokens=64,
                        ranking=[{"partition": cut}],
                    )
                )
            )
            ids = {"A": [[2, 0], [2, 1]], "B": [[10, 0], [10, 1]]}
            files = {}
            for fold, cohort in ids.items():
                path = root / (fold + ".json")
                path.write_text(
                    json.dumps(
                        [
                            dict(i=i, source=key, a=0, f=1, d=2, tokens=[99])
                            for i, key in enumerate(cohort)
                        ]
                    )
                )
                files[fold] = dict(
                    path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                )
            metadata = dict(
                concurrency=2,
                output_tokens=1,
                input_tokens=64,
                source_ids_by_fold=ids,
                train_folds=["A"],
                holdout_fold="B",
                runs=[dict(partition=cut, waves=files)],
            )
            manifest.write_text(json.dumps(metadata))
            report = confirm_files(plan, manifest, 1)
            self.assertEqual(report["holdout_mean_ms"], 1)
            (root / "B.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "SHA"):
                confirm_files(plan, manifest, 1)

    def test_four_stage_confirmation_uses_training_folds_then_independent_test(self):
        from examples.online_serving.hetero_pp import select_measured_ttft as selector

        cuts = [(2, 2, 2, 2), (1, 3, 2, 2), (1, 2, 3, 2)]
        data = dict(zip(cuts, [(100, 120, 90), (80, 70, 85), (50, 50, 75)]))
        calls = []

        def wave(cut, fold):
            calls.append((cut, fold))
            return data[cut]["ABC".index(fold)] * 1_000_000

        result = selector.confirm_ranked(cuts, 2, ["A", "B"], "C", 1, wave)
        self.assertEqual(result["selected_partition"], list(cuts[1]))
        self.assertEqual(result["holdout_mean_ms"], 85)
        self.assertEqual(calls[-1], (cuts[1], "C"))
        self.assertFalse(any(cut == cuts[2] for cut, _ in calls))
        with self.assertRaises(ValueError):
            selector.confirm_ranked(cuts, 2, ["A", "B"], "B", 1, wave)

    def test_request_counts_and_peak_concurrency_are_separate(self):
        rows = [
            dict(i=i, a=i // 2 * 3, f=i // 2 * 3 + 1, d=i // 2 * 3 + 2, tokens=[99])
            for i in range(6)
        ]
        self.assertEqual(total_ns(rows, 1, 6, concurrency=2), 6_000_000)
        with self.assertRaises(ValueError):
            total_ns(rows, 1, 6, concurrency=3)

    def test_against_exhaustive_with_ties_and_zeros(self):
        rng = random.Random(559)
        for scenario in range(500):
            candidates = list(range(1, 32))
            order = candidates[:]
            rng.shuffle(order)
            values = {
                c: {"A": rng.randrange(10), "B": rng.randrange(11)} for c in candidates
            }

            def measure(c, inc, values=values):
                tags = ("B", "A") if c % 2 else ("A", "B")
                return measure_until_dominated(tags, values[c].__getitem__, inc)

            opt = minimize(order, candidates, ("A", "B"), measure, 1)
            self.assertEqual(
                (opt["sum_ns"], opt["cut"]),
                min((sum(v.values()), c) for c, v in values.items()),
            )

    def test_missing_evidence_and_domains(self):
        with self.assertRaises(ValueError):
            minimize([1, 2], [1, 2, 3], ("A", "B"), lambda *args: None)
        for record in (Measurement(1, ("A",)), Measurement(-1, ("A", "B"))):
            with self.assertRaises(ValueError):
                minimize([1], [1], ("A", "B"), lambda *args, record=record: record)

    def test_dependent_wave_and_strict_cutoff(self):
        scores = {1: {"A": 0, "B": 7}, 2: {"A": 7, "B": 0}, 3: {"A": 8, "B": 0}}
        calls = []

        def measure(c, inc):
            def fetch(tag):
                calls.append((c, tag))
                return scores[c][tag]

            return measure_until_dominated(("A", "B"), fetch, inc)

        sol = minimize([2, 1, 3], set(scores), ("A", "B"), measure, 1)
        self.assertEqual(sol["cut"], 1)
        self.assertNotIn((3, "B"), calls)
        self.assertIn((2, "B"), calls)

    def test_measurement_and_context(self):
        row = {
            "i": 0,
            "tokens": [99],
            "a": 1000.000001,
            "f": 1000.000003,
            "d": 1000.000005,
        }
        self.assertEqual(total_ns([row], 1, 1), 2)
        for bad in ([], [row, row], [dict(row, tokens=[])]):
            with self.assertRaises(ValueError):
                total_ns(bad, 1, 1)
        for length in (0, 4033):
            with self.assertRaises(ValueError):
                validate_length(length)
        validate_length(4032)


if __name__ == "__main__":
    unittest.main()
