# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import itertools
import math
import unittest

from vllm.distributed.pp_partition_search import rank_partitions


class TestRank(unittest.TestCase):
    def test_certify_eight_stage_model_without_scoring_every_partition(self):
        # Each stage serves these batches alone. Its demand is independently
        # a lower bound; adding all eight demands would be unsound.
        seed = (3,) * 8
        target = (2, 3, 2, 3, 4, 3, 4, 3)

        def bottleneck(r, s, e):
            return (e - s) / target[r]

        seen = []

        def score(p):
            seen.append(p)
            return max(n / t for n, t in zip(p, target))

        result = rank_partitions(
            24,
            8,
            lambda *args: True,
            score,
            seed=seed,
            exact=True,
            segment_floor=lambda r, s, e: 0.0,
            bottleneck_floor=bottleneck,
        )
        self.assertEqual(result["partition"], target)
        self.assertEqual(result["model_optimality_gap_ms"], 0)
        self.assertTrue(result["model_optimality_certified"])
        self.assertFalse(result["exhaustive_model_search"])
        self.assertLess(len(seen), 50)

    def test_bottleneck_does_not_prune_partial_split_with_better_completion(self):
        scale = (0.4, 2.0, 0.8, 1.1)

        def fits(rank, start, end):
            return rank != 1 or end - start <= 3

        def latency(r, s, e):
            return (e - s) * scale[r]

        def resource(r, s, e):
            return (e - s) * scale[r] * 4

        def score(p):
            terms = [n * rate for n, rate in zip(p, scale)]
            return max(sum(terms), 4 * max(terms)) + (p[0] % 3)

        kwargs = dict(
            seed=(3, 2, 4, 3), segment_floor=latency, bottleneck_floor=resource
        )
        all_cuts = rank_partitions(
            12, 4, fits, score, budget=10000, seed=kwargs["seed"]
        )
        exact = rank_partitions(12, 4, fits, score, exact=True, **kwargs)
        self.assertEqual(
            exact["model_optimum_upper_ms"], all_cuts["model_optimum_upper_ms"]
        )
        for budget in (1, 6, 20):
            limited = rank_partitions(12, 4, fits, score, budget=budget, **kwargs)
            self.assertLessEqual(
                limited["model_optimum_lower_ms"], exact["model_optimum_upper_ms"]
            )
            self.assertGreaterEqual(
                limited["model_optimum_upper_ms"], exact["model_optimum_upper_ms"]
            )

    def test_default_finds_exact_model_minimum_for_ordinary_four_stage_case(self):
        target = (3, 5, 19, 5)
        result = rank_partitions(
            32,
            4,
            lambda *args: True,
            lambda p: float(p != target),
            seed=(8, 8, 8, 8),
        )
        self.assertEqual(result["partition"], target)
        self.assertEqual(result["model_optimality_gap_ms"], 0)
        self.assertTrue(result["exhaustive_model_search"])

    def test_exact_with_boundary_dependent_memory(self):
        def fits(r, s, e):
            return not (r == 1 and s <= 2 and e > 5)

        def score(p):
            return sum((a - b) ** 2 for a, b in zip(p, (2, 4, 3, 1)))

        result = rank_partitions(10, 4, fits, score, seed=(3, 3, 3, 1), budget=200)
        expected = []
        for points in itertools.combinations(range(1, 10), 3):
            bounds = (0, *points, 10)
            if all(fits(r, s, e) for r, (s, e) in enumerate(zip(bounds, bounds[1:]))):
                expected.append(tuple(e - s for s, e in zip(bounds, bounds[1:])))
        self.assertEqual(result["feasible_count"], len(expected))
        self.assertEqual(
            result["partition"], min(expected, key=lambda p: (score(p), p))
        )
        self.assertTrue(result["exhaustive_model_search"])

    def test_eight_stages_bounded(self):
        result = rank_partitions(
            64,
            8,
            lambda *args: True,
            lambda p: sum(x * x for x in p),
            seed=(8,) * 8,
            budget=45,
        )
        self.assertEqual(result["feasible_count"], math.comb(63, 7))
        self.assertEqual(result["evaluated_count"], 45)
        self.assertFalse(result["exhaustive_model_search"])
        self.assertEqual(result["partition"], (8,) * 8)

    def test_bounded_search_encloses_exhaustive_minimum(self):
        def fits(r, s, e):
            return e - s <= 10

        def floor(r, s, e):
            return (e - s) * (r + 1)

        def objective(p):
            return sum(n * (r + 1) for r, n in enumerate(p)) + abs(6 - p[1]) * 4

        seed = (5, 5, 5, 5)
        full = rank_partitions(20, 4, fits, objective, seed=seed, budget=1000)
        small = rank_partitions(
            20, 4, fits, objective, seed=seed, budget=24, segment_floor=floor
        )
        target = full["model_optimum_upper_ms"]
        self.assertLessEqual(small["model_optimum_lower_ms"], target)
        self.assertGreaterEqual(small["model_optimum_upper_ms"], target)
        self.assertLessEqual(small["evaluated_count"], 24)
