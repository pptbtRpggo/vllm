# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from itertools import product

import pytest

from examples.online_serving.hetero_pp.refine_ttft import from_manifest, refine


def test_local_optimum_can_be_wrong_and_global_search_can_cross_it():
    costs = [12, 9, 6, 10, 3, 7]
    bounds = [(1, 6)] * 2

    def fetch(p):
        return costs[p[0] - 1]

    a = refine(bounds, (3, 4), 3, fetch)
    assert a["partition"] == [3, 4]
    assert a["scope"] == "one_layer_neighbors"
    assert len(a["measurements"]) == 3
    b = refine(bounds, (3, 4), 6, fetch)
    assert b["partition"] == [5, 2]
    assert b["scope"] == "all_feasible"
    assert len(b["measurements"]) == 6


def test_does_not_treat_a_forecast_as_an_observation():
    known = {(2, 3): 12}
    r = refine([(1, 4)] * 2, (2, 3), 3, known.get, prior=lambda p: -p[0])
    assert r["partition"] == [2, 3]
    assert r["next_partition"] == [3, 2]
    assert r["scope"] == "measured_only"
    known[3, 2] = 10
    r = refine([(1, 4)] * 2, (2, 3), 3, known.get, prior=lambda p: -p[0])
    assert r["next_partition"] == [4, 1]
    assert r["objective_sum_ns"] == 10
    with pytest.raises(ValueError):
        refine([(1, 4)] * 2, (2, 3), 3, lambda p: 1.1)


def test_fully_explores_a_bounded_four_stage_domain_with_equal_costs():
    bounds = [(2, 5), (2, 3), (1, 4), (3, 5)]
    reference = {
        p for p in product(*(range(a, b + 1) for a, b in bounds)) if sum(p) == 12
    }
    seen = set()

    def fetch(p):
        assert p in reference and p not in seen
        seen.add(p)
        return 2**55 + p[0] - p[-1]

    r = refine(bounds, (3, 3, 3, 3), 200, fetch)
    assert r["scope"] == "all_feasible"
    assert seen == reference
    assert r["objective_sum_ns"] == min(2**55 + p[0] - p[-1] for p in reference)


def test_eight_stage_sparse_budget_never_scores_the_whole_space():
    calls = []

    def prior(p):
        calls.append(p)
        return sum(p[:3])

    r = refine([(1, 64)] * 8, (32,) * 8, 4, lambda p: 500 + sum(p[:3]), prior)
    assert len(r["measurements"]) == 4
    assert len(calls) <= 4 * 8 * 7
    assert r["scope"] == "measured_only"


def test_manifest_checks_actual_layers_runtime_and_complete_responses(tmp_path):
    def save(name, obj):
        path = tmp_path / name
        path.write_text(json.dumps(obj))
        return path

    prompts = [{"ids": [35], "source": "one", "output": 1}]
    save("inputs.json", {"test": prompts})
    manifest = save(
        "example.json",
        dict(
            bounds=[[1, 2], [1, 2]],
            start=[2, 1],
            concurrency=1,
            budget=2,
            model="pp",
            inputs="inputs.json",
            folds=["test"],
            benchmarks={"2,1": "a", "1,2": "b"},
        ),
    )
    for folder, layers, duration in [("a", [2, 1], 11), ("b", [1, 2], 6)]:
        (tmp_path / folder).mkdir()
        save(f"{folder}/complete.json", {"passed": True, "folds": ["test"]})
        save(
            f"{folder}/launch.json",
            {
                "traced": False,
                "partition": layers,
                "cmd": ["--served-model-name", "pp"],
            },
        )
        for i in (0, 1):
            save(
                f"{folder}/rank{i}.json",
                {
                    "rank": i,
                    "layer_range": [sum(layers[:i]), sum(layers[: i + 1])],
                    "effective": [5, 10],
                    "backend": "hccl",
                    "checkpoint": "m",
                    "budget": 2048,
                    "max_seqs": 256,
                },
            )
        save(
            f"{folder}/test.json",
            [
                dict(
                    i=0,
                    source="one",
                    input_tokens=1,
                    tokens=[3],
                    a=1,
                    f=1 + duration,
                    d=15,
                )
            ],
        )
    result = from_manifest(manifest)
    assert (result["partition"], result["scope"], result["mean_ttft_ms"]) == (
        [1, 2],
        "all_feasible",
        6,
    )
    b = tmp_path / "b/rank0.json"
    original = json.loads(b.read_text())
    for changed, message in [
        ({"layer_range": [0, 2]}, "actual|active layers"),
        ({"effective": [20, 40]}, "different worker"),
    ]:
        save(b, original | changed)
        with pytest.raises(ValueError, match=message):
            from_manifest(manifest)
    save(b, original)
    save("b/test.json", [])
    with pytest.raises(ValueError, match="identities or order"):
        from_manifest(manifest)
