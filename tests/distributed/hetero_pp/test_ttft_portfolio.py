# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import itertools
import json
import random

import pytest

from examples.online_serving.hetero_pp.select_ttft_portfolio import (
    load_plans,
    main,
    select_portfolio,
)


def test_compromise_can_beat_every_individual_optimum():
    a, b, c = (1, 3), (2, 2), (3, 1)
    plans = {"short": {a: 10, b: 12, c: 20}, "long": {a: 40, b: 24, c: 20}}
    result = select_portfolio(plans, 1)
    assert result["partitions"] == [[2, 2]]
    assert result["worst_ratio"] == pytest.approx(1.2)
    assert select_portfolio(plans, 2)["worst_ratio"] == 1


def test_unscored_layout_cannot_cover_a_workload():
    plans = {"x": {(1, 3): 10}, "y": {(3, 1): 12}}
    with pytest.raises(ValueError, match="cover"):
        select_portfolio(plans, 1)
    assert select_portfolio(plans, 2)["worst_ratio"] == 1


@pytest.mark.parametrize("stages", [2, 4, 8])
def test_against_exhaustive_subset_search(stages):
    rng = random.Random(371)
    layouts = [(k, 9 - k) + (1,) * (stages - 2) for k in range(1, 9)]
    for _ in range(8):
        cases = {str(i): {p: rng.randrange(1, 100) for p in layouts} for i in range(6)}
        for k in (1, 2, 3):
            expected = min(
                max(
                    min(table[p] for p in selected) / min(table.values())
                    for table in cases.values()
                )
                for selected in itertools.combinations(layouts, k)
            )
            result = select_portfolio(cases, k)
            chosen = [tuple(p) for p in result["partitions"]]
            assert len(set(chosen)) == len(chosen) <= k
            assert result["worst_ratio"] == expected
            assert (
                max(min(t[p] for p in chosen) / min(t.values()) for t in cases.values())
                == expected
            )


def test_reject_malformed_costs_or_candidates():
    for tables, k in [
        ({"x": {(1, 1): 0}}, 1),
        ({"x": {(1, 1): float("nan")}}, 1),
        ({"x": {(1, 2): 1}, "y": {(1, 1): 2}}, 1),
        ({"x": {(1, 2): 1}}, 0),
        ({"x": {(1, 2): 1}, "y": {}}, 2),
    ]:
        with pytest.raises(ValueError):
            select_portfolio(tables, k)


def test_public_plans_require_matching_profile_and_unique_layouts(tmp_path):
    def write(name, digest, duplicate=False):
        row = {"partition": [2, 2], "mean_ttft_ms": 1.0}
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    "manifest_sha256": digest,
                    "metric": "mean client TTFT (ms)",
                    "ranking": [row, row] if duplicate else [row],
                }
            )
        )
        return path

    a = write("a.json", "a" * 64)
    b = write("b.json", "a" * 64)
    cases, metadata = load_plans([a, b])
    assert len(metadata) == len(cases) == 2
    with pytest.raises(ValueError, match="profile"):
        load_plans([a, write("c.json", "c" * 64)])
    with pytest.raises(ValueError, match="duplicate"):
        load_plans([a, write("d.json", "a" * 64, True)])


def test_cli_shortlist_can_drive_real_confirmation_entrypoint(tmp_path):
    from examples.online_serving.hetero_pp.select_measured_ttft import confirm_files

    plan = tmp_path / "prior.json"
    plan.write_text(
        json.dumps(
            {
                "metric": "mean client TTFT (ms)",
                "manifest_sha256": "1" * 64,
                "requests": 2,
                "request_lengths": [
                    {"prompt": 8, "output": 1},
                    {"prompt": 16, "output": 2},
                ],
                "limits": {"concurrency": 2},
                "ranking": [
                    {"partition": [2, 1], "mean_ttft_ms": 8.0},
                    {"partition": [1, 2], "mean_ttft_ms": 10.0},
                ],
            }
        )
    )
    folder = tmp_path / "portfolio"
    args = ["--max-deployments", "1", "--output-dir", str(folder), str(plan)]
    main(args)
    main(args)
    primary = json.loads((folder / "portfolio.json").read_text())
    entry = primary["cases"][str(plan)]
    assert entry["source_plan_sha256"] == hashlib.sha256(plan.read_bytes()).hexdigest()
    shortlist = folder / entry["confirmation_plan"]
    outputs: dict[str, dict[str, str]] = {}
    measurements = {
        "concurrency": 2,
        "request_lengths": json.loads(plan.read_text())["request_lengths"],
        "train_folds": ["A"],
        "holdout_fold": "B",
        "source_ids_by_fold": {"A": [1, 2], "B": [3, 4]},
        "runs": [{"partition": [2, 1], "waves": outputs}],
    }
    book = tmp_path / "measurements.json"

    def check():
        book.write_text(json.dumps(measurements))
        return confirm_files(shortlist, book, 1, next_measurement=True)

    for fold, timing in [("A", 8), ("B", 12)]:
        need = check()
        assert (need["next_partition"], need["next_fold"]) == ([2, 1], fold)
        raw = tmp_path / (fold + ".json")
        rows = [
            dict(
                i=i,
                a=0,
                f=timing,
                d=timing + 1,
                source=source,
                input_tokens=8 * (i + 1),
                tokens=[4] * (i + 1),
            )
            for i, source in enumerate(measurements["source_ids_by_fold"][fold])
        ]
        raw.write_text(json.dumps(rows))
        outputs[fold] = {
            "path": raw.name,
            "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        }
    result = check()
    assert result["status"] == "complete" and result["selected_partition"] == [2, 1]
    assert result["training_mean_ms"] == 8 and result["holdout_mean_ms"] == 12
    plan.write_text(
        plan.read_text().replace('"mean_ttft_ms": 8.0', '"mean_ttft_ms": 7.0')
    )
    with pytest.raises(ValueError, match="different results"):
        main(args)
