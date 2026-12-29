# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from examples.online_serving.hetero_pp.select_edgeshard import choose_objective, main


def test_same_split_for_both_percentiles(capsys):
    # Latency wins P90 alone but misses the P99 threshold.
    assert choose_objective(p90=[(100, 60, 80)])["objective"] == "latency"
    main(["--p90", "100", "60", "80", "--p99", "200", "210", "170"])
    result = json.loads(capsys.readouterr().out)
    assert result["objective"] == "throughput"
    assert result["reduction_pct"]["latency"] == pytest.approx({"p90": 40, "p99": -5})
    assert result["reduction_pct"]["throughput"] == pytest.approx(
        {"p90": 20, "p99": 15}
    )


def test_normalize_before_comparing_estimates():
    result = choose_objective(p99=[(100, 130, 90), (200, 140, 210)])
    assert result["objective"] == "throughput"
    assert result["reduction_pct"]["throughput"]["p99"] == pytest.approx(-5)
    assert result["reduction_pct"]["latency"]["p99"] == pytest.approx(-30)


def test_same_worst_ratio_keeps_first_candidate():
    result = choose_objective(p90=[(100, 90, 60)], p99=[(200, 130, 180)])
    assert result["objective"] == "latency"


@pytest.mark.parametrize(
    "rows", [[], [(0, 1, 2)], [(1, float("nan"), 2)], [(1, 2, -1)]]
)
def test_missing_or_invalid_times(rows):
    with pytest.raises(ValueError):
        choose_objective(p90=rows)
