# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from itertools import product

import pytest

from examples.online_serving.hetero_pp.cohort_partition import (
    calibrate,
    design,
    minimize,
    predict,
)


def test_request_weights_can_reverse_the_optimum():
    bounds = [(1, 5), (1, 5)]
    observations = {(k, 6 - k): (10 + 2 * k, 30 - 2 * k) for k in (1, 3, 5)}
    model = calibrate(observations, bounds, 6)
    assert minimize(model, 4, 4)["partition"] == [1, 5]
    assert minimize(model, 4, 20)["partition"] == [5, 1]
    assert predict(model, (2, 4), 4, 20) == pytest.approx((14 + 4 * 26) / 5)


def test_multistage_result_matches_full_search_without_enumeration():
    bounds = [(1, 7), (1, 6), (1, 5), (1, 4)]
    pilots = design(bounds, 13, 9)
    assert len(set(pilots)) == 9
    assert pilots == design(bounds, 13, 9)
    observations = {
        p: (30 + max(2 * p[0], 4 * p[3]), 45 + max(3 * p[1], 4 * p[2])) for p in pilots
    }
    model = calibrate(observations, bounds, 13)
    for count in (8, 16, 150):
        result = minimize(model, 8, count)
        exact = min(
            predict(model, p, 8, count)
            for p in product(*(range(low, high + 1) for low, high in bounds))
            if sum(p) == 13
        )
        assert result["mean_ttft_ms"] == pytest.approx(exact)
        assert predict(model, tuple(result["partition"]), 8, count) == pytest.approx(
            exact
        )


def test_flat_scores_favour_an_observed_cut_and_respect_memory():
    bounds = [(2, 3), (1, 4), (2, 4)]
    obs = {p: (11, 7) for p in design(bounds, 8, 5)}
    result = minimize(calibrate(obs, bounds, 8), 4, 8)
    assert tuple(result["partition"]) in obs
    assert result["mean_ttft_ms"] == pytest.approx(9)
    with pytest.raises(ValueError):
        calibrate({(1, 4, 3): (11, 7)}, bounds, 8)
    with pytest.raises(ValueError):
        design(bounds, 12, 5)


def test_one_feasible_layout_and_unusable_measurements():
    bounds = [(3, 3), (2, 2)]
    assert design(bounds, 5, 8) == [(3, 2)]
    model = calibrate({(3, 2): (10, 20)}, bounds, 5)
    assert minimize(model, 4, 7)["mean_ttft_ms"] == pytest.approx(100 / 7)
    with pytest.raises(ValueError):
        calibrate({(3, 2): (float("nan"), 20)}, bounds, 5)
    with pytest.raises(ValueError):
        minimize(model, 0, 8)


def test_only_initial_requests_can_be_calibrated_without_refill_measurements():
    bounds = [(1, 3), (1, 3)]
    obs = {(1, 3): (7, None), (3, 1): (12, None)}
    model = calibrate(obs, bounds, 4)
    assert minimize(model, 32, 16)["partition"] == [1, 3]
    with pytest.raises(ValueError, match="refill"):
        minimize(model, 4, 5)
    with pytest.raises(ValueError, match="refill"):
        predict(model, (2, 2), 4, 5)
    with pytest.raises(ValueError, match="refill"):
        calibrate(obs | {(2, 2): (10, 8)}, bounds, 4)


def test_eight_devices_with_hundreds_of_layers_and_one_resource_limited_rank():
    bounds = [(12, 52)] * 7 + [(1, 14)]
    pilots = design(bounds, 240, 17)
    obs = {p: (100 + p[0], 40 + 2 * p[0]) for p in pilots}
    model = calibrate(obs, bounds, 240)
    result = minimize(model, 24, 150)
    p = result["partition"]
    assert p[0] == 12 and sum(p) == 240 and p[-1] <= 14
    assert result["mean_ttft_ms"] == pytest.approx((24 * 112 + 126 * 64) / 150)
