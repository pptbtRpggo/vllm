# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.distributed.pp_closed_loop import HostTiming, Limits, RequestSize, simulate


def test_compiled_replay_tracks_each_request_under_sequence_and_token_limits():
    from examples.online_serving.hetero_pp.ttft_shape_replay import (
        ShapeCost,
        fast_scorer,
    )

    stages = 5
    weights = np.arange(stages * 13).reshape(stages, 13) * 0.001
    fixed = np.arange(3 * stages).reshape(3, stages) + 0.3
    links = np.full((3, stages - 1, 2), 0.13)
    cost = ShapeCost(weights, fixed, links)
    work = [RequestSize(n, 3) for n in (9, 1, 3, 12, 1, 7, 2, 8)]
    limits = Limits(6, 5, 3, stages, 3)
    host = HostTiming(admit_gap_ms=0.1, mixed_result_ms=4.7, dispatch_ms=0.23)
    parts = (1, 2, 3, 4, 5)
    fast = fast_scorer(cost, work, limits, host)
    if fast is None:
        pytest.skip("C++ replay compiler unavailable")
    assert fast(parts) == pytest.approx(
        simulate(parts, work, limits, host, cost).ttft_ms, abs=1e-7
    )
    cost.fixed[2, :] = np.nan
    with pytest.raises(ValueError, match="decode"):
        fast(parts)


def test_layers_with_equal_token_counts_can_cost_different_times():
    from examples.online_serving.hetero_pp.ttft_shape_replay import fit_shape_cost

    def row(width, elapsed):
        return dict(
            num_tokens=8,
            num_reqs=width,
            layer_compute_ms={0: elapsed},
            batch_shape=[
                dict(
                    query_tokens=8 // width, context_tokens=0, prompt_tokens=8 // width
                )
            ]
            * width,
        )

    cost = fit_shape_cost(
        [{0: row(1, 2), 1: row(4, 8)}],
        [{"npu_core_fraction": "1/2"}],
        {"prefill": {"stages": [{"fixed_ms": 1}]}},
    )
    narrow = cost((2,), ((8, 0, 8),))
    wide = cost((2,), ((2, 0, 2),) * 4)
    assert wide.stages[0] > narrow.stages[0] > 1


def test_missing_compiler_keeps_python_scoring_available(monkeypatch):
    from examples.online_serving.hetero_pp.ttft_shape_replay import (
        ShapeCost,
        _native_library,
        fast_scorer,
    )

    monkeypatch.setenv("PATH", "")
    _native_library.cache_clear()
    try:
        cost = ShapeCost(np.ones((2, 13)), np.ones((3, 2)), np.ones((3, 1, 2)))
        work = [RequestSize(5, 2)]
        limits = Limits(1, 8, 2, 2)
        assert fast_scorer(cost, work, limits, HostTiming()) is None
        assert simulate((2, 2), work, limits, HostTiming(), cost).ttft_ms[0] > 0
    finally:
        _native_library.cache_clear()
