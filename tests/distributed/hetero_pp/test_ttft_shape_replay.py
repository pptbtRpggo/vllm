# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.distributed.pp_closed_loop import HostTiming, Limits, RequestSize, simulate


def test_gloo_releases_sender_before_done_but_waits_for_receiver():
    from examples.online_serving.hetero_pp.ttft_shape_replay import (
        ShapeCost,
        fast_scorer,
    )

    # One token per batch. First sender finishes at t=3, data arrives
    # at t=6, receiver finishes at t=16. Only then can batch 2 transfer.
    cost = ShapeCost(
        np.zeros((2, 13)),
        np.tile([0.99, 9.99], (3, 1)),
        np.tile([5.0, 0.0], (3, 1, 1)),
        sender=np.tile([2.0, 0.0], (3, 1, 1)),
    )
    work = [RequestSize(1, 1)] * 2
    limits = Limits(2, 1, 2, 2)
    host = HostTiming()
    parts = (1, 1)
    slow = simulate(parts, work, limits, host, cost, explain_batches=True)
    assert slow.ttft_ms == pytest.approx([16, 31])
    assert slow.batches[1]["stage_intervals_ms"][0] == pytest.approx((3, 4))
    fast = fast_scorer(cost, work, limits, host)
    if fast is not None:
        assert fast(parts) == pytest.approx(slow.ttft_ms)


@pytest.mark.parametrize("variable", [False, True])
def test_compiled_replay_tracks_each_request_under_sequence_and_token_limits(variable):
    from examples.online_serving.hetero_pp.ttft_shape_replay import (
        ShapeCost,
        fast_scorer,
    )

    stages = 5
    weights = np.arange(stages * 13).reshape(stages, 13) * 0.001
    fixed = np.arange(3 * stages).reshape(3, stages) + 0.3
    links = np.full((3, stages - 1, 2), 0.13)
    cost = ShapeCost(weights, fixed, links, tail_slopes=[0.25, 0.5, 0.75])
    work = [RequestSize(n, 3) for n in (9, 1, 3, 12, 1, 7, 2, 8)]
    if variable:
        work = [RequestSize(w.prompt, 1 + i % 5) for i, w in enumerate(work)]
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


def test_missing_mixed_phase_explains_how_to_reuse_the_capture():
    from examples.online_serving.hetero_pp.ttft_shape_replay import (
        ShapeCost,
        fast_scorer,
    )

    fixed = np.ones((3, 2))
    fixed[1] = np.nan
    cost = ShapeCost(np.zeros((2, 13)), fixed, np.zeros((3, 1, 2)))
    with pytest.raises(ValueError, match="no measured mixed.*--mixed-trace"):
        cost((1, 1), ((1, 1, 0), (2, 0, 2)))
    fast = fast_scorer(
        cost,
        [RequestSize(1, 3), RequestSize(2, 3)],
        Limits(2, 4, 2, 2),
        HostTiming(admit_gap_ms=1, dispatch_ms=3),
    )
    if fast is not None:
        with pytest.raises(ValueError, match="no measured mixed.*--mixed-trace"):
            fast((1, 1))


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


def test_tail_cost_replaces_measured_part_of_residual_and_tracks_logits_rows():
    from examples.online_serving.hetero_pp.profile_ttft import fit_terminal_cost
    from examples.online_serving.hetero_pp.ttft_shape_replay import fit_shape_cost

    def row(n):
        return dict(
            num_reqs=n,
            num_tokens=n,
            batch_shape=[dict(query_tokens=1, context_tokens=0, prompt_tokens=1)] * n,
            layer_compute_ms={0: 1.0},
            non_layer_compute_ms=2.0 + 3.0 * n,
            logits_rows=n,
            sampler_rows=n,
            logits_compute_ms=2.0 * n,
            sampler_compute_ms=1.0 * n,
        )

    rows = [row(1), row(3)]
    table = dict(enumerate(rows))
    tail = fit_terminal_cost(rows)
    fits = {
        "prefill": {
            "stages": [
                {"fixed_ms": 11.0, "handoff_ms": [1.0, 0.0]},
                {"fixed_ms": 8.0, "terminal_cost": tail},
            ]
        }
    }
    cost = fit_shape_cost([table, table], [{}, {}], fits)
    for width in (1, 2, 3):
        assert cost((4, 5), ((1, 0, 1),) * width).stages == pytest.approx(
            (15, 5 + 2 + 3 * width)
        )
    assert fit_terminal_cost([row(3)])["mode"] == "fixed_residual"
    assert fit_terminal_cost([{"num_reqs": 2}])["mode"] == "fixed_residual"
    assert fit_terminal_cost([row(1), {**row(3), "logits_rows": 4}])["mode"] == (
        "fixed_residual"
    )
    with pytest.raises(ValueError, match="residual"):
        fit_terminal_cost([row(1), {**row(3), "non_layer_compute_ms": 5}])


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
