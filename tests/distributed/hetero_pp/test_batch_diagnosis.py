# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from examples.online_serving.hetero_pp.diagnose_ttft_batches import (
    compare_requests,
    first_service,
    first_shapes,
    shape_score,
)
from vllm.distributed.pp_closed_loop import (
    DispatchLags,
    Durations,
    HostTiming,
    Limits,
    RequestSize,
    simulate,
)
from vllm.distributed.pp_dispatch_clock import fit_dispatch_lags


def test_dispatch_window_adds_arrivals_without_resetting_the_clock():
    work = [RequestSize(1, 1)] * 3
    run = simulate(
        (1, 1),
        work,
        Limits(3, 8, 8, 2),
        HostTiming(initial_gap_ms=2),
        lambda *_: Durations((1, 1), (0,)),
        explain_batches=True,
        dispatch_lags=DispatchLags(input=3),
    )
    assert [(b["dispatch_ms"], b["request_indices"]) for b in run.batches] == [
        (3, [0, 1]),
        (7, [2]),
    ]


def test_dispatch_distinguishes_own_token_from_full_pipeline():
    cost = lambda *_: Durations((2, 2), (0,))
    run = simulate(
        (1, 1),
        [RequestSize(1, 2)],
        Limits(1, 1, 1, 2),
        HostTiming(),
        cost,
        dispatch_lags=DispatchLags(sampled_token=3, free_pipeline_slot=7),
        explain_batches=True,
    )
    assert [b["dispatch_ms"] for b in run.batches] == [0, 7]
    full = simulate(
        (1, 1),
        [RequestSize(1, 1)] * 3,
        Limits(3, 1, 3, 2),
        HostTiming(),
        cost,
        dispatch_lags=DispatchLags(free_pipeline_slot=7),
        explain_batches=True,
    )
    assert [b["dispatch_ms"] for b in full.batches] == [0, 0, 11]


def test_queue_wait_and_service_use_final_prompt_chunk():
    sizes = [RequestSize(8, 2), RequestSize(2, 1)]
    batches = [
        (1, 5, [(0, 4)]),
        (4, 10, [(0, 4), (1, 2)]),
        (11, 12, [(0, 1)]),
    ]
    work = first_service(batches, sizes)
    assert work == [(1, 4, 10), (1, 4, 10)]
    actual = [[0, 1, 11], [1, 2, 12]]
    simulated = [[0, 2, 13], [0, 3, 12]]
    est = [(2, 6, 12), (2, 6, 12)]
    row = compare_requests(actual, work, simulated, est)
    assert row["actual_mean_client_ttft_ms"] == 11
    assert row["predicted_mean_client_ttft_ms"] == 12.5
    assert sum(x["bias_ms"] for x in row["components"].values()) == 1.5
    assert row["first_token_pairs"] == {"actual": 1, "predicted": 1, "shared": 1}
    assert row["first_batch_ordinal_matches"] == 0


def test_shared_first_token_pairs_for_splits_and_singletons():
    actual = [(0, 0, 1), (0, 0, 1), (1, 1, 2), (2, 4, 5)]
    pred = [(3, 3, 4), (4, 4, 5), (4, 4, 5), (5, 5, 6)]
    row = compare_requests(
        [[0, 0, x[2]] for x in actual], actual, [[0, 0, x[2]] for x in pred], pred
    )
    assert row["first_token_pairs"] == {"actual": 1, "predicted": 1, "shared": 0}
    assert row["components"]["send_to_engine_queue"]["mae_ms"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        first_service([(1, 2, [(0, 3)])], [RequestSize(8, 2)])


def test_fifo_result_read_can_follow_device_readiness():
    def cost(layers, shape):
        return Durations((1, 1), (0,))

    run = simulate(
        (2, 2),
        [RequestSize(1, 2), RequestSize(1, 1)],
        Limits(2, 1, 2, 2),
        HostTiming(initial_gap_ms=4, decode_result_ms=10),
        cost,
        explain_batches=True,
    )
    last = run.batches[-1]
    assert last["result_ready_ms"] < last["engine_return_ms"]
    assert last["engine_return_ms"] == run.first_ms[1]


def test_first_token_shape_distinguishes_work_from_request_identity():
    sizes = [RequestSize(4, 2)] * 4
    first = first_shapes([[(0, 4), (1, 4)], [(2, 4), (3, 4)]], sizes)
    permuted = first_shapes([[(3, 4), (1, 4)], [(2, 4), (0, 4)]], sizes)
    assert shape_score(first, permuted)["exact_shape_matches"] == 4
    mixed = first_shapes([[(0, 2)], [(0, 2), (1, 4)], [(0, 1), (2, 4), (3, 4)]], sizes)
    errors = shape_score(first, mixed)
    assert errors["exact_shape_matches"] == 0
    assert errors["mean_abs_differences"] == dict(
        requests=0.5, prefill_tokens=1, decode_requests=0.5, decode_context_tokens=2
    )


def test_fit_dispatch_with_observed_and_unseen_gate_types():
    work = [RequestSize(1, 1)] * 6
    wave: dict = {
        "client_send_ready_first_done_ms": [
            [v, v, v + 5, v + 5] for v in (0, 1, 8, 9, 16, 17)
        ],
        "batches": [
            {
                "dispatch_ms": t + 2,
                "return_ms": t + 5,
                "scheduled": [[i, 1], [i + 1, 1]],
            }
            for i, t in ((0, 0), (2, 8), (4, 16))
        ],
    }
    lags, counts = fit_dispatch_lags(wave, work, Limits(2, 8, 2, 2))
    assert lags.input == lags.sampled_token == 2
    assert counts["input"] == 3 and counts["sampled_token"] == 0
    wave["batches"][0]["scheduled"].pop()
    with pytest.raises(ValueError, match="eligible"):
        fit_dispatch_lags(wave, work, Limits(2, 8, 2, 2))


def test_two_returns_before_a_new_burst_release_distinct_pipeline_slots():
    run = simulate(
        (1, 1),
        [RequestSize(1, 1)] * 4,
        Limits(4, 1, 4, 2),
        HostTiming(),
        lambda *_: Durations((2, 2), (0,)),
        observed_arrivals=[(0, 0), (0, 0), (6, 6), (6, 6)],
        dispatch_lags=DispatchLags(free_pipeline_slot=7),
        explain_batches=True,
    )
    assert [b["dispatch_ms"] for b in run.batches] == [0, 0, 6, 13]
