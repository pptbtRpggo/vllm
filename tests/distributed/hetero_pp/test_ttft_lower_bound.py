# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from examples.online_serving.hetero_pp.ttft_lower_bound import TTFTLowerBound


def test_pending_requests_already_contribute_wait():
    run = TTFTLowerBound(3)
    run.sent(0, 10)
    run.sent(1, 15)
    run.first(1, 19)
    assert run.lower_bound_ns(20) == 14
    assert run.first_strict_loss_ns(20, 14) == 21
    assert run.lower_bound_ns(21) == 15
    run.first(0, 23)
    assert run.first_strict_loss_ns(24, 17) is None
    run.sent(2, 26)
    run.first(2, 30)
    assert run.lower_bound_ns(80) == 21


def test_exact_tie_never_eliminates():
    b = TTFTLowerBound(1)
    b.sent(0, 1)
    b.first(0, 11)
    assert b.first_strict_loss_ns(11, 10) is None
    assert b.first_strict_loss_ns(11, 9) == 11


def test_event_order_and_incomplete_results():
    b = TTFTLowerBound(2)
    b.sent(1, 3)
    with pytest.raises(ValueError):
        b.first(0, 4)
    with pytest.raises(ValueError):
        b.sent(1, 4)
    with pytest.raises(ValueError):
        b.first(1, 2)
    with pytest.raises(ValueError):
        b.sent(2, 5)
