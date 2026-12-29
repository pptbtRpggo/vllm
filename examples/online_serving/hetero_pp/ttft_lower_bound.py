# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact lower bound on a finite client's sum of time to first token."""


class TTFTLowerBound:
    """Feed send and first-token events synchronously from one monotonic clock."""

    def __init__(self, requests: int):
        if type(requests) is not int or requests < 1:
            raise ValueError("positive request count required")
        self.requests = requests
        self._issued: set[int] = set()
        self._pending: dict[int, int] = {}
        self._pending_sends_ns = 0
        self._finished_ttft_ns = 0
        self._last_ns = 0

    def _at(self, now_ns: int) -> None:
        if type(now_ns) is not int or now_ns < self._last_ns:
            raise ValueError("timestamps must be nonnegative monotonic nanoseconds")
        self._last_ns = now_ns

    def sent(self, request: int, now_ns: int) -> None:
        if (
            type(request) is not int
            or not 0 <= request < self.requests
            or request in self._issued
        ):
            raise ValueError("unknown or duplicate request")
        self._at(now_ns)
        self._issued.add(request)
        self._pending[request] = now_ns
        self._pending_sends_ns += now_ns

    def first(self, request: int, now_ns: int) -> None:
        if type(request) is not int or request not in self._pending:
            raise ValueError("first token must follow send, exactly once")
        self._at(now_ns)
        start = self._pending.pop(request)
        self._pending_sends_ns -= start
        self._finished_ttft_ns += now_ns - start

    @property
    def sent_requests(self) -> int:
        return len(self._issued)

    @property
    def first_tokens(self) -> int:
        return len(self._issued) - len(self._pending)

    def lower_bound_ns(self, now_ns: int) -> int:
        self._at(now_ns)
        return (
            self._finished_ttft_ns
            + len(self._pending) * now_ns
            - self._pending_sends_ns
        )

    def first_strict_loss_ns(self, now_ns: int, incumbent_sum_ns: int) -> int | None:
        """Return the earliest strict crossing assuming no intervening events.

        Recalculate on every send and first token. Recheck lower_bound_ns at the
        actual decision time. Exact ties remain eligible.
        """
        if type(incumbent_sum_ns) is not int or incumbent_sum_ns < 0:
            raise ValueError("incumbent must be a nonnegative sum in nanoseconds")
        remaining = incumbent_sum_ns - self.lower_bound_ns(now_ns)
        if remaining < 0:
            return now_ns
        if not self._pending:
            return None
        return now_ns + remaining // len(self._pending) + 1
