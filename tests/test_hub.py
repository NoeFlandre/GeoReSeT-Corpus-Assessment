"""Hub calls retry HTTP 429 with back-off, and raise every other error at once."""

from types import SimpleNamespace

import pytest

from georeset_corpus_assessment.hub import SERVER_ERRORS, with_backoff


class RateLimitedError(Exception):
    def __init__(self, status: int = 429, retry_after: str | None = None) -> None:
        super().__init__(status)
        headers = {"Retry-After": retry_after} if retry_after else {}
        self.response = SimpleNamespace(status_code=status, headers=headers)


def flaky(errors: list[Exception]):  # noqa: ANN201
    def call() -> str:
        if errors:
            raise errors.pop(0)
        return "done"

    return call


def test_rate_limits_are_retried_with_doubling_waits() -> None:
    waits: list[float] = []
    call = flaky([RateLimitedError(), RateLimitedError()])
    assert with_backoff(call, sleep=waits.append) == "done"
    assert waits == [1.0, 2.0]


def test_the_server_retry_after_wins() -> None:
    waits: list[float] = []
    call = flaky([RateLimitedError(retry_after="7")])
    assert with_backoff(call, sleep=waits.append) == "done"
    assert waits == [7.0]


def test_other_errors_are_raised_at_once() -> None:
    waits: list[float] = []
    with pytest.raises(RateLimitedError):
        with_backoff(flaky([RateLimitedError(status=500)]), sleep=waits.append)
    assert waits == []


def test_the_last_rate_limit_is_raised() -> None:
    waits: list[float] = []
    call = flaky([RateLimitedError() for _ in range(3)])
    with pytest.raises(RateLimitedError):
        with_backoff(call, attempts=3, sleep=waits.append)
    assert waits == [1.0, 2.0]


class ServerError(Exception):
    """An error shaped like ``urllib.error.HTTPError``: the status is in ``code``."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code
        self.headers: dict[str, str] = {}


def test_server_errors_are_retried_when_asked() -> None:
    waits: list[float] = []
    call = flaky([ServerError(500), ServerError(503)])
    assert with_backoff(call, sleep=waits.append, statuses=SERVER_ERRORS) == "done"
    assert waits == [1.0, 2.0]
