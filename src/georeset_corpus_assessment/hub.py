"""Hub calls that back off on HTTP 429, so jobs stay under the account's rate limits.

The package keeps its own copy of this policy: Grid'5000 jobs run it from
``code/src`` alone, where the repository's ``tools/abaca.py`` cannot be imported.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

RATE_LIMITED = 429
MAX_WAIT_S = 300.0


def with_backoff[T](
    call: Callable[[], T],
    attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``call``, retrying HTTP 429 at most ``attempts`` times in all.

    The server's ``Retry-After`` sets the wait; otherwise it doubles from one
    second, up to five minutes. Other errors, and the last 429, are raised.
    """
    for attempt in range(attempts - 1):
        try:
            return call()
        except Exception as error:
            response = getattr(error, "response", None)
            if getattr(response, "status_code", None) != RATE_LIMITED:
                raise
            retry_after = getattr(response, "headers", {}).get("Retry-After")
            sleep(float(retry_after) if retry_after else min(MAX_WAIT_S, 2.0**attempt))
    return call()
