"""
The calls to the public registries, and the time that all those of one analysis share.
"""

import time
from contextvars import ContextVar

# One registry call, and all the calls of one analysis together. A whole
# analysis is stopped after 60 s (src/web/limited.py): without a shared budget,
# a slow registry would make a normal document "too complex".
CALL_TIMEOUT_S = 10
REGISTRY_BUDGET_S = 15
# time.monotonic() at which the running analysis's budget ends; None outside one.
_registry_deadline: ContextVar[float | None] = ContextVar("registry_deadline", default=None)


def _registry_get(url: str, **kwargs):
    """
    ``requests.get`` within what is left of the analysis's registry budget.

    Example:
        >>> _registry_get(f"{ANNUAIRE_API_BASE}/search", params={"q": "732829320"})
        <Response [200]>

    Raises:
        requests.Timeout: the budget is spent (no request is sent), or this
            request was too slow. The callers report the number as unverified.
    """
    import requests

    timeout = CALL_TIMEOUT_S
    deadline = _registry_deadline.get()
    if deadline is not None:
        timeout = min(timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise requests.Timeout("registry time budget spent")
    return requests.get(url, timeout=timeout, **kwargs)
