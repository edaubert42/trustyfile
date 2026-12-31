"""
The answers of the API when it refuses: one shape, and the messages a customer reads.
"""

from __future__ import annotations

from fastapi.responses import JSONResponse

from src.accounts import ACCOUNT_PER_DAY
from src.site import chrome
from src.site.content import SITE

MSG_NOT_A_PDF = "The file could not be opened as a PDF. Only PDF documents are analysed."
MSG_TOO_MANY_PAGES = "The document has {count} pages; the limit is {limit}."
MSG_TOO_COMPLEX = "The document takes too much time or memory to analyse. The analysis was stopped."
MSG_TOO_LARGE = "The file is larger than {limit_mb} MB."
MSG_BUSY = "Every analysis slot is busy. Retry shortly."
MSG_RATE_LIMITED = "Too many requests from this client. Retry after the indicated delay."
MSG_ANALYSIS_FAILED = "The analysis failed. The document was not retained; retry, or report the problem."
# Where a person creates their key; the API answers in English.
ACCOUNT_URL = SITE + chrome.ACCOUNT_PATHS["en"]
MSG_KEY_MISSING = (
    "An API key is required: send it as 'Authorization: Bearer <key>'. "
    f"Create one with a free account: {ACCOUNT_URL}."
)
MSG_KEY_INVALID = "This API key is not valid."
MSG_KEY_EXPIRED = "This API key expired on {date}."
MSG_QUOTA_EXCEEDED = "The monthly quota of {limit} analyses is used up. It resets on {date}."
MSG_FREE_USED = (
    "Without an API key, {limit} analysis a day is free, and it is used up. It comes back on {date} at 00:00 UTC. "
    f"A free account gives {ACCOUNT_PER_DAY} a day, on the website and with the API key you create there: {ACCOUNT_URL}. "
    "For more, write to contact@trustyfile.com."
)
MSG_ACCOUNT_USED = (
    "The {limit} free analyses of the day of this account, website and API together, are used up. "
    "They come back on {date} at 00:00 UTC. For more, write to contact@trustyfile.com."
)
MSG_KEYS_UNAVAILABLE = "API keys cannot be checked right now. Retry shortly."


def _error(status: int, code: str, message: str, retry_after: int | None = None) -> JSONResponse:
    """The one error shape: ``{"error": {"code", "message"}}`` (+ Retry-After)."""
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)
