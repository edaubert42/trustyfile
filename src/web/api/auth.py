"""
The API key of a call: who it belongs to, and where its analyses are counted.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone

from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.accounts import Account, AccountStore
from src.api_keys import ApiKey, KeyStore, Quota
from src.api_keys import DB_ENV as API_DB_ENV
from src.web.api.errors import (
    MSG_KEYS_UNAVAILABLE, MSG_KEY_EXPIRED, MSG_KEY_INVALID, MSG_KEY_MISSING, _error,
)

logger = logging.getLogger(__name__)

# Reads the key from "Authorization: Bearer ..." and gives /api/docs its
# "Authorize" button. auto_error=False: a missing key gets our JSON error
# shape, not FastAPI's default 403.
_bearer = HTTPBearer(auto_error=False, description="Your trustyfile API key (tf_live_...).")


def _authenticate(
    credentials: HTTPAuthorizationCredentials | None,
) -> tuple[KeyStore, ApiKey] | tuple[AccountStore, Account] | JSONResponse:
    """
    Where the caller's analyses are counted and for whom, or the error to answer:
    a key made by hand has its own count, the key of an account takes from the account's.

    401 when the key is missing, unknown, revoked or expired; 503 when the
    key database is not configured or fails. An unknown and a revoked key get
    the same answer: a caller learns nothing about keys they do not hold.
    """
    if credentials is None or not credentials.credentials:
        return _unauthorized("API_KEY_MISSING", MSG_KEY_MISSING)
    store = KeyStore.from_env()
    if store is None:
        logger.error("API call refused: %s is not set, no key can be checked", API_DB_ENV)
        return _error(503, "API_KEYS_UNAVAILABLE", MSG_KEYS_UNAVAILABLE, retry_after=60)
    try:
        key = store.lookup(credentials.credentials)
        if key is None:
            accounts = AccountStore(store.path)
            if account := accounts.key_account(credentials.credentials):
                return accounts, account
    except sqlite3.Error:
        logger.exception("API key lookup failed")
        return _error(503, "API_KEYS_UNAVAILABLE", MSG_KEYS_UNAVAILABLE, retry_after=60)
    if key is None:
        return _unauthorized("API_KEY_INVALID", MSG_KEY_INVALID)
    if key.is_expired(datetime.now(timezone.utc)):
        return _unauthorized("API_KEY_EXPIRED", MSG_KEY_EXPIRED.format(date=key.expires_at.date().isoformat()))
    return store, key


def _unauthorized(code: str, message: str) -> JSONResponse:
    response = _error(401, code, message)
    response.headers["WWW-Authenticate"] = "Bearer"
    return response


def _quota_headers(quota: Quota) -> dict[str, str]:
    """Where the key stands, on every answer that spent or was refused a unit."""
    return {
        "X-Quota-Limit": str(quota.limit),
        "X-Quota-Remaining": str(quota.remaining),
        "X-Quota-Reset": quota.resets_at.isoformat(),
    }
