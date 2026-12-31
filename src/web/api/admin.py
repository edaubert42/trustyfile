"""
The owner's routes: the feedback as CSV, and the API keys made by hand.
"""

from __future__ import annotations

import hmac
import logging
import os
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from src.api_keys import UNCHANGED, ApiKey, KeyStore, Quota
from src.api_keys import DB_ENV as API_DB_ENV
from src.feedback import export_csv
from src.web.api.errors import MSG_RATE_LIMITED, _error
from src.web.api.limits import _limiter, client_key

logger = logging.getLogger(__name__)
router = APIRouter()

# Protected by HTTP Basic auth so the owner can open them in a browser (it
# shows its own password prompt) or use `curl -u admin:$TOKEN`: any user
# name, the password is TRUSTYFILE_ADMIN_TOKEN. With no token configured they
# answer 404, as if they did not exist — never open by accident. None of them
# appears in /api/docs.
ADMIN_TOKEN_ENV = "TRUSTYFILE_ADMIN_TOKEN"
_basic_auth = HTTPBasic(auto_error=False)


def _admin_refusal(request: Request, credentials: HTTPBasicCredentials | None) -> Response | None:
    """None when the caller is the owner, else the answer to send."""
    token = os.environ.get(ADMIN_TOKEN_ENV, "")
    if not token:
        return _error(404, "NOT_FOUND", "Not found.")
    # Shares the analysis rate limit: caps password guessing per client.
    client = client_key(request)
    if not _limiter.allow(client):
        return _error(429, "RATE_LIMITED", MSG_RATE_LIMITED, retry_after=_limiter.retry_after(client))
    # compare_digest takes the same time whatever the input, so response time
    # leaks nothing about how many leading characters were right.
    supplied = credentials.password if credentials else ""
    if not hmac.compare_digest(supplied.encode(), token.encode()):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="trustyfile admin"'})
    return None


@router.get("/api/v1/feedback.csv", include_in_schema=False)
def feedback_export(
    request: Request,
    credentials: HTTPBasicCredentials | None = Depends(_basic_auth),
) -> Response:
    """Download every feedback row as CSV (owner only)."""
    if (refusal := _admin_refusal(request, credentials)) is not None:
        return refusal
    text = export_csv()
    if text is None:
        return _error(404, "NO_FEEDBACK_DB", "No feedback database configured (TRUSTYFILE_FEEDBACK_DB).")
    return Response(
        content=text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="trustyfile-feedback.csv"'},
    )


# --- API key management --------------------------------------------------------
# Create a key for a customer, list keys with this month's usage, change a
# quota or an expiry (a trial turning paid), revoke a key. Example:
#   curl -u admin:$TOKEN -H 'Content-Type: application/json' \
#        -d '{"name": "Acme", "email": "it@acme.example", "monthly_quota": 1000,
#             "expires_in_days": 7}' https://www.trustyfile.com/api/v1/admin/keys
# The answer holds the key in clear, once: copy it to the customer then.

MAX_QUOTA = 1_000_000  # a typo guard, not a business limit
MAX_DAYS = 3650


class KeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200, description="Customer or project name")
    monthly_quota: int = Field(ge=0, le=MAX_QUOTA, description="Successful analyses per calendar month")
    email: str | None = Field(default=None, max_length=320)
    expires_in_days: int | None = Field(default=None, ge=1, le=MAX_DAYS, description="Trial length; omit for no expiry")


class KeyUpdate(BaseModel):
    monthly_quota: int | None = Field(default=None, ge=0, le=MAX_QUOTA)
    # Sent as null: remove the expiry. Left out: keep it.
    expires_in_days: int | None = Field(default=None, ge=1, le=MAX_DAYS)


def _admin_store() -> KeyStore | Response:
    store = KeyStore.from_env()
    if store is None:
        return _error(404, "NO_API_DB", f"No API key database configured ({API_DB_ENV}).")
    return store


def _key_json(key: ApiKey, quota: Quota) -> dict:
    """One key as the admin routes show it — never the secret, which is not stored."""
    return {
        "id": key.id,
        "key": key.shown,
        "name": key.name,
        "email": key.email,
        "monthly_quota": key.monthly_quota,
        "used_this_month": quota.used,
        "remaining": quota.remaining,
        "created_at": key.created_at.isoformat(),
        "expires_at": key.expires_at.isoformat() if key.expires_at else None,
        "revoked_at": key.revoked_at.isoformat() if key.revoked_at else None,
    }


def _days_from_now(days: int) -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=days)


@router.post("/api/v1/admin/keys", include_in_schema=False, status_code=201)
def admin_create_key(
    request: Request,
    body: KeyCreate,
    credentials: HTTPBasicCredentials | None = Depends(_basic_auth),
) -> Response:
    """Create a key. The only answer that ever contains the full secret."""
    if (refusal := _admin_refusal(request, credentials)) is not None:
        return refusal
    store = _admin_store()
    if isinstance(store, Response):
        return store
    secret, key = store.create(
        body.name.strip(),
        monthly_quota=body.monthly_quota,
        email=body.email,
        expires_at=_days_from_now(body.expires_in_days) if body.expires_in_days else None,
    )
    logger.info("API key %d created for %r (quota %d)", key.id, key.name, key.monthly_quota)
    return JSONResponse({"secret": secret, **_key_json(key, store.quota(key))}, status_code=201)


@router.get("/api/v1/admin/keys", include_in_schema=False)
def admin_list_keys(
    request: Request,
    credentials: HTTPBasicCredentials | None = Depends(_basic_auth),
) -> Response:
    """Every key, revoked ones included, with this month's usage."""
    if (refusal := _admin_refusal(request, credentials)) is not None:
        return refusal
    store = _admin_store()
    if isinstance(store, Response):
        return store
    return JSONResponse({"keys": [_key_json(key, store.quota(key)) for key in store.list_keys()]})


@router.patch("/api/v1/admin/keys/{key_id}", include_in_schema=False)
def admin_update_key(
    request: Request,
    key_id: int,
    body: KeyUpdate,
    credentials: HTTPBasicCredentials | None = Depends(_basic_auth),
) -> Response:
    """Change a key's monthly quota and/or expiry."""
    if (refusal := _admin_refusal(request, credentials)) is not None:
        return refusal
    store = _admin_store()
    if isinstance(store, Response):
        return store
    sent = body.model_fields_set
    monthly_quota = body.monthly_quota if "monthly_quota" in sent and body.monthly_quota is not None else UNCHANGED
    if "expires_in_days" not in sent:
        expires_at = UNCHANGED
    elif body.expires_in_days is None:
        expires_at = None
    else:
        expires_at = _days_from_now(body.expires_in_days)
    key = store.update(key_id, monthly_quota=monthly_quota, expires_at=expires_at)
    if key is None:
        return _error(404, "NOT_FOUND", "No such key.")
    logger.info("API key %d updated: %s", key_id, sorted(sent))
    return JSONResponse(_key_json(key, store.quota(key)))


@router.delete("/api/v1/admin/keys/{key_id}", include_in_schema=False)
def admin_revoke_key(
    request: Request,
    key_id: int,
    credentials: HTTPBasicCredentials | None = Depends(_basic_auth),
) -> Response:
    """Revoke a key for good. Its usage history stays, for the invoices."""
    if (refusal := _admin_refusal(request, credentials)) is not None:
        return refusal
    store = _admin_store()
    if isinstance(store, Response):
        return store
    key = store.revoke(key_id)
    if key is None:
        return _error(404, "NOT_FOUND", "No such key.")
    logger.info("API key %d revoked", key_id)
    return JSONResponse(_key_json(key, store.quota(key)))
