"""
The website: landing page, upload, results, batch — server-rendered HTML.

One FastAPI application serves the pages and, mounted underneath, the JSON
API (`src/web/api.py`). This file puts them together; each page has its own
file in `src/web/pages/`. The site took over from a Streamlit app without changing
what the visitor sees: the HTML of every block still comes
from `src/web/views/`, the templates only arrange those blocks on the page.

How a document travels through it:

    POST /scan             the code read by the live 2D-Doc scanner (static/scan.js)
    POST /analyse          the upload: checked, analysed, put in the store
      -> 303 /r/<token>    the results page (GET, so reload and "back" work)
         /r/<token>/page/1.png      preview, rendered on demand
         /r/<token>/original/1.png  the same page before the edits (before/after bar)
         /r/<token>/report.json     same bytes as the API answer
         /r/<token>/feedback        thumbs up / down

Several files at once land on `/b/<token>`, one row each. Nothing is written
to disk; the store (`src/web/store.py`) forgets an entry after 15 minutes
unread, and after one hour in any case. For a person signed in, the JSON report
and a small image of page 1 (never the PDF) also go, encrypted, in their history (`src/history.py`).

Run locally:
    uvicorn src.web.app:app --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.accounts import AccountStore
from src.api_keys import DB_ENV
from src.history import purge as purge_history
from src.web import account, limited
from src.web import api as json_api
from src.web.pages import batch, feedback, landing, pricing, results, scan, upload
from src.web.rendering import not_found_page

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = WEB_DIR.parent.parent / "public" / "static"

# Icons and images served from public/static/. In
# production Caddy serves most of these itself; the routes exist so the app
# is complete when run on its own.
PUBLIC_FILES = {
    "/favicon.ico": "favicon.ico",
    "/favicon.png": "favicon-48x48.png",
    "/favicon-48x48.png": "favicon-48x48.png",
    "/favicon-192x192.png": "favicon-192x192.png",
    "/apple-touch-icon.png": "apple-touch-icon.png",
    "/site.webmanifest": "site.webmanifest",
    "/og-image.png": "og-image-1200x630.png",
    "/logo.png": "logo.png",
    "/logo-76.png": "logo-76.png",
    "/logo-512.png": "logo-512.png",
}


@asynccontextmanager
async def _lifespan(_: FastAPI):
    """Get the analysis processes ready while the site starts, and keep nothing of the accounts past its time."""
    limited.warm_up()
    # On the database alone: rows may be left from before sign-in was switched off.
    purge = asyncio.create_task(_clean_up_every_hour()) if os.environ.get(DB_ENV, "").strip() else None
    yield
    if purge:
        purge.cancel()


async def _clean_up_every_hour() -> None:
    """Delete what the accounts keep past its time: now, then at each full hour, midnight UTC included."""
    while True:
        try:
            await run_in_threadpool(_clean_up)
        except Exception:  # an unreadable database must not end the task
            logger.exception("Could not clean the accounts up")
        now = datetime.now(timezone.utc)
        next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        await asyncio.sleep((next_hour - now).total_seconds())


def _clean_up() -> None:
    """The links, sessions and accounts out of date, the analyses of the days before, the expired results."""
    accounts = AccountStore.from_env()
    accounts.purge()
    purge_history(accounts.path)


app = FastAPI(title="trustyfile", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)


# --- Static files -------------------------------------------------------------


def _public_file(name: str):
    path = PUBLIC_DIR / name

    def serve() -> FileResponse:
        return FileResponse(path, headers={"Cache-Control": "public, max-age=604800"})

    return serve


for _route, _name in PUBLIC_FILES.items():
    app.add_api_route(_route, _public_file(_name), methods=["GET"], include_in_schema=False)


# --- Pages, accounts, assets and API ------------------------------------------

# Before the mounts: the last one answers every address left.
for _page in (landing, pricing, scan, upload, results, feedback, batch, account):
    app.include_router(_page.router)
app.mount("/assets", StaticFiles(directory=WEB_DIR / "static"), name="assets")


async def _api_or_not_found(scope, receive, send) -> None:
    """
    What no route above matched: the JSON API, or a 404 page.

    /api/* belongs to the API application (src/web/api.py), which answers in
    JSON, errors included. Any other address is a person or a crawler on a
    page that does not exist: they get the usual card and an honest 404.
    """
    if scope["type"] != "http" or scope["path"].startswith("/api/"):
        await json_api.api(scope, receive, send)
        return
    await not_found_page(Request(scope, receive))(scope, receive, send)


app.mount("/", _api_or_not_found)
