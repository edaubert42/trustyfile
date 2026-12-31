"""
Programmatic API (roadmap #13).

One endpoint does the work: ``POST /api/v1/analyze`` takes a PDF (multipart
field ``file``) and answers with the JSON report from ``src/report.py`` — the
same bytes the results page offers for download, so a script and a person
reading the page see one schema (``schema_version`` inside the body).

This file puts the API together: ``analysis.py`` holds the routes a customer calls,
``admin.py`` the owner's, ``docs.py`` the reference page.

How it is deployed: this app is mounted inside the website's application
(``src/web/app.py``), which uvicorn serves on 127.0.0.1:8000 (``start.sh``);
Caddy proxies to it and caps request bodies at the edge (``Caddyfile``).

Why the guards:
- The limits (10 MB, 20 pages, PDF only) are the ones the UI enforces and the
  disclaimer promises; here they are explicit status codes rather than an
  error card: 413, 422, 415.
- The process is shared with the website's pages and an analysis is CPU
  bound. A concurrency cap answers 503 at once when every slot is busy rather
  than queueing work that would slow the pages for everyone; a per-key rate
  limit keeps one script from monopolising the slots.
- An analysis runs in a child process, stopped over 60 s or 1.5 GB (422): see
  src/web/limited.py.
- The upload lives on disk only for the duration of the analysis (the
  analyzer takes a path) and is unlinked in a ``finally`` — the same "not
  retained" promise the UI makes.
- A call carries an API key (``Authorization: Bearer tf_live_...``) or none: the free
  plan, a few analyses a day per client address, shared with the website. Two kinds of
  key: the one a person creates in "My account" takes from the analyses of the day of the
  account (``src/accounts.py``); the one the owner makes by hand, through the
  ``/api/v1/admin/keys`` routes (``admin.py``), has a monthly quota
  (``src/api_keys.py``). Only successful analyses count.

Run locally:
    TRUSTYFILE_API_DB=/tmp/api.db TRUSTYFILE_ADMIN_TOKEN=dev \
        uvicorn src.web.api:api --host 127.0.0.1 --port 8000
    curl -u admin:dev -H 'Content-Type: application/json' \
        -d '{"name": "me", "monthly_quota": 100}' http://127.0.0.1:8000/api/v1/admin/keys
    curl -H "Authorization: Bearer tf_live_..." -F file=@invoice.pdf \
        "http://127.0.0.1:8000/api/v1/analyze?lang=fr"
"""

from __future__ import annotations

from fastapi import FastAPI

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.report import SCHEMA_VERSION
from src.web.api import admin, analysis, docs
from src.web.api.docs import OPENAPI_URL
from src.web.api.errors import ACCOUNT_URL

api = FastAPI(
    title="trustyfile API",
    version=f"1.{SCHEMA_VERSION}",
    description=(
        "Upload one PDF, get back the trustyfile analysis report: band, trust score, "
        "per-module findings and the FR/EN verdict. Same schema as the JSON download "
        "on the results page (`schema_version` in the body). Documents are analysed "
        "in memory and on a temporary file that is deleted when the answer is sent; "
        "nothing is retained.\n\n"
        f"Without a key, {FREE_PER_DAY} analysis a day is free. For more, send an API key as "
        "`Authorization: Bearer tf_live_...`. "
        f"[Create one in your free account]({ACCOUNT_URL}): it gives {ACCOUNT_PER_DAY} analyses a day (UTC), "
        "website and API together. For more than that, write to contact@trustyfile.com: we make a key with a "
        "monthly quota (calendar month, UTC). Only successful analyses count. Each answer to `/api/v1/analyze` carries "
        "`X-Quota-Limit`, `X-Quota-Remaining` and `X-Quota-Reset`; "
        "`GET /api/v1/usage` gives the same figures without spending one."
    ),
    # FastAPI's own docs page is replaced by the one of docs.py.
    docs_url=None,
    openapi_url=OPENAPI_URL,
    redoc_url=None,
)

for _part in (docs, analysis, admin):
    api.include_router(_part.router)
