"""The website's pages (src/web/app.py), driven in-process through TestClient.

No uvicorn and no network: the analyzer is built without the external checks
(INSEE, VIES, IBAN) and the VirusTotal lookup is stubbed. The document is the
committed sample invoice (public/static/demo/facture-exemple.pdf).
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
from datetime import timedelta
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import src.web.app as web_app
import src.web.documents as documents
import src.web.rendering as rendering
from src.accounts import MAIL_KEY_ENV
from src.analyzer import TrustyFileAnalyzer
from src.api_keys import DB_ENV as API_DB_ENV
from src.api_keys import FreeUse, KeyStore
from src.intake import MAX_PAGES
from src.web.store import TTLStore
from src.web.views.limit import limit_html

ROOT = Path(__file__).resolve().parent.parent
DEMO_PDF = ROOT / "public" / "static" / "demo" / "facture-exemple.pdf"


@pytest.fixture
def client(monkeypatch):
    """A client on an empty store, with every network call switched off."""
    monkeypatch.setattr(web_app, "store", TTLStore())
    monkeypatch.setattr(
        documents, "make_analyzer",
        lambda: TrustyFileAnalyzer(enable_external=False, enable_qr_scan=True),
    )
    monkeypatch.setattr(documents, "virustotal_lookup", lambda sha256: None)
    # follow_redirects off: the redirect itself is part of what is tested.
    return TestClient(web_app.app, follow_redirects=False)


def _upload(client: TestClient, *files: tuple[str, bytes], lang: str = "fr"):
    """POST the upload form with one or several (name, bytes) files."""
    parts = [("files", (name, data, "application/octet-stream")) for name, data in files]
    return client.post("/analyse", files=parts, data={"lang": lang})


def _pdf_with_pages(n: int) -> bytes:
    doc = fitz.open()
    for i in range(n):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1} - Facture 2026-{i:04d}, total 100,00 EUR")
    data = doc.tobytes()
    doc.close()
    return data


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buffer, format="JPEG")
    return buffer.getvalue()


def _analysed(client: TestClient, data: bytes | None = None, name: str = "facture.pdf") -> str:
    """Upload one PDF and return the path of its results page (/r/<token>)."""
    response = _upload(client, (name, data if data is not None else DEMO_PDF.read_bytes()))
    assert response.status_code == 303, response.text
    return response.headers["location"].split("?")[0]


# --------------------------------------------------------------------------
# Landing page and language
# --------------------------------------------------------------------------


def test_landing_is_french_by_default(client):
    response = client.get("/")
    assert response.status_code == 200
    assert '<html lang="fr"' in response.text
    assert 'id="tf-upload"' in response.text
    assert 'action="/analyse"' in response.text
    assert response.text.count("cloud.umami.is/script.js") == 1


def test_landing_in_english_by_path_query_and_browser(client):
    assert '<html lang="en"' in client.get("/en").text
    assert '<html lang="en"' in client.get("/?lang=en").text
    assert '<html lang="en"' in client.get("/", headers={"accept-language": "en-GB,en;q=0.9"}).text


def test_lang_parameter_wins_over_the_path_and_the_browser(client):
    response = client.get("/en?lang=fr", headers={"accept-language": "en"})
    assert '<html lang="fr"' in response.text


def test_header_links_the_guides_tools_api_and_the_other_language(client):
    page = client.get("/en").text
    assert '<html lang="en" data-theme="dark" data-themable>' in page
    assert 'href="/en/guides/"' in page and 'href="/en/guides/#outils"' in page
    assert 'href="/api/docs"' in page
    # The current language is plain text, the other one a link.
    assert '<span aria-current="true">EN</span>' in page
    assert '<a href="/?lang=fr" hreflang="fr" lang="fr">FR</a>' in page
    assert '<a href="/en" hreflang="en" lang="en">EN</a>' in client.get("/").text
    assert "?lang=en" not in client.get("/").text


def test_theme_toggle_only_on_pages_that_opt_in():
    """A page whose HTML still hard-codes dark colours must not offer light."""
    plain = rendering.render_page("message.html", "fr", body="").body.decode()
    assert "tf-theme-toggle" not in plain and "data-themable" not in plain
    themable = rendering.render_page("message.html", "fr", body="", themable=True).body.decode()
    assert 'data-themable' in themable and 'class="tf-chip tf-theme-toggle"' in themable
    assert 'localStorage.getItem("tf-theme")' in themable


def test_landing_is_indexable_and_carries_structured_data(client):
    """The landing page is what crawlers read: same head as the static copy."""
    text = client.get("/").text
    assert "noindex" not in text
    assert 'rel="canonical"' in text
    assert "application/ld+json" in text


@pytest.mark.parametrize("path", ["/index.html", "/r/", "/b/"])
def test_partial_addresses_redirect_home(client, path):
    response = client.get(path)
    assert response.status_code == 301
    assert response.headers["location"] == "/"


@pytest.mark.parametrize("path", ["/fr", "/fr/"])
def test_fr_stays_french_for_an_english_browser(client, path):
    response = client.get(path, headers={"accept-language": "en-US"})
    assert response.status_code == 301
    assert response.headers["location"] == "/?lang=fr"
    assert '<html lang="fr"' in client.get(response.headers["location"], headers={"accept-language": "en-US"}).text


def test_negotiated_pages_vary_on_accept_language(client):
    """/ answers French or English by browser: caches must key on the header."""
    vary = client.get("/").headers["vary"]
    assert "accept-language" in vary.lower()


def test_trailing_slash_is_one_page_not_two(client):
    response = client.get("/en/")
    assert response.status_code == 301
    assert response.headers["location"] == "/en"


def test_head_request_on_the_landing_page(client):
    assert client.head("/").status_code == 200


# chrome.css and app.css on every page, then each page's own stylesheet,
# linked from that page only. A new stylesheet must be added here, or the
# second test below fails.
SHARED_STYLESHEETS = {"chrome.css", "app.css"}
PAGE_STYLESHEETS = {"/": {"landing.css"}, "/tarifs": {"pricing.css"}, "/demo": {"results.css"},
                    "/compte": {"pricing.css", "account.css"}, "/page-qui-n-existe-pas": set()}


@pytest.mark.parametrize("path, sheets", PAGE_STYLESHEETS.items())
def test_a_page_links_the_shared_css_and_only_its_own_stylesheet(client, path, sheets, tmp_path, monkeypatch):
    monkeypatch.setenv(API_DB_ENV, str(tmp_path / "api.db"))  # /compte exists only with both
    monkeypatch.setenv(MAIL_KEY_ENV, "xkeysib-test")
    page = client.get(path).text
    linked = set(re.findall(r'href="/assets/([\w-]+\.css)\?v=', page))
    assert linked == SHARED_STYLESHEETS | sheets


def test_every_page_stylesheet_belongs_to_one_page():
    static = ROOT / "src" / "web" / "static"
    declared = set().union(*PAGE_STYLESHEETS.values())
    assert {p.name for p in static.glob("*.css")} - SHARED_STYLESHEETS == declared


@pytest.mark.parametrize("path, lang, price, other", [
    ("/tarifs", "fr", "2,99 €", '<a href="/en/pricing" hreflang="en" lang="en">EN</a>'),
    ("/en/pricing", "en", "€2.99", '<a href="/tarifs" hreflang="fr" lang="fr">FR</a>'),
])
def test_pricing_page_in_both_languages(client, path, lang, price, other):
    """The plans are shown, indexable, and the language toggle swaps pages."""
    page = client.get(path).text
    assert f'<html lang="{lang}"' in page
    assert price in page and "/assets/pricing.css?v=" in page
    assert f'rel="canonical" href="https://www.trustyfile.com{path}"' in page
    assert 'hreflang="x-default" href="https://www.trustyfile.com/tarifs"' in page
    assert other in page
    # A real title, and no level skipped: h1, h2 per plan group, h3 per card.
    assert re.search(r"<title>[^<]{40,60}</title>", page)
    assert [int(h) for h in re.findall(r"<h([1-6])", page)][:3] == [1, 2, 3]
    # Batch analysis is free for everyone: never sold as a paid feature.
    assert "Analyse par lot" not in page and "Batch analysis" not in page
    assert client.head(path).status_code == 200


def test_header_links_the_pricing_page(client):
    assert 'href="/tarifs"' in client.get("/").text
    assert 'href="/en/pricing"' in client.get("/en").text
    assert client.head("/en").status_code == 200


def test_unknown_address_is_an_honest_404_page(client):
    """A page for people, a 404 for crawlers; the API keeps answering JSON."""
    response = client.get("/no-such-page", headers={"accept-language": "en"})
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
    assert "Page not found" in response.text
    assert "Page introuvable" in client.get("/no-such-page").text
    api_miss = client.get("/api/v1/no-such-endpoint")
    assert api_miss.status_code == 404
    assert api_miss.headers["content-type"].startswith("application/json")


def test_static_assets_are_served(client):
    assert client.get("/assets/app.css").status_code == 200
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/assets/chrome.css").status_code == 200
    assert client.get("/assets/chrome.js").status_code == 200
    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/logo.png").headers["content-type"] == "image/png"


def test_the_json_api_is_still_mounted(client):
    assert client.get("/api/v1/health").json()["status"] == "ok"


# --------------------------------------------------------------------------
# One document: upload -> results page
# --------------------------------------------------------------------------


def test_upload_redirects_to_a_results_page(client):
    response = _upload(client, ("facture.pdf", DEMO_PDF.read_bytes()))
    # 303: the browser follows with a GET, so a reload never re-sends the file.
    assert response.status_code == 303
    assert response.headers["location"].startswith("/r/")
    assert response.headers["location"].endswith("?lang=fr")


def test_results_page_shows_the_verdict_and_is_not_indexed(client):
    page = client.get(_analysed(client))
    assert page.status_code == 200
    assert 'class="tf-card tf-score"' in page.text    # the score card
    assert 'id="tf-preview-img"' in page.text
    assert 'id="tf-feedback"' in page.text
    assert "noindex" in page.text


def test_results_page_follows_the_language(client):
    path = _analysed(client)
    french, english = client.get(path + "?lang=fr").text, client.get(path + "?lang=en").text
    assert '<html lang="fr"' in french
    assert '<html lang="en"' in english
    assert french != english


def test_two_invoice_numbers_read_as_a_sentence(client):
    """The page showed the raw list: "contient ['INV-2026-001', ...] numéros" (#175)."""
    with fitz.open() as doc:
        for number in ("INV-2026-002", "INV-2026-001"):
            doc.new_page().insert_text((72, 72), f"Facture n° {number}, total 100,00 EUR")
        path = _analysed(client, doc.tobytes())
    assert ("Le document contient 2 numéros de référence différents (INV-2026-001, INV-2026-002), "
            "ce qui est suspect.") in client.get(path + "?lang=fr").text
    assert ("The document contains 2 different reference numbers (INV-2026-001, INV-2026-002), "
            "which is suspicious.") in client.get(path + "?lang=en").text


def test_file_name_is_escaped(client):
    path = _analysed(client, name="<script>alert(1)</script>.pdf")
    assert "<script>alert(1)</script>" not in client.get(path).text


def test_preview_page_is_a_png(client):
    path = _analysed(client)
    image = client.get(f"{path}/page/1.png")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")
    # One visitor's document: never stored by a shared cache.
    assert image.headers["cache-control"].startswith("private")


def test_preview_page_out_of_range_is_404(client):
    path = _analysed(client)
    assert client.get(f"{path}/page/0.png").status_code == 404
    assert client.get(f"{path}/page/99.png").status_code == 404
    assert client.get("/r/unknown-token/page/1.png").status_code == 404


def test_report_download_matches_the_api_report(client, monkeypatch, tmp_path_factory):
    """The download and the API answer come from the same serializer."""
    path = _analysed(client, name="facture-exemple.pdf")
    download = client.get(f"{path}/report.json?lang=fr")
    assert download.status_code == 200
    assert download.headers["content-disposition"].startswith("attachment; filename=")
    # robots.txt lets crawlers fetch the demo's copy: the header keeps it out of the index.
    assert download.headers["x-robots-tag"] == "noindex"

    db = str(tmp_path_factory.mktemp("keys") / "api.db")
    monkeypatch.setenv(API_DB_ENV, db)
    secret, _ = KeyStore(db).create("tests", monthly_quota=10)
    api_answer = client.post(
        "/api/v1/analyze",
        files={"file": ("facture-exemple.pdf", DEMO_PDF.read_bytes(), "application/pdf")},
        params={"external": "false", "lang": "fr"},
        headers={"Authorization": f"Bearer {secret}"},
    )
    assert api_answer.status_code == 200, api_answer.text
    page_report, api_report = download.json(), api_answer.json()
    # The two analyses ran at different moments; everything else is equal.
    for report in (page_report, api_report):
        report.pop("analysed_at")
        report.pop("analysis_time_ms")
    assert page_report == api_report


def test_unknown_token_goes_back_to_the_upload_page(client):
    response = client.get("/r/no-such-token?lang=en")
    assert response.status_code == 303
    assert response.headers["location"] == "/?lang=en"
    assert client.get("/r/no-such-token/report.json").status_code == 404


def test_expired_document_goes_back_to_the_upload_page(client, monkeypatch):
    path = _analysed(client)
    assert client.get(path).status_code == 200
    # Fifteen minutes later nobody has read it: the store has forgotten it.
    monkeypatch.setattr(web_app.store, "ttl_s", -1)
    assert client.get(path).status_code == 303
    assert len(web_app.store) == 0


def test_empty_form_goes_back_to_the_upload_page(client):
    response = client.post("/analyse", data={"lang": "fr"})
    assert response.status_code == 303
    assert response.headers["location"] == "/?lang=fr"


# --------------------------------------------------------------------------
# Refused uploads: the error card
# --------------------------------------------------------------------------


def test_non_pdf_shows_the_error_card(client):
    response = _upload(client, ("notes.pdf", b"just some text, not a PDF"))
    assert response.status_code == 415
    assert "tf-page-message" in response.text
    assert len(web_app.store) == 0


def test_demo_report_json_answers_before_anyone_opens_the_demo(client):
    # A fresh process (after a deploy) has an empty store; crawlers fetch this URL directly.
    response = client.get("/r/demo/report.json?lang=en")
    assert response.status_code == 200
    assert response.json()["file"]["name"]


def test_too_many_pages_shows_the_error_card(client):
    response = _upload(client, ("long.pdf", _pdf_with_pages(MAX_PAGES + 1)))
    assert response.status_code == 422
    assert str(MAX_PAGES + 1) in response.text


def test_too_large_shows_the_error_card(client, monkeypatch):
    monkeypatch.setattr(web_app, "MAX_BYTES", 1000)
    response = _upload(client, ("big.pdf", DEMO_PDF.read_bytes()))
    assert response.status_code == 413
    assert len(web_app.store) == 0


def test_analysis_crash_shows_the_error_card_not_a_traceback(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(web_app, "analyse_item", boom)
    response = _upload(client, ("facture.pdf", DEMO_PDF.read_bytes()))
    assert response.status_code == 500
    assert "secret internal detail" not in response.text
    assert "Traceback" not in response.text


# --------------------------------------------------------------------------
# Photo: 2D-Doc scan only, never a score
# --------------------------------------------------------------------------


def test_photo_gets_a_scan_page_without_a_score(client):
    pytest.importorskip("pylibdmtx")
    response = _upload(client, ("photo.jpg", _jpeg()))
    assert response.status_code == 303
    page = client.get(response.headers["location"])
    assert page.status_code == 200
    assert 'tf-score' not in page.text                # no score card
    assert 'id="tf-feedback"' not in page.text


# --------------------------------------------------------------------------
# Sample document
# --------------------------------------------------------------------------


def test_demo_page_shows_the_sample_document(client):
    page = client.get("/demo")
    assert page.status_code == 200
    assert 'class="tf-card tf-score"' in page.text    # the score card
    # Analysed once, then kept under a fixed token whatever its age.
    assert web_app.store.get(web_app.DEMO_TOKEN).demo is True
    assert client.get("/r/demo/page/1.png").status_code == 200


# Bing's site scan flags a crawled page with no <h1> or no meta description.
@pytest.mark.parametrize("path", ["/", "/en", "/?lang=fr", "/?lang=en", "/demo?lang=fr", "/demo?lang=en"])
def test_crawled_pages_have_one_h1_and_a_meta_description(client, path):
    text = client.get(path).text
    assert text.count("<h1") == 1
    assert '<meta name="description" content="' in text


def test_landing_invites_to_the_sample_report(client):
    page = client.get("/?lang=fr").text
    assert "Essayez avec un exemple" in page
    assert 'href="/demo?lang=fr"' in page


def test_sample_report_has_one_link_to_analyse_another_document(client):
    page = client.get("/demo?lang=fr").text
    assert page.count("Nouvelle analyse") == 1
    assert "Analyser mon document" not in page


def test_real_report_offers_to_analyse_another_document(client):
    page = client.get(_analysed(client) + "?lang=fr").text
    assert "Nouvelle analyse" in page
    assert "Analyser mon document" not in page


# --------------------------------------------------------------------------
# Feedback
# --------------------------------------------------------------------------


def _feedback_rows(db: Path) -> list[tuple]:
    with sqlite3.connect(db) as connection:
        return connection.execute("SELECT rating, comment FROM feedback").fetchall()


def test_vote_then_comment_is_one_row(client, monkeypatch, tmp_path):
    db = tmp_path / "feedback.db"
    monkeypatch.setenv("TRUSTYFILE_FEEDBACK_DB", str(db))
    path = _analysed(client)

    assert client.post(f"{path}/feedback", json={"vote": "up"}).json() == {"ok": True}
    # A changed mind updates the row instead of adding one.
    assert client.post(f"{path}/feedback", json={"vote": "down"}).json() == {"ok": True}
    assert client.post(f"{path}/feedback", json={"comment": "faux positif"}).json() == {"ok": True}

    assert _feedback_rows(db) == [("down", "faux positif")]
    # A reload shows the vote again and no second comment box.
    page = client.get(path).text
    assert 'data-vote="down" data-sent="1"' in page
    assert 'aria-checked="true" aria-label="Thumbs down"' in page


def test_fresh_results_page_carries_no_vote(client):
    page = client.get(_analysed(client)).text
    assert 'data-vote="" data-sent=""' in page
    assert 'aria-checked="true"' not in page


def test_votes_on_the_sample_document_are_per_visitor(client, monkeypatch, tmp_path):
    """The sample document is shared: one visitor's vote must neither show
    on another's page nor overwrite another's row."""
    db = tmp_path / "feedback.db"
    monkeypatch.setenv("TRUSTYFILE_FEEDBACK_DB", str(db))
    assert client.get("/demo").status_code == 200

    first = client.post("/r/demo/feedback", json={"vote": "down"}).json()
    second = client.post("/r/demo/feedback", json={"vote": "up"}).json()
    assert first["ticket"] != second["ticket"]
    # The first visitor comments, then changes their mind: still their row.
    client.post("/r/demo/feedback", json={"comment": "pas clair", "ticket": first["ticket"]})
    again = client.post("/r/demo/feedback", json={"vote": "up", "ticket": first["ticket"]}).json()
    assert again["ticket"] == first["ticket"]

    rows = _feedback_rows(db)
    assert len(rows) == 2 and set(rows) == {("up", None), ("up", "pas clair")}
    # The page itself never carries anybody's vote.
    assert 'data-vote="" data-sent=""' in client.get("/demo").text


def test_uploaded_document_needs_no_ticket(client):
    path = _analysed(client)
    assert client.post(f"{path}/feedback", json={"vote": "up"}).json() == {"ok": True}


def test_feedback_rejects_what_it_does_not_understand(client):
    path = _analysed(client)
    assert client.post(f"{path}/feedback", json={"vote": "maybe"}).status_code == 400
    assert client.post(f"{path}/feedback", json=["up"]).status_code == 400
    assert client.post(f"{path}/feedback", content=b"not json").status_code == 400
    assert client.post("/r/no-such-token/feedback", json={"vote": "up"}).status_code == 404


# --------------------------------------------------------------------------
# Batch
# --------------------------------------------------------------------------


def test_several_files_land_on_the_batch_page(client):
    response = _upload(
        client,
        ("facture.pdf", DEMO_PDF.read_bytes()),
        ("notes.pdf", b"not a pdf"),
    )
    assert response.status_code == 303
    location = response.headers["location"]
    assert location.startswith("/b/")

    page = client.get(location)
    assert page.status_code == 200
    assert "facture.pdf" in page.text and "notes.pdf" in page.text
    # Only the analysed row can be opened.
    assert page.text.count("/open/") == 1


def test_batch_row_opens_its_results_page_with_a_way_back(client):
    location = _upload(
        client, ("a.pdf", DEMO_PDF.read_bytes()), ("b.pdf", _pdf_with_pages(1)),
    ).headers["location"]
    batch_path = location.split("?")[0]

    opened = client.get(f"{batch_path}/open/0?lang=fr")
    assert opened.status_code == 303
    target = opened.headers["location"]
    assert target.startswith("/r/") and f"from={batch_path.split('/')[-1]}" in target
    page = client.get(target)
    assert page.status_code == 200
    assert f'href="{batch_path}?lang=fr"' in page.text
    # Opening the same row twice reuses the same results page.
    assert client.get(f"{batch_path}/open/0?lang=fr").headers["location"] == target


def test_batch_row_that_failed_cannot_be_opened(client):
    location = _upload(
        client, ("a.pdf", DEMO_PDF.read_bytes()), ("notes.pdf", b"not a pdf"),
    ).headers["location"]
    batch_path = location.split("?")[0]
    assert client.get(f"{batch_path}/open/1").headers["location"].startswith(batch_path)
    assert client.get(f"{batch_path}/open/7").headers["location"].startswith(batch_path)


def test_batch_keeps_ten_files_and_says_so(client, monkeypatch):
    monkeypatch.setattr(web_app, "MAX_BATCH_FILES", 2)
    one_page = _pdf_with_pages(1)
    location = _upload(client, *[(f"doc{i}.pdf", one_page) for i in range(3)]).headers["location"]
    page = client.get(location).text
    assert "doc0.pdf" in page and "doc1.pdf" in page
    assert "doc2.pdf" not in page
    assert web_app.store.get(location.split("?")[0].split("/")[-1]).truncated is True


def test_the_free_plan_stops_the_website_and_the_api_together(client, monkeypatch):
    monkeypatch.setattr(web_app.json_api, "free_use", FreeUse(per_day=2))
    pdf = DEMO_PDF.read_bytes()
    # Neither a refused file nor the sample document counts.
    assert _upload(client, ("notes.pdf", b"not a pdf")).status_code == 415
    assert client.get("/demo").status_code == 200

    assert _upload(client, ("a.pdf", pdf)).status_code == 303
    from_the_api = client.post("/api/v1/analyze", files={"file": ("b.pdf", pdf)}, params={"external": "false"})
    assert from_the_api.status_code == 200, from_the_api.text

    refused = _upload(client, ("<b>c</b>.pdf", pdf))
    assert refused.status_code == 429
    assert "PDF gratuits du jour sont utilisés" in refused.text and "mailto:contact@trustyfile.com" in refused.text
    assert "&lt;b&gt;c&lt;/b&gt;.pdf" in refused.text and "<b>c</b>" not in refused.text
    assert "/assets/pricing.css?v=" in refused.text

    # Several files and nothing left: the same page, not a table where every row says no.
    several = _upload(client, ("d.pdf", pdf), ("e.pdf", pdf))
    assert several.status_code == 429 and "Vos 2 fichiers n'ont pas été analysés" in several.text


@pytest.mark.parametrize("error", [RuntimeError("boom"), web_app.limited.Stopped("over 30 s")])
def test_a_results_page_that_fails_does_not_count(client, monkeypatch, error):
    monkeypatch.setattr(web_app.json_api, "free_use", FreeUse(per_day=1))
    pdf = DEMO_PDF.read_bytes()
    with monkeypatch.context() as broken:
        def fail(*args, **kwargs):
            raise error

        broken.setattr(web_app, "to_document", fail)
        assert _upload(client, ("a.pdf", pdf)).status_code in (422, 500)
    assert _upload(client, ("a.pdf", pdf)).status_code == 303


@pytest.mark.parametrize("wait, text", [
    (timedelta(hours=8,minutes=31, seconds=5), "8 h 32 min"),
    (timedelta(hours=2), "2 h"),
    (timedelta(seconds=20), "1 min"),
])
def test_the_limit_page_says_how_long_to_wait(wait, text):
    for lang in ("fr", "en"):
        page = limit_html(["a.pdf"], 3, wait, lang)
        assert f"<strong>{text}</strong>" in page and "None" not in page  # None: a tool link that is gone


def test_a_batch_over_the_free_limit_analyses_what_is_left(client, monkeypatch):
    monkeypatch.setattr(web_app.json_api, "free_use", FreeUse(per_day=2))
    one_page = _pdf_with_pages(1)
    location = _upload(
        client, ("a.pdf", one_page), ("notes.pdf", b"not a pdf"), ("b.pdf", one_page), ("c.pdf", one_page),
    ).headers["location"]
    problems = [f.item.problem for f in web_app.store.get(location.split("?")[0].split("/")[-1]).files]
    assert problems == [None, "not_a_pdf", None, "free_limit"]
    assert "vos PDF gratuits du jour sont utilisés" in client.get(location).text
    report = client.get(location.split("?")[0] + "/report.json?lang=fr").text
    assert "FREE_LIMIT" in report


def test_batch_report_lists_every_row(client):
    location = _upload(
        client, ("a.pdf", DEMO_PDF.read_bytes()), ("notes.pdf", b"not a pdf"),
    ).headers["location"]
    report = client.get(location.split("?")[0] + "/report.json?lang=fr")
    assert report.status_code == 200
    assert report.headers["content-disposition"].startswith("attachment; filename=")
    assert "a.pdf" in report.text and "notes.pdf" in report.text
    json.loads(report.text)


def test_unknown_batch_goes_back_to_the_upload_page(client):
    assert client.get("/b/no-such-token").status_code == 303
    assert client.get("/b/no-such-token/report.json").status_code == 404


# --------------------------------------------------------------------------
# Before / after slider (the sample document is an edited file: its total
# went from 1 200 to 2 200 EUR in a second version)
# --------------------------------------------------------------------------


def test_sample_report_puts_the_before_after_bar_in_the_preview(client):
    page = client.get("/demo?lang=fr").text
    # One preview only: the "before" layer sits inside it, over the usual image.
    assert page.count('class="tf-preview') == 1
    assert 'src="/r/demo/page/1.png"' in page
    assert 'src="/r/demo/original/1.png"' in page
    assert 'data-pages="1"' in page
    assert "tf-ba-off" not in page
    assert "Soumis" in page and "Original récupéré" in page


def test_original_page_is_a_png(client):
    client.get("/demo")
    image = client.get("/r/demo/original/1.png")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert image.headers["cache-control"].startswith("private")


def test_original_of_unchanged_page_or_unknown_token_is_404(client):
    client.get("/demo")
    assert client.get("/r/demo/original/2.png").status_code == 404
    assert client.get("/r/demo/submitted/1.png").status_code == 404
    assert client.get("/r/unknown-token/original/1.png").status_code == 404


def test_single_version_upload_has_no_before_after_bar(client):
    response = _upload(client, ("one.pdf", _pdf_with_pages(1)))
    path = response.headers["location"].split("?")[0]
    assert "tf-ba" not in client.get(path).text
    assert client.get(f"{path}/original/1.png").status_code == 404


# --------------------------------------------------------------------------
# Optional document type on the upload form
# --------------------------------------------------------------------------


def test_landing_lists_the_guides_and_tools_it_is_given(client, monkeypatch):
    class Page:
        def __init__(self, slug, title):
            self.slug, self.title = slug, title

    monkeypatch.setattr(web_app, "GUIDES", {"en": [Page("g1", "Guide <one>")]})
    monkeypatch.setattr(web_app, "TOOLS", {"en": [Page("t1", "Tool")]})
    page = client.get("/en").text
    assert "/en/guides/g1" in page and "/en/tools/t1" in page
    assert "Guide &lt;one&gt;" in page
    # No guide, no tool: the folded link block disappears, the three steps stay.
    bare = client.get("/").text
    assert "tf-site-links" not in bare and "Déposez votre PDF" in bare


def test_landing_offers_the_document_type_picker(client):
    page = client.get("/?lang=fr").text
    # A dropdown: automatic detection first, so it is the default, then one
    # option per declarable type.
    picker = page.split('name="document_type"')[1].split("</select>")[0]
    assert re.findall(r'value="(\w*)"', picker) == ["", *web_app.DECLARABLE_TYPES]
    assert '<option value="">Détection automatique</option>' in picker
    assert '<option value="payslip">Fiche de paie</option>' in picker


def _upload_as(client, document_type: str):
    parts = [("files", ("one.pdf", _pdf_with_pages(1), "application/pdf"))]
    response = client.post("/analyse", files=parts, data={"lang": "fr", "document_type": document_type})
    path = response.headers["location"].split("?")[0]
    return client.get(f"{path}/report.json").json()["document_type"]


def test_declared_type_is_used_for_the_analysis(client):
    assert _upload_as(client, "payslip") == "payslip"


def test_unknown_declared_type_is_ignored(client):
    # Detected as an invoice: a value outside the list changes nothing.
    assert _upload_as(client, "scientific") == _upload_as(client, "")


def test_a_2d_doc_is_shown_under_the_verdict_not_folded(client, monkeypatch):
    # The signed barcode data is what a reader checks first: it sits in the
    # side column with the verdict, not in the folded checks at the bottom.
    import src.modules.twod_doc as twod_doc
    code = twod_doc.parse_twod_doc(
        "DC03FR000001234523450101" + "10" + "JEAN DUPONT" + twod_doc.GS
        + twod_doc.US + "SIG")
    monkeypatch.setattr(twod_doc, "PYLIBDMTX_AVAILABLE", True)
    monkeypatch.setattr(twod_doc, "scan_pdf_for_2d_doc", lambda path: [code])
    text = client.get(_analysed(client)).text
    panel = text.index("JEAN DUPONT")
    assert text.index('class="tf-card tf-score"') < panel < text.index('class="tf-feedback"')


def test_landing_offers_a_2d_doc_scan_that_opens_the_camera(client):
    # A second file input, images only: on a phone, capture opens the back
    # camera; the photo then goes through the existing 2D-Doc photo scan.
    page = client.get("/?lang=fr").text
    assert 'class="tf-dz-scan"' in page and "Scanner un 2D-Doc" in page
    assert re.search(r'<input id="tf-scan"[^>]*accept="image/\*"[^>]*capture="environment"', page)
    assert page.index('class="tf-dz-browse"') < page.index('class="tf-dz-scan"')
    assert "Scan a 2D-Doc" in client.get("/?lang=en").text
