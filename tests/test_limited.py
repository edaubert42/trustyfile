"""Time and memory limits of one analysis (src/web/limited.py), with real child
processes: alone, then through the page, the batch and the API."""

from __future__ import annotations

import json
import tempfile
import time
from functools import cache
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

import src.web.app as web_app
import src.web.documents as documents
from src.api_keys import DB_ENV, KeyStore
from src.modules.twod_doc import photo as twod_doc_photo
from src.web import limited
from src.web.api import analysis
from src.web.api.limits import MAX_CONCURRENT_ANALYSES, _analysis_slots
from src.web.store import TTLStore, store
from tests import limited_work

RUN = limited.run  # the real one: conftest.py replaces it in every test


@pytest.fixture(autouse=True)
def real_children(monkeypatch, tmp_path):
    """Real child processes, whose temp files would show up in tmp_path."""
    limited.warm_up()
    RUN(int, 30)  # the fork server is ready, and made its own temp folder
    monkeypatch.setattr(limited, "run", RUN)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@cache
def _pdf() -> bytes:
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), "Facture 2026-0001, total 100,00 EUR")
        return doc.tobytes()


def _slots_free() -> int:
    slots = _analysis_slots
    taken = 0
    while slots.acquire(blocking=False):
        taken += 1
    for _ in range(taken):
        slots.release()
    return taken


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


# --------------------------------------------------------------------------
# One child
# --------------------------------------------------------------------------


def test_the_result_comes_back():
    assert limited.run(sorted, 30, [2, 1], reverse=True) == [2, 1]


def test_a_stuck_c_call_is_stopped():
    started = time.monotonic()
    with pytest.raises(limited.Stopped, match="over 0.5 s"):
        limited.run(limited_work.hold_the_lock, 0.5)
    assert time.monotonic() - started < 10


def test_too_much_memory_is_stopped(monkeypatch):
    monkeypatch.setattr(limited, "MAX_MEMORY_BYTES", 400 << 20)
    with pytest.raises(limited.Stopped, match="over 400 MB"):
        limited.run(limited_work.grow, 30)


def test_a_dead_child_is_stopped_not_waited_for():
    with pytest.raises(limited.Stopped, match="died"):
        limited.run(limited_work.die, 30)


def test_an_answer_too_big_is_refused(monkeypatch):
    monkeypatch.setattr(limited, "MAX_ANSWER_BYTES", 1000)
    with pytest.raises(limited.Stopped):
        limited.run(bytes, 30, 2000)


def test_a_crash_carries_the_child_traceback():
    with pytest.raises(RuntimeError, match="module exploded"):
        limited.run(limited_work.crash, 30)


def test_a_stopped_child_leaves_no_file_and_no_program(tmp_path, tmp_path_factory):
    pid_file = tmp_path_factory.mktemp("pid") / "pid"
    with pytest.raises(limited.Stopped):
        limited.run(limited_work.leave_a_file_and_a_program, 2, str(pid_file))
    assert list(tmp_path.iterdir()) == []
    time.sleep(0.2)
    assert not _alive(int(pid_file.read_text()))


# --------------------------------------------------------------------------
# The page, the batch and the API
# --------------------------------------------------------------------------


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setattr(store, "__dict__", vars(TTLStore()))
    return TestClient(web_app.app, follow_redirects=False)


@pytest.fixture
def key_store(monkeypatch, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("keys") / "api.db")
    monkeypatch.setenv(DB_ENV, path)
    return KeyStore(path)


def _call_api(store: KeyStore) -> tuple[object, int]:
    """POST the PDF; the answer, and the quota units the key has used."""
    secret, key = store.create("tests", monthly_quota=5)
    response = TestClient(web_app.app).post(
        "/api/v1/analyze", params={"external": "false"},
        files={"file": ("facture.pdf", _pdf(), "application/pdf")},
        headers={"Authorization": f"Bearer {secret}"},
    )
    return response, store.quota(key).used


@pytest.mark.parametrize("lang, title", [("fr", "Document trop complexe"), ("en", "Document too complex")])
def test_page_says_the_analysis_was_stopped(site, monkeypatch, tmp_path, lang, title):
    monkeypatch.setattr(limited, "ANALYSIS_LIMIT_S", 0)
    response = site.post("/analyse", files={"files": ("facture.pdf", _pdf())}, data={"lang": lang})
    assert response.status_code == 422
    assert title in response.text
    assert _slots_free() == MAX_CONCURRENT_ANALYSES
    assert list(tmp_path.iterdir()) == []


def test_page_says_it_when_only_the_view_is_too_slow(site, monkeypatch):
    monkeypatch.setattr(documents, "_read_view", limited_work.hold_the_lock)
    monkeypatch.setattr(limited, "DISPLAY_LIMIT_S", 0.5)
    response = site.post("/analyse", files={"files": ("facture.pdf", _pdf())}, data={"lang": "fr"})
    assert response.status_code == 422
    assert "Document trop complexe" in response.text


def test_page_says_a_photo_scan_was_stopped(site, monkeypatch, tmp_path):
    monkeypatch.setattr(twod_doc_photo, "scan_photo", limited_work.hold_the_lock)
    monkeypatch.setattr(limited, "DISPLAY_LIMIT_S", 0.5)
    response = site.post("/analyse", files={"files": ("photo.jpg", b"\xff\xd8\xff\xe0")}, data={"lang": "fr"})
    assert response.status_code == 422
    assert "Document trop complexe" in response.text
    assert _slots_free() == MAX_CONCURRENT_ANALYSES
    assert list(tmp_path.iterdir()) == []


def test_a_photo_is_read_in_a_child(site, tmp_path):
    pytest.importorskip("pylibdmtx")
    from tests.test_twod_doc_photo import _SIGNED_HEADER, _SIGNED_MESSAGE, _jpeg_bytes, _photo

    photo = _jpeg_bytes(_photo(_SIGNED_HEADER + _SIGNED_MESSAGE))
    page = site.post("/analyse", files={"files": ("photo.jpg", photo)}).headers["location"]
    assert "JEAN DUPONT" in site.get(page).text
    assert list(tmp_path.iterdir()) == []


def test_batch_says_it_on_the_row(site, monkeypatch):
    monkeypatch.setattr(limited, "ANALYSIS_LIMIT_S", 0)
    files = [("files", (name, _pdf())) for name in ("a.pdf", "b.pdf")]
    page = site.post("/analyse", files=files, data={"lang": "fr"}).headers["location"]
    assert site.get(page).text.count("Trop complexe : analyse arrêtée.") == 2
    report = site.get(page.replace("?", "/report.json?")).json()
    assert [d["error"]["code"] for d in report["documents"]] == ["TOO_COMPLEX"] * 2
    assert _slots_free() == MAX_CONCURRENT_ANALYSES


def test_opening_a_batch_row_says_it_too(site, monkeypatch):
    files = [("files", (name, _pdf())) for name in ("a.pdf", "b.pdf")]
    token = site.post("/analyse", files=files).headers["location"].split("?")[0]
    monkeypatch.setattr(documents, "_read_view", limited_work.hold_the_lock)
    monkeypatch.setattr(limited, "DISPLAY_LIMIT_S", 0.5)
    response = site.get(f"{token}/open/0?lang=en")
    assert response.status_code == 422
    assert "Document too complex" in response.text


@pytest.mark.parametrize("step, limit", [("page_count", "DISPLAY_LIMIT_S"), ("_run_analysis", "ANALYSIS_LIMIT_S")])
def test_api_refuses_and_spends_no_quota(key_store, monkeypatch, step, limit):
    monkeypatch.setattr(analysis, step, limited_work.hold_the_lock)
    monkeypatch.setattr(limited, limit, 0.5)
    response, used = _call_api(key_store)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "TOO_COMPLEX"
    assert used == 0
    assert _slots_free() == MAX_CONCURRENT_ANALYSES


def test_a_child_gives_the_same_report_as_a_plain_call(key_store):
    response, used = _call_api(key_store)
    assert response.status_code == 200, response.text
    assert used == 1
    plain = json.loads(analysis._run_analysis(
        _pdf(), filename="facture.pdf", lang="fr", external=False, document_type=None))
    report = response.json()
    for one in (plain, report):
        one.pop("analysed_at")
        one.pop("analysis_time_ms")
    assert report == plain


def test_a_normal_upload_and_its_preview_go_through_children(site, tmp_path):
    page = site.post("/analyse", files={"files": ("facture.pdf", _pdf())}).headers["location"].split("?")[0]
    assert site.get(page).status_code == 200
    assert site.get(f"{page}/page/1.png").content.startswith(b"\x89PNG")
    assert list(tmp_path.iterdir()) == []
