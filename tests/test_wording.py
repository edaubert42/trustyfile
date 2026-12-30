"""Small wording of the results and the errors, in French and English (issue 402)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import fitz
import pytest
from PIL import Image

from src.analyzer import TrustyFileAnalyzer
from src.i18n import translate
from src.models import Flag
from src.summary import generate_rich_summary, get_flag_sentence
from src.web.views import details, findings, properties, verdict
from src.web.views.common import short_software, tool_label
from tests.test_web_pages import _upload, client  # noqa: F401

LANGS = ["fr", "en"]
CHROME = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
          "HeadlessChrome/1.0 Safari/537.36")


def _analyse(tmp_path: Path, doc: fitz.Document, **save):
    path = tmp_path / "file.pdf"
    doc.save(path, **save)
    return TrustyFileAnalyzer().analyze(str(path))


# --- A scan, or only too little text ------------------------------------------


@pytest.mark.parametrize("lang, expected", [("fr", "Ce document ne peut pas être vérifié."),
                                            ("en", "This document cannot be verified.")])
def test_a_blank_page_is_not_called_a_scan(tmp_path, lang, expected):
    doc = fitz.open()
    doc.new_page().draw_rect(fitz.Rect(50, 50, 200, 200))
    result = _analyse(tmp_path, doc)

    summary = generate_rich_summary(result, lang=lang)
    coverage = next(f for m in result.modules for f in m.flags if f.code == "COVERAGE_NO_TEXT_LAYER")

    assert summary.verdict == expected
    assert "scan" not in get_flag_sentence(coverage, lang).lower()


@pytest.mark.parametrize("lang, expected", [("fr", "Ce scan ne peut pas être vérifié."),
                                            ("en", "This scan cannot be verified.")])
def test_a_page_that_is_a_picture_is_still_called_a_scan(tmp_path, lang, expected):
    picture = io.BytesIO()
    Image.new("RGB", (300, 400), "white").save(picture, "PNG")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, stream=picture.getvalue())

    assert generate_rich_summary(_analyse(tmp_path, doc), lang=lang).verdict == expected


# --- A format that is not accepted, a password --------------------------------


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("name, data", [("photo.heic", b"\x00\x00\x00\x18ftypheic" + bytes(40)),
                                        ("photo.webp", b"RIFF\x00\x00\x00\x00WEBPVP8 " + bytes(40))])
def test_another_image_format_is_told_what_is_accepted(client, lang, name, data):  # noqa: F811
    response = _upload(client, (name, data), lang=lang)

    assert response.status_code == 415
    assert all(word in response.text for word in ("PDF", "JPEG", "PNG"))


@pytest.mark.parametrize("lang, ask", [("fr", "Envoyez une copie sans mot de passe."),
                                       ("en", "Send a copy without the password.")])
def test_a_protected_file_asks_for_a_copy_without_password(tmp_path, lang, ask):
    doc = fitz.open()
    doc.new_page().insert_text((50, 50), "Some text")
    result = _analyse(tmp_path, doc, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")
    summary = generate_rich_summary(result, lang=lang)
    flag = result.modules[0].flags[0]

    assert summary.verdict.endswith(ask)
    assert get_flag_sentence(flag, lang).endswith(ask)


# --- The browser's name ---------------------------------------------------------


@pytest.mark.parametrize("name, short", [
    (CHROME, "Chrome"),
    ("Mozilla/5.0 (Macintosh) AppleWebKit/605.1 (KHTML, like Gecko) Version/1.0 Safari/605.1", "Safari"),
    ("Mozilla/5.0 (Windows NT 10.0; rv:1.0) Gecko/20100101 Firefox/1.0", "Firefox"),
    (CHROME + " Edg/1.0", "Edge"),
    ("Microsoft Word", "Microsoft Word"),
])
def test_a_browser_is_shown_by_its_name(name, short):
    assert short_software(name) == short


@pytest.mark.parametrize("lang", LANGS)
def test_created_with_shows_the_browser_only(tmp_path, lang):
    doc = fitz.open()
    doc.new_page().insert_text((50, 50), "A letter with enough text to be read by the checks. " * 3)
    doc.set_metadata({"creator": CHROME, "producer": "Skia/PDF"})
    result = _analyse(tmp_path, doc)
    from src.web.viewmodel import build_document_view
    view = build_document_view(str(tmp_path / "file.pdf"), result, "file.pdf")

    rows = properties.file_properties_html(view, lang)

    assert f'title="{CHROME}">Chrome</span>' in rows
    assert "Chrome" in tool_label(f"{CHROME} → modified with Word", lambda key: translate(key, lang))


# --- The number of checks -------------------------------------------------------


@pytest.mark.parametrize("lang", LANGS)
def test_the_fold_title_counts_the_checks_that_ran(tmp_path, lang):
    doc = fitz.open()
    doc.new_page().insert_text((50, 50), "A letter with enough text to be read by the checks. " * 3)
    result = _analyse(tmp_path, doc)
    from src.web.viewmodel import build_document_view
    view = build_document_view(str(tmp_path / "file.pdf"), result, "file.pdf")
    checks = [("metadata", "ok", 0), ("fonts", "warn", 1), ("payslip", "na", 0)]

    fold = details.all_details_html(result, view, checks, lang)

    assert translate("n_checks_done", lang).format(n=2) in fold


# --- French numbers and plurals -------------------------------------------------


def _flag(code: str, **kept) -> Flag:
    return Flag("low", code, "m", details=kept)


@pytest.mark.parametrize("hours, fr, en", [
    (1.8, "1,8 h après", "1.8h after"),
    (30, "1 jour après", "1 day after"),
    (72, "3 jours après", "3 days after"),
    (1 / 60, "1 minute après", "1 minute after"),
])
def test_the_time_since_creation_is_written_properly(hours, fr, en):
    flag = _flag("META_DOCUMENT_MODIFIED", time_difference_hours=hours)

    assert fr in get_flag_sentence(flag, "fr")
    assert en in get_flag_sentence(flag, "en")


@pytest.mark.parametrize("code, key", [("STRUCT_EMBEDDED_FILES", "file_count"),
                                       ("STRUCT_ACROFORM_DETECTED", "total_count"),
                                       ("IMAGES_EXCESSIVE_COUNT", "page_count")])
@pytest.mark.parametrize("lang", LANGS)
def test_counts_have_no_bracketed_plural(code, key, lang):
    for number in (1, 3):
        assert "(s)" not in get_flag_sentence(_flag(code, **{key: number}), lang)


@pytest.mark.parametrize("number, ending", [
    (1, "1 fichier embarqué, qui pourrait être malveillant."),
    (3, "3 fichiers embarqués, qui pourraient être malveillants."),
])
def test_the_french_verb_agrees_with_the_number_of_attachments(number, ending):
    flag = _flag("STRUCT_EMBEDDED_FILES", file_count=number)

    assert get_flag_sentence(flag, "fr").endswith(ending)


def test_no_translation_has_a_bracketed_plural():
    for lang in LANGS:
        texts = json.loads(Path(f"src/translations/{lang}.json").read_text(encoding="utf-8"))
        assert not [text for text in texts.values() if "(s)" in text]


@pytest.mark.parametrize("lang, size", [("fr", "11,0 Mo"), ("en", "11.0 MB")])
def test_the_size_of_a_refused_file_uses_the_language_decimal(client, lang, size):  # noqa: F811
    response = _upload(client, ("big.pdf", b"%PDF" + bytes(11 * 1024 * 1024)), lang=lang)

    assert size in response.text


# --- Remarks about invoices -------------------------------------------------------


@pytest.mark.parametrize("code", ["META_SUSPICIOUS_PRODUCER", "META_IMAGE_EDITOR", "FONTS_EXCESSIVE_DIVERSITY",
                                  "IMAGES_NO_IMAGES", "STRUCT_JAVASCRIPT_DETECTED"])
@pytest.mark.parametrize("lang", LANGS)
def test_a_finding_of_any_document_does_not_speak_of_invoices(code, lang):
    sentence = get_flag_sentence(_flag(code, detected_tool="x", font_count=12), lang).lower()

    assert "invoic" not in sentence and "factur" not in sentence
