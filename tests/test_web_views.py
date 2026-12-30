"""Tests for the HTML views (src/web/views/) and the per-document view model.

The views are plain functions: data and a language in, an HTML string out.
That is what these tests rely on: no Streamlit, no browser.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.analyzer import TrustyFileAnalyzer
from src.batch import BatchItem
from src.i18n import translate
from src.models import AnalysisResult, Flag, ModuleResult
from src.summary import AnalysisSummary, generate_rich_summary, get_flag_sentence, top_reasons
from src.web.key_facts import Fact, key_facts
from src.web.viewmodel import (DocumentView, _editor_name, build_document_view,
                                doubtful_properties, module_checks)
from src.web.views import batch as batch_views
from src.web.views import details, errors, findings, properties, verdict
from src.web.views.common import esc
from src.web.virustotal import check_virustotal

DEMO = Path(__file__).resolve().parent.parent / "public" / "static" / "demo" / "facture-exemple.pdf"
HOSTILE = '<img src=x onerror="alert(1)">'


@pytest.fixture(scope="module")
def demo():
    """The sample invoice, analysed once: (result, view)."""
    result = TrustyFileAnalyzer(enable_external=False).analyze(str(DEMO))
    return result, build_document_view(str(DEMO), result, DEMO.name)


def test_view_model_gathers_what_the_page_shows(demo):
    result, view = demo
    assert view.file_name == DEMO.name
    assert view.file_hash == result.file_hash
    assert view.page_count >= 1
    assert view.all_flags, "the sample invoice is tampered: it has findings"
    assert view.virustotal is None          # no lookup function given


def test_view_model_calls_the_virustotal_lookup_once_with_the_hash(demo):
    result, _ = demo
    seen = []
    view = build_document_view(str(DEMO), result, DEMO.name,
                               virustotal_lookup=lambda sha: seen.append(sha) or {"status": "clean"})
    assert seen == [result.file_hash]
    assert view.virustotal == {"status": "clean"}


def test_doubtful_properties_name_the_rows_and_why(demo):
    _, view = demo
    # The sample was modified 18 days after its creation, in iLovePDF.
    assert doubtful_properties(view) == {
        "label_modification_date": ("prop_reason_days_after", {"days": 18}),
        "label_producer": ("prop_reason_META_ONLINE_CONVERTER", {}),
    }
    flagged = DocumentView(**{**view.__dict__, "virustotal": {"status": "malicious"}})
    doubts = doubtful_properties(flagged)
    assert doubts["label_virustotal"] == ("prop_reason_vt_malicious", {})
    for reason, _ in doubts.values():   # every reason has its sentence
        assert translate(reason, "fr") != reason and translate(reason, "en") != reason


def test_a_later_date_the_analysis_explained_raises_no_doubt(demo):
    _, view = demo
    explained = [Flag(severity="low" if f.code == "META_DOCUMENT_MODIFIED" else f.severity, code=f.code, message=f.message)
                 for f in view.all_flags]
    assert "label_modification_date" not in doubtful_properties(DocumentView(**{**view.__dict__, "all_flags": explained}))


def test_module_checks_rank_the_worst_first_and_skip_bookkeeping():
    result = AnalysisResult(file_hash="h", trust_score=50, risk_level="MEDIUM", modules=[
        ModuleResult("analysis", flags=[Flag("high", "X", "x")]),
        ModuleResult("fonts", confidence=0.3),
        ModuleResult("metadata", flags=[Flag("low", "META_A", "a")]),
        ModuleResult("structure"),
        ModuleResult("overlay", flags=[Flag("critical", "O", "o"), Flag("low", "P", "p")]),
    ])
    assert module_checks(result) == [
        ("overlay", "bad", 2), ("metadata", "warn", 1), ("structure", "ok", 0),
        ("fonts", "na", 0), ("payslip", "na", 0), ("identity", "na", 0),
    ]


def test_editor_name_is_read_from_the_last_revision():
    assert _editor_name({"diffs": [{"to_tool": "Word → modified with iLovePDF"}]}) == "iLovePDF"
    assert _editor_name({"diffs": [{"to_tool": "Word"}]}) is None
    assert _editor_name({"diffs": []}) is None


def test_virustotal_without_a_key_makes_no_call():
    assert check_virustotal("abc", None) is None
    assert check_virustotal("abc", "") is None


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_results_views_render_in_both_languages(demo, lang):
    result, view = demo
    summary = generate_rich_summary(result, lang=lang)

    facts = key_facts(result, view, lang)
    top = verdict.hero_html(result, view, summary, facts, lang, demo=True)
    assert f"<b>{result.trust_score}</b>" in top and translate("demo_meta", lang) in top
    assert top.count('class="tf-fact"') == len(facts) == 4

    reasons = findings.reasons_html(result, view, lang)
    assert translate("why_label", lang) in reasons

    props = properties.file_properties_html(view, lang)
    assert result.file_hash in props

    checks = module_checks(result)
    fold = details.all_details_html(result, view, checks, lang)
    assert fold.startswith('<details class="tf-all-details"')
    assert all(esc(translate(f"check_{name}", lang)) in fold for name, _, _ in checks)
    assert translate("detail_points_title", lang) in fold


def test_the_fold_says_only_what_the_reasons_did_not(demo):
    result, view = demo
    points = details.other_points_html(view, result.band, "fr")
    assert points.count("<li>") == len(view.all_flags) - len(view.reasons) > 0
    assert not any(esc(get_flag_sentence(flag, "fr")) in points for flag in view.reasons)
    only_reasons = DocumentView(**{**view.__dict__, "all_flags": view.reasons})
    assert details.other_points_html(only_reasons, result.band, "fr") == ""


def test_the_fold_does_not_repeat_a_reason_that_stands_for_several_findings(demo):
    result, view = demo
    flags = [Flag("high", "A", "same", {"page": 0, "bbox": (x, 0, x + 5, 5)}) for x in (0, 10)]
    merged = DocumentView(**{**view.__dict__, "all_flags": flags, "reasons": top_reasons(flags)})
    assert findings.reasons_html(result, merged, "fr").count('class="tf-reason"') == 1
    assert details.other_points_html(merged, result.band, "fr") == ""


def test_the_fold_does_not_say_again_that_a_document_is_a_scan(demo):
    _, view = demo
    flags = [Flag("medium", "COVERAGE_NO_TEXT_LAYER", "m"), Flag("low", "IMAGES_IMAGE_ONLY_PDF", "m")]
    scan = DocumentView(**{**view.__dict__, "all_flags": flags, "reasons": []})
    assert details.other_points_html(scan, "UNVERIFIABLE", "fr") == ""
    # With another band the reasons say nothing of the scan: the fold does.
    assert details.other_points_html(scan, "MEDIUM", "fr").count("<li>") == 2


def test_the_fold_shows_what_was_verified_and_escapes_it():
    def rows(**modules):
        result = AnalysisResult(file_hash="h", trust_score=50, risk_level="MEDIUM", modules=[
            ModuleResult(name, details=found) for name, found in modules.items()])
        return details.verified_rows(result, "en")

    assert rows() == rows(external={}, identity={"mrz_found": False}) == []
    assert rows(
        external={"verified_companies": [{"name": HOSTILE, "siret": "12345678200010", "status": "closed"}],
                  "verified_ibans": [{"iban": "FR7630006000011234567890189", "valid": True, "bank_name": None}]},
        identity={"mrz_found": True, "name": "DURAND CAMILLE", "date_of_birth": "1990-02-28", "expiry_date": "?"},
    ) == [
        ("Company", f"{esc(HOSTILE)}, SIRET 12345678200010, Closed"),
        ("Bank account", "FR76 3000 6000 0112 3456 7890 189, Valid"),
        ("Name", "DURAND CAMILLE"), ("Date of birth", "28/02/1990"), ("Expiry", "?"),
    ]


def test_a_version_with_many_changes_folds_the_rest(demo):
    _, view = demo
    diff = {"to_version": 2, "changes": [{"page": 1, "removed": [], "added": [f"line {n}" for n in range(5)]}]}
    changed = DocumentView(**{**view.__dict__, "history": {"version_count": 2, "diffs": [diff]}})
    shown, folded = findings.history_html(changed, "en").split("<details>")
    assert (shown.count("tf-change"), folded.count("tf-change")) == (3, 2)


@pytest.mark.parametrize("band, codes, headline, sub", [
    ("SUSPICIOUS", ["META_ONLINE_CONVERTER"], "Do not rely on this document.", "Ask the issuer for the original."),
    ("GENUINE", [], "V.", "No issues found."),
    ("GENUINE", ["META_VIRTUAL_PRINTER"], "V.", None),                 # a point was found: it is listed below
    ("GENUINE", ["TWOD_DOC_SIGNATURE_VALID"], "V.", "Its 2D-Doc code is signed and matches the page."),
    ("UNVERIFIABLE", ["COVERAGE_NO_TEXT_LAYER"], "V.", "Ask the issuer for the original PDF."),
])
def test_the_verdict_says_no_more_than_the_analysis(demo, band, codes, headline, sub):
    _, view = demo
    flags = [Flag(severity="low", code=code, message="m") for code in codes]
    result = AnalysisResult(file_hash="h", trust_score=0 if band == "UNVERIFIABLE" else 90, risk_level="LOW",
                            modules=[], analysis_time_ms=1, band=band, document_type="invoice")
    top = verdict.hero_html(result, DocumentView(**{**view.__dict__, "all_flags": flags}),
                            AnalysisSummary("V.", []), [], "en")
    assert f"<h1>{headline}</h1>" in top
    assert (f'<p class="tf-verdict-sub">{sub}</p>' in top) if sub else "tf-verdict-sub" not in top
    assert ("/ 100" in top) == (band != "UNVERIFIABLE")    # a scan has no score, and never shows a 0


def test_a_line_never_ends_inside_a_value():
    out = findings._reason(1, "T", "« 1 025,00 € » a été cachée le 4 novembre")
    assert "«\u00a01\u00a0025,00\u00a0€\u00a0» a été cachée le 4 novembre" in out


def test_the_file_line_says_the_type_when_known_and_the_whole_name():
    def line(document_type):
        return verdict._file_line("facture-energie.pdf", document_type, lambda key: key)
    assert line("invoice").startswith('<p class="tf-verdict-file"><span class="tf-pill">doctype_invoice</span>')
    assert "tf-pill" not in line("unknown")
    assert 'title="facture-energie.pdf"><span>facture</span><span>-energie.pdf</span>' in line("unknown")


def test_a_scan_is_its_own_reason():
    scan = Flag(severity="medium", code="COVERAGE_NO_TEXT_LAYER", message="m")
    out = findings.reasons_html(SimpleNamespace(band="UNVERIFIABLE", document_type="unknown"),
                                SimpleNamespace(reasons=[], all_flags=[scan]), "en")
    assert out.count('class="tf-reason"') == 1 and translate("scan_reason", "en") in out


def test_clean_checks_lists_only_the_checks_that_found_nothing():
    checks = [("overlay", "bad", 1), ("fonts", "ok", 0), ("payslip", "na", 0)]
    out = findings.clean_checks_html(checks, "en")
    assert out.count("<li>") == 1 and translate("check_fonts", "en") in out and "1 check " in out
    assert findings.clean_checks_html(checks[:1], "en") == ""


def test_file_properties_escape_what_the_pdf_controls(demo):
    """File name, producer and signer come from the upload: never raw HTML."""
    result, view = demo
    hostile = DocumentView(**{**view.__dict__, "file_name": HOSTILE,
                              "signature_info": HOSTILE, "editor_name": HOSTILE})
    out = properties.file_properties_html(hostile, "en")
    top = verdict.hero_html(result, hostile, AnalysisSummary(HOSTILE, []), [Fact(HOSTILE, HOSTILE, HOSTILE)], "en")
    for html in (out, top):
        assert "<img" not in html
        assert "&lt;img" in html


def test_virustotal_pill_follows_the_status(demo):
    _, view = demo
    link = "https://www.virustotal.com/gui/file/x"
    for status, key in (("clean", "vt_no_threats"), ("unknown", "vt_unknown")):
        shown = DocumentView(**{**view.__dict__, "virustotal":
                                {"status": status, "malicious": 0, "total": 70, "link": link}})
        out = properties.file_properties_html(shown, "en")
        assert translate(key, "en") in out and link in out
    assert link not in properties.file_properties_html(view, "en")


def test_error_card_carries_title_message_and_way_back():
    out = errors.error_card_html("Too big", "12.0 MB", "en")
    assert "Too big" in out and "12.0 MB" in out
    assert translate("back_to_home", "en") in out


def test_batch_card_of_a_refused_file_says_why():
    item = BatchItem(name=HOSTILE, size_bytes=5, pages=0, problem="not_a_pdf")
    card = batch_views.card_html(item, "/b/x/open/0", "en")
    assert translate("batch_refused", "en") in card and translate("batch_problem_not_a_pdf", "en") in card
    assert "href" not in card and "/ 100" not in card
    assert "<img" not in card


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_batch_card_uses_the_words_of_the_results_page(demo, lang):
    result, view = demo
    summary = generate_rich_summary(result, lang=lang)
    card = batch_views.card_html(
        BatchItem(name="a.pdf", size_bytes=5, pages=1, problem=None, result=result, summary=summary), "/b/x/open/0", lang)
    page = verdict.hero_html(result, view, summary, [], lang)
    title = re.search(r"<h1>(.*?)</h1>", page).group(1)
    assert f"<strong>{title}</strong>" in card
    assert f"<b>{result.trust_score}</b>" in card and 'data-tone="alert"' in card
    # Under it, a reason the results page gives too.
    detail = re.search(r"</strong><span>(.*?)</span>", card).group(1)
    assert detail in findings.reasons_html(result, view, lang).replace("\u00a0", " ")


def test_batch_card_without_a_score_shows_none():
    result = AnalysisResult(file_hash="h", trust_score=0, risk_level="UNVERIFIABLE", modules=[], band="UNVERIFIABLE")
    item = BatchItem(name="scan.pdf", size_bytes=5, pages=1, problem=None, result=result,
                     summary=generate_rich_summary(result, lang="fr"))
    card = batch_views.card_html(item, "/b/x/open/0", "fr")
    assert "/ 100" not in card and 'data-tone="na"' in card