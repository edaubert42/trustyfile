"""The sample document behind the landing page's "try with a sample document" button.

public/static/demo/facture-exemple.pdf is a fictitious invoice tampered on purpose by
scripts/make_demo_invoice.py. These tests pin that it is still caught for the
reasons the banner promises, that the generator still reproduces it, and that
the stand-in app.py wraps it in walks and talks like an upload.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "public" / "static" / "demo" / "facture-exemple.pdf"
sys.path.insert(0, str(ROOT / "scripts"))

EXPECTED_CODES = {
    "OVERLAY_COVER_AND_RETYPE",        # edit 1: the total covered and retyped
    "OVERLAY_REVISION_VALUE_CHANGED",  # edit 2: the date differs between revisions
    "FONTS_MIDLINE_CHANGE",            # edit 2: the new date in another font
    "STRUCT_INCREMENTAL_UPDATES",      # the three edits themselves
    "META_ONLINE_CONVERTER",           # saved by iLovePDF
    "META_DOCUMENT_MODIFIED",          # edit 3, 18 days after creation
}

# Findings about how the demo is built (PyMuPDF), not about the forgery.
UNWANTED_CODES = {"PROVENANCE_WRITER_UNVERIFIED"}


def _analyse(path: Path):
    from src.analyzer import TrustyFileAnalyzer

    result = TrustyFileAnalyzer(enable_external=False, enable_qr_scan=False).analyze(str(path))
    return result, {flag.code for module in result.modules for flag in module.flags}


def test_committed_sample_is_caught_for_the_reasons_the_banner_gives():
    assert DEMO.exists()
    assert DEMO.stat().st_size < 50_000  # it ships with the app: stay small
    result, codes = _analyse(DEMO)
    assert EXPECTED_CODES <= codes, codes
    assert not UNWANTED_CODES & codes, codes
    assert result.document_type == "invoice"
    assert result.band == "SUSPICIOUS", (result.band, result.trust_score)


def test_generator_still_reproduces_the_committed_sample(tmp_path):
    """Regenerating must give the same verdict — the script is the source."""
    import make_demo_invoice

    rebuilt = make_demo_invoice.build(tmp_path / "demo.pdf")
    result, codes = _analyse(rebuilt)
    assert EXPECTED_CODES <= codes, codes
    assert not UNWANTED_CODES & codes, codes
    assert result.band == "SUSPICIOUS"


def test_the_website_serves_the_committed_sample():
    import src.web.app as web_app

    assert web_app.DEMO_PDF == DEMO
    assert web_app.DEMO_NAME == DEMO.name


def test_only_the_original_total_is_the_sum_of_its_lines():
    """A visitor who adds up the page must find the original total, not the forged one."""
    from make_demo_invoice import ORIGINAL_TOTAL, TAMPERED_TOTAL

    def cents(amount: str) -> int:
        return int(re.sub(r"\D", "", amount))

    with pymupdf.open(DEMO) as doc:
        text = doc[0].get_text(sort=True)
    line, supplies, net, vat = (cents(re.search(label + r"\s+([\d ]+,\d\d) €", text)[1]) for label in (
        "Rénovation salle de bain", "Fournitures", "Total HT", "TVA 20 %"))
    assert line + supplies == net
    assert vat == round(net * 0.2)
    assert net + vat == cents(ORIGINAL_TOTAL) != cents(TAMPERED_TOTAL)
    for lang in ("fr", "en"):       # the picture of the landing page shows the demo
        strings = json.loads((ROOT / "src" / "translations" / f"{lang}.json").read_text())
        assert cents(strings["landing_sample_amount"]) == cents(TAMPERED_TOTAL)
