"""
Full-pipeline corpus band regression gate.

THE zero-false-positive guarantee, executable: every legitimate document
in the corpus must come out of the COMPLETE analyzer pipeline in the GENUINE
band. The 2026-07 audit found the two documents cited in evidence.py's own
calibration comments (facturx_invoice_EN16931, mustang_Facture_F20180027)
scoring 51/REVIEW with no regression test to catch it — this file is that
test.

The corpus is gitignored (real documents never leave the machine), so every
test here skips when it is absent instead of failing CI.

If a fix legitimately changes a document's band, the change must be argued in
the commit that updates this file — never silently loosened.
"""

import copy
import glob
import logging
import os

import pytest

import src.analyzer as analyzer_module
from scripts.corpus_names import sample_key
from src.analyzer import TrustyFileAnalyzer

# Local legit documents at the top of samples/legitimate/, plus downloaded
# reference files under samples/legitimate/web/ (126 ZUGFeRD/Factur-X invoices
# from github.com/ZUGFeRD/corpus). Until 2026-11-12 this pointed to
# samples/legitimate/real/, which no longer existed, so the gate skipped.
LEGIT_DIR = os.path.join("samples", "legitimate")
CORPUS = sorted(
    glob.glob(os.path.join(LEGIT_DIR, "*.pdf"))
    + glob.glob(os.path.join(LEGIT_DIR, "web", "**", "*.pdf"), recursive=True)
)

# Documented exceptions: sample_key of the document -> (allowed bands, reason).
# Never its file name: this repository is public (scripts/corpus_names.py).
# Each entry also allows GENUINE, so a fix that improves the doc never fails.
_SCAN = "image-only scan: no text layer, the coverage gate says UNVERIFIABLE by design"
_INTARSYS = ("Intarsys sample invoice whose text was retouched by hand in Acrobat "
             "(STRUCT_ACROBAT_TEXT_EDIT is true). Rule cost accepted (2026-11-13): "
             "5 forged invoices carry the same lone signal once their file "
             "history is wiped, and they must stay SUSPICIOUS")
_RESAVED = ("received invoice re-saved in Acrobat after it was issued (XMP says so). "
            "Rule cost accepted (2026-12-14): the forgeries ccb70c60e835 and "
            "12722691790c carry the very same two signals and must stay SUSPICIOUS")
_PRINTER = "virtual printer: origin unverifiable, REVIEW is the ceiling"
BAND_EXCEPTIONS: dict[str, tuple[set[str], str]] = {
    "b00195e97f8c": ({"GENUINE", "SUSPICIOUS"},
        "law firm invoice from a Word template, re-saved by an unknown tool 26 h "
        "after export. Rule cost accepted (2026-11-12): 5 forged editor files "
        "have the same lone date signal, and they must stay SUSPICIOUS"),
    "a3b700e2db9b": ({"SUSPICIOUS"},
        "example of an e-invoice library: its printed total is wrong, its XML is of another "
        "invoice, and it was changed after its creation"),
    "8dfb1192c9c0": ({"GENUINE", "SUSPICIOUS"},
        "ministry notice (DALO appeal), classified unknown: a high mid-line font "
        "change, an Acrobat XMP edit and a ModDate long after creation add up "
        "below 50. The OCR no longer reads its body text as an MRZ (2026-11-12)"),
    "f5d036492d9f": ({"GENUINE", "UNVERIFIABLE"}, _SCAN),
    "2d93a821cc28": ({"GENUINE", "UNVERIFIABLE"}, _SCAN),
    # These two invoices went through a virtual printer, so REVIEW is their
    # ceiling (scoring.UNVERIFIED_ORIGIN_CODES): GENUINE is no longer reachable.
    "ac6b7cff261d": ({"REVIEW"},
        "Microsoft Print To PDF: origin unverifiable"),
    "758f2690c2b1": ({"REVIEW"},
        "PDFCreator, the issuer's own pipeline: origin unverifiable"),
    "a273053c58ac": ({"REVIEW"}, _PRINTER + " (PDFCreator)"),
    "f352ed137132": ({"REVIEW"}, _PRINTER + " (PDFCreator)"),
    "08d514685557": ({"REVIEW"}, _PRINTER + " (PDFCreator)"),
    "53e766242184": ({"REVIEW"}, _PRINTER + " (Microsoft Print To PDF)"),
    "54f943609994": ({"GENUINE", "UNVERIFIABLE"}, _SCAN),
    "d2f941c8c54e": ({"GENUINE", "SUSPICIOUS"}, _RESAVED),
    "9f3b1a1635d2": ({"GENUINE", "REVIEW", "SUSPICIOUS"}, _RESAVED),
    "b42a6005af09": ({"GENUINE", "SUSPICIOUS"},
        "the client name was retyped in Acrobat (STRUCT_ACROBAT_TEXT_EDIT is true); "
        "the same file also sits in samples/suspicious/"),
    "6931ca370401": ({"GENUINE", "SUSPICIOUS"},
        "invoice drawn in Illustrator, saved again 1 h 47 after creation. Same lone "
        "date signal as b00195e97f8c, same accepted cost"),
    "908e17861007": ({"GENUINE", "SUSPICIOUS"},
        "Orange invoice made by OpenPDF without a CreationDate. User rule "
        "(2026-11-12): a missing CreationDate is very suspect"),
    "56a2e87aa6b8": ({"GENUINE", "REVIEW"},
        "a CV edited over several sessions: not an issued document"),
    "95e4c5e1ad44": ({"GENUINE", "REVIEW"},
        "long technical spec, not an issued document"),
    "c693d79f5b0e": ({"GENUINE", "REVIEW"},
        "school exercise subject, not an issued document"),
    # Public files, web/zugferd: EN16931 ElektronischeAdresse, EN16931
    # RechnungsUebertragung, EXTENDED Fremdwaehrung
    "c0aaa3578c26":
        ({"GENUINE", "SUSPICIOUS"}, _INTARSYS),
    "d008b85fafe0":
        ({"GENUINE", "SUSPICIOUS"}, _INTARSYS),
    "c84b02534504":
        ({"GENUINE", "SUSPICIOUS"}, _INTARSYS),
}

logging.disable(logging.CRITICAL)


@pytest.mark.skipif(not CORPUS, reason="legit corpus not present (gitignored)")
@pytest.mark.parametrize("pdf_path", CORPUS, ids=[os.path.basename(p) for p in CORPUS])
def test_legit_corpus_doc_reaches_expected_band(pdf_path):
    """Each legitimate document must be GENUINE through the full pipeline."""
    result = TrustyFileAnalyzer(enable_external=False).analyze(pdf_path)
    name = os.path.basename(pdf_path)
    allowed, reason = BAND_EXCEPTIONS.get(sample_key(pdf_path), ({"GENUINE"}, ""))
    flags = [
        f"{f.severity}:{f.code}" for m in result.modules for f in m.flags
    ]
    assert result.band in allowed, (
        f"{name}: band {result.band} (score {result.trust_score}) not in {allowed}"
        f"{' — exception reason: ' + reason if reason else ''}; flags: {flags}"
    )


@pytest.mark.skipif(not CORPUS, reason="legit corpus not present (gitignored)")
def test_corpus_is_nonempty_when_present():
    """Guard against the gate silently passing on an empty directory."""
    assert len(CORPUS) >= 10, (
        f"expected the full legit corpus, found only {len(CORPUS)} files"
    )


@pytest.mark.skipif(not CORPUS, reason="legit corpus not present (gitignored)")
def test_band_exceptions_name_existing_files():
    """A stale exception (file changed or removed) must not linger unnoticed."""
    stale = sorted(set(BAND_EXCEPTIONS) - {sample_key(p) for p in CORPUS})
    assert not stale, f"BAND_EXCEPTIONS names files absent from the corpus: {stale}"


# =============================================================================
# Symmetric TAMPER gate (adversarial review F4): calibration changes that
# silently push tampered documents into GENUINE must fail here, not ship.
# =============================================================================

TAMPER_CORPUS = sorted(glob.glob(os.path.join("samples", "suspicious", "**", "*.pdf"),
                                 recursive=True))

# Documented exceptions: doc basename -> reason a GENUINE band is tolerated.
TAMPER_GENUINE_EXCEPTIONS: dict[str, str] = {
    # User decision (2026-07, post-adversarial-review): the image-over-plain-
    # text signal stays at high because legit stamp/seal/signature images
    # over text are common and unrepresented in the corpus. A lone hit is
    # therefore 92/GENUINE (flag visible in the report). Covering a VALUE
    # (OVERLAY_IMAGE_OVER_VALUE) is critical and NOT excepted.
    "forged_image_patch_over_text.pdf":
        "image-over-plain-text is deliberately high (FP-first) — lone flag stays GENUINE",
}


@pytest.mark.skipif(not TAMPER_CORPUS, reason="tamper corpus not present (gitignored)")
@pytest.mark.parametrize("pdf_path", TAMPER_CORPUS,
                         ids=[os.path.basename(p) for p in TAMPER_CORPUS])
def test_tampered_corpus_doc_never_genuine(pdf_path):
    """Each tampered document must land in REVIEW or worse."""
    result = TrustyFileAnalyzer(enable_external=False).analyze(pdf_path)
    name = os.path.basename(pdf_path)
    if result.band == "GENUINE" and name in TAMPER_GENUINE_EXCEPTIONS:
        pytest.xfail(TAMPER_GENUINE_EXCEPTIONS[name])
    flags = [f"{f.severity}:{f.code}" for m in result.modules for f in m.flags]
    assert result.band != "GENUINE", (
        f"{name}: tampered doc scored {result.trust_score}/GENUINE; flags: {flags}"
    )


def _run_each_step_once(monkeypatch) -> None:
    """Make repeated analyses of ONE document reuse the steps they share.

    A step (extraction, a detection module) called again with the same
    arguments returns its first result. A step that depends on the declared
    type gets a different argument, so it runs again: analyze_twod_doc receives
    identity=True for one declared type and False for the others.
    """
    results: dict = {}

    def once(name, step):
        def run(*args, **kwargs):
            # id(): PDFData is not hashable. The cached extraction keeps it alive.
            key = (name, *map(id, args), *sorted(kwargs.items()))
            if key not in results:
                results[key] = step(*args, **kwargs)
            result = results[key]
            # A copy: a run that edited its flags would change the next verdict.
            return copy.deepcopy(result) if name.startswith("analyze_") else result
        return run

    shared = [name for name in vars(analyzer_module) if name.startswith("analyze_")]
    for name in [*shared, "extract_pdf_data", "detect_document_type", "is_likely_identity_doc"]:
        monkeypatch.setattr(analyzer_module, name, once(name, getattr(analyzer_module, name)))


# Bands from strictest to most lenient, for the declared-type gate below.
_BAND_RANK = {"SUSPICIOUS": 0, "UNVERIFIABLE": 1, "REVIEW": 2, "GENUINE": 3}


@pytest.mark.skipif(not TAMPER_CORPUS, reason="tamper corpus not present (gitignored)")
@pytest.mark.parametrize("pdf_path", TAMPER_CORPUS,
                         ids=[os.path.basename(p) for p in TAMPER_CORPUS])
def test_declared_type_never_softens_a_forgery(pdf_path, monkeypatch):
    """Whatever type a forger picks on the upload form, the verdict is at
    least as strict as with the automatic detection."""
    from src.document_type import DECLARABLE_TYPES

    _run_each_step_once(monkeypatch)
    analyzer = TrustyFileAnalyzer(enable_external=False)
    detected = analyzer.analyze(pdf_path).band
    softer = {}
    for declared in DECLARABLE_TYPES:
        band = analyzer.analyze(pdf_path, document_type=declared).band
        if _BAND_RANK[band] > _BAND_RANK[detected]:
            softer[declared] = band
    assert not softer, f"{os.path.basename(pdf_path)}: {detected} with detection, softer as {softer}"
