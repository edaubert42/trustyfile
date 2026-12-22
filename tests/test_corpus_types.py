"""
Corpus gate for the document-type classifier (src/document_type.py).

Since 2026-11-12 the type decides real verdicts: on an issued type (invoice,
attestation...) a provenance break forces SUSPICIOUS, on "unknown" it caps at
REVIEW, on any other type it is only a hint. So a wrong type now costs either
a missed forgery or a false alarm, and this file measures it.

Each labelled document lists the types it may receive. NOT_ISSUED means any
type outside scoring.ISSUED_DOCUMENT_TYPES, "unknown" included: the classifier
has no type for a menu or a cover letter, and that is fine as long as it does
not call it an invoice or an identity document.

The corpus is gitignored (real documents never leave the machine), so every
test here skips when it is absent. Documents without a text layer (scans) are
skipped: the classifier returns "unknown" for them by design.

KNOWN_MISSES lists today's errors with their cause. A fix that corrects one
must remove it (test_known_misses_are_still_misses), so progress is visible.
"""

import glob
import logging
import os
import typing

import pytest

from scripts.corpus_names import sample_key
from src.document_type import detect_document_type
from src.extractors.pdf_extractor import extract_pdf_data
from src.models import DocumentType
from src.scoring import ISSUED_DOCUMENT_TYPES

logging.disable(logging.CRITICAL)

ALL_TYPES = frozenset(typing.get_args(DocumentType))
NOT_ISSUED = ALL_TYPES - ISSUED_DOCUMENT_TYPES

# Folder prefix (under samples/) -> accepted types. Most specific prefix wins.
FOLDER_LABELS: dict[str, frozenset[str]] = {
    "doctypes/attestation/": frozenset({"attestation"}),
    "doctypes/certificate/": frozenset({"certificate"}),
    "doctypes/menu/": NOT_ISSUED,
    "doctypes/press_release/": NOT_ISSUED,
    "doctypes/letter/": NOT_ISSUED,
    "doctypes/bank_statement/": frozenset({"bank_statement"}),
    "doctypes/price_list/": NOT_ISSUED,
    "doctypes/technical/": NOT_ISSUED,
    "legitimate/web/zugferd/": frozenset({"invoice"}),
    "suspicious/editors/": frozenset({"invoice"}),
    "2d_doc/ants_2d-doc_cabspec": NOT_ISSUED,   # ANTS technical spec pages
}

INVOICE = frozenset({"invoice"})
ATTESTATION = frozenset({"attestation"})
RECORD = frozenset({"official_record"})
# Single files -> accepted types. A real document is folder/sample_key, never
# its file name: this repository is public (scripts/corpus_names.py).
FILE_LABELS: dict[str, frozenset[str]] = {
    # Local legit invoices
    "legitimate/b00195e97f8c": INVOICE,
    "legitimate/17012396f09a": INVOICE,
    "legitimate/8cb4b0b95b36": INVOICE,
    "legitimate/ac6b7cff261d": INVOICE,
    "legitimate/758f2690c2b1": INVOICE,
    "legitimate/ea2426fd599a": INVOICE,
    "legitimate/7383a777a555": INVOICE,
    "legitimate/9c15e2ff642b": INVOICE,
    "legitimate/c098c884f6ad": INVOICE,
    "legitimate/d7c9baf6e4a1": INVOICE,
    "legitimate/a467c58c4218": INVOICE,
    "legitimate/c5238475e6cb": INVOICE,
    "legitimate/2e999652a2a3": frozenset({"tax_document"}),
    # Local legit documents that are not issued
    "legitimate/c3eed70ac909": NOT_ISSUED,
    "legitimate/7a1049059ba3": NOT_ISSUED,
    "legitimate/8dfb1192c9c0": NOT_ISSUED,          # ministry notice on the DALO appeal
    "legitimate/95e4c5e1ad44": NOT_ISSUED,
    "legitimate/9c0ffa10e932": NOT_ISSUED,
    "legitimate/9e928daee63f": NOT_ISSUED,
    "legitimate/d822c6acbe66": NOT_ISSUED,
    "legitimate/0a87886cf490": NOT_ISSUED,
    "legitimate/79782f7e894e": NOT_ISSUED,
    "legitimate/c693d79f5b0e": NOT_ISSUED,
    "legitimate/56a2e87aa6b8": NOT_ISSUED,
    # 2D-Doc folder: specs and one tax notice
    "2d_doc/code.pdf": NOT_ISSUED,
    "2d_doc/technical_spec.pdf": NOT_ISSUED,
    "2d_doc/id.pdf": NOT_ISSUED,                  # full ANTS spec, not an ID
    "2d_doc/test_taxes.pdf": frozenset({"tax_document"}),
    "2d_doc/test.pdf": RECORD,                    # driving-licence record (RII)
    # Official records and attestations an administration issues
    "legitimate/02b5724bf2f9": RECORD,
    "legitimate/918b18bbe77d": ATTESTATION,   # France Travail
    # Suspicious corpus: the genre is still known
    "suspicious/92458a0900c9": INVOICE,
    "suspicious/ccb70c60e835": INVOICE,
    "suspicious/ddf20130203f": INVOICE,
    "suspicious/f39fbcf33412": INVOICE,
    "suspicious/abd0ee505b2b": INVOICE,
    "suspicious/12722691790c": INVOICE,
    "suspicious/demo_suspicious.pdf": INVOICE,
    "suspicious/b939f12abb8a": INVOICE,
    "suspicious/b42a6005af09": INVOICE,
    "suspicious/876fa3c49d9a": INVOICE,
    "suspicious/55b6aca50277": ATTESTATION,
    "suspicious/26e9f56fb8f9": RECORD,
    "suspicious/8521e0ac702c": ATTESTATION,
}

# Path under samples/ -> why the classifier gets it wrong today.
KNOWN_MISSES: dict[str, str] = {
    # Baseline 2026-11-12, before the classifier rework
    "2d_doc/id.pdf":
        "ANTS spec quoting invoice, tax and payslip fields: invoice wins on count",
    "doctypes/attestation/carizy-attestation-multi-pro-rc-2026.pdf":
        "only 'attestation' (listed twice) + 'certifions que'; 'avoir' and "
        "'rest' match inside other words",
    "doctypes/certificate/carrlane-ec-conformity.pdf":
        "'hereby certifies' alone; one keyword is below the 3-hit minimum",
    "legitimate/web/zugferd/ZUGFeRDv1__correct__Intarsys__ZUGFeRD_1p0_COMFORT_Kraftfahrversicherung_Bruttopreise.pdf":
        "German insurance invoice: 'rechnung' and an amount only",
}

SAMPLES = "samples"
MIN_TEXT_CHARS = 50   # below this the document is a scan: always "unknown"


def _label(rel: str) -> frozenset[str] | None:
    hashed = f"{os.path.dirname(rel)}/{sample_key(os.path.join(SAMPLES, rel))}"
    for name in (rel, hashed):
        if name in FILE_LABELS:
            return FILE_LABELS[name]
    prefixes = [p for p in FOLDER_LABELS if rel.startswith(p)]
    if not prefixes:
        return None
    return FOLDER_LABELS[max(prefixes, key=len)]


def _corpus() -> list[tuple[str, frozenset[str]]]:
    found = []
    for path in sorted(glob.glob(os.path.join(SAMPLES, "**", "*.pdf"), recursive=True)):
        rel = os.path.relpath(path, SAMPLES).replace(os.sep, "/")
        label = _label(rel)
        if label is not None:
            found.append((rel, label))
    return found


CORPUS = _corpus()


@pytest.mark.skipif(not CORPUS, reason="labelled corpus not present (gitignored)")
def test_every_hashed_label_has_its_document():
    """A changed or removed document would otherwise leave the gate unnoticed."""
    hashed = {name for name in FILE_LABELS if not name.endswith(".pdf")}
    present = {f"{os.path.dirname(rel)}/{sample_key(os.path.join(SAMPLES, rel))}"
               for rel, _ in CORPUS}
    assert not hashed - present


def _detect(rel: str) -> str | None:
    """Type of a corpus document, or None when it has no text layer."""
    data = extract_pdf_data(os.path.join(SAMPLES, rel))
    if len(" ".join(data.text_by_page).strip()) < MIN_TEXT_CHARS:
        return None
    return detect_document_type(data)


@pytest.mark.skipif(not CORPUS, reason="labelled corpus not present (gitignored)")
@pytest.mark.parametrize("rel,accepted", CORPUS, ids=[rel for rel, _ in CORPUS])
def test_corpus_doc_gets_an_accepted_type(rel, accepted):
    if rel in KNOWN_MISSES:
        pytest.skip(f"known miss: {KNOWN_MISSES[rel]}")
    got = _detect(rel)
    if got is None:
        pytest.skip("no text layer")
    assert got in accepted, f"{rel}: classified {got!r}, expected one of {sorted(accepted)}"


@pytest.mark.skipif(not CORPUS, reason="labelled corpus not present (gitignored)")
def test_known_misses_are_still_misses():
    """A fixed miss must leave KNOWN_MISSES, and a stale entry must not linger."""
    labels = dict(CORPUS)
    fixed, stale = [], []
    for rel in KNOWN_MISSES:
        if rel not in labels:
            stale.append(rel)
        elif _detect(rel) in labels[rel]:
            fixed.append(rel)
    assert not stale, f"KNOWN_MISSES names unlabelled or absent files: {stale}"
    assert not fixed, f"now classified correctly, remove from KNOWN_MISSES: {fixed}"
