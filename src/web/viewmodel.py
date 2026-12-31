"""
Per-document data for the results page, computed once.

The results page needs more than the analysis itself: the page count, the
findings with their region on the page, the PDF metadata, the revision
history, the date written on the document, the VirusTotal answer. The
Streamlit page used to recompute all of it on every click (page change,
language switch, thumbs up...). `build_document_view` does it once, right
after the analysis; the views in `src/web/views/` then only format it.

Example:
    >>> view = build_document_view(path, result, "facture.pdf")
    >>> view.page_count, len(view.all_flags), view.stated_date
    (2, 5, datetime.datetime(2026, 3, 12, 0, 0))
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import fitz

from src.dates import days_between, seconds_between, to_naive_utc
from src.evidence import GENUINE_CODES
from src.extractors.pdf_extractor import PDFMetadata, extract_pdf_data
from src.models import AnalysisResult, Flag
from src.modules.content import extract_dates_from_text
from src.modules.structure.versions.history import get_modification_history
from src.preview import order_reasons, with_located_regions
from src.scoring import collect_all_flags
from src.summary import top_reasons


@dataclass
class DocumentView:
    """
    Everything the results page shows about one document, besides the score.

    Attributes:
        file_name: The uploaded file's name.
        file_hash: Its SHA-256 (from the analysis).
        page_count: Number of pages, for the page selector.
        all_flags: Every finding. Display copies: text findings (VAT, IBAN,
            SIRET...) carry the region of their value on the page, so they
            can be highlighted. The analysis result itself is untouched.
        reasons: The few most severe findings, shown next to the verdict,
            the ones with a region on the page first (their position is the
            number drawn on the preview).
        metadata: PDF metadata (dates, producer, creator).
        full_text: The document's text, all pages joined by newlines.
        history: Revision history (see structure.get_modification_history).
        signature_info: Name of the signer when the PDF is signed, else None.
        stated_date: The date written on the first page (invoice / letter
            date), else None.
        editor_name: Software that modified the PDF after its creation, when
            it differs from the producer, else None.
        virustotal: VirusTotal answer for the file hash, None when not asked
            or not available.
    """

    file_name: str
    file_hash: str
    page_count: int
    all_flags: list[Flag]
    reasons: list[Flag]
    metadata: PDFMetadata
    full_text: str
    history: dict
    signature_info: str | None
    stated_date: datetime | None
    editor_name: str | None
    virustotal: dict | None


def pdf_page_count(pdf_path: str) -> int:
    """Number of pages of a PDF on disk."""
    doc = fitz.open(pdf_path)
    try:
        return len(doc)
    finally:
        doc.close()


def _signer(result: AnalysisResult) -> str | None:
    """Name of the signer, read from the structure module's findings."""
    for module in result.modules:
        if module.module != "structure":
            continue
        for flag in module.flags:
            if flag.details and "signer" in flag.details:
                return flag.details.get("signer", "Unknown")
    return None


def _stated_date(first_page_text: str) -> datetime | None:
    """
    The date the document gives itself (invoice date, letter date).

    Only the first page is read: that is where a document is dated.
    """
    dates = extract_dates_from_text(first_page_text)
    document_dates = [d for d in dates if d.date_type in ("document", "invoice")]
    return document_dates[0].date if document_dates else None


def _editor_name(history: dict) -> str | None:
    """
    Software that modified the PDF after it was created, if any.

    The last revision's "to_tool" reads "Word → modified with iLovePDF" when
    the XMP toolkit reveals a second tool; the part after the arrow is the
    editor.

    Example:
        >>> _editor_name({"diffs": [{"to_tool": "Word → modified with iLovePDF"}]})
        'iLovePDF'
        >>> _editor_name({"diffs": []}) is None
        True
    """
    if not history.get("diffs"):
        return None
    to_tool = history["diffs"][-1].get("to_tool", "")
    if "→ modified with" in to_tool:
        return to_tool.split("→ modified with ")[-1]
    return None


def build_document_view(
    pdf_path: str,
    result: AnalysisResult,
    file_name: str,
    virustotal_lookup: Callable[[str], dict | None] | None = None,
) -> DocumentView:
    """
    Compute everything the results page needs about one analysed document.

    Args:
        pdf_path: The PDF on disk (read here, not kept).
        result: Its analysis.
        file_name: The uploaded file's name, for display.
        virustotal_lookup: Optional sha256 -> answer function (a network
            call). None skips the lookup.

    Returns:
        A DocumentView, safe to keep in memory after the file is deleted.
    """
    all_flags = with_located_regions(collect_all_flags(result.modules), pdf_path)
    reasons = order_reasons(top_reasons(all_flags, band=result.band, holding=result.holding_codes))

    pdf_data = extract_pdf_data(pdf_path)
    history = get_modification_history(pdf_path)
    pages = pdf_data.text_by_page

    return DocumentView(
        file_name=file_name,
        file_hash=result.file_hash,
        page_count=pdf_page_count(pdf_path),
        all_flags=all_flags,
        reasons=reasons,
        metadata=pdf_data.metadata,
        full_text="\n".join(pages) if pages else "",
        history=history,
        signature_info=_signer(result),
        stated_date=_stated_date(pages[0] if pages else ""),
        editor_name=_editor_name(history),
        virustotal=virustotal_lookup(result.file_hash) if virustotal_lookup else None,
    )


# Findings that question the Producer string itself (a property row): the
# translation key "prop_reason_<CODE>" is the short reason under the row.
PRODUCER_CODES = (
    "META_ONLINE_CONVERTER", "META_IMAGE_EDITOR", "META_IMAGE_CONVERSION",
    "META_AI_GENERATED", "META_PDF_EDITOR", "META_REOPENED_IN_DRAW", "CONTENT_REMADE_AFTER_ISSUE",
    "META_SUSPICIOUS_PRODUCER", "META_VIRTUAL_PRINTER",
    "PROVENANCE_PRODUCER_MISMATCH", "PROVENANCE_FILE_REWRITTEN",
    "PROVENANCE_PAGE_OTHER_WRITER", "PROVENANCE_PDF_CONVERTED",
)


def software_rows(view: DocumentView) -> list[tuple[str, str]]:
    """
    The software the file names: what created it, then what saved it when it
    is another one.

    Returns:
        (label key, name) pairs, empty when the file names none.

    Example:
        Creator "Microsoft Word", Producer "iLovePDF":
        [("label_creator", "Microsoft Word"), ("label_producer", "iLovePDF")]
    """
    creator, producer = (view.metadata.creator or "").strip(), (view.metadata.producer or "").strip()
    rows = [("label_creator", creator)] if creator else []
    if producer and producer.lower() != creator.lower():
        rows.append(("label_producer", producer))
    return rows


def _doubtful_software(view: DocumentView, flag: Flag) -> str:
    """Label of the row a finding about the software speaks of, among software_rows()."""
    names = {label: name.lower() for label, name in software_rows(view)}
    # LibreOffice Draw signs "Draw"
    tool = ((flag.details or {}).get("detected_tool") or "").lower().removeprefix("libreoffice ")
    if "label_creator" in names and (
            "label_producer" not in names
            or tool and tool in names["label_creator"] and tool not in names["label_producer"]):
        return "label_creator"
    return "label_producer"


def doubtful_properties(view: DocumentView, ignored: set[str] = frozenset()) -> dict[str, tuple[str, dict]]:
    """
    The file properties worth a second look, each with its reason.

    Args:
        view: The per-document data.
        ignored: Finding codes that raise no doubt (see scoring.outweighed_codes).

    Returns:
        Property label key -> (reason translation key, format arguments).

    Example:
        A file modified 18 days after its creation by an online editor:
        {"label_modification_date": ("prop_reason_days_after", {"days": 18}),
         "label_producer": ("prop_reason_META_ONLINE_CONVERTER", {})}
    """
    meta = view.metadata
    doubtful: dict[str, tuple[str, dict]] = {}
    gap = seconds_between(meta.mod_date, meta.creation_date)
    # A low finding is a later date the analysis explained: the pages did not change.
    explained = any(f.code == "META_DOCUMENT_MODIFIED" and f.severity == "low" for f in view.all_flags)
    if gap is not None and gap > 86400 and not explained:
        days = int(gap // 86400)
        if to_naive_utc(meta.mod_date) < to_naive_utc(meta.creation_date):
            reason = ("prop_reason_before_creation", {})
        else:
            reason = ("prop_reason_one_day_after", {}) if days == 1 else ("prop_reason_days_after", {"days": days})
        doubtful["label_modification_date"] = reason
    # stated_date is read on the page (naive), creation_date in the metadata
    # (UTC-aware): days_between normalises both.
    stated_gap = days_between(view.stated_date, meta.creation_date)
    if stated_gap is not None and stated_gap > 7:
        doubtful["label_stated_date"] = ("prop_reason_stated_gap", {"days": stated_gap})
    # An editor read in the first lines of the file, or in an earlier version, is not the software these rows name
    producer_flag = next((f for f in view.all_flags if f.code in PRODUCER_CODES and f.code not in ignored
                          and (f.details or {}).get("read_in") is None), None)
    if producer_flag is not None:
        doubtful[_doubtful_software(view, producer_flag)] = (f"prop_reason_{producer_flag.code}", {})
    if view.virustotal and view.virustotal.get("status") == "malicious":
        doubtful["label_virustotal"] = ("prop_reason_vt_malicious", {})
    return doubtful


# Bookkeeping steps of the analyzer, not checks a reader would recognise.
_NOT_CHECKS = {"extraction", "analysis", "coverage"}
# Checks that only run on some documents: "not applicable" when absent.
_CONDITIONAL_CHECKS = ("payslip", "identity")
_STATUS_ORDER = {"bad": 0, "warn": 1, "ok": 2, "na": 3}


def module_checks(result: AnalysisResult) -> list[tuple[str, str, int]]:
    """
    Every check of the analysis with its status, worst first.

    Status: "bad" (a high or critical finding), "warn" (lesser findings),
    "ok" (nothing found), "na" (nothing to check: no 2D-Doc, no e-invoice,
    not a payslip...). Modules report that last case as a confidence of 0.3
    or less with no finding.

    Returns:
        (module name, status, number of findings) tuples.

    Example:
        >>> module_checks(result)[:2]
        [("overlay", "bad", 1), ("structure", "bad", 2)]
    """
    checks = []
    for module in result.modules:
        if module.module in _NOT_CHECKS:
            continue
        problems = [f for f in module.flags if f.code not in GENUINE_CODES]
        if any(f.severity in ("critical", "high") for f in problems):
            status = "bad"
        elif problems:
            status = "warn"
        elif module.confidence <= 0.3 and not module.flags:
            status = "na"
        else:
            status = "ok"
        checks.append((module.module, status, len(problems)))
    ran = {module.module for module in result.modules}
    checks += [(name, "na", 0) for name in _CONDITIONAL_CHECKS if name not in ran]
    return sorted(checks, key=lambda check: _STATUS_ORDER[check[1]])
