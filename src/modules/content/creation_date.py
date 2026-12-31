"""The date printed on the document against the day its file was made."""

import re
from datetime import datetime

from src.dates import to_naive_utc
from src.models import Flag
from src.modules.content.dates import ExtractedDate


def _date_creation_severity(gap_days: int, created_before: bool) -> str:
    """How suspicious a gap between the written date and the PDF creation date is.

    The two directions are NOT symmetric:

    - Created BEFORE its own date: a file cannot be produced before the day
      it was written — except a billing run that generates on the 28th an
      invoice dated the 1st (hence the 7-day grace, handled by the caller).
      This is the backdating tell: medium > 7 days, high > 30, critical > 180.
    - Created AFTER its date: the everyday case of a duplicate or an invoice
      re-downloaded from a customer portal (EDF, Free... generate the PDF on
      download). Always "low": shown, but it weighs almost nothing. An old
      invoice edited and re-saved also lands here — it is caught by the
      edit detectors (revisions, fonts, cover boxes), not by its date.

    Real data: 19 of 25 genuine ZUGFeRD-corpus invoices in REVIEW carried a
    critical mismatch in the "after" direction (example invoices produced
    months after their printed date).

    Examples:
        >>> _date_creation_severity(200, created_before=True)
        'critical'
        >>> _date_creation_severity(200, created_before=False)
        'low'
    """
    if not created_before:
        return "low"
    if gap_days > 180:
        return "critical"
    if gap_days > 30:
        return "high"
    return "medium"


# Programs that turn a finished PDF into another one: Ghostscript (compression,
# print queues) and cairo (pdftocairo). They issue nothing by themselves.
_REWRITERS = re.compile(r"(?:(?:GPL|AFPL|Artifex) )?Ghostscript\b|cairo \d", re.I)
REMADE_MIN_DAYS = 15


def check_date_vs_creation(
    dates: list[ExtractedDate],
    creation_date: datetime | None,
    producer: str | None = None,
) -> list[Flag]:
    """
    Compare document/letter dates with the PDF creation date.

    A letter dated "PARIS, le 12 mai 2025" should have a PDF creation
    date close to May 12, 2025. Created long BEFORE that date is the
    backdating tell; created after is usually a duplicate or a re-download
    (see _date_creation_severity).

    We only check dates of type "document" (letter dates) and "invoice",
    because these represent the date the document was supposedly produced.

    Args:
        dates: All extracted dates from the document text
        creation_date: PDF metadata creation date
        producer: Program that wrote the file. One that only rewrites PDF files,
            weeks after the date, did not issue the document
            (CONTENT_REMADE_AFTER_ISSUE).

    Returns:
        List of Flag objects for suspicious gaps
    """
    if not creation_date:
        return []

    # parse_pdf_date returns timezone-aware (UTC) datetimes, but the dates
    # extracted from document text are naive (no zone info available), and
    # mixing the two raises TypeError. See src/dates.py.
    creation_date = to_naive_utc(creation_date)

    flags = []

    # Only check the PRIMARY date of each type — the first "document" date
    # (e.g. "PARIS, le 14 mai 2024") and the first "invoice" date.
    # Comparing ALL dates of these types causes false positives on informational
    # dates (tax declaration periods, etc.) that happen to be classified as
    # "invoice" or "document".
    # A date under a bare "Date:" label is the document's own date: when there
    # is one, it is the only one compared (a date cited in the body, such as
    # "Agreement dated 12/03/2019", is not when this document was produced).
    doc_dates = []
    labelled = next((d for d in dates if d.labelled), None)
    first_document = next((d for d in dates if d.date_type == "document"), None)
    first_invoice = next((d for d in dates if d.date_type == "invoice"), None)
    if labelled:
        doc_dates.append(labelled)
    else:
        if first_document:
            doc_dates.append(first_document)
        if first_invoice:
            doc_dates.append(first_invoice)

    for d in doc_dates:
        # Signed gap: positive when the file was created BEFORE the date
        # written in it, negative when it was created after.
        days_before = (d.date - creation_date).days
        gap = abs(days_before)
        if gap <= 7:
            continue                    # same week: normal generation delay

        created_before = days_before > 0
        severity = _date_creation_severity(gap, created_before)

        if created_before:
            message = (f"The PDF was created {gap} days BEFORE the date written in "
                       f"it ({creation_date.strftime('%Y-%m-%d')} vs "
                       f"{d.date.strftime('%Y-%m-%d')})")
        else:
            message = (f"The PDF was created {gap} days after the date written in "
                       f"it ({creation_date.strftime('%Y-%m-%d')} vs "
                       f"{d.date.strftime('%Y-%m-%d')}) — typical of a duplicate "
                       f"or a re-download")

        # Not when the page also holds a date close to the file's: "employed since
        # 01/09/2020 ... signed on 14/10/2026"
        if (not created_before and gap >= REMADE_MIN_DAYS and _REWRITERS.match(producer or "")
                and not any(abs((creation_date - other.date).days) < REMADE_MIN_DAYS for other in dates)
                and not any(flag.code == "CONTENT_REMADE_AFTER_ISSUE" for flag in flags)):
            program = re.sub(r"\s*\(https?:.*", "", producer)          # cairo 1.18.0 (https://...)
            flags.append(Flag(
                severity="medium", code="CONTENT_REMADE_AFTER_ISSUE",
                message=f"The file was written by {program}, {gap} days after the date of the document",
                details={"producer": program, "gap_days": gap}))

        flags.append(Flag(
            severity=severity,
            code="CONTENT_DATE_CREATION_MISMATCH",
            message=message,
            details={
                "document_date": d.date.isoformat(),
                "creation_date": creation_date.isoformat(),
                "gap_days": gap,
                "direction": "created_before" if created_before else "created_after",
                "context": d.context,
            }
        ))

    return flags
