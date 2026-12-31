"""
The creation and modification dates: an order or a gap that is not normal, a date that is not one.
"""

import re
from datetime import datetime, timedelta, timezone

from dateutil import parser as date_parser

from src.dates import to_aware_utc
from src.extractors.pdf_extractor import parse_pdf_date
from src.models import Flag


def check_dates(
    creation_date: datetime | None,
    mod_date: datetime | None
) -> list[Flag]:
    """
    Check for suspicious date patterns in metadata.

    We check for:
    1. Future creation date (impossible without clock manipulation)
    2. Modification date much later than creation (document was edited)
    3. Modification date before creation (data corruption or manipulation)

    Args:
        creation_date: When the PDF was created
        mod_date: When the PDF was last modified

    Returns:
        List of Flag objects for any suspicious findings
    """
    # Everything below is compared against datetime.now(timezone.utc), so both
    # dates must be aware. parse_pdf_date already returns aware datetimes, but
    # tests (and other callers) may still pass naive ones. See src/dates.py.
    creation_date = to_aware_utc(creation_date)
    mod_date = to_aware_utc(mod_date)

    flags = []
    now = datetime.now(timezone.utc)

    # Check 1: Future creation date
    if creation_date and creation_date > now + timedelta(days=1):
        # Allow 1 day tolerance for timezone differences.
        # HIGH, not critical (2026-07 judge panel): the timestamp is a single
        # unauthenticated metadata field — scanners/MFPs with drifted or
        # never-configured clocks stamp far-future dates on genuine documents.
        flags.append(Flag(
            severity="high",
            code="META_FUTURE_CREATION_DATE",
            message="Document creation date is in the future",
            details={
                "creation_date": creation_date.isoformat(),
                "current_date": now.isoformat(),
            }
        ))

    # Check 2: Modification after creation
    # For official documents (attestations, certificates, invoices), the PDF
    # should be generated once and never modified. Any modification is suspicious.
    # A legitimate PDF generator creates and finalizes within 1-2 seconds max.
    if creation_date and mod_date:
        time_difference = mod_date - creation_date

        # Allow only 2 seconds tolerance - PDF generation is instant
        if time_difference > timedelta(seconds=2):
            # Severity graded by gap (2026-07 judge panel — was a flat
            # critical). ModDate/CreationDate are unauthenticated fields, and
            # legitimate pipelines rewrite ModDate: scan-then-view, sign,
            # flatten, optimize. A gap under 30 minutes is overwhelmingly a
            # viewer/scanner pipeline (medium); a longer gap means the file
            # really was reopened and edited later (high) — suspicious, but a
            # single uncorroborated metadata comparison is never critical.
            if time_difference > timedelta(days=1):
                days = time_difference.days
                message = f"Document was modified {days} days after creation"
            else:
                hours = int(time_difference.total_seconds() / 3600)
                minutes = int((time_difference.total_seconds() % 3600) / 60)
                seconds = int(time_difference.total_seconds())
                if hours > 0:
                    message = f"Document was modified {hours}h {minutes}min after creation"
                elif minutes > 0:
                    message = f"Document was modified {minutes} minute(s) after creation - possibly tampered"
                else:
                    message = f"Document was modified {seconds} second(s) after creation - possibly tampered"

            flags.append(Flag(
                severity="medium" if time_difference <= timedelta(minutes=30) else "high",
                code="META_DOCUMENT_MODIFIED",
                message=message,
                details={
                    "creation_date": creation_date.isoformat(),
                    "modification_date": mod_date.isoformat(),
                    "time_difference_hours": round(time_difference.total_seconds() / 3600, 2),
                    "explanation": "Official documents should never be modified after creation. "
                                   "This document was edited after it was originally generated.",
                }
            ))

    # Check 3: Modification before creation (impossible - data corrupted or faked).
    # A time zone misread explains some hours; critical (soft) from a day on.
    if creation_date and mod_date and mod_date < creation_date:
        flags.append(Flag(
            severity="critical" if creation_date - mod_date > timedelta(days=1) else "high",
            code="META_IMPOSSIBLE_DATES",
            message="Modification date is before creation date (impossible)",
            details={
                "creation_date": creation_date.isoformat(),
                "mod_date": mod_date.isoformat(),
            }
        ))

    return flags


# Characters a PDF date ever uses: "D:20240115143052+01'00'", "...Z".
_PDF_DATE_CHARS = re.compile(r"^(D:)?[0-9Z+\-' ]+$")


def _is_garbled_date(value: str) -> bool:
    """True when a metadata date is not a date in any format.

    A valid PDF date passes. So does a non-standard but real date
    ("2024-01-15T10:00:00", written by some libraries): dateutil reads it.
    Junk does not: "hello", "D:2026110fsdffsd1", a valid date plus letters.

    Examples:
        >>> _is_garbled_date("D:20240115143052+01'00'")
        False
        >>> _is_garbled_date("2024-01-15T10:00:00")
        False
        >>> _is_garbled_date("D:2026110fsdffsd1")
        True
    """
    if parse_pdf_date(value) is not None and _PDF_DATE_CHARS.match(value):
        return False
    try:
        date_parser.parse(value.removeprefix("D:"))
        return False
    except (ValueError, OverflowError):
        return True


def check_malformed_dates(metadata_dict: dict) -> list[Flag]:
    """Flag a creation or modification date that is not a date.

    Software always writes a real date. Junk there means the metadata was
    edited by hand, and it also dodged the date checks: an unreadable
    CreationDate is neither "missing" nor "older than ModDate". User rule
    2026-11-12; 0 of 205 corpus files have one (all use the standard form).
    """
    flags = []
    for key, label in (("creationDate", "creation"), ("modDate", "modification")):
        value = (metadata_dict.get(key) or "").strip()
        if value and _is_garbled_date(value):
            flags.append(Flag(
                severity="high",
                code="META_MALFORMED_DATE",
                message=f"The {label} date in the metadata is not a date: {value}",
                details={"field": key, "value": value},
            ))
    return flags
