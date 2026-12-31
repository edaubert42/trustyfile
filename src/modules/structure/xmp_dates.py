"""
The dates of the Info dictionary against their XMP copies (backdating tell).

A PDF records its creation date TWICE:
  1. the Info dictionary:  /CreationDate (D:20240115143052+01'00')
  2. the XMP packet:       xmp:CreateDate="2024-01-15T14:30:52+01:00"
A generator writes both at the same moment, so they agree. Most metadata
editors (online "PDF metadata" tools, exiftool's PDF group, PyPDF scripts)
only rewrite the Info copy — the one every viewer displays. A forger who
backdates a document that way leaves the original date behind in the XMP.
"""

import logging
import re
from datetime import datetime, timedelta, timezone

from src.dates import parse_xmp_date
from src.models import Flag
from src.modules.structure.xmp import _read_catalog_xmp

logger = logging.getLogger(__name__)

# How far apart the two dates may be before we call it a disagreement.
# Two days absorbs every honest source of drift at once:
#   - time zones: one copy written in local time without an offset, the other
#     in UTC, is up to 14 hours apart (UTC+14 is the extreme);
#   - precision: XMP allows a date with no time ("2024-01-15" = midnight), so
#     a document created at 23:59 differs by almost 24 hours.
# 14 h + 24 h < 48 h. Backdating that matters (an invoice moved to last month,
# a pay slip moved to last year) is far larger than two days.
XMP_INFO_DATE_TOLERANCE = timedelta(days=2)

# xmp:CreateDate appears in one of two equivalent XML spellings:
#   attribute form:  <rdf:Description xmp:CreateDate="2024-01-15T10:00:00Z" .../>
#   element form:    <xmp:CreateDate>2024-01-15T10:00:00Z</xmp:CreateDate>
# "xap:" is the namespace prefix Adobe used before 2004; old files still carry it.
# A regex rather than an XML parser on purpose: XMP packets in the wild are
# often slightly malformed, and we only need one value out of them.
_XMP_CREATE_DATE_RE = re.compile(
    r"(?:xmp|xap):CreateDate\s*=\s*[\"']([^\"']+)[\"']"            # attribute form
    r"|<(?:xmp|xap):CreateDate>\s*([^<]+?)\s*</(?:xmp|xap):CreateDate>"  # element form
)

_XMP_MODIFY_DATE_RE = re.compile(
    r"(?:xmp|xap):ModifyDate\s*=\s*[\"']([^\"']+)[\"']"            # attribute form
    r"|<(?:xmp|xap):ModifyDate>\s*([^<]+?)\s*</(?:xmp|xap):ModifyDate>"  # element form
)


def extract_xmp_create_date(xmp_text: str | None) -> str | None:
    """Return the raw xmp:CreateDate value from an XMP packet, or None.

    Args:
        xmp_text: the document-level XMP packet as a string.

    Returns:
        The date text exactly as written (not parsed yet), or None if absent.

    Examples:
        >>> extract_xmp_create_date('<x xmp:CreateDate="2024-01-15T10:00:00Z"/>')
        '2024-01-15T10:00:00Z'
        >>> extract_xmp_create_date('<xmp:CreateDate>2024-01-15</xmp:CreateDate>')
        '2024-01-15'
        >>> extract_xmp_create_date('<x xmp:ModifyDate="2024-01-15"/>') is None
        True
    """
    if not xmp_text:
        return None
    match = _XMP_CREATE_DATE_RE.search(xmp_text)
    if not match:
        return None
    # Exactly one of the two alternatives matched; the other group is None.
    return match.group(1) or match.group(2)


def check_xmp_info_date_mismatch(
    pdf_path: str,
    info_creation_date: datetime | None,
    info_mod_date: datetime | None = None,
) -> list[Flag]:
    """Flag a document whose Info dates are earlier than its XMP ones.

    Two comparisons, one flag at most: the creation dates (backdating), else
    the modification dates (xmp:ModifyDate later than /ModDate: the Info dates
    were reset after an edit the XMP still records).

    Only ONE direction is flagged for the creation date, deliberately:

    - Info EARLIER than XMP (flagged, medium): the visible creation date
      claims the file existed before the date its own XMP recorded. That is
      what backdating with an Info-only editor produces.
    - Info LATER than XMP (ignored): template-based generators often embed a
      static XMP packet taken from the template — with the template's old
      CreateDate — and write a fresh Info date on every export. That pattern
      is common on genuine invoices, so flagging it would mean false positives.

    The creation date is medium: a re-save tool that regenerates the XMP with
    the current time trips it too, and an honest document of the corpus does.
    The modification date is critical (soft: to be checked): none does, and
    scoring grades it low on a signed file or an e-invoice.

    Args:
        pdf_path: path to the PDF.
        info_creation_date: the Info /CreationDate, already parsed by the
            extractor (aware UTC, see parse_pdf_date), or None.
        info_mod_date: the Info /ModDate, parsed the same way, or None.

    Returns:
        A list with one STRUCT_XMP_DATE_MISMATCH flag, or an empty list.

    Example:
        Info says 2024-01-15, XMP says 2024-03-20 -> one medium flag with
        details["difference_days"] == 65. Info says 2024-03-20 and XMP
        2024-01-15 -> no flag (template pattern).
    """
    xmp_text = _read_catalog_xmp(pdf_path)

    found = _xmp_date_gap(xmp_text, _XMP_CREATE_DATE_RE, info_creation_date)
    if found:
        info_date, xmp_date, xmp_raw = found
        gap = xmp_date - info_date
        return [Flag(
            severity="medium",
            code="STRUCT_XMP_DATE_MISMATCH",
            message=(
                f"Creation date in the document info ({info_date.date()}) is "
                f"{gap.days} days earlier than the one recorded in its XMP metadata "
                f"({xmp_date.date()})"
            ),
            details={
                "date_field": "CreateDate",
                "info_creation_date": info_date.isoformat(),
                "xmp_create_date": xmp_date.isoformat(),
                "xmp_create_date_raw": xmp_raw,
                "difference_days": gap.days,
                "explanation": (
                    "A PDF stores its creation date twice, and generators write both "
                    "at once. Here the date shown by viewers is earlier than the copy "
                    "in the XMP metadata: the visible date was likely changed after "
                    "the fact (backdating), or the file was re-processed by a tool "
                    "that rewrote its XMP."
                ),
            },
        )]

    if info_creation_date and info_mod_date and info_mod_date < info_creation_date:
        return []  # a stale /ModDate, already reported as META_IMPOSSIBLE_DATES
    found = _xmp_date_gap(xmp_text, _XMP_MODIFY_DATE_RE, info_mod_date)
    if found:
        info_date, xmp_date, xmp_raw = found
        gap = xmp_date - info_date
        return [Flag(
            severity="critical",
            code="STRUCT_XMP_DATE_MISMATCH",
            message=(
                f"The XMP metadata records a modification on {xmp_date.date()}, "
                f"{gap.days} days after the one in the document info "
                f"({info_date.date()})"
            ),
            details={
                "date_field": "ModifyDate",
                "info_mod_date": info_date.isoformat(),
                "xmp_modify_date": xmp_date.isoformat(),
                "xmp_modify_date_raw": xmp_raw,
                "difference_days": gap.days,
                "explanation": (
                    "A PDF stores its modification date twice. The XMP metadata "
                    "records a later change than the date shown by viewers: the "
                    "visible date was likely reset after an edit."
                ),
            },
        )]

    return []


def _xmp_date_gap(
    xmp_text: str, pattern: re.Pattern, info_date: datetime | None,
) -> tuple[datetime, datetime, str] | None:
    """Compare one XMP date with its Info copy.

    Args:
        xmp_text: the document-level XMP packet.
        pattern: regex for the XMP date (attribute and element forms).
        info_date: the parsed Info date, or None.

    Returns:
        (info date, XMP date, raw XMP text) when the XMP date is later than
        the Info one by more than XMP_INFO_DATE_TOLERANCE, else None.

    Example:
        XMP ModifyDate "2024-03-20", Info 2024-01-15 -> a 65-day gap tuple.
    """
    match = pattern.search(xmp_text)
    if info_date is None or not match:
        return None
    # Exactly one of the two alternatives matched; the other group is None.
    xmp_raw = match.group(1) or match.group(2)
    xmp_date = parse_xmp_date(xmp_raw)
    if xmp_date is None:
        return None  # a date we cannot compare safely

    # The extractor already returns aware UTC, but normalise anyway so a naive
    # datetime from another caller (tests, scripts) cannot raise a TypeError.
    if info_date.tzinfo is None:
        info_date = info_date.replace(tzinfo=timezone.utc)

    if xmp_date - info_date <= XMP_INFO_DATE_TOLERANCE:
        return None
    return info_date, xmp_date, xmp_raw
