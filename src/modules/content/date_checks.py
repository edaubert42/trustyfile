"""Dates that cannot be: impossible, in the wrong order, or in the future."""

import re
from datetime import datetime, timedelta

from src.models import Flag
from src.modules.content.date_formats import parse_french_date
from src.modules.content.dates import ExtractedDate


def check_impossible_dates(dates: list[ExtractedDate]) -> list[Flag]:
    """
    Check for dates that cannot exist or are illogical.

    What we check:
    - Very old dates (before 2000) in recent invoices
    - Very future dates (more than 1 year ahead)

    Note:
        Python's datetime already validates dates during parsing,
        so truly impossible dates like Feb 30 won't make it here.
        But we check for "logically impossible" dates like far future.

    Returns:
        At most one flag of each kind, on the first date found.
        Example: 24 instalments from 2028 to 2030 -> [CONTENT_FAR_FUTURE_DATE]
    """
    flags = []
    now = datetime.now()
    one_year_future = now + timedelta(days=365)
    very_old = datetime(2000, 1, 1)

    # Broad keywords for dates that can naturally be far in the future.
    # Used to SKIP the "far future" flag (permissive — better to miss a flag
    # than false-positive on a valid expiry date like a driving license).
    future_ok_keywords = ["jusqu'au", "jusqu'a", "valable", "validité", "expire",
                          "expiration", "valid until", "expiry", "expires"]

    # Strict keywords for expired document check.
    # Only flag expiry when the context clearly indicates document validity,
    # not generic deadlines like "reply before..." or billing periods.
    expiry_keywords = ["valable jusqu", "validité", "expire le", "date d'expiration",
                       "valid until", "expiry date", "expires on"]

    for ed in dates:
        # Check for future dates (more than 1 year ahead)
        if ed.date > one_year_future:
            # Skip reference dates and expiry/validity dates — naturally far future
            if ed.date_type == "reference_date":
                continue
            ctx = ed.context.lower()
            if any(kw in ctx for kw in future_ok_keywords):
                continue

            # MEDIUM, not critical (2026-07 judge panel): single regex-extracted
            # date with a hand-built, incomplete expiry-keyword allowlist —
            # multi-year contracts, financing schedules and OCR digit misreads
            # all trip it legitimately.
            flags.append(Flag(
                severity="medium",
                code="CONTENT_FAR_FUTURE_DATE",
                message=f"Date is more than 1 year in the future: {ed.date.strftime('%Y-%m-%d')}",
                details={
                    "date": ed.date.isoformat(),
                    "context": ed.context,
                }
            ))

        # Check for very old dates (might be typo or manipulation)
        # Skip dates that are likely birth dates — these are naturally old
        elif ed.date < very_old:
            if ed.date_type == "reference_date":
                continue
            # Check context for keywords that justify an old date
            # Normalize non-breaking spaces (\xa0) to regular spaces
            ctx = ed.context.lower().replace('\xa0', ' ')
            # Birth dates
            birth_keywords = ["né ", "née ", "né(e)", "born", "birth", "naissance",
                              "date de naissance", "date of birth", "dob"]
            if any(kw in ctx for kw in birth_keywords):
                continue
            # Legal references (law articles, decrees, etc.)
            legal_keywords = ["loi ", "loi n°", "article ", "décret", "decret",
                              "arrêté", "arrete", "ordonnance n°", "directive",
                              "règlement", "reglement", "code ", "l. ", "r. "]
            if any(kw in ctx for kw in legal_keywords):
                continue

            flags.append(Flag(
                severity="medium",
                code="CONTENT_VERY_OLD_DATE",
                message=f"Date is suspiciously old: {ed.date.strftime('%Y-%m-%d')}",
                details={
                    "date": ed.date.isoformat(),
                    "context": ed.context,
                }
            ))

    # Check for expired documents: expiry date is in the past
    for ed in dates:
        ctx = ed.context.lower()
        if any(kw in ctx for kw in expiry_keywords):
            if ed.date < now:
                days_expired = (now - ed.date).days
                flags.append(Flag(
                    severity="medium",
                    code="CONTENT_EXPIRED_DOCUMENT",
                    message=f"Document appears expired since {ed.date.strftime('%Y-%m-%d')} ({days_expired} days ago)",
                    details={
                        "expiry_date": ed.date.isoformat(),
                        "days_expired": days_expired,
                        "context": ed.context,
                    }
                ))

    # One finding per kind: a loan schedule repeats the same remark at each row
    first: dict[str, Flag] = {}
    for flag in flags:
        first.setdefault(flag.code, flag)
    return list(first.values())


# "du 01/03/2024 au 31/03/2024", "from 1 March 2024 to 31 March 2024": the
# START of a period whose END is the date being classified. Anchored on the
# last line of the context, which ends with that end date.
_PERIOD_RE = re.compile(r"\b(?:du|from)\s+(?P<start>.+?)\s+(?:au|to)\s+\S[^\n]*$",
                        re.IGNORECASE)
_NUMERIC_DATE_FORMATS = ("%d/%m/%Y", "%d.%m.%Y", "%d-%m-%Y", "%d/%m/%y")


def _period_start(d: ExtractedDate) -> datetime | None:
    """Start of the "du X au Y" period this date ends, or None.

    Example:
        context "Abonnement\ndu 01/03/2024 au 31/03/2024" (date = 31/03)
        -> datetime(2024, 3, 1)
        context "Livré le 31/03/2024" -> None (not the end of a period)
    """
    last_line = d.context.strip().split("\n")[-1]
    m = _PERIOD_RE.search(last_line)
    if not m:
        return None
    start = m.group("start").strip()
    for fmt in _NUMERIC_DATE_FORMATS:
        try:
            return datetime.strptime(start, fmt)
        except ValueError:
            pass
    return parse_french_date(start.lower())


# Context of a payment date and of a delivery date, read on the last line of
# the date's context (the one ending with the date).
_PAYMENT_RE = re.compile(r"paiement|payée?\b|payment|paid", re.IGNORECASE)
_DELIVERY_RE = re.compile(r"livraison|livrée?\b|deliver", re.IGNORECASE)


def _last_line(d: ExtractedDate) -> str:
    return d.context.strip().split("\n")[-1]


def _is_prepaid(dates: list[ExtractedDate], invoice_date: datetime) -> bool:
    """True when a payment date falls on or before the invoice date.

    Example: "Date du paiement : 04/05/2023" on an invoice of 05/05/2023.
    """
    return any(_PAYMENT_RE.search(_last_line(d)) and d.date <= invoice_date + timedelta(days=1)
               for d in dates)


def check_date_logic(dates: list[ExtractedDate]) -> list[Flag]:
    """
    Check if dates are logically consistent with each other.

    Only runs coherence checks when we're confident the document is an invoice
    (i.e. we found an invoice date). For letters or other documents, these
    checks are not relevant.

    Rules:
    - Due date should be >= invoice date (can't be due before invoiced)
    - Order date should be <= invoice date (order comes before invoice)
    """
    flags = []

    # Find dates by type
    invoice_dates = [d for d in dates if d.date_type == "invoice"]
    due_dates = [d for d in dates if d.date_type == "due"]
    order_dates = [d for d in dates if d.date_type == "order"]
    service_dates = [d for d in dates if d.date_type == "service"]

    # Only run checks if we identified an invoice date (confirms it's an invoice)
    if not invoice_dates:
        return flags

    # Check: Due date vs Invoice date
    # Due date should not be before invoice date
    # One flag per document: several early due dates are one contradiction,
    # and each extra critical flag would add weight.
    if invoice_dates and due_dates:
        invoice_date = invoice_dates[0].date
        for dd in due_dates:
            if dd.date < invoice_date - timedelta(days=1):
                flags.append(Flag(
                    severity="critical",  # SOFT: alone it means REVIEW
                    code="CONTENT_ANACHRONISM_DUE",
                    message=f"Due date ({dd.date.strftime('%Y-%m-%d')}) is before invoice date ({invoice_date.strftime('%Y-%m-%d')})",
                    details={
                        "invoice_date": invoice_date.isoformat(),
                        "due_date": dd.date.isoformat(),
                    }
                ))
                break

    # Check: Order date vs Invoice date
    # Order should be before or same as invoice
    if invoice_dates and order_dates:
        invoice_date = invoice_dates[0].date
        for od in order_dates:
            if od.date > invoice_date + timedelta(days=1):
                flags.append(Flag(
                    severity="high",
                    code="CONTENT_ANACHRONISM_ORDER",
                    message=f"Order date ({od.date.strftime('%Y-%m-%d')}) is after invoice date ({invoice_date.strftime('%Y-%m-%d')})",
                    details={
                        "invoice_date": invoice_date.isoformat(),
                        "order_date": od.date.isoformat(),
                    }
                ))

    # Check: Service date vs Invoice date
    # A service/delivery date materially AFTER the invoice date is an anachronism
    # (you cannot invoice for a service not yet rendered). 1-day tolerance.
    #
    # Except the END of a period that has already STARTED: French utilities
    # bill the subscription for the current month in advance ("à terme à
    # échoir"). Real case: an EDF invoice dated 12/03/2024 with "Abonnement
    # du 01/03/2024 au 31/03/2024" was flagged for its 31/03. A period that
    # starts AFTER the invoice is still flagged.
    #
    # Except a delivery after a prepaid order: an online shop invoices at
    # payment and ships later. Real case: paid 04/05/2023, invoiced 05/05,
    # "Date de livraison : 12/05/2023".
    if invoice_dates and service_dates:
        invoice_date = invoice_dates[0].date
        prepaid = _is_prepaid(dates, invoice_date)
        for sd in service_dates:
            start = _period_start(sd)
            if start is not None and start <= invoice_date + timedelta(days=1):
                continue                  # period in progress: billed in advance
            if prepaid and _DELIVERY_RE.search(_last_line(sd)):
                continue                  # paid online, invoiced, shipped later
            if sd.date > invoice_date + timedelta(days=1):
                flags.append(Flag(
                    severity="high",
                    code="CONTENT_ANACHRONISM_SERVICE",
                    message=(
                        f"Service date ({sd.date.strftime('%Y-%m-%d')}) is after "
                        f"invoice date ({invoice_date.strftime('%Y-%m-%d')})"
                    ),
                    details={
                        "invoice_date": invoice_date.isoformat(),
                        "service_date": sd.date.isoformat(),
                    },
                ))

    return flags


# Numeric date whose day and month slots are BOTH <= 12: "01/12/2026" is
# Dec 1 (French day-first) or Jan 12 (US month-first) — the digits alone
# cannot tell us which. Used to avoid flagging a legit US date as "future".
_AMBIGUOUS_NUMERIC_DATE_RE = re.compile(r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})\b")


def _month_first_reading(extracted: ExtractedDate) -> datetime | None:
    """The month-first (US) reading of an ambiguous numeric date, if any.

    Re-parses the numeric date from the flag candidate's context. Returns the
    swapped datetime only when the date is genuinely ambiguous (both slots
    <= 12 and the swap is a valid calendar date) and the context's day-first
    reading is the one we extracted (so we swap the RIGHT occurrence).
    Returns None for unambiguous or non-numeric dates.
    """
    for m in _AMBIGUOUS_NUMERIC_DATE_RE.finditer(extracted.context or ""):
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if year < 100:
            year += 2000
        if not (1 <= day <= 12 and 1 <= month <= 12):
            continue  # unambiguous — day-first is the only reading
        try:
            day_first = datetime(year, month, day)
            month_first = datetime(year, day, month)
        except ValueError:
            continue
        # Only the occurrence that produced this ExtractedDate counts.
        if day_first.date() == extracted.date.date():
            return month_first
    return None


def check_future_document_date(dates: list[ExtractedDate], full_text: str = "") -> list[Flag]:
    """
    Check if the document/invoice/letter date is in the future.

    A document dated in the future is very suspicious -
    it suggests the date was manually set or fabricated.

    We check dates of type "invoice", "document", and "creation".

    FP guard (verified audit finding): numeric dates are parsed day-first
    (French convention), but a US document writes month-first. For an
    AMBIGUOUS date (both slots <= 12) we flag only if BOTH readings are in
    the future — "01/12/2026" seen in July 2026 is Dec 1 (future) OR Jan 12
    (past), so it must not flag; "05/06/2028" is future either way, so it does.

    The exemption is withheld when `full_text` shows French markers
    (facture/TVA/SIRET/SIREN): a French document is day-first by convention,
    so its day-first reading is authoritative — otherwise a fraudster could
    date a French invoice up to 11 months ahead via an ambiguous date
    (adversarial-review tightening).
    """
    flags = []
    now = datetime.now()

    # French documents write day-first; only non-French docs get the
    # month-first ambiguity exemption below.
    is_french_doc = bool(re.search(
        r"\bfactures?\b|\btva\b|\bsiret\b|\bsiren\b", (full_text or "").lower()
    ))

    # Check document-level dates: invoice, document (letter), creation
    doc_dates = [d for d in dates if d.date_type in ("invoice", "document", "creation")]

    for d in doc_dates:
        # Skip ambiguous numeric dates whose US (month-first) reading is NOT
        # in the future — plausibly a legit US-format document, not fraud.
        alt = None if is_french_doc else _month_first_reading(d)
        if alt is not None and alt <= now + timedelta(days=1):
            continue
        # Allow 1 day tolerance for timezone differences
        if d.date > now + timedelta(days=1):
            # HIGH, not critical (2026-07 judge panel): the comparison is
            # deterministic but WHICH date is "the document date" rests on
            # keyword context heuristics over OCR-able free text — a
            # single-source classification, not corroborated proof.
            flags.append(Flag(
                severity="high",
                code="CONTENT_FUTURE_DOCUMENT_DATE",
                message=f"Document date is in the future: {d.date.strftime('%Y-%m-%d')}",
                details={
                    "date": d.date.isoformat(),
                    "date_type": d.date_type,
                    "context": d.context,
                    "current_date": now.isoformat(),
                }
            ))

    return flags
