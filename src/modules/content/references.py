"""Invoice numbers: finding them, the date they carry, the ones that differ."""

import re

from src.models import Flag
from src.modules.content.dates import ExtractedDate


def extract_invoice_reference(text: str) -> tuple[str | None, str | None]:
    """
    Extract the invoice reference number from the document (first occurrence).

    Common patterns:
    - "Facture N° 2024-001"
    - "N° de facture: FAC-202401-0023"
    - "Invoice #INV2024001234"
    - "Réf: 20240115-042"

    Args:
        text: Full text of the document

    Returns:
        Tuple of (reference_number, context) or (None, None) if not found
    """
    refs = extract_all_invoice_references(text)
    # Prefer the document's own number (invoice family) over external refs.
    for ref, context, family in refs:
        if family == "invoice":
            return ref, context
    if refs:
        return refs[0][0], refs[0][1]
    return None, None


def extract_all_invoice_references(text: str) -> list[tuple[str, str, str]]:
    """
    Extract ALL reference numbers from the document, tagged by keyword family.

    This finds every occurrence of a reference number, which is useful
    for cross-checking consistency (did someone change it in one place
    but forget another?). The family tag ("invoice" or "external") says
    WHICH kind of keyword introduced the number — only same-family
    occurrences are comparable.

    Args:
        text: Full text of the document

    Returns:
        List of (reference_number, context, family) tuples for all occurrences
    """
    results = []
    seen_positions = set()  # Avoid duplicate matches at same position

    # Keywords that precede reference numbers (French and English), grouped by
    # FAMILY. Only the "invoice" family identifies the document's own number;
    # "external" references (customer PO, order number) legitimately differ
    # from the invoice number on virtually every B2B invoice, so consistency
    # is only ever checked WITHIN the invoice family (verified audit FP).
    keyword_families = {
        "invoice": [
            r"facture\s*n[°o]?\s*:?\s*",
            r"facture\s+du\s+\d{2}/\d{2}/\d{4}\s*n[°o]?\s*",  # "Facture du XX/XX/XXXX n°"
            r"n[°o]\s*(?:de\s*)?facture\s*:?\s*",
            r"référence\s*facture\s*:?\s*",
            r"invoice\s*#?\s*:?\s*",
            r"invoice\s*n[°o]?\s*:?\s*",
        ],
        "external": [
            r"votre\s*référence\s*:?\s*",  # customer's own reference
            r"notre\s*référence\s*:?\s*",  # sender's filing reference
            r"commande\s*n[°o]?\s*:?\s*",  # order number
            r"order\s*#?\s*:?\s*",
            # An internal "Document n°" (dossier/archive id) legitimately
            # differs from the invoice number (adversarial-review finding) —
            # extracted for display, never compared against "Facture n°".
            r"document\s*n[°o]?\s*:?\s*",
        ],
    }

    # Patterns to EXCLUDE (these are not invoice references)
    exclude_patterns = [
        r"libre\s*r[ée]ponse",  # Postal reply code
        r"cedex",  # Postal code
        r"t[ée]l[ée]?phone",  # Phone number
        r"fax",
        r"client\s*n[°o]",  # Customer number (different from invoice)
        r"contrat\s*n[°o]",  # Contract number
        r"compte\s*n[°o]",  # Account number
        r"pdl",  # Point de livraison (utility meter ID)
        r"pce",  # Point de comptage (utility meter ID)
    ]

    # Pattern for the reference number itself
    # Matches: 2024-001, FAC-202401-0023, INV2024001234, 20240115-042, etc.
    # A year and a month each in its own group are captured with the counter that
    # follows them ("FA-2026-10-014"): without it the month cannot be told apart.
    ref_pattern = r"([A-Z]{0,5}[-]?(?:20\d\d-(?:0[1-9]|1[0-2])[-/]\d+|\d{4,}[-]?\d*)[A-Z]?)"

    for family, keywords in keyword_families.items():
        for keyword in keywords:
            pattern = keyword + ref_pattern
            for match in re.finditer(pattern, text, re.IGNORECASE):
                # Avoid duplicates at the same position
                if match.start() in seen_positions:
                    continue

                # Get extended context to check for exclusions
                start_ctx = max(0, match.start() - 50)
                end_ctx = min(len(text), match.end() + 10)
                extended_context = text[start_ctx:end_ctx].lower()

                # Skip if context matches an exclusion pattern
                should_exclude = False
                for excl in exclude_patterns:
                    if re.search(excl, extended_context, re.IGNORECASE):
                        should_exclude = True
                        break

                if should_exclude:
                    continue

                seen_positions.add(match.start())

                ref = match.group(1).upper()  # Normalize to uppercase
                # Get context around the match: the line up to it ("Acompte versé le 12/10/2026
                # sur facture n° 12"), at least 30 characters. A line that starts with a small
                # letter goes on from the line above.
                line = text.rfind("\n", 0, match.start()) + 1
                if line == match.start() and match.group(0)[0].islower():
                    line = text.rfind("\n", 0, max(0, line - 1)) + 1
                start = max(0, min(max(line, match.start() - 90), match.start() - 30))
                end = min(len(text), match.end() + 10)
                context = text[start:end].strip()

                results.append((ref, context, family))

    return results


# A date in one piece ("20240115", "202401"), a year and a month each in its own group
# ("2026-10-014"), or a year in its own group ("2026-0418").
_DATE_IN_REFERENCE = re.compile(
    r"\D*(?P<year>20\d\d)"
    r"(?:(?P<month>0[1-9]|1[0-2])(?P<day>0[1-9]|[12]\d|3[01])?(?!\d)"
    r"|[^\da-z]+(?P<month_group>0[1-9]|1[0-2])[^\da-z]+\d"
    r"|(?!\d))", re.I)


def extract_date_from_reference(reference: str) -> dict | None:
    """
    Try to extract a date from an invoice reference number.

    The digits after a year are most often a counter: "FA-2026-0418" is the
    invoice no. 418 of 2026, not the one of 18 April. They are read as a month
    and a day only when nothing separates them from the year.

    Common patterns:
    - "2024-001", "FA-2026-0418" → the year only
    - "FAC-202401-0023", "FA-2024-01-023" → January 2024 (YYYYMM)
    - "20240115-042" → 15 January 2024 (YYYYMMDD)
    - "FAC2024001234", "2048157" → None: a plain number may start with 20
    - "FA-20260314001", "F2026001" → None too: a counter glued to a date or a
      year cannot be told from a plain number

    Args:
        reference: The invoice reference number

    Returns:
        Dict with extracted date info, or None if no date pattern found
        Example: {"year": 2024, "month": 1, "day": 15, "pattern": "YYYYMMDD"}
    """
    found = _DATE_IN_REFERENCE.match(reference)
    if not found:
        return None
    month, day = found["month"] or found["month_group"], found["day"]
    return {"year": int(found["year"]), "month": int(month) if month else None, "day": int(day) if day else None,
            "pattern": "YYYYMMDD" if day else "YYYYMM" if month else "YYYY"}


def check_reference_date_match(
    text: str,
    dates: list[ExtractedDate]
) -> list[Flag]:
    """
    Check if the invoice reference number matches the invoice date.

    If the reference contains a date (like "2024" in "FAC-2024-001"),
    it should match the invoice date. A mismatch suggests manipulation.

    Args:
        text: Full document text
        dates: List of extracted dates

    Returns:
        List of Flag objects for any mismatches found
    """
    flags = []

    # Find invoice reference
    reference, context = extract_invoice_reference(text)
    if not reference:
        return flags  # No reference found, can't check

    # Try to extract date from reference
    ref_date_info = extract_date_from_reference(reference)
    if not ref_date_info:
        return flags  # No date pattern in reference, can't check

    # Find the invoice date
    invoice_dates = [d for d in dates if d.date_type == "invoice"]
    if not invoice_dates:
        return flags  # No invoice date found, can't check

    invoice_date = invoice_dates[0].date

    # Compare based on what precision we have
    mismatch = False
    mismatch_details = {}

    # Check year
    if ref_date_info["year"] != invoice_date.year:
        mismatch = True
        mismatch_details["year_in_reference"] = ref_date_info["year"]
        mismatch_details["year_in_invoice_date"] = invoice_date.year

    # Check month (if present in reference)
    if ref_date_info.get("month") and ref_date_info["month"] != invoice_date.month:
        mismatch = True
        mismatch_details["month_in_reference"] = ref_date_info["month"]
        mismatch_details["month_in_invoice_date"] = invoice_date.month

    # Check day (if present in reference)
    if ref_date_info.get("day") and ref_date_info["day"] != invoice_date.day:
        mismatch = True
        mismatch_details["day_in_reference"] = ref_date_info["day"]
        mismatch_details["day_in_invoice_date"] = invoice_date.day

    if mismatch:
        # Determine severity based on how big the mismatch is
        if "year_in_reference" in mismatch_details:
            severity = "high"  # Year mismatch is very suspicious
        elif "month_in_reference" in mismatch_details:
            severity = "medium"  # Month mismatch is moderately suspicious
        else:
            severity = "low"  # Day mismatch might be a minor error

        flags.append(Flag(
            severity=severity,
            code="CONTENT_REFERENCE_DATE_MISMATCH",
            message=f"Invoice reference '{reference}' doesn't match invoice date ({invoice_date.strftime('%Y-%m-%d')})",
            details={
                "reference": reference,
                "reference_date_pattern": ref_date_info["pattern"],
                "invoice_date": invoice_date.isoformat(),
                **mismatch_details,
            }
        ))

    return flags


# "Annule et remplace la facture n° 12", "Acompte réglé : facture n° 12": the number of an
# earlier invoice, not a second number for this one.
_ANOTHER_INVOICE = re.compile(
    r"\b(?:annul|rempla(?:ce|[cç]ant|cement\s+de\s+(?:la|votre|notre)\s+facture)\b|acompte|avoir\b"
    r"|pr[ée]c[ée]dent|rectifi|replac(?:es|ing|ement\s+(?:for|of))\b|cancel|deposit|previous|credit\s+note)", re.I)

# The title of a reminder or a statement of account, alone on its line: such a document
# lists several invoices. A sentence ("Rappel : tout retard...") is not a title.
_LISTS_INVOICES = re.compile(
    r"^[ \t]*(?:objet[ \t]*:[ \t]*)?"
    r"(?:(?:lettre de )?relance|(?:(?:dernier|second|deuxi[èe]me) )?rappel|relev[ée] de (?:compte|factures)"
    r"|mise en demeure|(?:payment )?reminder|statement of account)\b[^\n.:]{0,40}$", re.I | re.M)

# This many different numbers: a list of invoices (the direct debits of a bank
# statement), not one number changed in one place and forgotten in another.
_MANY_INVOICES = 5


def check_reference_consistency(text: str) -> list[Flag]:
    """
    Check if the invoice reference number is consistent across the document.

    Fraudsters often change the reference number in one place (like the header)
    but forget to change it in other places (footer, payment section, etc.).

    Args:
        text: Full document text

    Returns:
        List of Flag objects if inconsistent references are found
    """
    flags = []

    # Find all references, keeping only the INVOICE family: the document's own
    # number. External references (customer PO, order number) legitimately
    # differ from the invoice number, so they are never compared (audit FP).
    all_refs = extract_all_invoice_references(text)
    invoice_refs = [(ref, ctx) for ref, ctx, family in all_refs
                    if family == "invoice" and not _ANOTHER_INVOICE.search(ctx)]

    if len(invoice_refs) < 2:
        return flags  # Only one or no invoice number found, nothing to compare

    # Check if all invoice-number occurrences agree
    unique_refs = set(ref for ref, _ in invoice_refs)

    if len(unique_refs) > 1:
        # The document's own number differs between occurrences — the classic
        # header-edited-footer-forgotten tamper trace. SOFT high (not critical):
        # multi-invoice documents can legitimately cite several invoice
        # numbers, so a lone hit must not wreck the score. A list of invoices
        # gets a remark only, which asks for no check.
        a_list = len(unique_refs) >= _MANY_INVOICES or _LISTS_INVOICES.search(text)
        flags.append(Flag(
            severity="low" if a_list else "high",
            code="CONTENT_INCONSISTENT_REFERENCES",
            message=f"Document contains different invoice numbers: {', '.join(sorted(unique_refs))}",
            details={
                "references_found": [
                    {"reference": ref, "context": ctx[-60:]}
                    for ref, ctx in invoice_refs
                ],
                "unique_references": list(unique_refs),
            }
        ))

    return flags
