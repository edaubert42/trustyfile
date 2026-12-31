"""What each date of a document is: invoice, service, due, payment... from the words before it."""

import re
import unicodedata
from datetime import datetime
from typing import NamedTuple

from src.modules.content.date_formats import find_abbreviated_month_dates, find_french_dates, find_numeric_dates


class ExtractedDate(NamedTuple):
    """
    A date found in the document with its context.

    Attributes:
        date: The parsed datetime object
        context: Text surrounding the date (helps identify what it is)
        date_type: What we think this date represents (if identified)
        labelled: True when the date stands right after a bare "Date:" label,
            the document's own date (see _OWN_DATE_LABEL)
    """
    date: datetime
    context: str
    date_type: str | None  # "invoice", "service", "due", "creation", "order" or None
    labelled: bool = False


# A bare "Date:" / "Dated:" label, alone on the line before the date (or on
# the line above it, as PDF tables often split label and value). That is the
# document's own date. Investigation doc 3: without it, "Loan Agreement dated
# 12/03/2019" in the body was taken as the date of a notice dated 2026.
_OWN_DATE_LABEL = re.compile(r"^\s*dated?\s*:?\s*$", re.IGNORECASE)

# Keywords that help identify what a date represents
# Enriched with terms from real French invoices:
# Allopneus, Amazon, Castorama, Darty, Free Pro, Leroy Merlin,
# Maisons du Monde, OVH, Uber, EDF
DATE_CONTEXT_KEYWORDS = {
    # invoice: Date of the document itself
    "invoice": [
        # French terms
        "date facture",
        "date de facture",
        "date de la facture",
        "date de facturation",
        "date d'émission",
        "date de vente",
        "facture du",
        "facturé le",
        "émise le",
        # English terms
        "invoice date",
        "dated",
        "billing date",
    ],

    # service: Delivery or service period
    "service": [
        # French terms
        "date de la livraison",
        "date de livraison",
        "livraison le",
        "livrée le",
        "livré le",
        "période",
        "période de consommation",
        "période du",
        "du",  # Often used as "du ... au ..."
        "livrée à",
        "livré à",
        "prise en charge à",
        "prise en charge le",
        "garantie jusqu'au",
        "prestation",
        "prestation du",
        # English terms
        "service period",
        "service date",
        "delivery date",
        "delivered on",
    ],

    # due: Payment due date
    "due": [
        # French terms
        "date d'échéance",
        "date échéance",
        "échéance",
        "échéance le",
        "à payer avant",
        "à payer le",
        "à partir du",  # For direct debit
        "sera prélevé le",
        "prélèvement le",
        "payable avant le",
        "payable le",
        "date limite",
        "date limite de paiement",
        # English terms
        "due date",
        "payment due",
        "payable by",
        "pay by",
        "due by",
    ],

    # creation: Technical creation of the document
    "creation": [
        # French terms
        "date d'émission",
        "générée le",
        "généré le",
        "créée le",
        "créé le",
        "imprimé le",
        "édité le",
        "éditée le",
        # English terms
        "created on",
        "created",
        "generated on",
        "generated",
        "printed on",
    ],

    # document: Date the letter/document was produced (establishment date).
    # ONLY patterns that mean "this document was written/made on this date".
    # Used by check_date_vs_creation to compare with PDF creation date.
    "document": [
        # French letter date patterns
        "fait à",
        "fait le",
        "fait a",
        ", le",
        "établi le",
        "établi à",
        "rédigé le",
        "rédigé à",
        "le présent",
    ],

    # reference_date: Dates that appear in the document content but do NOT
    # represent when this document was produced. Examples: date of birth,
    # date a license was issued, expiry date, notification date, etc.
    # These are NOT compared against PDF creation date.
    "reference_date": [
        "certifié le",
        "délivré le",
        "délivré à",
        "notifié le",
        "valable jusqu",
        "expire le",
        "date de naissance",
        "né le",
        "née le",
        "né(e) le",
        "date d'expiration",
        "date de validité",
        "date de délivrance",
        "issued at",
        "issued on",
        "dated at",
        "valid until",
        "expiry date",
        "date of birth",
    ],

    # order: Original order date
    "order": [
        # French terms
        "date de la commande",
        "date commande",
        "date de commande",
        "commande du",
        "commandé le",
        "commande n°",  # Often followed by date
        "n° de commande",
        # English terms
        "order date",
        "ordered on",
        "order placed",
    ],
}

# Short keywords matched as whole words: without accents, "né le" would
# otherwise be found inside "en ligne le".
_WHOLE_WORD_KEYWORDS = frozenset({"du", "ne le", "nee le"})

# Turns of phrase that say little about a date ("Facture n° 12 du ..."):
# an explicit label on the line above wins over them.
_GENERIC_KEYWORDS = frozenset({"du", ", le"})


def fold_accents(text: str) -> str:
    """Lowercase and strip accents: "Échéance" -> "echeance".

    "dû" (owed) is dropped first: folded, it would read as the "du" of a
    "du ... au ..." service period.
    """
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"\bdû\b", " ", text)
    return "".join(ch for ch in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(ch))


def _longest_keyword_type(folded: str, ignore: frozenset = frozenset()) -> str | None:
    """Date type of the longest keyword found in an accent-folded text.

    Keywords listed in ``ignore`` are not looked for.
    """
    all_matches = []

    for date_type, keywords in DATE_CONTEXT_KEYWORDS.items():
        for keyword in keywords:
            key = fold_accents(keyword)
            if key in ignore:
                continue
            if key in _WHOLE_WORD_KEYWORDS:
                found = re.search(rf"\b{key}\b", folded) is not None
            else:
                found = key in folded
            if found:
                all_matches.append((len(key), date_type))

    if not all_matches:
        return None
    # Longest first; on a tie, the order of DATE_CONTEXT_KEYWORDS decides
    return max(all_matches, key=lambda m: m[0])[1]


def identify_date_type(context: str) -> str | None:
    """
    Try to identify what a date represents based on surrounding text.

    The date's own line (the last one of the context) is read first, the
    line above only when it names nothing. A generic "du" / ", le" gives way
    to an explicit label above, unless that line carries its own date (its
    label is then taken). Accents are ignored.

    We check longer phrases first to avoid false matches.
    For example, "date de la commande" should match "order" not "invoice"
    (even though it contains "date").

    Special case: if a city name appears before ", le" and the date,
    it's almost certainly the establishment date of a letter/document.
    Example: "Paris, le 06/01/2026", "À Marseille, le 3 mars 2026"

    Args:
        context: Text around the date (typically 60 chars before and after)

    Returns:
        Date type string or None if can't determine

    Example:
        >>> identify_date_type("Date de facture: 15 janvier 2024")
        "invoice"
        >>> identify_date_type("Paris, le 06/01/2024")
        "document"
    """
    # Special case: City + ", le" pattern → establishment date
    # Matches: "Paris, le", "À Lyon, le", "Fait à Marseille, le"
    # A capitalized word (city) followed by ", le" right before the date
    if re.search(r"[A-ZÀ-Ü][a-zà-ÿ]+,\s*le\s*$", context.rstrip()):
        return "document"

    above, _, last_line = context.rstrip().rpartition("\n")
    own_line = fold_accents(last_line)

    explicit = _longest_keyword_type(own_line, ignore=_GENERIC_KEYWORDS)
    if explicit:
        return explicit
    if not (find_numeric_dates(above) or find_french_dates(above)):
        label_above = _longest_keyword_type(fold_accents(above),
                                            ignore=_GENERIC_KEYWORDS)
        if label_above:
            return label_above

    return (_longest_keyword_type(own_line)
            or _longest_keyword_type(fold_accents(context)))


def _has_own_date_label(text: str, source_text: str) -> bool:
    """True when the date follows a bare "Date:" label (same line or line above).

    Examples:
        >>> _has_own_date_label("Date: 05/11/2026", "05/11/2026")
        True
        >>> _has_own_date_label("Date\n05/11/2026", "05/11/2026")
        True
        >>> _has_own_date_label("Loan Agreement dated 12/03/2019", "12/03/2019")
        False
    """
    pos = text.lower().find(source_text.lower())
    if pos < 0:
        return False
    line_start = text.rfind("\n", 0, pos) + 1
    before = text[line_start:pos]
    if before.strip():
        return bool(_OWN_DATE_LABEL.match(before))
    prev_start = text.rfind("\n", 0, max(0, line_start - 1)) + 1
    return bool(_OWN_DATE_LABEL.match(text[prev_start:max(prev_start, line_start - 1)]))


def extract_dates_from_text(text: str) -> list[ExtractedDate]:
    """
    Find all dates in text and identify their types.

    Uses three methods:
    1. Our custom French date parser (for "15 janvier 2024", "1er fév. 2024")
    2. Our custom numeric parser (for "15/01/2024" in DD/MM/YYYY format)
    3. datefinder as fallback (for English dates and other formats)

    Args:
        text: Full text content of the document

    Returns:
        List of ExtractedDate objects with date, context, and type
    """
    extracted = []
    seen_dates = set()  # Avoid duplicates (same date at same position)

    def add_date(date: datetime, source_text: str):
        """Helper to add a date with its context, avoiding duplicates."""
        # Create a key to detect duplicates
        key = (date.date(), source_text.strip().lower())
        if key in seen_dates:
            return
        seen_dates.add(key)

        # Get context: find where this date appears and grab text BEFORE it
        # We include the previous line too, because in PDFs the label
        # (e.g. "Né le") is often on the line above the date value.
        try:
            pos = text.lower().find(source_text.lower())
            if pos >= 0:
                # Find start of current line
                current_line_start = text.rfind('\n', 0, pos)
                if current_line_start < 0:
                    current_line_start = 0
                else:
                    current_line_start += 1  # skip the \n itself

                # Find start of previous line (label might be there)
                prev_line_start = text.rfind('\n', 0, max(0, current_line_start - 1))
                if prev_line_start < 0:
                    prev_line_start = 0
                else:
                    prev_line_start += 1

                # Use previous line start, but cap at 120 chars before date
                start = max(prev_line_start, pos - 120)

                # Context = previous line + current line up to date
                end = pos + len(source_text)
                context = text[start:end]
            else:
                context = source_text
        except Exception:
            context = source_text

        # Identify what this date represents
        date_type = identify_date_type(context)

        extracted.append(ExtractedDate(
            date=date,
            context=context.strip(),
            date_type=date_type,
            labelled=_has_own_date_label(text, source_text),
        ))

    # Method 1: French dates with month names ("15 janvier 2024", "1er sept. 2024")
    for date, source in find_french_dates(text):
        add_date(date, source)

    # Method 2: Numeric dates (DD/MM/YYYY, DD/MM/YY, with optional time)
    for date, source in find_numeric_dates(text):
        add_date(date, source)

    # Method 3: Abbreviated month-year dates ("Mar 23", "Avr 24")
    for date, source in find_abbreviated_month_dates(text):
        add_date(date, source)

    # Method 3: datefinder as fallback (English dates, ISO format, etc.)
    # NOTE: datefinder is disabled for now because it produces garbage results
    # with French text (e.g., "15 janvier" becomes 2026-01-15).
    # Our custom French and numeric parsers handle most invoice scenarios.
    # TODO: Re-enable for English documents or find a better library
    # try:
    #     matches = datefinder.find_dates(text, source=True)
    #     for date, source_text in matches:
    #         # Skip if the source is just a year (like "2024")
    #         if len(source_text.strip()) <= 4:
    #             continue
    #         add_date(date, source_text)
    # except Exception:
    #     # datefinder can sometimes crash on weird input
    #     pass

    return extracted
