"""The amounts of a document, and the ones that should agree."""

import re

from src.models import Flag


def extract_amounts(text: str) -> list[tuple[float, str]]:
    """
    Extract monetary amounts from text.

    Matches patterns like:
    - 1,234.56 EUR
    - €1234.56
    - 1 234,56€
    - $1,234.56

    Args:
        text: Document text

    Returns:
        List of (amount as float, original string)
    """
    amounts = []

    # Pattern for amounts with various formats
    # This regex matches:
    # - Optional currency symbol at start
    # - Numbers with optional thousand separators (comma or space)
    # - Decimal part with . or ,
    # - Optional currency symbol or code at end
    patterns = [
        # Format: €1,234.56 or $1,234.56
        r'[€$£]\s?[\d\s,]+[.,]\d{2}',
        # Format: 1,234.56 EUR or 1234.56€
        r'[\d\s,]+[.,]\d{2}\s?[€$£]?(?:\s?(?:EUR|USD|GBP))?',
        # Format: 1 234,56 (European with space as thousand sep)
        r'\d{1,3}(?:\s\d{3})*[,]\d{2}',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            try:
                # Clean the string: remove currency symbols and normalize
                cleaned = match
                cleaned = re.sub(r'[€$£]', '', cleaned)
                cleaned = re.sub(r'EUR|USD|GBP', '', cleaned, flags=re.IGNORECASE)
                cleaned = cleaned.strip()

                # Handle European format (1 234,56) vs US format (1,234.56)
                if ',' in cleaned and '.' not in cleaned:
                    # European: comma is decimal separator
                    cleaned = cleaned.replace(' ', '').replace(',', '.')
                else:
                    # US: period is decimal separator, comma is thousand sep
                    cleaned = cleaned.replace(' ', '').replace(',', '')

                amount = float(cleaned)

                # Filter out small amounts that might be false positives
                if amount >= 1.0:
                    amounts.append((amount, match.strip()))
            except ValueError:
                continue

    return amounts


def check_duplicate_amounts(text: str) -> list[Flag]:
    """
    Check for suspicious patterns in amounts.

    Note:
        Removed the "repeated amount" check — on real invoices, the total
        amount naturally appears many times (subtotal, total HT, total TTC,
        amount due, payment reference, etc.). This produced too many false
        positives. Real copy-paste fraud (digit replacement via Paint) is
        detected by the image paste noise analysis module instead.
    """
    return []
