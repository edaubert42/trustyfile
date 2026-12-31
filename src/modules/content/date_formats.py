"""The dates written in a text: "15 janvier 2024", "15/01/2024", "15-Jan-2024"."""

import re
from datetime import datetime

FRENCH_MONTHS = {
    # January
    "janvier": 1, "jan": 1, "janv": 1, "jan.": 1, "janv.": 1,
    # February
    "février": 2, "fevrier": 2, "fév": 2, "fev": 2, "fév.": 2, "fev.": 2,
    # March
    "mars": 3, "mar": 3, "mar.": 3,
    # April
    "avril": 4, "avr": 4, "avr.": 4,
    # May
    "mai": 5,
    # June
    "juin": 6, "jun": 6, "jun.": 6,
    # July
    "juillet": 7, "juil": 7, "jul": 7, "juil.": 7, "jul.": 7,
    # August
    "août": 8, "aout": 8, "aoû": 8, "aoû.": 8,
    # September
    "septembre": 9, "sept": 9, "sep": 9, "sept.": 9, "sep.": 9,
    # October
    "octobre": 10, "oct": 10, "oct.": 10,
    # November
    "novembre": 11, "nov": 11, "nov.": 11,
    # December
    "décembre": 12, "decembre": 12, "déc": 12, "dec": 12, "déc.": 12, "dec.": 12,
}


def parse_french_date(text: str) -> datetime | None:
    """
    Parse a French date string like "15 janvier 2024" or "1er février 2024".

    Args:
        text: The date string to parse

    Returns:
        datetime object or None if parsing fails

    Examples:
        >>> parse_french_date("15 janvier 2024")
        datetime(2024, 1, 15)
        >>> parse_french_date("1er février 2024")
        datetime(2024, 2, 1)
    """
    text = text.lower().strip()

    # Pattern: day month year (e.g., "15 janvier 2024" or "1er février 2024")
    # The "er" handles French ordinal for 1st (1er)
    pattern = r"(\d{1,2})(?:er)?\s+([a-zéûô]+)\.?\s+(\d{4})"

    match = re.search(pattern, text)
    if match:
        day = int(match.group(1))
        month_name = match.group(2)
        year = int(match.group(3))

        month = FRENCH_MONTHS.get(month_name)
        if month:
            try:
                return datetime(year, month, day)
            except ValueError:
                # Invalid date like Feb 30
                return None

    return None


def find_french_dates(text: str) -> list[tuple[datetime, str]]:
    """
    Find all French-format dates in text.

    Returns list of (datetime, source_text) tuples, same format as datefinder.

    Args:
        text: Full text to search

    Returns:
        List of (datetime, original_string) tuples
    """
    results = []

    # Build pattern from month names, escaping dots for regex
    # Sort by length descending so "sept." matches before "sep"
    month_patterns = sorted(FRENCH_MONTHS.keys(), key=len, reverse=True)
    month_patterns_escaped = [re.escape(m) for m in month_patterns]

    # Pattern for French dates: "15 janvier 2024" or "1er février 2024" or "15 sept. 2024"
    pattern = r"\d{1,2}(?:er)?\s+(?:" + "|".join(month_patterns_escaped) + r")\s+\d{4}"

    for match in re.finditer(pattern, text.lower()):
        source = match.group()
        # Get the original text (with original case) from the same position
        original = text[match.start():match.end()]
        date = parse_french_date(source)
        if date:
            results.append((date, original))

    return results


def find_numeric_dates(text: str) -> list[tuple[datetime, str]]:
    """
    Find all numeric dates in text.

    Supported formats (French convention: day first):
    - DD/MM/YYYY (e.g., 01/02/2024)
    - DD-MM-YYYY (e.g., 01-02-2024)
    - DD/MM/YY (e.g., 01/02/24) - assumes 2000s
    - DD/MM/YYYY H:MM (e.g., 17/08/2022 0:10) - with timestamp

    Args:
        text: Full text to search

    Returns:
        List of (datetime, original_string) tuples
    """
    results = []

    # Pattern 1: DD/MM/YYYY or DD-MM-YYYY with optional time
    # The time part is optional: H:MM or HH:MM
    pattern_full = r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})(?:\s+(\d{1,2}):(\d{2}))?\b"

    for match in re.finditer(pattern_full, text):
        source = match.group()
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        hour = int(match.group(4)) if match.group(4) else 0
        minute = int(match.group(5)) if match.group(5) else 0

        # Validate: day should be 1-31, month should be 1-12
        if 1 <= day <= 31 and 1 <= month <= 12:
            try:
                date = datetime(year, month, day, hour, minute)
                results.append((date, source))
            except ValueError:
                # Invalid date (e.g., Feb 30)
                pass

    # Pattern 2: DD/MM/YY (short year format)
    pattern_short = r"\b(\d{1,2})[/\-](\d{1,2})[/\-](\d{2})\b"

    for match in re.finditer(pattern_short, text):
        source = match.group()
        day = int(match.group(1))
        month = int(match.group(2))
        year_short = int(match.group(3))

        # Convert 2-digit year to 4-digit (assume 2000s for 00-99)
        # 24 -> 2024, 99 -> 2099 (invoices won't be from 1900s)
        year = 2000 + year_short

        # Validate
        if 1 <= day <= 31 and 1 <= month <= 12:
            try:
                date = datetime(year, month, day)
                # Check we didn't already find this as a 4-digit year
                if not any(d.date() == date.date() for d, _ in results):
                    results.append((date, source))
            except ValueError:
                pass

    return results


def find_abbreviated_month_dates(text: str) -> list[tuple[datetime, str]]:
    """
    Find abbreviated month-year dates like "Mar 23", "Avr 23", "Jan 24".

    These are often used in consumption graphs or summaries.

    Args:
        text: Full text to search

    Returns:
        List of (datetime, original_string) tuples
    """
    results = []

    # Abbreviated months (3 letters, with or without dot)
    abbrev_months = {
        "jan": 1, "fév": 2, "fev": 2, "mar": 3, "avr": 4,
        "mai": 5, "jun": 6, "jui": 7, "jul": 7, "aoû": 8, "aou": 8,
        "sep": 9, "oct": 10, "nov": 11, "déc": 12, "dec": 12,
    }

    # Pattern: Abbreviated month + 2-digit year (e.g., "Mar 23", "Avr. 24")
    pattern = r"\b([A-Za-zéûô]{3})\.?\s+(\d{2})\b"

    for match in re.finditer(pattern, text, re.IGNORECASE):
        source = match.group()
        month_abbrev = match.group(1).lower()
        year_short = int(match.group(2))

        month = abbrev_months.get(month_abbrev)
        if month:
            year = 2000 + year_short
            try:
                # Use day 1 as default (we only know month/year)
                date = datetime(year, month, 1)
                results.append((date, source))
            except ValueError:
                pass

    return results
