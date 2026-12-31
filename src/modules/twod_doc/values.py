"""
Is a value signed in a 2D-Doc printed on the page?

One finder per kind of value: text, amount, number, BIC, date. A page writes the
same value in its own way (digits in groups, a month in letters); each finder
accepts those ways and nothing else, and returns None for any other value. The
names of persons are compared in twod_doc/persons.py.
"""
import re
import unicodedata

def normalize_text(text: str) -> str:
    """
    Normalize text for comparison.

    This handles common variations that shouldn't be considered fraud:
    - Case differences (DUPONT vs Dupont)
    - Extra whitespace
    - Accents (for simpler comparison)

    Args:
        text: Raw text string

    Returns:
        Normalized string for comparison
    """
    # Convert to uppercase
    result = text.upper()

    # Normalize unicode (decompose accents)
    result = unicodedata.normalize('NFD', result)

    # Remove combining characters (accents)
    result = ''.join(c for c in result if unicodedata.category(c) != 'Mn')

    # Collapse whitespace
    result = ' '.join(result.split())

    return result


def normalize_amount(amount_str: str) -> float | None:
    """
    Parse an amount string into a float.

    Handles various formats:
    - "1234" -> 1234.0
    - "1 234,56" -> 1234.56
    - "1234.56€" -> 1234.56
    - "-2 864,00" -> -2864.0

    Args:
        amount_str: String containing an amount

    Returns:
        Float value, or None if parsing fails
    """
    # Remove currency symbols and spaces
    cleaned = re.sub(r'[€$£\s]', '', amount_str)

    # Handle French format: 1 234,56 -> 1234.56
    # First remove spaces used as thousand separators
    cleaned = cleaned.replace(' ', '')

    # Then handle comma as decimal separator
    # If there's both . and ,, the last one is the decimal separator
    if ',' in cleaned and '.' in cleaned:
        # Determine which is decimal (the one closer to the end)
        comma_pos = cleaned.rfind(',')
        dot_pos = cleaned.rfind('.')
        if comma_pos > dot_pos:
            # Comma is decimal: 1.234,56
            cleaned = cleaned.replace('.', '').replace(',', '.')
        else:
            # Dot is decimal: 1,234.56
            cleaned = cleaned.replace(',', '')
    elif ',' in cleaned:
        # Only comma: assume it's decimal separator
        cleaned = cleaned.replace(',', '.')

    try:
        return float(cleaned)
    except ValueError:
        return None


def find_text_in_pdf(pdf_text: str, search_value: str, normalize: bool = True) -> str | None:
    """
    Search for a value in PDF text.

    Args:
        pdf_text: Full text extracted from PDF
        search_value: Value to search for
        normalize: Whether to normalize both texts before comparison

    Returns:
        The matching text found, or None if not found
    """
    if normalize:
        pdf_normalized = normalize_text(pdf_text)
        search_normalized = normalize_text(search_value)
        if search_normalized in pdf_normalized:
            return search_value  # Return original value
    else:
        if search_value in pdf_text:
            return search_value

    return None


# One amount as it is printed, never two amounts glued together.
#
#   -?[ ]*            optional minus, possibly followed by spaces ("-     11947")
#   \d{1,3}(?:[ ]\d{3})+   digits grouped by thousands with ONE space ("52 418")
#   | \d{1,3}(?:\.\d{3})+(?=,\d)   or with dots, when a decimal comma tells them
#                          from decimals ("1.234,50", not "1.234")
#   | \d+                  or a plain run of digits ("52418")
#   (?:[.,]\d+)?      optional decimals ("2 864,00")
#
# "Space" here is a horizontal space only: regular, non-breaking (U+00A0) or
# narrow non-breaking (U+202F). The previous pattern used \s, which also
# matches a NEWLINE: on a tax notice the calculation column
#     "-      2864\n       2864\n      52418\n      12860"
# was read as ONE number, 286428645241812860, so the revenu fiscal de
# référence of a genuine notice was "not found" (three false
# TWOD_DOC_FIELD_MISMATCH flags on a real Avis d'impôt 2023).
_H_SPACE = "[ \u00a0\u202f]"  # space, no-break space, narrow no-break space
_AMOUNT_RE = re.compile(
    rf"-?{_H_SPACE}*(?:\d{{1,3}}(?:{_H_SPACE}\d{{3}})+|\d{{1,3}}(?:\.\d{{3}})+(?=,\d)|\d+)(?:[.,]\d+)?"
)


def find_amount_in_pdf(pdf_text: str, amount: float, tolerance: float = 0.01) -> str | None:
    """
    Search for an amount in PDF text.

    This function looks for numbers that match the target amount,
    handling various formats:
    - 1234, 1 234, 1234.00, 1 234,00€
    - -1234, - 1234, -      1234 (negative with spaces)
    - 52 418 (thousands separator with space or non-breaking space)
    - 1.234,50 (thousands separator with dot, before a decimal comma)

    Args:
        pdf_text: Full text extracted from PDF
        amount: Target amount as float
        tolerance: Allowed difference (default 0.01 for rounding errors)

    Returns:
        The matching text found, or None if not found
    """
    for match in _AMOUNT_RE.finditer(pdf_text):
        found_str = match.group().strip()
        found_amount = normalize_amount(found_str)
        if found_amount is None:
            continue
        # Compare MAGNITUDES. On a tax notice the sign is carried by the
        # layout, not by the number: the withholding is printed
        # "-     11947" (the minus is the subtraction in the calculation
        # column), and a negative balance of -2864 appears as
        # "Somme qui vous est remboursée : 2 864,00 €". Every digit must
        # still match.
        if abs(abs(found_amount) - abs(amount)) <= tolerance:
            return found_str

    return None


# What may stand between two groups of characters of one number.
_GROUP_SEPARATOR = "[ \u00a0\u202f._/-]?"


def find_number_in_pdf(pdf_text: str, number: str) -> str | None:
    """
    Search for a bill or tax number, printed in one piece or in groups.

    Every letter and digit must follow in order, on one line, and no digit may
    stand right before or after: "1234" is not in "12345".

    Returns:
        The number as the page prints it, or None.

    Example:
        >>> find_number_in_pdf("Numéro fiscal : 30 12 345 678 901 C", "3012345678901")
        '30 12 345 678 901'
        >>> find_number_in_pdf("Numéro fiscal : 30 12 345 678 902", "3012345678901") is None
        True
    """
    characters = re.findall(r"[^\W_]", number)
    if not characters:
        return None
    match = re.search(rf"(?<!\d){_GROUP_SEPARATOR.join(characters)}(?!\d)", pdf_text, re.IGNORECASE)
    return match.group() if match else None


def find_bic_in_pdf(pdf_text: str, bic: str) -> str | None:
    """
    Search for a BIC, printed with or without its branch code.

    The first 8 characters are the bank, the last 3 one of its branches ("XXX" is
    the head office). A page may leave the branch out, not print another one.

    Returns:
        The signed BIC when the page prints it, or None.

    Example:
        >>> find_bic_in_pdf("BIC : EXAM FR PP", "EXAMFRPPXXX")
        'EXAMFRPPXXX'
        >>> find_bic_in_pdf("BIC : EXAMFRPP831", "EXAMFRPP839") is None
        True
    """
    signed = re.sub(r"\s+", "", bic).upper()
    if not signed:
        return None
    if signed in re.sub(r"\s+", "", pdf_text).upper():
        return bic
    bank = f"{_H_SPACE}?".join(map(re.escape, signed[:8]))
    another_branch = rf"{_H_SPACE}?(?-i:[A-Z0-9]{{3}})(?!\w)"
    return bic if re.search(rf"(?<!\w){bank}(?!\w|{another_branch})", pdf_text, re.IGNORECASE) else None


# The first letters of each month, enough to tell it from the others.
_MONTHS = ("JAN", "FEV", "MAR", "AVR", "MAI", "JUIN", "JUIL", "AOU", "SEP", "OCT", "NOV", "DEC")


def find_date_in_pdf(pdf_text: str, signed: str) -> str | None:
    """
    Search for a date signed as DDMMYYYY, printed in figures or with its month in letters.

    The order day, month, year is the one of a French page: "02/01/1990" is
    another date than "01/02/1990".

    Returns:
        The date as the page prints it, in upper case without accents, or None.

    Example:
        >>> find_date_in_pdf("né le 1er février 1990", "01021990")
        '1ER FEVRIER 1990'
        >>> find_date_in_pdf("né le 02/01/1990", "01021990") is None
        True
    """
    day, month, year = int(signed[:2]), int(signed[2:4]), signed[4:]
    months = f"0?{month}"
    if 1 <= month <= 12:
        months += rf"|{_MONTHS[month - 1]}[A-Z]*"
    match = re.search(rf"(?<!\d)(?:{signed}|0?{day}(?:ER)?[ ./-]{{1,3}}(?:{months})[ ./-]{{1,3}}{year})(?!\d)",
                      normalize_text(pdf_text))
    return match.group() if match else None
