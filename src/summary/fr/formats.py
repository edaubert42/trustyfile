"""
Numbers, amounts and dates as French writes them.
"""


def _decimal_fr(value: float) -> str:
    """One decimal at most, with a comma: 1.8 -> "1,8", 2.0 -> "2"."""
    return f"{round(value, 1):g}".replace(".", ",")


def _eur_fr(value: float) -> str:
    """French money format: thin-space thousands, comma decimals.

    Example:
        >>> _eur_fr(2400)
        '2 400,00'
    """
    return f"{value:,.2f}".replace(",", "\u202f").replace(".", ",")


def _date_fr(iso: str) -> str:
    """ISO date to French order ("2024-02-28" -> "28/02/2024")."""
    year, month, day = iso.split("-")
    return f"{day}/{month}/{year}"
