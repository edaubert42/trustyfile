"""
What a 2D-Doc says, in the order a person looks for it: whose document it is,
the one value people open it for, up to four more, then the rest by theme.

The choices and the formats are those of the 2D-Doc Scan phone app. Names of
fields, formats and themes: src/data/twod_doc_fields.json.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from src.i18n import translator
from src.modules.twod_doc import FIELDS, TwoDocData, TwoDocField, hex_date_to_date

Row = tuple[str, str]  # label, value

HIGHLIGHTS = 4
THEMES = ("identity", "amounts", "details", "places", "dates", "references")

# Who the document is about: the first group whose last field is present.
HOLDERS = [group.split() for group in (
    "10", "12 13", "30", "60 62", "61 62", "60 6G", "46", "73 72", "81 80", "B0 B2", "B1 B2", "F0 F1", "L1 L0",
    "I4 I3", "FI", "4N", "4G", "4K", "C2 C1", "DK DJ", "DC DB", "DR DQ", "D1", "DM", "DE", "DT", "JB", "92", "87", "60",
)]
# An address, line by line ("+" joins on the same line).
ADDRESSES = [[line.split("+") for line in address.split()] for address in (
    "20 21 22 23 24+25+26", "6S 6T 6U 6V 6W+6X+6Y", "HI HJ+HK+HL", "4O 4P+4Q", "AU AV AW AX AY+AZ", "J4 J5 J6+J7+J9",
)]
# The one thing people open the document for: the first of these, else the
# address, else the first of IMPORTANT.
HERO = """
    41 58 5A 39 38 4D 4J 31 35 94 AG E5 E0 F5 FM L3 A1 HM 85 82 BK BG D0 D6 DA DZ I0 5T G3 6J 66 AH AL ED J2 8D 6O
""".split()
# What a reader looks for next, most useful first.
IMPORTANT = """
    4V 4X 4W 43 4Z 45 48 1D 18 1A 32 53 54 5O 5M 55 56 5C 5X 50 36 37 4E 4I
    E6 E4 E2 E3 AC EC EA E9 65 62 63 64 6G 72 6M 6P 69 6A 67 68 6Q 6Z 6N 08 40 44 47 49 4Y
    A2 A3 AA A9 AP AR AQ C3 C7 C6
    70 71 77 75 BI BH BJ BA BF BB B7 B8
    F6 F2 FH FK FT FL FC FD L5 L7 L8 L9 LA L2
    4C 4F 4H 4L 4M 4U 4T 4S 8C 8A 83 84 86 AI AJ AK A0 6F
    90 91 93 95 96 G0 G1 G2 G4 HO HQ HR HS I5 I6
    D5 D3 D4 D7 D8 D9 DE DM DT DQ H4 H5 HC J0 J1 J3 JT K4 K7 K8 K9 06 6H
""".split()
RANK = {di: rank for rank, di in enumerate(HERO + IMPORTANT)}


@dataclass(frozen=True)
class Summary:
    """One 2D-Doc, sorted. `sections`: (theme, rows), without the empty themes."""

    holder: str | None
    hero: Row | None
    highlights: list[Row]
    sections: list[tuple[str, list[Row]]]


def _day(value: date | None) -> str | None:
    return f"{value:%d/%m/%Y}" if value else None


def _digits_to_date(digits: str) -> str | None:
    """"08051942" -> "08/05/1942". A few fields are written YYYYMMDD: "19" or
    "20" is never a month, so the two cannot be mixed up."""
    if not re.fullmatch("[0-9]{8}", digits):
        return None
    if int(digits[4:6]) <= 12:
        return f"{digits[6:]}/{digits[4:6]}/{digits[:4]}"
    return f"{digits[:2]}/{digits[2:4]}/{digits[4:]}"


def _euros(value: str, lang: str) -> str | None:
    """"-1234567,5" -> "-1 234 567,50 €" (en: "-1,234,567.50 €")."""
    match = re.fullmatch(r"(-?)([0-9]{1,15})(?:[.,]([0-9]+))?", value)
    if not match:
        return None
    sign, units, cents = match.groups()
    amount = f"{int(units):,}" + (f".{cents:0<2}" if cents else "")
    if lang == "fr":
        amount = amount.replace(",", "\u202f").replace(".", ",")
    return f"{sign}{amount}\u202f€"


def _convert(value: str, kind: str | dict[str, str] | None, lang: str) -> str | None:
    """The value in the format of its field, None when it does not fit it."""
    t = translator(lang)
    if isinstance(kind, dict):
        # shortcut: the official wording of a coded value is French on the English page too;
        # translate them in twod_doc_fields.json if English readers ask.
        return kind.get(value.strip())
    if kind == "sex":
        return t(f"twod_sex_{value}") if value in ("M", "F", "X", "U") else None
    if kind == "bool":
        return {"0": t("twod_no"), "1": t("twod_yes")}.get(value)
    if kind == "euros":
        return _euros(value, lang)
    if kind == "days":
        return _day(hex_date_to_date(value)) if re.fullmatch("[0-9A-F]{4}", value) else None
    if kind == "date":
        return _digits_to_date(value)
    if kind in ("time", "datetime"):
        day, clock = (_digits_to_date(value[:8]), value[8:]) if kind == "datetime" else ("", value)
        if day is None or not re.fullmatch("[0-9]{4}([0-9]{2})?", clock):
            return None
        clock = ":".join(re.findall("..", clock))
        return f"{day}{' à ' if lang == 'fr' else ', '}{clock}" if day else clock
    if kind in ("name", "address"):
        return (" " if kind == "name" else ", ").join(part for part in value.split("/") if part)
    if kind == "integer" and re.fullmatch(r"[0-9]{1,15}([.,][0-9]+)?", value):
        number = re.sub("^0+(?=[0-9])", "", value)
        return number.replace(".", ",") if lang == "fr" else number.replace(",", ".")
    if kind == "base36" and re.fullmatch("[0-9A-Z]", value):
        return str(int(value, 36))
    if kind == "hex" and re.fullmatch("[0-9A-F]{1,8}", value):
        return str(int(value, 16))
    if kind == "schoolYear" and re.fullmatch("[0-9A-F]{3}", value):
        return f"{int(value, 16) - 1}-{int(value, 16)}"
    return None


def format_field(field: TwoDocField, lang: str) -> str:
    """
    A signed value as a person reads it, or as it was signed when it does not
    fit the format of its field.

    Example:
        >>> format_field(TwoDocField("69", "08051942"), "fr")
        '08/05/1942'
        >>> format_field(TwoDocField("69", "INCONNUE"), "fr")
        'INCONNUE'
    """
    text = _convert(field.value, FIELDS.get(field.di, {}).get("format"), lang) or field.value.strip()
    return f"{text}…" if field.truncated else text


def summarize(code: TwoDocData, lang: str) -> Summary:
    """
    Sort the fields of a 2D-Doc. Every field that has a value is in the
    result, once.

    Example: a tax notice -> holder "MARTIN CLAIRE", hero ("Revenu fiscal de
    référence", "41 250 €"), highlights (tax, withheld, left to pay, shares),
    sections [("dates", [("Année des revenus", "2025"), ...]), ...]
    """
    t = translator(lang)
    left = [field for field in code.fields if field.value.strip()]

    def take(di: str) -> TwoDocField | None:
        field = next((f for f in left if f.di == di), None)
        if field:
            left.remove(field)
        return field

    def join(dis: list[str]) -> str:
        return " ".join(format_field(field, lang) for di in dis if (field := take(di)))

    def row(field: TwoDocField) -> Row:
        label = FIELDS.get(field.di, {}).get(lang) or t("twod_field").format(di=field.di)
        return label, format_field(field, lang)

    def take_rows(dis: list[str], limit: int) -> list[Row]:
        rows: list[Row] = []
        for di in dis:
            if len(rows) < limit and (field := take(di)):
                rows.append(row(field))
        return rows

    present = {field.di for field in left}
    holder = join(next((group for group in HOLDERS if group[-1] in present), [])) or None
    addresses = [(t("twod_address"), lines) for address in ADDRESSES
                 if (lines := "\n".join(filter(None, map(join, address))))]
    first = take_rows(HERO, 1)
    if not first:
        first = [addresses.pop(0)] if addresses else take_rows(IMPORTANT, 1)
    highlights = addresses + take_rows(HERO + IMPORTANT, HIGHLIGHTS - len(addresses))

    themes: dict[str, list[Row]] = {theme: [] for theme in THEMES}
    for field in sorted(left, key=lambda f: RANK.get(f.di, len(RANK))):
        themes[FIELDS.get(field.di, {}).get("theme", "details")].append(row(field))
    for key, day in (("twod_issued_on", code.header.emission_date), ("twod_signed_on", code.header.signature_date)):
        if day:
            themes["dates"].append((t(key), _day(day)))
    return Summary(holder, first[0] if first else None, highlights,
                   [(theme, rows) for theme, rows in themes.items() if rows])
