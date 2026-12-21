"""
Reading the grand total printed on an invoice.

A page prints many sums: the net, the VAT, discounts, section totals, the grand
total. arithmetic.py compares the grand total with the e-invoice XML, so taking
one sum for another is either a false alarm or a forgery confirmed. The rule is
to never guess: every amount found on a "total" line gets a kind (see Reading),
and an amount that cannot be explained prevents any confirmation.
"""
import math
import re
from collections.abc import Callable
from typing import NamedTuple

from src.modules.overlay import CURRENCY_WORDS
from src.modules.payslip import visual_lines
from src.modules.span_conflict import money_value

# --- Grand-total anchors (lower-cased; matched as substrings of a text line) ----
# We deliberately do NOT re-derive the totals-block identity (HT + VAT = TTC) from
# the visible text: that check false-positives on legitimate invoices carrying a
# document-level charge (shipping/handling) or deduction (prepaid deposit,
# "net a payer") between the subtotal and the total, because the visible
# "subtotal/net" is the pre-charge goods total, not the taxable base. Only the
# XML carries the true post-charge TaxBasisTotalAmount, so the internal identity
# is checked THERE (charge-robust). Here we extract just the prominent visible
# total, used ONLY for the XML cross-check (set membership, which tolerates the
# deposit case). See the design spec's "Deferred" note (VAT-rate consistency is
# the charge-immune way to revive a visible-text check later).
_GRAND_ANCHORS = (
    "total ttc", "montant ttc", "total \u00e0 payer", "total a payer", "net \u00e0 payer",
    "net a payer", "amount due", "grand total", "gesamtbetrag", "bruttobetrag",
    "total", "montant total",
)

# A line that carries one of these NET/subtotal markers is NOT the grand total,
# even if it also contains the greedy bare "total" anchor ("Total HT",
# "Sous-total", "Nettobetrag"). Disqualifying them keeps the grand-total
# extraction from collapsing to "ambiguous" on every invoice that shows a
# subtotal line alongside the total.
_NOT_GRAND_MARKERS = (
    "total ht", "montant ht", "sous-total", "sous total", "subtotal",
    "net amount", "nettobetrag", "zwischensumme",
    # German document-level charge / allowance sums ("Gesamtbetrag der
    # Zuschläge"): they start with the grand-total word but are not the total.
    "zuschläge", "abschläge",
)


def _label_re(label: str) -> re.Pattern:
    """Pattern finding `label` whatever the space between its words.

    Some generators space words so widely that a visual row reads
    "Gesamtbetrag   der   Zuschläge": a plain substring test would miss it.

    Example:
        >>> bool(_label_re("total ttc").search("TOTAL   TTC   120,00"))
        True
    """
    return re.compile(r"\s+".join(re.escape(w) for w in label.split()), re.I)


_GRAND_RES = tuple(_label_re(a) for a in _GRAND_ANCHORS)
_NOT_GRAND_RES = tuple(_label_re(m) for m in _NOT_GRAND_MARKERS)
# The two anchors that say nothing about WHICH total. They are trusted only when
# the label says no more than that: "Total commande" may be another total.
_BARE_ANCHORS = ("total", "montant total")
_BARE_RES = tuple(_label_re(a) for a in _BARE_ANCHORS)
_SPECIFIC_RES = tuple(_label_re(a) for a in _GRAND_ANCHORS if a not in _BARE_ANCHORS)

# Words a bare anchor may carry and still name the grand total ("Total général
# TTC", "Total de la facture"). Any other word means another total.
_TAX_INCLUDED_WORDS = frozenset({
    "ttc", "with", "avec", "incl", "inc", "inkl", "including", "included",
    "compris", "comprise", "comprises", "inclus", "incluse", "incluses",
    "mit", "inklusive", "enthält", "enthalten", "einschliesslich", "einschl", "brutto",   # casefold: ß is ss
})
_VAT_WORDS = frozenset({
    "tva", "vat", "tax", "taxes",
    "mwst", "ust", "mehrwertsteuer", "umsatzsteuer", "steuer", "steuern",
})
# These name another sum (the VAT, the net) unless the label also says "tax
# included": "Total net TTC" is the grand total, "Total net" is not.
_TAX_OR_NET_WORDS = _VAT_WORDS | {"net"}
_TOTAL_LABEL_WORDS = CURRENCY_WORDS | _TAX_INCLUDED_WORDS | _TAX_OR_NET_WORDS | {
    "en", "de", "la", "général", "general", "amount", "facture", "invoice",
    "toutes", "due", "dû", "à", "a", "régler", "regler", "payable",
}
# Labels of a VAT, net or discount sum, each with the words that turn it back
# into the grand total: "Total TVA" / "Total TVA comprise", "Total remise" /
# "Total remise déduite". Only the VAT is always below the grand total: 8 600,00
# less a discount of 5 000,00 leaves 3 600,00 to pay.
_VAT_SUM = (_VAT_WORDS, _TAX_INCLUDED_WORDS)
_NET_AND_DISCOUNT_SUMS = (
    (frozenset({"ht"}), _TAX_INCLUDED_WORDS),
    (frozenset({"remise", "remises", "rabais", "ristourne", "ristournes", "escompte",
                "escomptes", "discount", "discounts"}),
     frozenset({"déduit", "déduite", "déduites", "après", "after", "less", "moins", "net", "nette"})),
)

# "Gesamtbetrag" is an amount to pay and also the start of "Gesamtbetrag der
# Umsatzsteuer", the VAT sum: the words after it tell. Those before it do not, a
# "USt-IdNr." may share its row.
_GERMAN_LABEL_RE = re.compile("gesamtbetrag.*", re.I)

# "T.T.C." is "TTC", not three one-letter words. Same for "H.T." and "T.V.A.".
_DOTTED_RE = re.compile(r"\b(?:T\.\s?T\.\s?C|H\.\s?T|T\.\s?V\.\s?A)\b\.?", re.I)
# "Total after tax" is the total: the two words are dropped. Not in "Umsatzsteuer
# nach Steuersatz" or "nach MwSt.-Satz", a VAT sum by rate.
_AFTER_TAX_RE = re.compile(
    rf"\b(?:nach|after|après)\s+(?:{'|'.join(sorted(_VAT_WORDS))})\b(?!\.?-)", re.I)
_WORD_RE = re.compile(r"[^\W\d_]+")
# Written after an amount, these qualify it ("Total 3 000,00 EUR HT"); written
# before one, they are its label ("HT : 3 000,00").
_TAX_QUALIFIERS = frozenset({"ht", "ttc"})
_VAT_NAMES = frozenset({"tva", "vat", "mwst", "ust"})
# Short words that start a label. Any other word of three letters or less after
# an amount is a unit or a preposition ("12,50 h", "120,00 le 15/10").
_SHORT_LABELS = frozenset({"tax", "net"})
_LONG_UNITS = frozenset({"heure", "heures", "jour", "jours"})

# One amount and no more, in a run of amounts separated by single spaces.
_ONE_AMOUNT_RE = re.compile(
    "(?<!\\d)(?:\\d{1,3}(?:[ .,'\u00a0\u202f]\\d{3})+|\\d+)[.,]\\d{2}(?!\\d)")
_COLON_RE = re.compile(r"\.?\s*[:=]")
# The end of a line, with no VAT rate: in "600,00 EUR TVA" the amount is the VAT,
# in "3 600,00 EUR (TVA 20 %)" it is not.
_AMOUNT_WITHOUT_RATE_RE = re.compile(_ONE_AMOUNT_RE.pattern + r"[^\d%]*$")
# The amount right after a word, with the VAT rate before it ("TVA 20 % 600,00"),
# its currency, and up to the next word.
_NEXT_AMOUNT_RE = re.compile(
    "[\\s.(]*(?:\\d[\\d.,]*\\s*%[\\s):=]*)?[-\u2212\u2013\u20ac$\u00a3]?\\s*" + _ONE_AMOUNT_RE.pattern
    + "\\s*(?:[\u20ac$\u00a3]|(?:eur|euros?)\\b)?\\s*", re.I)
# A monetary amount inside a line ("1 200,00", "104.90", "1.200,00"). Same
# anchored shape as overlay._AMOUNT_RE (rejects date fragments via the trailing
# lookahead), tolerant of NBSP/narrow-NBSP thousands separators. A rate
# ("TVA 20,00 %") is not an amount.
_LINE_AMOUNT_RE = re.compile("(?<!\\d)\\d[\\d\\s.,]*[.,]\\d{2}(?![.,]?\\d|\\s*%)")
# What payslip.visual_lines puts between two columns of the same visual row.
_COLUMN_GAP = "   "
# A minus sign glued to the amount: "-120,00", "-€120.00" (hyphen, true minus,
# en dash). A detached one ("Total TTC - 120,00") is a separator, not a sign.
_MINUS_BEFORE_RE = re.compile("[-\u2212\u2013][\u20ac$\u00a3]?$")
# Same, written after the amount as some German software does: "120,00-".
_MINUS_AFTER_RE = re.compile("[-\u2212\u2013](?!\\s?\\d)")


class Reading(NamedTuple):
    """One amount of a "total" line, and what its label says it is.

    kind:
        "to pay"   the label names the amount to pay: "Total TTC", "Net à payer"
        "total"    the label says nothing else than total: "Total", "Total général"
        "unknown"  another total, maybe the grand one: "Total commande"
        "other"    not the grand total, or not clear: "Total TVA", a row with
                   several amounts
    """
    kind: str
    value: float


# =============================================================================
# CUTTING A LINE INTO LABELS AND AMOUNTS
# =============================================================================

def _label_words(line: str) -> tuple[set[int], set[int]]:
    """Positions of the words that begin a label, and of those that close one,
    written after their amount ("120,00 TTC").

    HT, TTC and TVA are written before their amount or after it. The next amount
    is theirs, unless the word after THAT amount claims it: the line is read from
    its end.

    Examples (the words that begin a label are marked, HT / TTC / TVA close one
    when they are not):
        "[Total] : 120,00 EUR [dont] [TVA] 20,00"
        "[Total] : 120,00 EUR ([HT] : 100,00)"
        "[Total] 100,00 HT 20,00 TVA 120,00 TTC"      they qualify the amounts
        "[Total] HT 100,00 + [TVA] 20,00 = 120,00 TTC"
        "[Total] 12,50 h 3 000,00"                    a unit
    """
    labels, qualifiers = set(), set()
    vat_at_the_end = bool(_AMOUNT_WITHOUT_RATE_RE.search(line))    # only the last word asks
    for word in reversed(list(_WORD_RE.finditer(line))):
        name = word.group().casefold()
        if name in CURRENCY_WORDS or name in _LONG_UNITS:
            is_label = False
        elif name not in _TAX_QUALIFIERS | _VAT_NAMES:
            is_label = len(name) > 3 or name in _SHORT_LABELS
        elif _COLON_RE.match(line, word.end()):
            is_label = True
        elif own := _NEXT_AMOUNT_RE.match(line, word.end()):
            is_label = own.end() not in qualifiers
        else:
            is_label = name in _VAT_NAMES and not vat_at_the_end    # "TVA comprise"
        if is_label:
            labels.add(word.start())
        elif name in _TAX_QUALIFIERS | _VAT_NAMES:
            qualifiers.add(word.start())
        vat_at_the_end = False
    return labels, qualifiers


def _label_pieces(line: str) -> list[str]:
    """Cut a line into one piece per label and its amount.

    One line can carry several totals side by side. Read as a whole, only one
    of them would count, and a net total or a discount would hide the grand
    total. A new piece starts at the first label after an amount (in a table
    row, at the beginning of the label's cell), or after an amount's "TTC".

    Examples:
        >>> _label_pieces("Total HT : 3 000,00 Total TTC : 3 600,00")
        ['Total HT : 3 000,00', 'Total TTC : 3 600,00']
        >>> _label_pieces("Total 3 600,00 TTC 600,00 TVA")
        ['Total 3 600,00 TTC', '600,00 TVA', '']
        >>> _label_pieces("Gesamtbetrag   der   Abschläge   12,00 EUR")
        ['Gesamtbetrag   der   Abschläge   12,00 EUR']
        >>> _label_pieces("Total   12,50 heures   3 000,00 EUR")
        ['Total   12,50 heures   3 000,00 EUR']
    """
    in_table = _COLUMN_GAP in line
    labels, qualifiers = _label_words(line)
    amount_ends = [m.end() for m in _LINE_AMOUNT_RE.finditer(line)]
    pieces, start, read = [], 0, 0          # `read`: amounts already in a piece
    for word in _WORD_RE.finditer(line):
        closes = word.start() in qualifiers
        if not closes and word.start() not in labels:
            continue
        cut = word.start()
        if in_table and not closes:
            cell = line.rfind(_COLUMN_GAP, 0, cut)
            cut = cell + len(_COLUMN_GAP) if cell >= 0 else 0
        if read < len(amount_ends) and start < amount_ends[read] <= cut:
            cut = word.end() if closes else cut
            pieces.append(line[start:cut].strip())
            start = cut
            while read < len(amount_ends) and amount_ends[read] <= start:
                read += 1
    return [*pieces, line[start:].strip()]


# =============================================================================
# READING ONE PIECE
# =============================================================================

def _words(piece: str) -> set[str]:
    return {word.casefold() for word in _WORD_RE.findall(piece)}


def _signed_amount(cell: str) -> float | None:
    """First amount of one table cell, with its minus sign, or None.

    Example:
        >>> _signed_amount("-233,47 €"), _signed_amount("8,79-")
        (-233.47, -8.79)
    """
    m = _LINE_AMOUNT_RE.search(cell)
    value = money_value(m.group(0)) if m else None
    if value is None:
        return None
    negative = (_MINUS_BEFORE_RE.search(cell[:m.start()])
                or _MINUS_AFTER_RE.match(cell, m.end()))
    return round(-value if negative else value, 2)


def _amount_after_label(remainder: str) -> float | None:
    """The one amount belonging to a label, given the rest of its row, or None.

    A visual row can run through several table columns, so the row is read cell
    by cell and dropped (None) whenever the amount could be something else.

    Examples:
        >>> _amount_after_label(" :   3 600,00 EUR")
        3600.0
        >>> _amount_after_label("   3 600,00   dont TVA   600,00")  # next label: stop
        3600.0
        >>> _amount_after_label("   100,00   20,00   120,00") is None  # net, VAT, gross
        True
        >>> _amount_after_label("   3   600,00") is None  # 3 600,00, or 3 items?
        True
    """
    cells = remainder.split(_COLUMN_GAP)
    values = set()
    for i, cell in enumerate(cells):
        # The first cell is the end of the label itself ("Total TTC en euros").
        if i > 0 and not _words(cell) <= CURRENCY_WORDS | _TAX_QUALIFIERS:
            break  # another column's label: what follows belongs to it
        if len(_LINE_AMOUNT_RE.findall(cell)) > 1:
            return None  # "12,50 h 3 000,00": which one?
        value = _signed_amount(cell)
        if value is None:
            continue
        if (i > 0 and re.match(r"\d{3}(?!\d)", cell)
                and re.search(r"(?<!\d)\d{1,3}$", cells[i - 1])):
            return None  # maybe one number cut at its thousands separator
        values.add(value)
    return values.pop() if len(values) == 1 else None


def _is_plain_total_label(piece: str) -> bool:
    """True when a bare "total" says nothing more than the grand total.

    Examples:
        >>> _is_plain_total_label("Total   3 600,00 EUR")
        True
        >>> _is_plain_total_label("Total général TTC   3 600,00")
        True
        >>> _is_plain_total_label("Total commande   50,00")
        False
    """
    for match in (a.search(piece) for a in _BARE_RES):
        if not match:
            continue
        # Only the anchor's own table cell is its label.
        before = piece[:match.start()].split(_COLUMN_GAP)[-1]
        after = piece[match.end():].split(_COLUMN_GAP)[0]
        words = _words(f"{before} {after}")
        if words <= _TOTAL_LABEL_WORDS and (
                not words & _TAX_OR_NET_WORDS or words & _TAX_INCLUDED_WORDS):
            return True
    return False


def _names_other_sum(piece: str, may_be_vat: bool = True) -> bool:
    """True for the label of a VAT, net or discount sum.

    `may_be_vat` is False when the amount is too large to be a VAT sum.

    Examples:
        >>> _names_other_sum("Montant total de la TVA : 600,00")
        True
        >>> _names_other_sum("Total avec TVA : 3 600,00")
        False
        >>> _names_other_sum("Total net de remise : 3 600,00")
        False
    """
    words = _words(piece)
    sums = _NET_AND_DISCOUNT_SUMS + ((_VAT_SUM,) if may_be_vat else ())
    return any(words & names and not words & exceptions for names, exceptions in sums)


def _all_amounts(piece: str) -> set[float]:
    """Every amount of a piece, for a piece whose total is not clear.

    Never empty when the piece holds an amount: one that cannot be read is
    given as NaN, which equals nothing.

    Example:
        >>> sorted(_all_amounts("Total TTC 3 000,00 600,00 3 600,00"))
        [600.0, 3000.0, 3600.0]
    """
    amounts = set()
    for run in _LINE_AMOUNT_RE.findall(piece):       # may be several, spaced alike
        found = [money_value(m) for m in _ONE_AMOUNT_RE.findall(run)]
        amounts |= {math.nan if value is None else round(value, 2) for value in found or [None]}
    return amounts


def read_totals(text: str, largest_sum: float = math.inf) -> set[Reading]:
    """Every amount written on a "total" line, with its kind.

    No amount of such a line disappears: the ones that belong to no total are
    of kind "other". Only net totals and subtotals (_NOT_GRAND_MARKERS) are left
    out: invoices print one per section, and the XML need not know them. A net
    label that also says "TTC" holds the grand total too: it is kept.

    `largest_sum` is the largest sum of the XML, when it is known. A VAT sum is
    a part of it: a larger amount next to a VAT word is a total.

    Example:
        >>> sorted(read_totals("Total TTC : 120,00 dont TVA : 20,00"))
        [Reading(kind='other', value=20.0), Reading(kind='to pay', value=120.0)]
    """
    found = set()
    for line in (text or "").splitlines():
        line = _DOTTED_RE.sub(lambda m: re.sub(r"[.\s]", "", m.group()), line)
        line = _AFTER_TAX_RE.sub("", line)
        if not any(anchor.search(line) for anchor in _GRAND_RES):
            continue
        for piece in _label_pieces(line):
            if any(marker.search(piece) for marker in _NOT_GRAND_RES):
                if not _TAX_QUALIFIERS <= _words(piece):    # "Total HT / TTC": both sums
                    continue
                kind, value = "other", None
            else:
                kind, value = _read_piece(piece, largest_sum)
            left = _all_amounts(piece)
            if kind != "other":
                found.add(Reading(kind, value))
                left.discard(abs(value))
            found |= {Reading("other", amount) for amount in left}
    return found


def _read_piece(piece: str, largest_sum: float) -> tuple[str, float | None]:
    """Kind and amount of one label with its amount; "other" when not clear."""
    ends = [m.end() for m in (anchor.search(piece) for anchor in _GRAND_RES) if m]
    value = _amount_after_label(piece[max(ends):]) if ends else None
    if value is None:
        return "other", None
    may_be_vat = abs(value) <= largest_sum
    if any(anchor.search(piece) for anchor in _SPECIFIC_RES):
        german = _GERMAN_LABEL_RE.search(piece)
        is_other = german and _names_other_sum(german.group(), may_be_vat)
        return ("other" if is_other else "to pay"), value
    if _names_other_sum(piece, may_be_vat):
        return "other", value
    return ("total" if _is_plain_total_label(piece) else "unknown"), value


# =============================================================================
# THE GRAND TOTAL OF A PAGE
# =============================================================================

def _values(readings: set[Reading], *kinds: str) -> set[float]:
    return {reading.value for reading in readings if reading.kind in kinds}


def read_visible_total(file_path: str, text: str, contradicts: Callable[[float], bool],
                       known_sums: set[float]) -> tuple[float | None, bool]:
    """The visible grand total to compare with the XML, and whether to doubt it.

    Invoices often print "TOTAL TTC :" and its value in two table columns.
    PyMuPDF's plain text puts each cell on its own line, so the label has no
    amount next to it; the visual rows put the two back together. Both readings
    are used: the plain text also reads files whose rows cannot be rebuilt
    (rotated pages, for instance).

    A page can print several totals, one of them forged, or one of them an
    honest section sum. Against the XML, three outcomes:

      every total agrees          -> (total, False): confirmed
      the only total disagrees    -> (total, False): contradicted
      anything else               -> (None, True): doubt, nothing is concluded

    In a doubt, one case is still a contradiction: the plain text shows a label
    that can only be the amount to pay ("Total TTC"), and it disagrees.

    Args:
        contradicts: tells whether an amount is none of the totals of the XML.
        known_sums: every sum the XML states (VAT, discounts...). An amount of
            kind "other" that is not one of them is a doubt.

    Returns:
        (total, doubt). `total` is None when nothing was read or in a doubt.
        `doubt` = something on the page is not explained or could not be read: no
        match, not even the IBAN's, may then count in the document's favour.

    Example:
        Cells "TOTAL TTC :" (x=300) and "3 600,00 EUR" (x=480) on the same
        baseline -> (3600.0, False), where the plain text alone reads nothing.
    """
    rows = visual_lines(file_path)
    largest = max(map(abs, known_sums), default=math.inf)
    inline = read_totals(text, largest)
    every = inline | read_totals("\n".join(rows or []), largest)
    totals = _values(every, "to pay", "total", "unknown")
    # The totals to trust: those whose label names the grand total, else any
    # inline one ("Total commande : 120,00").
    named = _values(every, "to pay", "total") or _values(inline, "unknown")

    wrong = {value for value in totals if contradicts(value)}
    if not wrong:
        unexplained = any(
            contradicts(value) and not any(abs(value - abs(known)) < 0.005 for known in known_sums)
            for value in _values(every, "other"))
        if unexplained:
            return None, True
        return next(iter(named), None), rows is None    # rows not read: not verified
    if wrong == totals and len(named) == 1:
        return next(iter(named)), False
    to_pay = _values(inline, "to pay")
    if len(to_pay) == 1 and _values(inline, "to pay", "total", "unknown") <= wrong:
        return next(iter(to_pay)), False
    return None, True
