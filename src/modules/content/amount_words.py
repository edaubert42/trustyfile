"""
Amounts written in words, checked against their figures (issue #146).

A French receipt, contract or invoice often writes the same sum twice, so
that nobody can add a digit to it:

    la somme de sept cent trente-cinq euros (735,00 EUR)
    Arrêtée la présente facture à la somme de cent vingt euros

Whoever edits the figures has to rewrite the words too, and often forgets.

Two places are read, and only these, because there the words and the figures
certainly stand for the same sum:
  - words directly followed by their figures alone in brackets;
  - the closing formula of an invoice ("arrêtée ... à"): its sum must be one
    of the amounts printed in figures somewhere in the document.

What a finding proves: the document contradicts itself. A typing mistake in a
hand-made receipt does this too, so the flag is soft: it asks for a check.

Skipped, never guessed: words that do not form a valid French number (an OCR
error, "cent vingt cent"), a number that may be the end of a longer one we
cannot read ("cemt vingt", "un milliard cent"), a sum followed by cents we did
not read ("euros et 50 centimes"), and brackets holding anything but one amount.

Few real documents of the local corpus write a sum in words (2026-12-21): the
guards above, not a measurement, are what limits false alarms.

shortcut: French only, add a language when documents in it are analysed.
"""

import re
import unicodedata
from decimal import Decimal
from difflib import get_close_matches

from src.models import Flag

_VALUES = {word: value for value, word in enumerate(
    "zero un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize".split())}
_VALUES |= {"une": 1, "vingt": 20, "vingts": 20, "trente": 30, "quarante": 40, "cinquante": 50,
            "soixante": 60, "septante": 70, "huitante": 80, "nonante": 90}
_SCALES = {"mille": 1_000, "million": 1_000_000, "millions": 1_000_000}
_WORD = "(?:" + "|".join(sorted([*_VALUES, *_SCALES, "cents?", "et"], key=len, reverse=True)) + ")"
NUMBER_WORDS = rf"{_WORD}(?:[\s-]+{_WORD}){{0,20}}"     # bounded: a hostile page may repeat "un" forever

# What may stand just before a number written in front of brackets. Anything else
# could be a misread or unsupported part of it ("cemt", "milliards"): skip.
_BEFORE_A_NUMBER = re.compile(r"(?:^|[:;,.(=\"«]|\b(?:de|a|entre|soit|montant|somme)|\bd')$")

# "cent vingt euros", "un million d'euros", "douze euros et cinquante centimes"
_SUM = (rf"\b(?P<euros>{NUMBER_WORDS})\s+(?:d')?euros?\b"
        rf"(?:\s+(?:et\s+)?(?P<cents>{NUMBER_WORDS})\s+(?:centimes?|cents?)\b)?")
# "1 200,50", "1.200,50", "1200.50", "1,200.50", "1'200.50". A thousands separator is never a
# line break: "1" above "120,00" is a quantity and a price.
_FIGURES = (r"(?<![\d.,])(?P<units>\d{1,3}(?:,\d{3})+(?=\.\d{2})|\d{1,3}(?:[ .']\d{3})+|\d+)"
            r"(?:[.,](?P<decimals>\d{2}))?(?![\d.,]*\d)")
_CURRENCY = r"(?:€|eur\b|euros?\b)"

_SUM_THEN_FIGURES = re.compile(rf"{_SUM}\s*\(\s*{_FIGURES}\s*{_CURRENCY}\s*\)")
_CLOSING_FORMULA = re.compile(
    rf"\barretee?\s+(?:la|le)\s+present[e]?\s+\w+\s+a\s+(?:la\s+somme\s+de\s+)?{_SUM}")
# What may be the rest of a sum: on the same line any number or "et"; on the next
# one only a number of cents ("50 cts"), because "150,00" is something else.
_MORE_ON_THE_LINE = re.compile(rf" ?,? ?(?:et\b|\d|{_WORD}\b)")
_CENTS_NEXT_LINE = re.compile(rf"\s*,?\s*(?:et\s+)?(?:[\do]{{1,2}}|{NUMBER_WORDS})\s*c(?:en)?ts?\b")
_AMOUNT_NEXT_LINE = re.compile(r"\s*\d[\d .]*[.,]\d{2}\b")
_ANY_FIGURES = re.compile(_FIGURES)
# "cent euros TTC et 56 cts": the tax words are skipped only when cents follow them.
# "cent euros TTC 150 €" or "TTC et payable à réception" say nothing about cents.
_TAX_BEFORE_CENTS = re.compile(
    r"^\s*(?:ttc|ht|toutes taxes comprises|hors taxes?)\b"
    rf"(?=\s*,?\s*(?:et\s+)?(?:[\do]{{1,2}}|{NUMBER_WORDS})\s*c(?:en)?t(?:ime)?s?\b)")


def _normalize(text: str) -> str:
    """Lower case, no accents, single spaces, line breaks kept: "Arrêtée  à" -> "arretee a"."""
    decomposed = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return "\n".join(" ".join(line.split()) for line in plain.splitlines())


def french_number(words: str) -> int | None:
    """Value of a number written in French words, None when it is not one.

    Example:
        >>> french_number("sept cent trente-cinq")
        735
        >>> french_number("deux mille quatre-vingt-dix-neuf")
        2099
        >>> french_number("cent vingt cent") is None
        True
    """
    total, group, scale_above = 0, 0, None       # group: what precedes "mille", "million"
    started = False                              # "cent" alone is 100, "zero cent" is not a number
    tokens = re.split(r"[\s-]+", words.strip())
    if not tokens or tokens[0] == "et" or tokens[-1] == "et":
        return None
    for word in tokens:
        if word == "et":
            continue
        if word in _SCALES:
            scale = _SCALES[word]
            if scale_above is not None and scale >= scale_above:
                return None                      # "mille mille", "mille millions"
            total += (group if started else 1) * scale
            group, started, scale_above = 0, False, scale
            continue
        if word in ("cent", "cents"):
            if group > 19:
                return None                      # "vingt cent"
            group = (group if started else 1) * 100
        else:
            value, last = _VALUES[word], group % 100
            if value == 20 and last == 4:
                value = 76                       # quatre-vingt: 4 + 76
            elif last and not (last % 10 == 0 and (value < 10 or (last in (60, 80) and value < 17))):
                return None                      # "trente vingt", "deux trois"
            group += value
        started = True
    return total + group


def _sum_in_words(match: re.Match) -> Decimal | None:
    """The sum a match of _SUM writes in words, cents included."""
    euros = french_number(match["euros"])
    cents = french_number(match["cents"]) if match["cents"] else 0
    if euros is None or cents is None or cents > 99:
        return None
    return Decimal(euros) + Decimal(cents) / 100


def _sum_in_figures(match: re.Match) -> Decimal:
    """The sum a match of _FIGURES writes in figures: "1 200,50" -> 1200.50."""
    return Decimal(re.sub(r"\D", "", match["units"]) + "." + (match["decimals"] or "0"))


def _may_go_on(after: str) -> bool:
    """True when what follows a sum may be cents we did not read.

    Example:
        >>> _may_go_on("\\net 50cts"), _may_go_on("\\net cinquamte cemtimes")
        (True, True)
        >>> _may_go_on("\\net payable sous 30 jours"), _may_go_on("\\n150,00")
        (False, False)
    """
    after = _TAX_BEFORE_CENTS.sub("", after)
    if _MORE_ON_THE_LINE.match(after) or _CENTS_NEXT_LINE.match(after):
        return True
    if _AMOUNT_NEXT_LINE.match(after):
        return False
    # The same misread by an OCR: "el 5O cemtimes". Every word up to "centimes"
    # may be a number: "Montants arrondis au centime" is something else.
    for position, word in enumerate(re.findall(r"\w+", after[:80].replace("rn", "m"))[:6]):
        if get_close_matches(word, ("centimes", "centime"), cutoff=0.81):
            return position > 0
        if not _may_be_a_number(word):
            return False
    return False


def _may_be_a_number(word: str) -> bool:
    """True for a number, an "et", or what an OCR makes of them.

    Example:
        >>> [_may_be_a_number(word) for word in ("50", "5o", "cinquamte", "dlx", "so", "ct")]
        [True, True, True, True, True, True]
        >>> [_may_be_a_number(word) for word in ("montant", "arrondis", "au", "en")]
        [False, False, False, False]
    """
    if re.search(r"\d", word):
        return True
    if len(word) <= 2:
        return word not in ("au", "en", "le", "la", "du", "de")
    return bool(get_close_matches(word, _VALUES, cutoff=0.6 if len(word) == 3 else 0.75))


def _flag(match: re.Match, words: Decimal, figures: Decimal | None) -> Flag:
    printed = f"the figures say {figures:.2f}" if figures is not None else "no figure in the document matches"
    return Flag(
        # Critical but SOFT, like PAYSLIP_NET_MISMATCH: alone it lands in
        # REVIEW ("check this"), never in a fraud band.
        severity="critical",
        code="CONTENT_AMOUNT_WORDS_MISMATCH",
        message=f"The amount in words is {words:.2f} but {printed}",
        details={"words": float(words), "figures": None if figures is None else float(figures),
                 "text": " ".join(match["euros"].split())},
    )


def check_amount_in_words(text: str) -> list[Flag]:
    """CONTENT_AMOUNT_WORDS_MISMATCH: a sum in words is not the sum in figures.

    Args:
        text: The text of the whole document.

    Returns:
        At most one flag, for the first sum that disagrees.

    Example:
        >>> flag, = check_amount_in_words("la somme de cent vingt euros (150,00 EUR)")
        >>> flag.details["words"], flag.details["figures"]
        (120.0, 150.0)
        >>> check_amount_in_words("la somme de cent vingt euros (120,00 EUR)")
        []
    """
    norm = _normalize(text)
    for match in _SUM_THEN_FIGURES.finditer(norm):
        if not _BEFORE_A_NUMBER.search(norm[:match.start()].rstrip()[-20:]):
            continue
        words, figures = _sum_in_words(match), _sum_in_figures(match)
        if words is not None and words != figures:
            return [_flag(match, words, figures)]
    printed = {_sum_in_figures(m) for m in _ANY_FIGURES.finditer(norm)}
    for match in _CLOSING_FORMULA.finditer(norm):
        words = _sum_in_words(match)
        if words is not None and words not in printed and not _may_go_on(norm[match.end():]):
            return [_flag(match, words, None)]
    return []
