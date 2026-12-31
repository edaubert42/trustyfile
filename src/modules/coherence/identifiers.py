"""Numbers that carry their own proof: the last digits follow from the others.

Whoever changes one digit of a tax number or of a payment reference, or makes
one up, does not know it. No program prints a wrong one: it is copied from a
register, or computed. The rules are those of the python-stdnum library.

SIRET, SIREN, French VAT, NIR and IBAN are checked by the content module.
"""

import re
from collections.abc import Callable, Iterator

from stdnum import get_cc_module, luhn
from stdnum.be import ogm_vcs
from stdnum.ch import esr, uid
from stdnum.eu import at_02
from stdnum.exceptions import InvalidChecksum, ValidationError
from stdnum.fr import nif

from src.models import Flag
from src.modules.coherence.sheet import Sheet, placeholder
from src.modules.shared.run_checks import finding

CODE = "COHERENCE_IDENTIFIER"

# The countries whose two letters stand before a VAT number, France apart. Not
# read, because they are words too: NO ("VAT no 727..."), EL ("IVA el 12-01...") and SI.
_VAT_COUNTRIES = "at be bg ch cy cz de dk ee es fi gb hr hu ie it lt lu lv mt nl pl pt ro se sk xi".split()
_VAT = re.compile(r"\b(?:vat|tva|btw|mwst|ust|uid|iva|nif|moms|alv|intracom\w*)\b[^\d\n]{0,25}?"
                  rf"\b((?:{'|'.join(_VAT_COUNTRIES)})e?[ -]?[a-z]?\d(?:[ -]?\d|\.\d(?=\d\d)){{6,12}}(?:[a-z]{{1,2}}(?:\d{{2}})?)?)(?![a-z\d]| ?[.-]?\d)")


def _vat(number: str) -> None:
    """The VAT rule of the country named by the first two letters."""
    number = number.replace("xi", "gb")         # Northern Ireland
    if number.startswith("ch"):                 # ch.vat wants the "MWST" printed after it
        uid.validate(number)
    else:
        get_cc_module(number[:2], "vat").validate(number)


# A number, in the first group, and the rule that raises when it is wrong
_NUMBERS: tuple[tuple[re.Pattern, Callable[[str], object]], ...] = (
    (_VAT, _vat),
    # SEPA creditor: "FR46ZZZ005002". The French one has 6 characters after ZZZ
    # (EPC262-08), often with the mandate reference glued to it.
    (re.compile(r"\b(fr ?\d{2} ?zzz ?[\da-z]{6}|(?!fr)[a-z]{2} ?\d{2} ?zzz ?[\da-z]{6,28}\b)"), at_02.validate),
    # French tax number, on a tax notice
    (re.compile(r"\bnumero fiscal\b[^\d\n]{0,25}([0-3]\d ?\d{2} ?\d{3} ?\d{3} ?\d{3})(?! ?\d)"), nif.validate),
    # French doctor's number, on a prescription
    (re.compile(r"\brpps\b[^\d\n]{0,6}(\d{11})(?!\d)"), luhn.validate),
    # Payment reference of Belgium
    (re.compile(r"(\+\+\+ ?\d{3}/\d{4}/\d{5} ?\+\+\+)"), ogm_vcs.validate),
    # Payment reference of Switzerland, a few lines after the Swiss account it goes with
    (re.compile(r"\b(?:ch|li)\d{2} ?\d{4}[\s\S]{0,400}?(?<!\d)(?<!\d )(\d{2}(?: \d{5}){5})(?! ?\d)"), esr.validate),
)


def _wrong_numbers(text: str) -> Iterator[str]:
    """The numbers of a text whose check digits are wrong.

    Only the check digits accuse: a wrong length may be a number read badly.

    Examples:
        >>> list(_wrong_numbers("n° tva : be 0428.759.497, rpps 10003876546"))
        []
        >>> list(_wrong_numbers("n° tva : be 0428.759.498"))
        ['BE 0428.759.498']
        >>> list(_wrong_numbers("vat no 727 2558 22, tva de 1 234 567.89"))
        []
    """
    for pattern, validate in _NUMBERS:
        for match in pattern.finditer(text):
            try:
                validate(match[1])
            except InvalidChecksum:
                if not placeholder(match[1]):
                    yield match[1].upper()
            except ValidationError:
                pass


def check_identifiers(sheet: Sheet) -> Flag | None:
    """A labelled number whose check digits are wrong.

    Example:
        "RPPS 10073951264", the last digit should be 0 -> Flag(kind="check_digit")
    """
    for index, page in enumerate(sheet.pages):
        for number in _wrong_numbers(re.sub(r" {2,}", " ", page)):
            return finding(CODE, "check_digit", number, index)
    return None


CHECKS = (check_identifiers,)
