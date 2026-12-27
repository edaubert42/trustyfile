"""What appeared or was abolished on a known day: VAT rates, lines of a pay slip, names.

Each fact is given with its real day and where to read it. The margins (a quotation
that announces the next rate, a credit note at the old one) are in legal_dates.py.
"""

from datetime import date
from typing import NamedTuple

_ALWAYS, _STILL = date(1900, 1, 1), date(2200, 1, 1)


class Rate(NamedTuple):
    """A VAT rate and the days it applied."""
    percent: float
    first: date = _ALWAYS
    last: date = _STILL


def _any_time(*percents: float) -> tuple[Rate, ...]:
    """Rates that still apply, or whose days are not sure enough to accuse."""
    return tuple(Rate(percent) for percent in percents)


# European Commission, "VAT rates applied in the Member States" (history of each country); estv.admin.ch for
# Switzerland; gov.uk. Every rate of the country is there, islands included: one that is missing proves nothing.
VAT_RATES: dict[str, tuple[Rate, ...]] = {
    "fr": (Rate(20, date(2014, 1, 1)), Rate(10, date(2014, 1, 1)), Rate(7, date(2012, 1, 1), date(2013, 12, 31)),
           Rate(19.6, date(2000, 4, 1), date(2013, 12, 31)), Rate(20.6, last=date(2000, 3, 31)), Rate(18.6, last=date(1995, 7, 31)),
           *_any_time(0.9, 1.05, 1.75, 2.1, 5.5, 8, 8.5, 13)),
    # 16 % came back for six months in 2020
    "de": (Rate(19, date(2007, 1, 1)), Rate(16, last=date(2006, 12, 31)), Rate(16, date(2020, 7, 1), date(2020, 12, 31)), *_any_time(5, 7)),
    "at": _any_time(4.9, 5, 10, 12, 13, 19, 20),
    "be": _any_time(6, 12, 21),
    "lu": (Rate(17, date(2015, 1, 1)), Rate(16, date(2023, 1, 1), date(2023, 12, 31)), Rate(15, last=date(2014, 12, 31)), *_any_time(3, 6, 7, 8, 12, 13, 14)),
    "nl": (Rate(21, date(2012, 10, 1)), Rate(19, last=date(2012, 9, 30)), Rate(9, date(2019, 1, 1)), Rate(6, last=date(2018, 12, 31))),
    "it": (Rate(22, date(2013, 10, 1)), Rate(21, date(2011, 9, 17), date(2013, 9, 30)), Rate(20, last=date(2011, 9, 16)), *_any_time(4, 5, 10)),
    "es": (Rate(21, date(2012, 9, 1)), Rate(18, date(2010, 7, 1), date(2012, 8, 31)), Rate(16, last=date(2010, 6, 30)), *_any_time(2, 4, 5, 7, 7.5, 8, 10)),
    "pt": _any_time(4, 5, 6, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23),
    "gb": (Rate(20, date(2011, 1, 4)), Rate(17.5, last=date(2011, 1, 3)), Rate(15, date(2008, 12, 1), date(2009, 12, 31)), *_any_time(5, 12.5)),
    "ch": (Rate(8.1, date(2024, 1, 1)), Rate(7.7, date(2018, 1, 1), date(2023, 12, 31)), Rate(8, date(2011, 1, 1), date(2017, 12, 31)),
           Rate(7.6, last=date(2010, 12, 31)), *_any_time(2, 2.4, 2.5, 2.6, 3.6, 3.7, 3.8)),
}


# A seller of the Union charges a consumer abroad the rate of the buyer's country and prints its own tax
# number only: digital services since 2015, goods sold at a distance mostly since July 2021
DESTINATION_RATE_SINCE = date(2015, 1, 1)
UNION = frozenset(VAT_RATES) - {"gb", "ch"}
# The rates of the members, those of the table with their days, those of the other members at any time.
# Portugal is left out: its other rates are all here, and the 16 % of the Azores would excuse any old 16 %
UNION_RATES: tuple[Rate, ...] = (*_any_time(5, 8, 9, 11, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24, 25, 25.5, 27),
                                 *(rate for country in sorted(UNION - {"pt"}) for rate in VAT_RATES[country]))


class Fact(NamedTuple):
    """Something printed on a document that belongs to a period.

    Attributes:
        name: Shown to the reader.
        pattern: The thing, on one row (lower case, no accents, columns three spaces apart).
        first: First day it could be printed: the law or the announcement, not the day it applied.
        last: Last day a row that charges it could be printed, late corrections included.
        document: Words of the only documents it is looked for in.
        unless: Words that explain it.
    """
    name: str
    pattern: str
    first: date = _ALWAYS
    last: date = _STILL
    document: str = ""
    unless: str = r"(?!)"


FRENCH_PAY_SLIP = r"\bbulletins? de (?:paie|paye|salaire)\b|\bfiche de paie\b"
_HOME_TAX = r"^(?=.*\btaxe d'habitation\b)(?=.*\breference de l'avis\b)"      # the notice, not a lease that speaks of the tax
_AMOUNT = r"\d{1,3}(?: ?\d{3})*,\d\d(?!\d)"
_BASE = r"\d{1,2} ?\d{3},\d\d"
_CHARGED = rf"\b.*? {{2,}}-?{_AMOUNT}.*? {{2,}}-?{_AMOUNT}"      # a base, a rate, an amount
_MONACO = r"\bmonaco\b|\bccss\b|\b980\d\d\b"                    # its social security, its post codes
_STAGE = rf"\b(?:spectacles?|intermittents?|artistes?|cachets?|expatrie\w*|onss)\b|{_MONACO}"        # ONSS: Belgium
_REGION = r"auvergne|bourgogne|bretagne|centre|corse|grand est|guadeloupe|guyane|hauts|ile|martinique|mayotte|normandie|nouvelle|occitanie|pays|provence|reunion"

FACTS: tuple[Fact, ...] = (
    # --- names -----------------------------------------------------------------
    # Law 2023-1196 of 18 December 2023, name in use from 1 January 2024. "SOS France Travail Services" is another thing
    Fact("France Travail", rf"(?:^|   |\b(?:a|par|de|chez) )france travail(?=$|   |[,;:.)]| - | (?:{_REGION})\b)", first=date(2023, 1, 1)),
    Fact("BoursoBank", r"\bboursobank\b", first=date(2023, 6, 1)),                                   # 2 October 2023
    Fact("TotalEnergies", r"\btotalenergies\b", first=date(2021, 2, 1)),                             # 28 May 2021, announced in February
    Fact("Enedis", r"\benedis\b", first=date(2016, 5, 30)),                                          # 31 May 2016, ERDF before
    Fact("Engie", r"\bengie\b", first=date(2015, 4, 24)),                                            # 24 April 2015, GDF Suez before
    Fact("MaPrimeRénov'", r"\bmaprimerenov\b", first=date(2019, 6, 1)),                          # 1 January 2020
    Fact("DREETS", r"\bdreets\b", first=date(2020, 12, 9)),                                          # 1 April 2021, DIRECCTE before
    Fact("tribunal judiciaire", r"\btribunal judiciaire d[e'] ?[a-z]", first=date(2019, 3, 23)),     # law 2019-222, 1 January 2020
    # --- texts of law ------------------------------------------------------------
    Fact("règlement (UE) 2016/679", r"\b(?:ue|eu)\)? ?(?:n°|no\.?|nr\.?)? ?2016/679\b", first=date(2016, 4, 27)),   # GDPR
    Fact("art. L441-10", r"\bl\.? ?441-10\b", first=date(2019, 4, 24), unless=r"\bagricoles?\b"),    # order 2019-359
    Fact("indemnité de 40 €", r"\bindemnite forfaitaire\b.*\b40(?:,00)? ?(?:€|eur\b|euros\b)",
         first=date(2012, 3, 22), document=r"^(?=.*\brecouvrement\b)(?=.*\b(?:facture|devis|avoir)\b)"),                      # law 2012-387, 1 January 2013
    # --- pay slips -----------------------------------------------------------------
    Fact("prélèvement à la source", r"\bpreleve(?:ment)? a la source\b", first=date(2018, 8, 31), document=FRENCH_PAY_SLIP),          # 1 January 2019
    Fact("montant net social", r"\bmontant net social\b", first=date(2023, 1, 31), document=FRENCH_PAY_SLIP),                     # 1 July 2023
    Fact("AGFF", rf"\bagff{_CHARGED}", last=date(2019, 12, 31), document=FRENCH_PAY_SLIP, unless=_MONACO),   # 31 December 2018
    # Employee's share of health insurance: 31 December 2017 (Alsace-Moselle keeps one, at another rate)
    Fact("maladie 0,75 %", r"^(?!.*\b(?:complementaire|maintien|prevoyance|mutuelle)\b).*\bmaladie\b.* {2,}" + _BASE + r" {2,}0,75(?: ?%)?(?: {2,}|$)",
         last=date(2018, 6, 30), document=FRENCH_PAY_SLIP, unless=_MONACO),
    # Employee's share of unemployment insurance: 30 September 2018. Still paid by artists and technicians of the stage
    Fact("chômage (part salariale)",
         rf"\bchomage\b(?!.*\b(?:ags|apec)\b).*? {{2,}}{_AMOUNT} {{2,}}[1-9],\d{{2,4}}(?: ?%)? {{2,}}-?(?!0,00){_AMOUNT} {{2,}}[1-9],\d{{2,4}}(?: ?%)? {{2,}}-?(?!0,00){_AMOUNT}"
         r"|\bchomage\b.*? {2,}(?:" + _BASE + r" {2,}2,40?(?: ?%)?|2,40? ?%)(?: {2,}|$)",   # 2,40 %: the employee only, until 2017
         last=date(2019, 3, 31), document=FRENCH_PAY_SLIP, unless=_STAGE),
    # --- taxes and banks -------------------------------------------------------------
    Fact("audiovisuel public", r"^(?:contribution a l'audiovisuel public|redevance (?:audiovisuelle|tele\w*))\b[^\d]*[1-9]\d{1,2}\b",
         last=date(2022, 12, 31), document=_HOME_TAX),                                               # law 2022-1157, 16 August 2022
    Fact("taxe d'habitation (résidence principale)", r"^residence principale(?= -|   |$)", last=date(2023, 6, 30), document=_HOME_TAX,
         unless=r"\bsecondaires?\b|\bfonciere\b"),                                                   # 1 January 2023
    # 30 September 2010; the guarantee of securities is still 70 000 euros
    Fact("garantie des dépôts de 70 000 €", r"\bdepots\b.*\b70 ?000 ?(?:€|eur)|\b70 ?000 ?(?:€|eur).*\bdepots\b",
         last=date(2011, 12, 31), document=r"\breleve\b", unless=r"\btitres\b"),
)

# Monthly ceiling of the social security, the base of several contributions (order published each December)
CEILINGS = {2014: 3129, 2015: 3170, 2016: 3218, 2017: 3269, 2018: 3311, 2019: 3377, 2020: 3428, 2021: 3428, 2022: 3428, 2023: 3666, 2024: 3864, 2025: 3925, 2026: 4005}
