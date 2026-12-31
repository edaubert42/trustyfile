"""Something printed on the page did not exist yet, or no longer, on the day of the document.

An old invoice or pay slip made today from a recent template, or an old file
given a new date, keeps a rate, a line or a name of the other period: VAT at
20 % in 2009, a pay slip of 2026 with a contribution abolished in 2018.

Honest issuers keep old words for years, so an old rate or contribution counts
only when it is charged. What is too recent has one honest reason, a document
issued again: it then prints a recent date somewhere, and one is enough to
excuse it.
"""

import re
from collections.abc import Iterator
from datetime import date, timedelta

from src.models import Flag
from src.modules.coherence.document_day import Days, dates, document_days
from src.modules.coherence.legal_facts import (CEILINGS, DESTINATION_RATE_SINCE, FACTS, FRENCH_PAY_SLIP, UNION, UNION_RATES,
                                               VAT_RATES, Rate)
from src.modules.coherence.sheet import NEW_PAGE, Sheet
from src.modules.shared.run_checks import finding

CODE = "COHERENCE_DATE"

_BEFORE = timedelta(days=184)           # a quotation of the last months already uses the next rate
_AFTER = timedelta(days=731)            # a credit note, a building site, a yearly regularisation keep the old one

_VAT = r"(?:t\.?v\.?a|m\.?w\.?st|ust|umsatzsteuer|mehrwertsteuer|vat|i\.?v\.?a|btw)"
_PERCENT = r"(\d{1,2}(?:[.,]\d{1,2})?)"
# "Ritenuta 20 %   IVA 22 %", "MwSt., 3 % Skonto": a percent next to the tax that is not its rate
_NOT_THE_RATE = r"remise|rabais|escompte|acompte|retenue|commission|rabatt|skonto|provision|discount|deposit|sconto|ritenuta|retencion|irpf|descuento|penalite|interet|majoration"
_VAT_ROW = re.compile(rf"\b{_VAT}\b\.?(?! ?-?(?:id|nr|no|n°))(?:(?!{_NOT_THE_RATE})[^%\d]){{0,30}}{_PERCENT} ?%"
                      rf"|(?<![\d.,]){_PERCENT} ?% (?:(?!   )[^\d%]){{0,12}}\b{_VAT}\b(?! (?:incl|excl|escl|compris|non|hors|en sus)|[^%\d]{{0,30}}\d[\d.,]* ?%)")
_RATE_FIRST = re.compile(rf"^{_PERCENT} ?% {{2,}}\d")
_MONEY = re.compile(r"(?<![\d.,])\d{1,3}(?:[ .,'’]?\d{3})*[.,]\d\d(?![\d%]| ?%)")
_CREDIT_NOTE = re.compile(r"\bavoir\b|\bcredit note\b|\bgutschrift\b|\bnota di credito\b|\bcreditnota\b|\babono\b|\brectificati\w+\b")
_ARREARS = re.compile(r"\bregul\w*|\brappels?\b|\barrieres?\b")
# Who sells, who buys: a sale abroad may use the rate of either country. By tax number, by a word of
# the country, or else by the name of the tax next to a currency
_COUNTRY = re.compile(r"\b(at|be|bg|cy|cz|dk|ee|el|es|fi|fr|gb|hr|hu|ie|it|lt|lu|lv|mt|nl|pl|pt|ro|se|si|sk|xi)[ -]?[a-z]?\d(?:[ .]?\d){6,11}(?:[a-z]\d{0,2})?\b"
                      r"|\b(?<!capital )(de) ?\d{3} ?\d{3} ?\d{3}\b(?! ?\d| ?(?:€|eur|pesos|chf))"         # "capital de 143 041 457 euros"
                      r"|\b(che)[ -]?\d{3}\.\d{3}\.\d{3}\b")
_FRENCH_VAT = re.compile(r"\bfr ?\d{2} ?\d{3} ?\d{3} ?\d{3}\b")
_HIGHEST_VAT = 27                       # Hungary
_COUNTRY_WORDS = {country: re.compile(words) for country, words in {
    "fr": r"\bsiret\b|\bsiren\b|\brcs\b", "de": r"\bsteuernummer\b|\bamtsgericht\b|\bhrb\b", "at": r"\bfirmenbuch\w*|\bosterreich\b", "nl": r"\bkvk\b",
    "it": r"\bpartita iva\b|\bp\.? ?iva\b|\bcodice fiscale\b", "es": r"\b[cn]if\b.{0,60}\biva\b", "pt": r"\bcontribuinte\b|\bnipc\b"}.items()}
_TAX_AND_CURRENCY = tuple((re.compile(tax), re.compile(currency), countries) for tax, currency, countries in (
    (r"\btva\b", r"€|\beur\b", {"fr", "be", "lu"}), (r"\b(?:mwst|ust|umsatzsteuer|mehrwertsteuer)\b", r"€|\beur\b", {"de", "at", "lu"}),
    (r"\bbtw\b", r"€|\beur\b", {"nl", "be"}), (r"\biva\b", r"€|\beur\b", {"it", "es", "pt"}), (r"\bvat\b", r"£|\bgbp\b", {"gb"}),
    (r"\b(?:tva|mwst|iva|vat)\b", r"\bchf\b", {"ch"})))
# "TVA 20 %" of Morocco, "TVA 19 %" of Romania: the name of the tax says nothing there
_OTHER_CURRENCY = re.compile(r"\b(?:mad|dhs?|dinars?|dirhams?|tnd|dzd|ron|lei|f ?cfa|xof|xaf|xpf|cfp)\b")
_CAPPED = re.compile(r"\b(?:plafonnee?|tranche (?:1|a)|t1|ta)\b.*? {2,}(\d ?\d{3},\d\d) {2,}\d")
_CEILING = re.compile(r"\bplafond\b(?=.{0,30}\b(?:s\.?s|securite sociale|mois|mensuel|pmss)\b)[^\d]*? {2,}(\d ?\d{3}(?:,\d\d)?)(?: |$)")
_GROSS = re.compile(r"^(?:total |salaire )?brut\b[^\d]*(\d{1,3}(?: ?\d{3})*,\d\d)", re.M)


def _pages(sheet: Sheet) -> Iterator[tuple[int, str]]:
    """Each row with its page."""
    page = -1
    for row in sheet.rows:
        if row == NEW_PAGE:
            page += 1
        else:
            yield page, row


def _shown(name: str, day: date) -> str:
    return f"{name}, {day:%d/%m/%Y}"


def _countries(sheet: Sheet) -> set[str]:
    """The countries whose VAT the page may charge.

    Examples:
        "TVA FR 27 552 081 317 ... BTW NL 004495445B01" -> {"fr", "nl"}
        "Steuernummer 12/345/67890" -> {"de"}
        "btw 21 %   € 42,00" -> {"nl", "be"}
    """
    text = sheet.flat
    found = {(country or german or "ch").replace("xi", "gb") for country, german, _ in _COUNTRY.findall(text)}
    found |= {country for country, words in _COUNTRY_WORDS.items() if words.search(text)}
    if found or _OTHER_CURRENCY.search(text):
        return found
    return {country for tax, currency, countries in _TAX_AND_CURRENCY if tax.search(text) and currency.search(text) for country in countries}


def _value(text: str) -> float:
    """"1 200,00", "1.200,00" and "1,200.00" are 1200.0, "19,6" is 19.6."""
    whole, sign, cents = re.fullmatch(r"(.*?)(?:([.,])(\d{1,2}))?", text).groups()
    return float(re.sub(r"\D", "", whole) + (f".{cents}" if sign else ""))


def _too_early(first: date, days: Days, margin: timedelta = timedelta()) -> bool:
    """The document, and every date it prints, are before the first day."""
    return days.last < first - margin and days.latest < first


def _applied(rate: Rate, days: Days) -> bool:
    """The rate, margins included, may be charged on the day of the document."""
    return days.oldest <= rate.last + _AFTER and not _too_early(rate.first, days, _BEFORE)


def _of_a_buyer_abroad(percent: float, countries: set[str], days: Days) -> bool:
    """The rate may be the one of another country of the Union, where the consumer lives.

    Example:
        Italian seller, 2026, "TVA 20 %", the French rate of that day -> True
    """
    if not countries <= UNION or days.last < DESTINATION_RATE_SINCE:
        return False
    return any(rate.percent == percent and _applied(rate, days) for rate in UNION_RATES)


def _vat_rows(sheet: Sheet) -> Iterator[tuple[int, str, bool]]:
    """The VAT rates that are charged: page, rate, and whether the row holds a base and its tax.

    Examples:
        "tva 20 %   84,00" -> "20", False
        "taux   base ht   montant tva", then "20 %   420,00   84,00" -> "20", True
    """
    title = -10                                         # rows since the title of a VAT table
    for page, row in _pages(sheet):
        title = 0 if re.search(rf"\b{_VAT}\b", row) and "%" not in row else title + 1
        amounts = [_value(text) for text in _MONEY.findall(row)]
        if not amounts or dates(row):
            continue                                    # "Rappel du 12/03/2013, TVA 19,6 %": the rate of that day
        found, in_table = _VAT_ROW.search(row), _RATE_FIRST.match(row)
        text = found and (found[1] or found[2]) or in_table and in_table[1]
        if not text or found and found[2] and re.search(_NOT_THE_RATE, row[:found.end()]):
            continue                                    # "Remise 15 % avant TVA", "25 % d'acompte (TVA)"
        taxed = any(abs(base * _value(text) / 100 - tax) < 0.011 for base in amounts for tax in amounts if tax)
        if found or taxed and 0 <= title <= 4:
            yield page, text, taxed


def check_vat_rate(sheet: Sheet) -> Flag | None:
    """A VAT rate charged years before it existed, or long after it was changed.

    Examples:
        Invoice of 12/05/2009, French seller, "TVA 20 %   84,00" -> Flag(kind="not_yet"), 20 % started in 2014
        Invoice of 15/10/2026, "TVA 19,6 %   196,00" -> Flag(kind="no_longer")
        "18 %   1 665,00   299,70" between two French companies -> Flag(kind="never")
    """
    days, countries, flat = document_days(sheet), _countries(sheet), sheet.flat
    if days is None or not countries or not countries <= VAT_RATES.keys():
        return None
    # Abroad, the rate is the one of the buyer: both companies must be French
    all_french = countries == {"fr"} and len(set(_FRENCH_VAT.findall(flat))) > 1
    for page, text, taxed in _vat_rows(sheet):
        name, percent = f"TVA {text} %", _value(text)
        rates = [rate for country in countries for rate in VAT_RATES[country] if rate.percent == percent]
        if rates:
            # Two French companies: the sale is at home
            abroad = not all_french and _of_a_buyer_abroad(percent, countries, days)
            if not abroad and not any(_applied(rate, days) for rate in rates):
                if not any(days.oldest > rate.last + _AFTER for rate in rates):
                    return finding(CODE, "not_yet", _shown(name, days.last), page)
                if not _CREDIT_NOTE.search(flat):
                    return finding(CODE, "no_longer", _shown(name, days.first), page)
        elif taxed and 0 < percent <= _HIGHEST_VAT and all_french:
            return finding(CODE, "never", _shown(name, days.last), page)
    return None


def check_facts(sheet: Sheet) -> Flag | None:
    """A name, a text of law or a line of a pay slip of another period.

    Examples:
        Pay slip of 31/05/2021 with "Montant net social" -> Flag(kind="not_yet"), printed since 2023
        Pay slip of October 2026 with a line "AGFF   3 180,00   0,80   25,44" -> Flag(kind="no_longer")
    """
    days, flat = document_days(sheet), sheet.flat
    if days is None:
        return None
    for fact in FACTS:
        if fact.document == FRENCH_PAY_SLIP and not days.slip:
            continue
        # Without a label, an old day may be the one of an operation in a list downloaded today
        early, late = days.said and _too_early(fact.first, days), days.oldest > fact.last
        if (early or late) and re.search(fact.document, flat) and not re.search(fact.unless, flat):
            for page, row in _pages(sheet):
                if re.search(fact.pattern, row) and not (late and _ARREARS.search(row)):
                    return finding(CODE, "not_yet", _shown(fact.name, days.last), page) if early else \
                        finding(CODE, "no_longer", _shown(fact.name, days.first), page)
    return None


def check_ceiling(sheet: Sheet) -> Flag | None:
    """The social security ceiling of a pay slip is the one of its own year.

    It is printed as such, or as the base of the contributions that are capped.
    In December and January the next year's or the last one's is left alone:
    a salary may be paid the month after.

    Example:
        Period June 2026, gross pay 4 900,00, "Vieillesse plafonnée   3 864,00   6,90 ...":
        3 864 was the ceiling of 2024 -> Flag(kind="ceiling")
    """
    days = document_days(sheet)
    if days is None or not days.slip or days.first != days.last or re.search(r"\bmayotte\b", sheet.flat):
        return None
    year, month = days.last.year, days.last.month
    gross = max(map(_value, _GROSS.findall("\n".join(sheet.rows))), default=0)
    for page, row in _pages(sheet):
        capped, printed = _CAPPED.search(row), _CEILING.search(row)
        text = printed[1] if printed else capped[1] if capped and gross > _value(capped[1]) else ""
        years_off = min((abs(year - other) for other, ceiling in CEILINGS.items() if text and ceiling == _value(text)), default=0)
        if years_off > 1 or years_off == 1 and year in CEILINGS and month not in (1, 12):
            return finding(CODE, "ceiling", _shown(text, days.last), page)
    return None


CHECKS = (check_vat_rate, check_facts, check_ceiling)
