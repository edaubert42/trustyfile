"""The day a document says it was made: "Facture n° 12 du 15/10/2026", "Période : octobre 2026"."""

import calendar
import re
from collections.abc import Iterator
from datetime import date
from itertools import islice
from typing import NamedTuple

from src.modules.coherence.sheet import Sheet

_MONTHS = {name: number for number, names in enumerate((
    "janvier janv january jan januar janner enero gennaio januari", "fevrier fevr february feb februar febrero febbraio februari",
    "mars march mar marz maerz marzo maart", "avril avr april apr abril aprile", "mai may mayo maggio mei",
    "juin june jun juni junio giugno", "juillet juil july jul juli julio luglio", "aout august aug agosto augustus",
    "septembre sept september sep septiembre settembre", "octobre oct october oktober okt octubre ottobre",
    "novembre nov november noviembre", "decembre dec december dezember dez diciembre dicembre"), start=1) for name in names.split()}
_MONTH = rf"(?:{'|'.join(sorted(_MONTHS, key=len, reverse=True))})\b\.?"
_YEAR = r"(?:19|20)\d\d"
_DATE = re.compile(
    rf"(?<![\d/.,-])(?:(?P<d>\d{{1,2}})(?P<sep> ?[/.-] ?)(?P<m>\d{{1,2}})(?P=sep)(?P<y>{_YEAR}|(?<!-\d\d-)\d\d)|(?P<y2>{_YEAR})(?P<sep2>[/-])(?P<m2>\d\d)(?P=sep2)(?P<d2>\d\d)"
    rf"|(?P<d3>\d{{1,2}})(?:er|st|nd|rd|th|\.)?[ -](?:de |of )?(?P<m3>{_MONTH})[ ,-]{{1,2}}(?:de |del )?(?P<y3>{_YEAR}|\d\d(?=$|   |[;)]))"
    rf"|\b(?P<m4>{_MONTH}) (?P<d4>\d{{1,2}})(?:st|nd|rd|th)?,? (?P<y4>{_YEAR})|\b(?P<m5>{_MONTH}) (?:de )?(?P<y5>{_YEAR}))(?![\d/-]|[.,]\d)")
# The day of a law, of a birth, of a hire: not a day of this document
_OF_SOMETHING_ELSE = re.compile(
    r"\b(?:loi|libertes?|decret|ordonnance|arrete|directive|reglement|circulaire|avis|jugement|urteil|bfh|bmf|gesetz|act|law|version|stand|"
    r"nee?(?:\(e\))?|naissance|birth|born|geb\w*|nacimiento|nascita|anciennete|entree|embauche|eintritt|joined|hired?|depuis|since|seit|"
    r"immatricul\w*|creee?|registered|gegrundet|founded|fondee?|"
    r"commande|order|bestellung|auftrag|pedido|ordine|lieferschein\w*)\b[^,;]*$")
_ISSUED = re.compile(
    r"(?:\b(?:date|datum|fecha|data)(?: (?:de|d'|du|der|of|the|la))*(?: ?(?:facture|facturation|emission|etablissement|edition|creation|document|devis|avoir|releve|"
    r"quittance|invoice|issued?|bill|statement|receipt|factura|expedicion|fattura|emissione))?|"
    r"\b(?:facture|devis|note de frais|releve annuel|attestation|recu|ticket|invoice|receipt|quotation|quote|rechnung|\w*abrechnung|offerte|factura|fattura|ricevuta|parcella|factuur)|"
    r"\b(?:dated|issued(?: on)?|erstellt am|rilasciat[oa] il)|\b(?:invoice|bill|billing|issue|statement|receipt|tax point|quote) date|\bdate issued|\b(?:rechnungs|beleg|ausstellungs|angebots|factuur)-?datum|"
    r"\b(?:facture|devis|avoir|releve|quittance|note|invoice|rechnung|factura|fattura|factuur)\b[^,;]{0,40}? (?:du|en date du|of|dated|vom|del|van)|"
    r"\b(?:edite|emis|etabli|delivre|fait|signe|imprime)e?(?: a [a-z' -]{2,40}?,?)?(?:,? le)?)\W{0,4}$")
# "Lyon, le 15 octobre 2026" alone in its column. Not "Né à Lyon, le", nor "Marathon de Lyon, le"
_PLACE = re.compile(r"(?:^| - |   )(?!.* (?:a|de|du) )[a-z][a-z' -]{2,30},(?: (?:le|den|li|the))?\W{0,4}$")
# "Facture 12 du 5 janvier 2013" may be the invoice that another document speaks of
_NAMED = re.compile(r" (?:du|of|dated|vom|del|van)\W{0,4}$")
_SPEAKS_OF_ANOTHER = re.compile(r"\b(?:attestation|certificat|avoir|recu|relance|rappel|conteste|contestation|reclamation|litige|soldee?s?|reglee?s?|payees?|acquittee?s?|"
                                r"receipt|reminder|paid|complaint|quittung|mahnung|bezahlt|ricevuta|sollecito|recibo)\b")
_REPRINT = re.compile(r"\bduplicat\w*|\breedit\w*|\breimpr\w*|\b(?:imprime|edite)e? (?:le|du)\b|\bcopie\b|\breprint\w*|\bprinted\b|\b(?:aus)?gedruckt\b|\bzweitschrift\b|\bristampa\b|\bcopia\b")
# "Date   Libellé   Montant" is the title of a list of operations, not of a document
_ABOUT_DOCUMENT = re.compile(r"n°|\b(?:numero|number|no|nr|factures?|invoice|rechnungs\w*|clients?|customer|kunden\w*|reference|echeance)\b")
_ANOTHER_DAY = re.compile(r"\b(?:due|payment|delivery|start|end|expiry|expiration|valid\w*|echeance|limite|livraison|paiement|falligkeits?|zahlungs?|liefer\w*|leistungs?|"
                          r"vencimiento|scadenza|verval)[ -]?(?:date|datum)?\W{0,4}$")
_PERIOD = re.compile(r"\b(?:periode|mois|paie|salaire|bulletin|pay period|abrechnungsmonat|abrechnungszeitraum)\b(?!.{0,20}\b(?:conges|reference|acquisition)\b)[^,;]*$")
# "Période : 05/2026" at the start of its column. Not "Rappel salaire 03/2023"
_SHORT_PERIOD = re.compile(rf"(?:^|   )(?:periode|mois|paie|bulletin de (?:paie|paye|salaire))(?: de paie| du mois)? ?[:-]? *(0[1-9]|1[0-2])/({_YEAR})(?![\d/])")
PAY_SLIP = r"\bbulletins? de (?:paie|paye|salaire)\b|\bfiche de paie\b|\bpay ?slip\b|\b(?:lohn|gehalts|entgelt)abrechnung\b"
_LITTLE_WORDS = ("", "le", "du", "den", "the")         # "Facture 12   du 15/10/2026", "Le 15 octobre 2026"
_LABEL = 80                     # characters before a date where its label is
_DATES_IN_ROW = 8
_ONE_DOCUMENT = 120             # days: the dates of one invoice, from the order to the payment


_NUMERIC = re.compile(rf"(?<![\d/.,-])(\d{{1,2}})[/.-](\d{{1,2}})[/.-]{_YEAR}(?!\d)")
_BARE_YEAR = re.compile(r"(?<![\d.,/-])20\d\d(?![\d/-]|[.,]\d| ?(?:€|eur|kwh|m2|m3))")


class Days(NamedTuple):
    """When the document was made.

    Attributes:
        first, last: The first and the last day it may have been made.
        latest: The last date it prints, whatever it is about, a year alone included.
        oldest: The same as first, but the oldest date of the page when it says it was printed again.
        said: A label says it is the day of the document, and of no other.
        slip: It is the end of the period of a pay slip.
        reprinted: The page says it was printed again, or is a copy.
    """
    first: date
    last: date
    latest: date
    oldest: date
    said: bool
    slip: bool
    reprinted: bool


class Written(NamedTuple):
    """A date as it is written in a row, that may not exist.

    Attributes:
        day: None for a month alone.
        numeric: "05/06/2026": the first two numbers may be read either way.
        full_year: The year has four figures.
        start, end: Where it is in the row.
    """
    day: int | None
    month: int
    year: int
    numeric: bool
    full_year: bool
    start: int
    end: int

    def read(self, month_first: bool = False) -> date | None:
        """The date itself, None when the calendar has no such day. A month alone is its last day."""
        day, month = (self.month, self.day) if self.numeric and month_first else (self.day, self.month)
        if not 1 <= month <= 12:
            return None
        last_day = calendar.monthrange(self.year, month)[1]
        return date(self.year, month, day or last_day) if day is None or 1 <= day <= last_day else None


def written_dates(text: str) -> Iterator[Written]:
    """What is written as a date in a row.

    Example:
        "du 01/09/2026 au 31/09/2026" -> Written(day=1, month=9, ...), Written(day=31, month=9, ...)
    """
    for match in islice(_DATE.finditer(text) if any(char.isdigit() for char in text) else (), _DATES_IN_ROW):
        day, month, year = (next((part for name in names if (part := match[name])), None)
                            for names in (("d", "d2", "d3", "d4"), ("m", "m2", "m3", "m4", "m5"), ("y", "y2", "y3", "y4", "y5")))
        yield Written(int(day) if day else None, int(month) if month.isdigit() else _MONTHS[month.rstrip(".")],
                      int(year) + (0 if len(year) == 4 else 1900 if int(year) > 69 else 2000),
                      bool(match["d"]), len(year) == 4, match.start(), match.end())


def dates(text: str, month_first: bool = False) -> list[tuple[date, str, str]]:
    """The dates of a row, each with what is written before and after it. A month alone counts as its last day."""
    return [(day, text[:written.start], text[written.end:]) for written in written_dates(text) if (day := written.read(month_first))]


def _month_first(rows: list[str]) -> bool:
    """"10/25/2026": some date of the document can only be read with the month first."""
    pairs = [(int(first), int(second)) for row in rows for first, second in _NUMERIC.findall(row)]
    return any(b > 12 >= a for a, b in pairs) and not any(a > 12 for a, _ in pairs)


def document_days(sheet: Sheet) -> Days | None:
    """When the document was made. None when the page does not say it clearly.

    Read, in this order: the end of the period of a pay slip, the dates that
    follow a label ("Date de facture", "Rechnungsdatum", "Fait à Lyon, le"), or
    the dates alone in their column when all those of the page are close.

    Examples:
        "Période du 01/05/2021 au 31/05/2021" -> 31/05/2021
        "Facture n° 12 du 15/10/2026   Échéance : 14/11/2026" -> 15/10/2026, latest 14/11/2026
    """
    rows = sheet.rows
    month_first = _month_first(rows)
    issued, named, period, alone, others, every, before = [], [], [], [], [], [], ""
    for row in rows:
        cells = row.split("   ")
        found = dates(row, month_first)
        period += [date(int(year), int(month), calendar.monthrange(int(year), int(month))[1]) for month, year in _SHORT_PERIOD.findall(row)]
        every += [day for day, _, _ in found] + [date(int(year), 1, 1) for year in _BARE_YEAR.findall(row)]
        for number, (day, text, after) in enumerate(found):
            columns = text.split("   ")
            cell = (columns[-1] if columns[-1].strip(" :") not in _LITTLE_WORDS else "   ".join(columns[-2:]))[-_LABEL:]
            if _OF_SOMETHING_ELSE.search(cell):
                continue
            others.append(day)
            ends = not after.partition("   ")[0].strip(" .")
            if text.endswith(("   ", ": ")) or columns[-1].strip() in _LITTLE_WORDS and ends:
                alone.append(day)                       # not in a sentence, that may speak of another day
            title, at = before.split("   "), len(columns) - 1
            above = not columns[-1] and len(title) == len(cells) and _ABOUT_DOCUMENT.search(before) and not _ISSUED.search(cell)
            label = title[at] if above else cell
            if (_ISSUED.search(label) or ends and _PLACE.search(label)) and not _ANOTHER_DAY.search(label):
                issued.append(day)
                named += [day] if _NAMED.search(label) else []
            if _PERIOD.search(text[-_LABEL:]) and number == len(found) - 1:
                period.append(day)
        before = row
    flat = sheet.flat
    slip = bool(period and re.search(PAY_SLIP, flat))
    others += period if slip else []
    if not others:
        return None
    days = period if slip else issued or alone
    if not days or days is alone and (max(others) - min(others)).days > _ONE_DOCUMENT:
        return None
    of_another = days is issued and named == issued and (len(set(named)) > 1 or _SPEAKS_OF_ANOTHER.search(flat))
    reprinted = bool(_REPRINT.search(flat))
    return Days(min(days), max(days), max(every + others), min(others if reprinted else days),
                days is not alone and not of_another, slip, reprinted)
