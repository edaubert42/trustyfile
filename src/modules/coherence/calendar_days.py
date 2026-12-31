"""A date that the calendar contradicts: 31 September, a wrong weekday, too many days between two dates.

Whoever moves a date by hand changes the figures and forgets what goes with them.
A software counts its dates: it prints none of these. A person who types a letter
makes the same mistakes, so a date counts only where a document prints its own
(issue, period, due date, payment), not in a sentence.
"""

import re
from collections.abc import Iterator
from datetime import date, timedelta

from src.models import Flag
from src.modules.coherence.document_day import Written, written_dates
from src.modules.coherence.sheet import Sheet
from src.modules.shared.run_checks import finding

CODE = "COHERENCE_CALENDAR"

_LABEL = 60                     # characters before a date where its label is
# "Date de facturation : ", "Paiement le ", "Payé par carte le ": the date is one of the document
_OWN = re.compile(r"\b(?:date|\w*datum|fecha|data|periode|period|zeitraum|echeance|due|fallig(?:keit)?|vencimiento|scadenza|facture|invoice|rechnung|factura|fattura|"
                  r"paiement|payment|payee?|paid|bezahlt|pagado|pagato|reglee?|preleve(?:e|ment)?|virement|releve|statement|quittance|recu|receipt|ticket|"
                  r"arrivee|depart|arrival|departure|check-?(?:in|out)|anreise|abreise|entree|sortie|editee?|emise?|delivree?|issued|fait a)\b[^.;:?!()]{0,30}(?:: *)?$")
# "à régler avant le 31 juin": a deadline that a person typed
_DEADLINE = re.compile(r"\b(?:avant|before|by|until|till|jusqu'au|au plus tard|later than|pour le|bis|spatestens|entro|antes)\b[^,;:]{0,15}$")
# "La date du 31/04/2026 est invalide", "votre demande du 31/04/2026": a letter repeats the mistake of someone else
_IN_A_SENTENCE = re.compile(r"\b(?:(?:la|the|cette|this|une|a|das) (?:date|datum|fecha|data)|vous avez|you (?:have|gave)|"
                            r"(?:votre|vos|your|ihre?) (?!facture|releve|bulletin|echeance|invoice|bill|statement|rechnung))\b(?:(?!   )[^:])*$")
_SAID_WRONG = re.compile(r"\b(?:in|un)valid\w*|\bungultig\w*|\bongeldig\w*|\b(?:no|non) valid\w*|\bimpossible\b|\bn'existe\b|\binexistant\w*|\bnot exist\b|\berrat\w+|\berrone\w*|"
                         r"\berreur\b|\berror\b|\bincorrect\w*|\brectifiee?s?\b|\bcorrig\w*|\bremplacee?\b|\breplaced\b|\bberichtig\w*")
# Banks count years of 12 months of 30 days, and may print the 30 February. Not the interest of a late payment
_YEAR_OF_360_DAYS = re.compile(r"\binterets?\b(?! (?:de retard|moratoire))|\bagios?\b|\b(?!verzugs)\w*zins\w*|\binterest\b(?! (?:on|for) (?:late|overdue))|\binteressi\b|\bintereses\b|"
                               r"\bcoupon\b|\bvaluta\b|\bwertstellung\b|\bdate de valeur\b|\b360\b|\bmois de 30 jours\b|\b\d+ tage [\d,.]+ ?%")
_FROM = re.compile(r"\b(?:du|from|vom|dal|del)\W{0,3}$")
_BETWEEN = re.compile(r"^ ?(?:inclus )?(?:au|to|bis|al|-|–|jusqu'au|until|through|tot)(?: (?:le|the|zum))? ?$")


def _numbered(*weeks: str) -> dict[str, int]:
    """The place of each name in its list: "lundi mardi" -> {"lundi": 0, "mardi": 1}."""
    return {name: number for week in weeks for number, name in enumerate(week.split())}


_FULL_NAMES = _numbered("lundi mardi mercredi jeudi vendredi samedi dimanche", "monday tuesday wednesday thursday friday saturday sunday",
                        "montag dienstag mittwoch donnerstag freitag samstag sonntag", "lunes martes miercoles jueves viernes sabado domingo",
                        "lunedi martedi mercoledi giovedi venerdi sabato domenica", "maandag dinsdag woensdag donderdag vrijdag zaterdag zondag")
_SHORT_NAMES = _numbered("lun mar mer jeu ven sam dim", "mon tue wed thu fri sat sun", "mon tues wed thurs fri sat sun")
_WEEKDAYS = _FULL_NAMES | _SHORT_NAMES
# "Cagnes-sur-Mer, le 15/10/2026", "ticket de jeu 15/10/2026": a short name counts at the start of a column, or after "le"
_WEEKDAY = re.compile(rf"(?:(?<![\w-])(?<!herr )(?<!herrn )(?<!frau )(?<!santo )(?P<full>{'|'.join(_FULL_NAMES)})|(?:^|[:(] ?|   |\b(?:le|the) )(?P<short>{'|'.join(_SHORT_NAMES)}))"
                      r"\b\.?,? ?(?:the |den |dem |le |el |il )?$")
_LONGEST_WEEKDAY = 20

_NUMBERS = {name: number for number, names in enumerate((
    "un une one ein eine", "deux two zwei", "trois three drei", "quatre four vier", "cinq five funf", "six sechs", "sept seven sieben", "huit eight acht",
    "neuf nine neun", "dix ten zehn", "onze eleven elf", "douze twelve zwolf"), start=1) for name in names.split()}
_UNITS = {"day": "jour jours day days tag tage tagen dias giorni dagen", "night": "nuit nuits night nights nacht nachte nachten",
          "week": "semaine semaines week weeks woche wochen", "month": "mois month months monat monate monaten",
          "year": "an ans annee annees year years jahr jahre jahren"}
_UNIT = {name: unit for unit, names in _UNITS.items() for name in names.split()}
_DAYS_IN = {"day": 1, "night": 1, "week": 7, "month": 30.44, "year": 365.25}
# "soit 30 jours", "(3 nuits)": nothing else after the unit. Not "3 mois de préavis", nor "soit 45 jours au total",
# with the leaves before. "Durée : 12 mois" may be the one of the whole contract
_DURATION = re.compile(rf"^\W{{0,4}}(?:inclu\w*\W{{1,3}})?(?:(?P<so>soit|for|a total of|i\.e\.)\W{{1,3}}|(?:duree|duration|total|dauer|insgesamt)\W{{1,3}})?"
                       rf"(?P<count>\d{{1,4}}|{'|'.join(_NUMBERS)}) (?:calendar |consecutive )?(?P<unit>{'|'.join(sorted(_UNIT, key=len, reverse=True))})"
                       r"(?=(?: (?:inclus|calendaires?|consecutifs?))* *(?:$|[.,;)]|   ))")
# Two skips for 15 days, two consultants: 30 days are right. A sick leave is about one person
_ONE_PERSON = re.compile(r"\barrets?\b|\bsick\b|\bkrank\w*|\barbeitsunfahig\w*|\bmalattia\b|\bbaja\b|\bhospitalis\w*|\bconges?\b|\babsence\b|\bemploye?e?\b|\bemployed\b")


def _shown(row: str, first: Written, last: Written) -> str:
    return " ".join(row[first.start:last.end].split())


def _no_such_day(row: str, all_written: list[Written], in_interest: bool) -> str | None:
    """A date of the document that no month holds.

    Examples:
        "periode du 01/09/2026 au 31/09/2026" -> "31/09/2026"
        "date de facturation : 29/02/2026" -> "29/02/2026"
        "a regler avant le 31/06/2026" -> None, a deadline typed by someone
        "interets du 30/12/2025 au 30/02/2026" -> None, a year of 360 days
    """
    if _SAID_WRONG.search(row):
        return None
    for number, written in enumerate(all_written):
        # Two figures for the year: "31/09/26" may be 26 September 2031
        if not written.full_year or written.read() or written.numeric and written.read(month_first=True):
            continue
        if not any(1 <= month <= 12 and 29 <= day <= 31 for day, month in ((written.day, written.month), (written.month, written.day))):
            continue                                    # "97 novembre 2019" is a number, then a month
        if in_interest and 2 in (written.month, written.day):
            continue
        before = row[max(0, written.start - _LABEL):written.start]
        ends_period = number and _BETWEEN.match(row[all_written[number - 1].end:written.start])
        starts_period = _FROM.search(before) and number + 1 < len(all_written) and _BETWEEN.match(row[written.end:all_written[number + 1].start])
        if ends_period or starts_period or _OWN.search(before) and not _DEADLINE.search(before) and not _IN_A_SENTENCE.search(before):
            return _shown(row, written, written)
    return None


def _wrong_weekday(row: str, all_written: list[Written]) -> str | None:
    """A weekday printed before a date of another weekday.

    Example:
        "paye par carte le jeudi 25 octobre 2026", a Sunday -> "jeudi 25 octobre 2026"
    """
    for written in all_written:
        window = max(0, written.start - _LONGEST_WEEKDAY)
        named = _WEEKDAY.search(row[window:written.start])
        days = [day for day in (written.read(), written.read(month_first=True)) if day]
        if named and written.day and written.full_year and days:
            name = named["full"] or named["short"]
            start = window + named.start("full" if named["full"] else "short")
            if all(day.weekday() != _WEEKDAYS[name] for day in days) and _OWN.search(row[:start][-_LABEL:]):    # alone, it may be the one of a poster
                return _shown(row, written._replace(start=start), written)
    return None


def _commercial_days(first: date, last: date) -> int:
    """The days between two dates when every month has 30, as pay slips and rents count.

    Example:
        >>> _commercial_days(date(2026, 2, 1), date(2026, 2, 28))
        29
    """
    of_month = [30 if (day + timedelta(days=1)).day == 1 else day.day for day in (first, last)]
    return 360 * (last.year - first.year) + 30 * (last.month - first.month) + of_month[1] - of_month[0]


def _fits(first: date, last: date, count: int, unit: str) -> bool:
    """A number of days, nights, months... that two dates can make, whatever the way of counting."""
    days, wanted = (last - first).days, count * _DAYS_IN[unit]
    if unit in ("month", "year"):
        return abs(wanted - days) <= 1.1 * _DAYS_IN[unit]
    # Fewer: only the days worked, the nights paid. Two rooms for three nights are six nights
    return wanted <= max(days, _commercial_days(first, last)) + _DAYS_IN[unit] or unit == "night" and count % days == 0


def _wrong_duration(row: str, all_written: list[Written]) -> str | None:
    """A duration written after two dates that do not make it.

    Example:
        "du 05/10/2026 au 19/10/2026 inclus, soit 30 jours" -> "05/10/2026 au 19/10/2026 inclus, soit 30 jours"
    """
    if len(all_written) != 2:                           # "du 13 au 17 et du 24 au 28, soit 10 jours"
        return None
    first, last = all_written
    duration = _DURATION.match(row[last.end:last.end + _LABEL])
    if not duration or "   " in duration[0] or not first.day or not last.day or not _BETWEEN.match(row[first.end:last.start]):
        return None                                     # in the next column, it is the one of something else
    unit = _UNIT[duration["unit"]]
    # "Abonnement du 01/09 au 30/09 (12 mois)" is the whole contract, "conseil : 32 jours" the days of a team
    if not {"night": True, "month": duration["so"], "year": duration["so"]}.get(unit, _ONE_PERSON.search(row)):
        return None
    count = int(duration["count"]) if duration["count"].isdigit() else _NUMBERS[duration["count"]]
    # "05/06/2026 to 07/06/2026, 60 days" is right with the month first
    periods = [(start, end) for order in (False, True) if (start := first.read(order)) and (end := last.read(order)) and start < end]
    if not periods or any(_fits(start, end, count, unit) for start, end in periods):
        return None
    end = last.end + duration.end()
    closes = "(" in duration[0] and row[end:end + 1] == ")"
    return _shown(row, first, last._replace(end=end + closes))


def _findings(sheet: Sheet) -> Iterator[Flag]:
    in_interest = bool(_YEAR_OF_360_DAYS.search(sheet.flat))
    for page, text in enumerate(sheet.pages):
        for row in text.splitlines():
            if all_written := list(written_dates(row)):
                for kind, found in (("no_such_day", _no_such_day(row, all_written, in_interest)),
                                    ("weekday", _wrong_weekday(row, all_written)),
                                    ("duration", _wrong_duration(row, all_written))):
                    if found:
                        yield finding(CODE, kind, found, page)


def check_calendar(sheet: Sheet) -> Flag | None:
    """The first date of the document that the calendar contradicts.

    Example:
        Pay slip "Période du 01/09/2026 au 31/09/2026" -> Flag(kind="no_such_day", found="31/09/2026")
    """
    return next(_findings(sheet), None)


CHECKS = (check_calendar,)
