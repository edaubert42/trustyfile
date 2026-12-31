"""Coherence module: a date that the calendar contradicts.

The texts are made up. "|" separates the rows, three spaces the columns.
"""

import time
from datetime import date

import fitz
import pytest

from src.kind_sentences import SENTENCES
from src.modules.coherence import analyze_coherence
from src.modules.coherence.calendar_days import CODE, check_calendar
from src.modules.coherence.document_day import dates, written_dates
from src.modules.coherence.sheet import Sheet
from src.modules.shared.page_rows import normalize
from src.scoring.doubts import CONTRADICTION_CODES


def _found(text: str) -> tuple[str, str] | None:
    flag = check_calendar(Sheet(tuple(normalize(page.replace("|", "\n")) for page in text.split("\f"))))
    return flag and (flag.details["kind"], flag.details["found"])


@pytest.mark.parametrize("text, found", [
    ("Bulletin de paie   Période du 01/09/2026 au 31/09/2026", "31/09/2026"),
    ("Date de facturation : 29/02/2026", "29/02/2026"),
    ("Facture n° F-88 du 31 novembre 2026", "31 novembre 2026"),
    ("Échéance :   31/11/2026", "31/11/2026"),                          # the label is in the column before
    ("Invoice date: 02/30/2026", "02/30/2026"),                         # neither way of reading it
    ("Rechnungsdatum: 31.06.2026", "31.06.2026"),
    ("Statement period from 1 June 2026 to 31 June 2026", "31 june 2026"),
    ("Payé le 30 février 2026 par carte", "30 fevrier 2026"),
    ("Séjour du 31/06/2026 au 05/07/2026", "31/06/2026"),
    ("Votre facture du 31/09/2026", "31/09/2026"),                      # the title of a bill
    ("Votre espace client   Date de facturation   31/09/2026", "31/09/2026"),
    ("Date de facturation : 29/02/2026|Remis à l'intéressé", "29/02/2026"),
    ("Date de facture : 30/02/2026|Tout retard entraîne des intérêts de retard", "30/02/2026"),
    ("Intérêts du trimestre|Date : 31/09/2026", "31/09/2026"),          # only February is longer at the bank
])
def test_a_day_that_does_not_exist(text, found):
    assert _found(text) == ("no_such_day", found)


@pytest.mark.parametrize("text", [
    "Date de facturation : 29/02/2028",                                 # a leap year
    "Invoice date: 10/25/2026",                                         # the month first
    "Cotisation à régler avant le 31/06/2026",                          # a deadline typed by someone
    "Paiement avant le 31/06/2026",
    "Merci d'effectuer le paiement pour le 31 juin 2026",
    "Échéance : au plus tard le 31 juin 2026",
    "La réunion du comité se tiendra autour du match, 31 juin 2026",
    "Date : 31/09/26",                                                  # 26 September 2031 for some
    "Facture n° 97 novembre 2019",                                      # a number, then a month
    "Facture 39/11/2010",
    "Échéance : 31/11",
    # Someone points at the mistake
    "La date 31/04/2026 est invalide.",
    "Vous avez déclaré la date du 31/04/2026, veuillez la vérifier",
    "Ungültiges Datum: 31.02.2026",
    "We could not process the date 31/04/2026 given on your claim",
    "Votre courrier du 31/04/2026 nous est bien parvenu",
    "Suite à votre paiement du 31/04/2026, votre compte est à jour",
    "Nous avons bien reçu votre demande du 31/04/2026",
    "Vous avez indiqué comme date de départ le 31/04/2026",
    # A bank that counts 12 months of 30 days
    "Intérêts courus du 30/12/2025 au 30/02/2026 : 60 jours",
    "Zinsabrechnung|Date de valeur : 30.02.2026",
    "31.12.2025 - 30.02.2026   60 Tage   1,85 %",
    "Coupon period 30/02/2026 - 30/08/2026, 30E/360, 180 days",
])
def test_a_date_left_alone(text):
    assert _found(text) is None


@pytest.mark.parametrize("text, found", [
    ("Payé par carte le jeudi 25 octobre 2026", "jeudi 25 octobre 2026"),
    ("Date : mardi 15/10/2026", "mardi 15/10/2026"),
    ("Payé le mer. 15/10/2026", "mer. 15/10/2026"),
    ("Date de facture   Lun 15/10/2026", "lun 15/10/2026"),
    ("Date de facture : lun. 15/10/2026", "lun. 15/10/2026"),
    ("Invoice date: Monday, October 25, 2026", "monday, october 25, 2026"),
    ("Rechnungsdatum: Montag, den 25.10.2026", "montag, den 25.10.2026"),
])
def test_a_wrong_weekday(text, found):
    assert _found(text) == ("weekday", found)


@pytest.mark.parametrize("text", [
    "Payé par carte le dimanche 25 octobre 2026",
    "Invoice date: Wednesday 05/06/2026",                               # 6 May, the month first
    "Date : lundi 04/05/2026",
    "Le concert aura lieu jeudi 25 octobre 2026",                       # a poster, a letter
    "Date : jeudi 25/10/26",
    "Fait à Cagnes-sur-Mer, le 15/10/2026",
    "Fait à Villers sur Mer, le 15/10/2026",
    "Ticket de jeu 25/10/2026",
    "Rechnung Herr Sonntag, 26.10.2026",
    "Rechnung an Herrn Sonntag, 26.10.2026",
    "Rechnung an Frau Montag, 27.10.2026",
    "Payé le mar 5 2026",                                               # 5 March
    "Factura Santo Domingo, 26/10/2026",
    "Fermé le lundi   Date : 25/10/2026",
])
def test_a_weekday_left_alone(text):
    assert _found(text) is None


@pytest.mark.parametrize("text, found", [
    ("Arrêt de travail du 05/10/2026 au 19/10/2026 inclus, soit 30 jours.", "05/10/2026 au 19/10/2026 inclus, soit 30 jours"),
    ("Employée du 01/03/2019 au 31/08/2026, soit trois ans.", "01/03/2019 au 31/08/2026, soit trois ans"),
    ("Contrat du 01/09/2026 au 31/08/2027 (soit 6 mois)", "01/09/2026 au 31/08/2027 (soit 6 mois)"),
    ("Séjour du 12/10/2026 au 14/10/2026 (5 nuits)", "12/10/2026 au 14/10/2026 (5 nuits)"),
    ("Arrêt (du 05/10/2026 au 19/10/2026, soit 30 jours)", "05/10/2026 au 19/10/2026, soit 30 jours"),
    ("Sick leave from 5 October 2026 to 19 October 2026, for 30 days", "5 october 2026 to 19 october 2026, for 30 days"),
    ("Congés du 01/02/2026 au 28/02/2026 : 31 jours", "01/02/2026 au 28/02/2026 : 31 jours"),
    ("Krankgeschrieben vom 05.10.2026 bis 19.10.2026, insgesamt 5 Wochen", "05.10.2026 bis 19.10.2026, insgesamt 5 wochen"),
])
def test_a_duration_its_dates_do_not_make(text, found):
    assert _found(text) == ("duration", found)


@pytest.mark.parametrize("text", [
    "Arrêt de travail du 05/10/2026 au 19/10/2026 inclus, soit 15 jours",
    "Arrêt de travail du 05/10/2026 au 19/10/2026, soit 14 jours",
    "Formation du 05/10/2026 au 30/10/2026, soit 8 jours",              # the days worked only
    "Séjour du 12/10/2026 au 15/10/2026 : 6 nuits",                     # two rooms
    "Bail du 01/09/2026 au 31/08/2029, soit 3 ans",
    "Contrat du 01/09/2026 au 28/02/2027, soit six mois",
    "Contrat du 01/01/2026 au 31/12/2026 : 3 mois de préavis",
    "Employé du 01/01/2024 au 31/12/2025, soit 14 mois d'activité",
    "Du 01/09/2025 au 30/06/2026 soit 43 semaines",
    "Sick leave from 05/06/2026 to 07/06/2026, 60 days",                # the month first
    "Le 05/10/2026 et le 19/10/2026 : 30 jours",
    # Months of 30 days, on pay slips and rents
    "Loyer du 01/02/2026 au 28/02/2026 (30 jours)",
    "Congé du 01/02/2026 au 28/02/2026 (30 jours)",
    "Krankengeld vom 16.02.2026 bis 28.02.2026: 15 Tage",
    "Absence du 01/02/2026 au 15/03/2026 : 45 jours",
    "Absence du 31/01/2026 au 28/02/2026 : 30 jours",
    # Several things
    "Location de 2 bennes du 05/10/2026 au 19/10/2026, soit 30 jours",
    "Two staff, from 5 October 2026 to 19 October 2026, 30 days in total",
    "Prestation de conseil du 01/09/2026 au 30/09/2026, soit 32 jours",
    # Another duration
    "Abonnement du 01/09/2026 au 30/09/2026 (12 mois)",
    "Abonnement du 01/09/2026 au 30/09/2026 (durée : 12 mois)",
    "Bail du 01/09/2026 au 31/08/2027 (3 ans)",
    # The leaves before are counted too
    "Congés du 13/07/2026 au 17/07/2026 et du 24/08/2026 au 28/08/2026, soit 10 jours",
    "Prolongation d'arrêt de travail du 16/10/2026 au 30/10/2026, soit 45 jours au total",
    "Forfait mobile du 01/09/2026 au 30/09/2026   24 mois",
    "Arrêts du 01/10/2026 au 20/10/2026   45 jours",
    "Congé du 05/10/2026 au 19/10/2026 : 30 jours calendaires de préavis",
    "Du 05/10/2026 au 19/10/2026 : 30 jours calendaires de préavis",
])
def test_a_duration_left_alone(text):
    assert _found(text) is None


def test_the_page_and_the_first_finding():
    text = "Conditions générales\fDate de facturation : 29/02/2026|Échéance : 31/11/2026"
    flag = check_calendar(Sheet(tuple(normalize(page.replace("|", "\n")) for page in text.split("\f"))))
    assert flag.details == {"kind": "no_such_day", "found": "29/02/2026", "page": 1}


def test_on_a_real_file(tmp_path):
    doc = fitz.open()
    doc.new_page().insert_text((60, 80), "Bulletin de paie   Periode du 01/09/2026 au 31/09/2026")
    doc.save(tmp_path / "slip.pdf")
    flags = analyze_coherence(type("Data", (), {"file_path": str(tmp_path / "slip.pdf")})).flags
    assert [(flag.code, flag.details["found"]) for flag in flags] == [(CODE, "31/09/2026")]
    assert CODE in CONTRADICTION_CODES


@pytest.mark.parametrize("kind", ["no_such_day", "weekday", "duration"])
def test_every_kind_has_its_sentences(kind):
    assert all("{found}" in sentence for sentence in SENTENCES[CODE][kind])


def test_the_dates_of_a_row_read_as_before():
    assert [written.read() for written in written_dates("du 31/09/2026 au 05/10/2026")] == [None, date(2026, 10, 5)]
    assert dates("10/25/2026   mars 2026", month_first=True) == [
        (date(2026, 10, 25), "", "   mars 2026"), (date(2026, 3, 31), "10/25/2026   ", "")]


@pytest.mark.parametrize("text", [
    "du 01/09/2026 au " * 20_000, "date " * 50_000 + "31/09/2026", "facture" + " " * 100_000 + "31/09/2026", "soit " * 40_000 + "30 jours",
    "|".join(["Paiement le jeudi 25 octobre 2028 du 01/09/2026 au 30/09/2026, soit 30 jours"] * 5_000),
])
def test_a_hostile_text_is_read_fast(text):
    start = time.monotonic()
    check_calendar(Sheet((normalize(text.replace("|", "\n")),)))
    assert time.monotonic() - start < 3
