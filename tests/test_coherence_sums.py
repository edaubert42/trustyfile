"""Coherence module: a list that does not make its total, a balance column that breaks.

The texts are made up. "|" separates the lines of a list.
"""

import time

import pytest

from src.modules.coherence.balances import check_balances
from src.modules.coherence.lists import check_list_total
from src.modules.coherence.sheet import Sheet
from src.modules.shared.page_rows import normalize


def _found(check, *pages: list[str]) -> str | None:
    flag = check(Sheet(tuple(normalize("\n".join(page)) for page in pages)))
    return flag and flag.details["found"]


# --- lists ----------------------------------------------------------------------

@pytest.mark.parametrize("text, found", [
    ("Loyer hors charges   650,00|Provision pour charges   85,00|Total payé   1 735,00", "1 735,00"),
    ("Loyer   500,00|Charges   50,00|Aide au logement   200,00|Total à payer   470,00", "470,00"),
    ("Allocations familiales   151,05|Prime d'activité   118,72|Total payé   682,17", "682,17"),
    ("Salaire   2 150,00|Indemnité de congés   1 284,60|Cotisations   −912,34|Net payé   9 614,76", "9 614,76"),
    ("Impôt sur le revenu net   2 214|Retenue à la source   - 3 100|Somme à vous rembourser   1 886", "1 886"),
    # "suite" in a sentence carries nothing over
    ("Suite à votre demande, voici le détail.|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    # a reference above is not the start of the list
    ("Numéro de bail   4512|Votre quittance|du mois|d'octobre|2026 :|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Salaire brut   2 140,00|Solde de congés payés   610,00|Indemnité de rupture   480,00|Total   4 230,00", "4 230,00"),
    # above the list: one amount alone, or an address
    ("Dépôt de garantie   1 300,00|Objet : quittance|Voici votre reçu.|Merci de votre confiance.|Le bailleur,|soussigné.|"
     "Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    # a list, then another that is not the rest of it
    ("Loyer   650,00|Charges   85,00|Votre reçu|du mois|de novembre|est joint.|Parking   40,00|Cave   20,00|Total   1 060,00", "1 060,00"),
    ("Consultation   200,00|Lecture,|échanges,|rédaction,|envoi.|Acte   120,00|Lecture,|échanges,|rédaction,|envoi.|"
     "Envoi   300,00|Copies   150,00|Total   770,00|Votre reçu|du mois|de novembre|est joint.|Audience   400,00|Courrier   50,00|Total   770,00", "770,00"),
    ("Appartement 12 B|Quittance|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Bâtiment 3 (B)|Quittance|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Logement :|Loyer   650,00|Charges   50,00|Services :|Parking   40,00|Internet   20,00|Total   1 760,00", "1 760,00"),
    # a date above is not a line of the list
    ("Période du 01/11/2026 au 30/11/2026|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Du 1er novembre 2026 au 30 novembre 2026|Payé le   05/11/2026|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Période du 1er au 30 novembre 2026|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Période du 01 au 30/11/2026|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Du 15 octobre au 14 novembre 2026|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Période : 1er au 30/11/2026|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Période : 11/2026|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
    ("Quittance de loyer - novembre 2026|Loyer   650,00|Charges   85,00|Total   1 735,00", "1 735,00"),
])
def test_a_list_that_does_not_make_its_total(text, found):
    assert _found(check_list_total, text.split("|")) == found


@pytest.mark.parametrize("text", [
    "Loyer hors charges   650,00|Provision pour charges   85,00|Total payé   735,00",
    "Loyer   650,00|Charges   85,00|APL versée au bailleur   212,00|Total à payer   523,00",     # taken off, without a minus
    "Loyer   650,00|Dont parking   50,00|Charges   85,00|Total   735,00",
    "Loyer   650,00|Charges   85,00|Total   735,00|Déjà versé   500,00|Reste à payer   235,00",
    "Impôt sur le revenu net   2 214|Retenue à la source   - 3 100|Somme à vous rembourser   886",
    "Dépenses du mois :|Alimentation   412|Transport   84|Loisirs   55|Total   552",             # rounded to the euro
    # the box of every French pay slip: three readings of one pay
    "Net social   2 100,00|Net imposable   2 050,00|Impôt sur le revenu   80,00|Net payé   1 850,00",
    "Salaire du mois   2 150,00|Indemnité de congés   1 284,60|Net payé   2 661,46",             # contributions not printed
    "Mars   120,00|Avril   120,00|Mai   120,00|Total annuel   1 440,00",                         # the next months only
    "Abonnement   12,00|Consommation   40,00|Total   67,00|Report du mois dernier   15,00",      # another number fills the gap
    "Page 2|Suite de la liste|Loyer   650,00|Charges   85,00|Total   935,00",
    # lines with a mark after the amount, then lines without
    "Loyer   600,00 € TTC|Charges   80,00 € TTC|Parking   50,00 €|Assurance   20,00 €|Total   750,00 €",
    "Loyer   600,00 (1)|Charges   80,00 (1)|Parking   50,00|Assurance   20,00|Total   750,00|(1) révisable",
    "Pain   1,20 *|Lait   0,95 *|Sucre   2,10|Riz   3,05|Total   7,30",
    "Pain   1,20 A|Lait   0,95 A|Sucre   2,10|Riz   3,05|Total   7,30",
    # lines with their date after the amount, or in the label
    "Loyer   600,00   11/2026|Charges   80,00   01/11/2026|Parking   50,00|Assurance   20,00|Total   750,00",
    "Acompte 240 € le 02/11/2026|Acompte 300,00 le 18/11/2026|Parking   50,00|Assurance   30,00|Total   620,00",
    "Loyer   600   01/11/2026|Parking   50|Assurance   30|Total   680",
    "Acompte 300 le 02/11/2026|Acompte 200 le 18/11/2026|Parking   50,00|Assurance   70,00|Total   620,00",
    "Acompte € 300 le 02/11/2026|Virement de 200 reçu le 18/11/2026|Parking   50,00|Assurance   70,00|Total   620,00",
    "Loyer de novembre 2026   600,00|Charges   80,00|Parking   50,00|Assurance   20,00|Total   750,00",
    # one list in two parts: titles again, or a long description
    "Eau froide   30,00|Eau chaude   70,00|Charges communes|Libellé   Montant|Entretien   40,00|Ascenseur   25,00|Total   165,00",
    "Consultation   200,00|Analyse des pièces,|recherches,|préparation,|envoi.|Acte   300,00|Lecture,|échanges,|rédaction,|envoi.|"
    "Audience   400,00|Courrier   50,00|Total   950,00",
    "Aide au logement   200,00|Allocation de base   300,00|Ces montants|tiennent compte|de votre situation|connue à ce jour.|"
    "Prime d'activité   120,00|Complément   80,00|Total   700,00",
    "Consultation   200,00|Acte   300,00|Analyse des pièces,|recherches,|préparation,|envoi.|Audience   400,00|Courrier   50,00|Total   950,00",
    "Salaire brut   2 140,00|Acompte déjà versé   - 310,00|Solde de congés payés   610,00|Indemnité de rupture   480,00|Total   2 920,00",
    "Autre dépense 300,00|Loyer   650,00|Charges   85,00|Total   1 035,00",                       # read from its middle
    "Loyer   1   650,00|Charges   85,00|Total   1 735,00",                                       # 1 650,00, or one rent?
    # two titled sections, one grand total
    "Logement :|Loyer   650,00|Charges   50,00|Services :|Parking   40,00|Internet   20,00|Total   760,00",
    "Liste (suite)|Loyer   650,00|Charges   85,00|Total   935,00",
])
def test_an_honest_list(text):
    assert _found(check_list_total, text.split("|")) is None


FIRST_PAGE = ["Montant", "Loyer   650,00", "Charges   85,00"]


@pytest.mark.parametrize("footer", ["Page 1/2", "Suite page suivante", "Suite au verso", "SARL au capital de 8 000 EUR"])
def test_an_honest_list_cut_by_a_page_break(footer):
    second = ["Désignation   Montant", "Parking   50,00", "Eau   20,00", "Total   805,00"]
    assert _found(check_list_total, [*FIRST_PAGE, footer], second) is None


def test_a_list_on_its_own_page():
    wrong = ["Montant", "Parking   50,00", "Eau   20,00", "Total   170,00"]
    assert _found(check_list_total, ["Bonjour", "Page 1/2"], wrong) == "170,00"
    assert _found(check_list_total, [*FIRST_PAGE, "Total   735,00", "Page 1/2"], wrong) == "170,00"


# --- balances -------------------------------------------------------------------

def _money(cents: int) -> str:
    return f"{cents // 100:,}".replace(",", " ") + f",{cents % 100:02}"


def _rows(start: int, count: int = 10) -> list[str]:
    """Card payments, and money received every fourth day."""
    rows, balance = [], start
    for day in range(1, count + 1):
        amount = 1337 * day % 5000 + 100
        balance += amount if day % 4 == 0 else -amount
        rows.append(f"{day:02}/10   Opération {day}   {_money(amount)}   {_money(balance)}")
    return rows


OPENING = f"Solde au 30/09   {_money(500000)}"
ROWS = _rows(500000)


def _changed(rows: list[str], index: int, column: int, text: str) -> list[str]:
    cells = rows[index].split("   ")
    cells[column] = text
    return [*rows[:index], "   ".join(cells), *rows[index + 1:]]


def test_a_balance_that_does_not_follow():
    assert _found(check_balances, [OPENING, *ROWS]) is None
    assert _found(check_balances, [OPENING, *_changed(ROWS, 4, 3, "9 999,99")]) == "9 999,99"
    # an amount was raised, the balance after it was left
    assert _found(check_balances, [OPENING, *_changed(ROWS, 4, 2, "1 850,00")]) == ROWS[4].split("   ")[3]
    # the balance carried to the next page is not the same there
    before = ROWS[4].split("   ")[3]
    pages = [OPENING, *ROWS[:5], f"Solde à reporter   {before}"], ["Solde reporté   7 000,00", *_rows(700000)]
    assert _found(check_balances, *pages) == "7 000,00"


@pytest.mark.parametrize("column, text, found", [
    (2, "1 850,00", ROWS[1].split("   ")[3]),    # the amount was raised, the balance after it was left
    (3, "9 999,99", "9 999,99"),                 # the balance was raised
])
def test_a_short_statement_under_its_opening_balance(column, text, found):
    assert _found(check_balances, [OPENING, *ROWS[:5]]) is None
    assert _found(check_balances, [OPENING, *_changed(ROWS[:5], 1, column, text)]) == found


@pytest.mark.parametrize("pages", [
    # two accounts on one statement
    ([OPENING, *ROWS, "Livret A", f"Solde au 30/09   {_money(900000)}", *_rows(900000)],),
    (["Compte courant", *ROWS, "Livret A", "Date   Libellé   Montant   Solde", *_rows(900000)],),
    ([OPENING, *ROWS], ["Page 2", *_rows(900000)]),
    # an operation printed another way
    ([OPENING, *ROWS[:4], "05/10   Frais   12 EUR", *ROWS[5:]],),
    ([OPENING, *ROWS[:4], "Frais de dossier   20,00", *ROWS[5:]],),
    # a payment abroad: its price and its fee
    ([OPENING, *_rows(500000, 5), "06/10   Achat   18,52   0,30   4 884,59", *_rows(488459)],),
    # the last column is no balance
    ([f"{day:02}/10   Pose   {day * 10},00   {day * 12},00" for day in range(1, 12)],),
    # "4   950,00": 4 950,00 or 950,00?
    ([OPENING, *_changed(ROWS, 4, 3, "4   950,00")],),
    # too short to be sure: no opening balance, or two rows only that follow
    (_changed(ROWS[:6], 2, 3, "9 999,99"),),
    ([OPENING, *_changed(ROWS[:4], 1, 3, "9 999,99")],),
    # short, under an opening balance: rows out of order, a fee apart, one balance a day, newest first
    ([OPENING, ROWS[0], ROWS[2], ROWS[1], *ROWS[3:6]],),
    ([OPENING, *ROWS[:2], "dont commission   15,00", *_rows(400000, 5)[2:]],),
    ([OPENING, *ROWS[:2], "03/10   Carte   12,00", *_rows(400000, 6)[2:]],),
    ([f"Solde au 31/10   {ROWS[5].split('   ')[3]}", *reversed(ROWS[:6]), OPENING],),
    # the last column does not move: a price, a rent, a rate, changed once
    ([f"{day:02}/10   Journée   450,00   {'225,00' if day == 4 else '450,00'}" for day in range(1, 11)],),
    ([f"{day:02}/10   Loyer   700,00   35,00   {'735,00' if day < 6 else '748,00'}" for day in range(1, 11)],),
    # a running total that starts again: the stock of two articles
    (["Article A", *(f"{day:02}/10   Entrée   10,00   {day * 10},00" for day in range(1, 7)),
      "Article B", *(f"{day:02}/10   Entrée   5,00   {day * 5},00" for day in range(1, 7))],),
    # a client who pays each invoice
    (["Solde au 01/01   0,00", "05/01   Facture 12   240,00   240,00", "20/01   Règlement   240,00   0,00",
      "05/02   Facture 31   180,00   180,00", "10/02   Avoir   30,00   150,00", "20/02   Règlement   150,00   0,00"],),
])
def test_honest_statements(pages):
    assert _found(check_balances, *pages) is None


def test_a_running_total_that_does_not_follow():
    rows = [f"{day:02}/10   Entrée   10,00   {day * 10},00" for day in range(1, 11)]
    assert _found(check_balances, _changed(rows, 4, 3, "90,00")) == "90,00"


def test_a_loan_schedule():
    """The capital left moves by the capital paid, not by the payment."""
    rows = [f"{i}   500,00   {_money(20000 - 100 * i)}   {_money(30000 + 100 * i)}   {_money(10000000 - sum(30000 + 100 * k for k in range(1, i + 1)))}"
            for i in range(1, 13)]
    assert _found(check_balances, rows) is None
    assert _found(check_balances, _changed(rows, 6, 4, "87 654,32")) == "87 654,32"


def test_hostile_pages_are_read_fast():
    lists = ["Montants", *(f"ligne {'x' * i}   {i} 000,17" for i in range(1, 10)), "Total   99 999,99"] * 100
    table = [f"{i % 28 + 1}/10   {'1,11 ' * 100}" for i in range(4000)]
    start = time.monotonic()
    _found(check_list_total, lists)
    _found(check_balances, table)
    assert time.monotonic() - start < 10
