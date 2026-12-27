"""Coherence module: a multiplication printed on the page has a wrong result.

The texts are made up. "|" separates the rows, three spaces the columns.
"""

import time

import pytest

from src.modules.coherence.products import check_table_products, check_written_products
from src.modules.coherence.sheet import Sheet
from src.modules.payslip import _normalize


def _found(check, *pages: str) -> str | None:
    flag = check(Sheet(tuple(_normalize(page.replace("|", "\n")) for page in pages)))
    return flag and flag.details["found"]


TITLES = "Désignation   Qté   P.U.   Montant|"
RIGHT = "Pose   3   25,00   75,00|Peinture   12   31,40   376,80|Vernis   4   18,25   73,00|"
PAY = ("Sécurité sociale plafonnée   2 640,00   6,90   182,16   8,55   225,72|Assurance chômage   2 640,00   4,05   106,92|"
       "Complémentaire tranche 1   2 640,00   3,15   83,16   4,72   124,61|Allocations familiales   2 640,00   5,25   138,60|")


# --- tables ---------------------------------------------------------------------

@pytest.mark.parametrize("text, found", [
    (RIGHT + "Ponçage   8   40,00   620,00", "8 x 40,00 = 620,00"),                                  # the amount was raised
    ("Ponçage   8   40,00   120,00|" + RIGHT, "8 x 40,00 = 120,00"),                                # or the quantity
    ("Heures pleines   412 kWh   0,1952   124,30|Heures creuses   286 kWh   0,1537   43,96|"
     "Accise   698 kWh   0,02998   20,93", "412 x 0,1952 = 124,30"),
    ("Hosting   3   $25.00   $75.00|Support   12   $131.40   $1,576.80|Audit   2   $950.00   $4,900.00", "2 x 950.00 = 4,900.00"),
    ("Montage   3 Std   45,00 €   135,00 €|Kabel   12 m   2,35 €   28,20 €|Schalter   4 Stk   8,10 €   92,40 €", "4 x 8,10 = 92,40"),
    (PAY + "Mutuelle   2 640,00   1,25   133,00", "2 640,00 x 1,25 = 133,00"),                      # base x rate, in percent
])
def test_a_row_that_does_not_multiply_like_the_others(text, found):
    assert _found(check_table_products, text) == found


@pytest.mark.parametrize("text, found", [
    (TITLES + "Site internet   1   1 450,00   2 450,00|Total HT   2 450,00", "1 x 1 450,00 = 2 450,00"),
    ("Description   Qty   Unit price   Amount|Consulting   6   110.00   960.00|Total   960.00", "6 x 110.00 = 960.00"),
])
def test_one_line_under_the_titles_of_its_columns(text, found):
    assert _found(check_table_products, text) == found


@pytest.mark.parametrize("row", [
    "Ponçage   8   40,00   320,00",
    "Ponçage (remise fidélité)   8   40,00   290,00",
    "Ponçage   8   40,00   272,00",                     # 15 % off, said nowhere
    "Carreaux, 12 pour 10   12   40,00   400,00",
    "Ponçage   8   40,00   384,00",                     # the amount with VAT
    "Vis, le cent   250   4,20   10,50",
    "Location, 6 mois   2   40,00   480,00",
    "Forfait   1   0,00   95,00",
    "Déplacement   2   95,00   95,00",
    "Acompte   500,00   200,00   300,00",
    "Dalle   3   1,25   2,00   7,50",                   # number x width x height
    "Découpe laser (minimum de facturation 60 €)   3   4,20   60,00",
    "Transport *   3   4,20   60,00|* minimum de perception 60,00 €",
    "Stationnement (plafonné à 80 €)   57   2,50   80,00",
    "Accès plateforme (période partielle)   14   15,00   35,00",
    "Seats Nov 9 - Nov 30   14   29,00   135,33",       # ten days of thirty
    "Nuit   7   50,87   x1,50   534,14",
    "Heures majorées à 25 %   12   15,80   237,00",
    "Bordure   26   47,85   1 258,46",                  # 26,30 m, rounded on the page
    "Mobiles   31   01:16:45   0,34   26,10",
    "Abonnement du 01/09 au 31/12   2   30,00   240,00",
    "Carton de vin   2   3,50   84,00",
])
def test_an_honest_row(row):
    assert _found(check_table_products, RIGHT + row) is None


@pytest.mark.parametrize("text", [
    TITLES + "Licence   3   10,00   360,00",                                    # twelve months, said nowhere
    TITLES + "Conseil   2   450,00   900,00|Total   3   450,00   1 350,00",      # not a line of the table
    RIGHT + "Notes|a|b|c|d|Congés   25,00   18,00   9,00",                        # far below: another table
    "Équipe   Joués   Gagnés   Points|Lions   22   15   48|Ours   22   12   41|Loups   22   9   33",
    PAY + "Assurance maladie   2 640,00   8,00   127,36",                         # on what is above a threshold
    PAY + "Base plafonnée   2 640,00   1,646   43,45",                            # "1,646" is a rate
    "",
])
def test_other_tables(text):
    assert _found(check_table_products, text) is None


DISCOUNTS = "Pose   3   25,00   0,00   75,00|Peinture   12   31,40   0,00   376,80|Vernis   4   18,25   0,00   73,00|"


@pytest.mark.parametrize("row", [
    "Ponçage   4   31,40   7,00   118,60",                              # money taken off the line
    "Ponçage   4   31,40   1,75   118,60",                              # or off each one
    "Ponçage   4   31,40   7,00   132,60",                              # a fee added
])
def test_a_column_in_money_explains_the_amount(row):
    assert _found(check_table_products, DISCOUNTS + row) is None


def test_a_column_in_money_that_does_not_give_the_amount():
    assert _found(check_table_products, DISCOUNTS + "Ponçage   4   31,40   7,00   518,60") == "4 x 31,40 = 518,60"


def test_two_wrong_rows_among_three_are_another_kind_of_table():
    assert _found(check_table_products, RIGHT + "A   7   31,00   500,10|B   9   12,00   431,70|C   5   17,00   219,30") is None


# --- written out ----------------------------------------------------------------

@pytest.mark.parametrize("text, found", [
    ("Titres-restaurant : 19 x 4,40 (part salariale)   -183,60", "19 x 4,40 = 183,60"),
    ("Tonte des haies : 3 h x 45,00 = 235,00 €", "3 x 45,00 = 235,00"),
    ("Conversion : 120 m3 x 11,2 kWh/m3 = 1 544 kWh", "120 x 11,2 = 1 544"),
    ("2 x Menu 18,50   57,00", "2 x 18,50 = 57,00"),
    ("Commission 4 % sur CA 62 000,00   3 480,00", "4 % x 62 000,00 = 3 480,00"),
    ("Situation n° 2 : 40 % de 30 000,00 € HT   1   14 500,00   14 500,00", "40 % x 30 000,00 = 14 500,00"),
])
def test_a_written_calculation_that_is_wrong(text, found):
    assert _found(check_written_products, text) == found


@pytest.mark.parametrize("text", [
    "Titres-restaurant : 19 x 4,40 (part salariale)   -83,60",
    "Câble 3 x 2,50 mm2   86,40",
    "Eau minérale 6 x 1,50 L   3,12",                                   # the size of a bottle
    "Farine 4 x 2,50 kg   7,96",
    "Tuile de rive 50x24   6,21   0,70   4,35",
    "Pneu 26 x 2,00   60,20|Pneu 20 x 2,25   56,00",
    "Panneau 4,50 x 2,15   447,37",
    "(2 x 229,00) + (20 x 1,89) = 495,80",
    "Indemnité 80,00 : 43 x 28,00 = 52,10",
    "2 x 3 x 1,65 = 9,90",
    "Remise de 10 % sur 250,00   225,00",
    "TVA 20 % sur 250,00   300,00",
    "Intérêts 3 % sur 10 000,00   75,00",
    "3 x 33,33 = 100,00",
    "3 x 4,50 € = 50,00 € (minimum facturé)",
    "5:30 x 65,00 = 357,50 €",
    "5,30 h x 50,00 = 275,00 € (5 h 30)",
])
def test_an_honest_writing(text):
    assert _found(check_written_products, text) is None


@pytest.mark.parametrize("page", [
    "1   2,00   3,00|" * 5000, "9" * 1000 + "|", ("1 x " * 250 + "|") * 200, ("1,11   " * 140 + "|") * 200,
    ("a " * 480 + "|") * 500, "".join(f"a   {i}   1,37   {i * 1.37:.2f}|".replace(".", ",") for i in range(2, 2000)),
])
def test_hostile_pages_are_read_fast(page):
    start = time.monotonic()
    for check in (check_table_products, check_written_products):
        _found(check, page)
    assert time.monotonic() - start < 2
