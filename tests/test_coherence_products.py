"""Coherence module: a multiplication printed on the page has a wrong result.

The texts are made up. "|" separates the rows, three spaces the columns.
"""

import time

import fitz
import pytest

from src.modules.coherence.products import check_table_products, check_written_products
from src.modules.coherence.sheet import Sheet, read_sheet
from src.modules.shared.page_rows import normalize


def _found(check, *pages: str) -> str | None:
    flag = check(Sheet(tuple(normalize(page.replace("|", "\n")) for page in pages)))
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
    (TITLES + "Ponçage   3   150   470,00", "3 x 150 = 470,00"),
    (TITLES + "Ponçage   3   150,00   470,50", "3 x 150,00 = 470,50"),
])
def test_one_line_under_the_titles_of_its_columns(text, found):
    assert _found(check_table_products, text) == found


@pytest.mark.parametrize("rows", [
    "Service A   12   31   47,85",
    "Service A   12   31   47,85|Service B   2   11   30,00",
    "Service B   2   11   30,00|Service A   12   31   47,85",
])
def test_two_counts_and_a_fee_are_not_a_product(rows):
    """A yearly summary of bank fees: two whole numbers never give cents."""
    assert _found(check_table_products, "Service   Nombre   Prix unitaire   Montant|" + rows) is None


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


# --- where the numbers stand on the page (issue #346) -----------------------------

CONTRIBUTIONS = [("Assurance maladie", "2 480.00", "0.7300", "18.10"), ("Vieillesse", "2 480.00", "6.9000", "171.12"),
                 ("Retraite complémentaire", "2 480.00", "4.0100", "99.45")]


def _drawn(rows, right_aligned=True):
    """The check on a drawn page: label | base | rate | employee | employer | box beside the table."""
    with fitz.open() as doc:
        page = doc.new_page()
        for i, (label, *cells) in enumerate(rows):
            page.insert_text((30, 80 + 14 * i), label, fontsize=8)
            for x, cell in zip((260, 310, 370, 430, 540), cells):
                page.insert_text((x - right_aligned * fitz.get_text_length(cell, fontsize=8), 80 + 14 * i), cell, fontsize=8)
        flag = check_table_products(read_sheet(doc))
    return flag and flag.details["found"]


@pytest.mark.parametrize("right_aligned", [True, False])
@pytest.mark.parametrize("employer, box", [
    ("243.30", "17 360.00"),                            # the gross of the year so far
    ("45.50", "1 806.40"),                              # it could be 45.50 % of 2 480.00
])
def test_a_box_beside_the_table_is_not_the_result(right_aligned, employer, box):
    row = ("Autres contributions dues par l'employeur", "2 480.00", "", "", employer, box)
    assert _drawn([*CONTRIBUTIONS, row], right_aligned) is None


@pytest.mark.parametrize("right_aligned", [True, False])
@pytest.mark.parametrize("raised", ["72.28", "1 272.28"])
def test_a_wrong_result_in_its_column_is_still_reported(right_aligned, raised):
    rows = [*CONTRIBUTIONS, ("Prévoyance", "2 480.00", "1.1000", raised)]
    assert _drawn(rows, right_aligned) == f"2 480.00 x 1.1000 = {raised}"


def test_the_rows_in_the_same_columns_may_be_further_down():
    """The rows next to the wrong one are the employer's, in columns of their own."""
    employer = [(f"Part patronale {i}", "2 480.00", "", "", rate, amount) for i, (rate, amount) in enumerate(
        [("8.2900", "205.59"), ("6.3700", "157.98"), ("1.8300", "45.38"), ("4.3900", "108.87"), ("0.6100", "15.13")])]
    assert _drawn([("Prévoyance", "2 480.00", "1.1000", "72.28"), *employer, *CONTRIBUTIONS]) == "2 480.00 x 1.1000 = 72.28"


ARTICLES = [("Article", "Qte", "Prix unitaire", "Montant"), ("Chaise", "3", "150,00", "450,00"),
            ("Table", "8", "200,00", "1 600,00"), ("Lampe", "5", "12,40", "62,00")]


@pytest.mark.parametrize("right_aligned", [True, False])
@pytest.mark.parametrize("row, found", [
    (("Autre", "12", "35,00", "", "", "9 870,45"), None),       # the amount is missing, a box is on the right
    (("9 870,45", "12", "35,00"), None),                        # or on the left
    (("Autre", "12", "35,00", "920,00"), "12 x 35,00 = 920,00"),
])
def test_a_box_beside_a_table_with_titles(right_aligned, row, found):
    assert _drawn([*ARTICLES, row], right_aligned) == found
    assert _drawn([*ARTICLES[:2], row], right_aligned) == found                 # known by its titles only


TOTALS = [("Base HT", "TVA", "Port"), ("2 097,00", "419,40", "83,00")]


def _with_totals(items, totals, xs):
    """The check on a drawn invoice: the lines, then a block of totals at the places xs."""
    with fitz.open() as doc:
        page = doc.new_page()
        for i, (cells, at) in enumerate([(row, (30, 260, 310, 400)) for row in items] + [(row, xs) for row in totals]):
            for x, cell in zip(at, cells):
                page.insert_text((x, 80 + 14 * i), cell, fontsize=8)
        flag = check_table_products(read_sheet(doc))
    return flag and flag.details["found"]


@pytest.mark.parametrize("lines", [1, 2, 3])
@pytest.mark.parametrize("xs", [(30, 150, 280), (260, 310, 400), (330, 400, 470)])
def test_a_row_of_totals_is_not_a_line_of_the_table(lines, xs):
    items = ARTICLES[:lines + 1]
    assert _with_totals(items, TOTALS, xs) is None
    wrong = [*items[:-1], (*items[-1][:3], "987,65")]
    assert _with_totals(wrong, TOTALS, xs) == f"{items[-1][1]} x {items[-1][2]} = 987,65"        # nor does it hide a wrong line


@pytest.mark.parametrize("xs", [(30, 150, 280), (330, 400, 470)])
def test_a_row_of_totals_without_titles_stands_in_other_columns(xs):
    assert _with_totals(ARTICLES, TOTALS[1:], xs) is None


def test_a_base_pay_above_the_titles_of_the_contributions():
    rows = [("Elements de paie", "Nombre", "Taux", "Montant"), ("Salaire de base", "151,67", "17,30", "3 918,45"),
            ("Cotisations", "Base", "Taux sal.", "Part salarie"), ("Retraite", "2 731,60", "6,90", "188,48"), ("Prevoyance", "2 731,60", "0,35", "9,56")]
    assert _drawn(rows) == "151,67 x 17,30 = 3 918,45"


@pytest.mark.parametrize("under", [("Finition mate", "Livraison atelier"), ("Garantie", "inclus", "inclus", "inclus")])
def test_words_under_each_line_are_not_the_titles_of_another_table(under):
    rows = [ARTICLES[0], ARTICLES[1], under, ARTICLES[2], under, ("Lampe", "5", "12,40", "98,70"), under]
    assert _with_totals(rows, [], ()) == "5 x 12,40 = 98,70"
    assert _with_totals([("Designation", "Nombre", "Taux", "Montant"), *rows[1:]], [], ()) == "5 x 12,40 = 98,70"      # known by the other lines


def test_titles_repeated_on_the_next_page_are_the_same_table():
    titles = "Designation   Nombre   Taux   Montant"
    pages = ("\n".join([titles, *("   ".join(row) for row in ARTICLES[1:])]), f"{titles}\nPose   6   45,00   987,65")
    assert check_table_products(Sheet(pages)).details["found"] == "6 x 45,00 = 987,65"


@pytest.mark.parametrize("rows", [
    # a fee on each article, in a column of its own
    [("Article", "Qte", "PU HT", "Eco-part.", "Montant HT"), ("Chaise", "2", "114,84", "0,00", "229,68"),
     ("Table", "6", "189,22", "0,00", "1 135,32"), ("Canape", "4", "186,17", "5,80", "767,88")],
    # a fixed part without cents: the French scale of mileage expenses
    [("Trajet", "Km", "Bareme", "Fixe", "Montant"), ("Avril", "200", "0,636", "0", "127,20"),
     ("Mai", "300", "0,636", "0", "190,80"), ("Juin", "6000", "0,357", "1 395", "3 537,00")],
    # one month of a price for the year
    [("Designation", "Qte", "Prix unitaire", "Montant"), ("Support", "3", "100,00", "300,00"),
     ("Formation", "4", "150,00", "600,00"), ("Licence, tarif annuel", "7", "300,00", "175,00")],
    # the VAT of Martinique, in the amount
    [("Designation", "Qte", "PU HT", "Montant TTC"), ("Article", "3", "100,00", "325,50"), ("TVA 8,5 %", "", "", "25,50")],
])
def test_an_honest_table_with_another_term(rows):
    assert _drawn(rows) is None


def test_a_small_whole_number_explains_nothing():
    """"34,68" is 2 x 14,84 and 5: the 5 is the number of the line."""
    rows = [("Article", "Qte", "PU HT", "Ligne", "Montant HT"), ("Chaise", "2", "14,84", "5", "34,68"),
            ("Table", "6", "189,22", "6", "1 135,32"), ("Lampe", "4", "186,17", "7", "744,68")]
    assert _drawn(rows) == "2 x 14,84 = 34,68"


@pytest.mark.parametrize("wrong", ["8 000,00", "17 000,00"])
def test_a_rare_vat_rate_is_not_a_multiple(wrong):
    rows = [("Designation", "Qte", "PU HT", "Montant"), ("Chaise", "3", "150,00", "450,00"),
            ("Table", "2", "200,00", "400,00"), ("Lampe", "10", "200,00", wrong)]
    assert _drawn(rows) == f"10 x 200,00 = {wrong}"


def test_a_price_for_several():
    assert _found(check_written_products, "cafe 2 x 3,19   5,00\noffre 2 pour 5 eur") is None
    assert _found(check_written_products, "cafe 5 x 3,19   13,19\noffre 2 pour 5 eur") is None          # twice the offer, and one more
    assert _found(check_written_products, "cafe 2 x 3,19   5,00") == "2 x 3,19 = 5,00"
    assert _found(check_written_products, "cafe 2 x 3,19   15,00\noffre 2 pour 5 eur") == "2 x 3,19 = 15,00"


@pytest.mark.parametrize("text", ["biere blonde 12 x 0,33   9,90", "tablette chene 2 x 0,80   34,50"])
def test_a_size_without_its_unit(text):
    assert _found(check_written_products, text) is None


def test_a_small_price_many_times():
    assert _found(check_written_products, "photocopies 500 x 0,10   80,00") == "500 x 0,10 = 80,00"


def test_a_long_table_does_not_hide_the_columns_of_the_next_one():
    """Right-aligned amounts start at many different places, and are one column."""
    long = [f"{i}   1,37   {i * 1.37:.2f}".replace(".", ",") for i in range(2, 82)]
    short = ["3   17,35   52,05", "7   23,15   162,05", "9   41,45   973,05"]
    places = [((90 - i / 10, 100), (150, 160), (210 - i / 10, 220)) for i in range(80)] + [((300, 305), (350, 370), (410, 430))] * 3
    assert check_table_products(Sheet(("\n".join(long + short),), (tuple(places),))).details["found"] == "9 x 41,45 = 973,05"


def test_titles_repeated_on_each_row_are_read_fast():
    rows = [f"qte prix montant   {i}   1,37   {i * 1.37 + i % 2 * 7000:.2f}".replace(".", ",") for i in range(2, 800)]
    places = tuple(((0, 50), *((x + i / 1000, x + 1 + i / 1000) for x in (100, 200, 300 + i % 2 * 50))) for i in range(798))
    start = time.process_time()
    check_table_products(Sheet(("\n".join(rows),), (places,)))
    assert time.process_time() - start < 8


def test_many_places_are_compared_fast():
    """Rows that multiply right and rows that do not, no two of them at the same place."""
    amounts = [i * 1.37 + (i % 2) * 7000 for i in range(2, 2000)]
    text = "\n".join(f"a   {i}   1,37   {amount:.2f}".replace(".", ",") for i, amount in enumerate(amounts, 2))
    places = tuple(tuple((x + i / 1000, x + 1 + i / 1000) for x in ((0, 100, 200, 300), (0, 110, 210, 310))[i % 2]) for i in range(1998))
    start = time.process_time()
    assert check_table_products(Sheet((text,), (places,))) is None
    assert time.process_time() - start < 3


@pytest.mark.parametrize("page", [
    "1   2,00   3,00|" * 5000, "9" * 1000 + "|", ("1 x " * 250 + "|") * 200, ("1,11   " * 140 + "|") * 200,
    ("a " * 480 + "|") * 500, "".join(f"a   {i}   1,37   {i * 1.37:.2f}|".replace(".", ",") for i in range(2, 2000)),
])
def test_hostile_pages_are_read_fast(page):
    start = time.monotonic()
    for check in (check_table_products, check_written_products):
        _found(check, page)
    assert time.monotonic() - start < 2
