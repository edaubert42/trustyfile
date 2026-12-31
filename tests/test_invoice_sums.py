"""The sums printed on an invoice without e-invoice XML (issue #129)."""
import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.arithmetic import analyze_arithmetic
from src.modules.invoice.checks import _printed_twice, check_rows
from src.modules.invoice.reading import label_kind as _label_kind, read_row
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

TOTALS, RATE, LINES = (f"ARITH_VISIBLE_{name}_MISMATCH" for name in ("TOTALS", "VAT_RATE", "LINES"))

HEAD = ["ATELIER NOVALIS SAS   TVA intracommunautaire : FR03552081317", "Facture FA-2026-1042 du 15/10/2026",
        "Désignation   Qté   P.U. HT   Montant HT"]
ITEMS = ["Conseil octobre 2026   3   200,00 EUR   600,00 EUR", "Support   2   200,00 EUR   400,00 EUR"]
NET, VAT, GROSS = "Total HT :   1 000,00 EUR", "TVA (20 %) :   200,00 EUR", "Total TTC :   1 200,00 EUR"
FOOT = ["En cas de retard, indemnité forfaitaire pour frais de recouvrement de 40,00 €"]


def _code(*before, items=ITEMS, net=NET, vat=VAT, gross=GROSS, between=(), after=()):
    flag = check_rows([*HEAD, *before, *items, net, *between, vat, gross, *after, *FOOT])
    return flag and flag.code


def test_invoice_that_adds_up():
    assert _code() is None


@pytest.mark.parametrize("change, code", [
    ({"gross": "Total TTC :   4 200,00 EUR"}, TOTALS),
    ({"net": "Total HT :   3 000,00 EUR"}, TOTALS),                     # breaks all three sums: one flag
    ({"vat": "TVA (20 %) :   450,00 EUR", "gross": "Total TTC :   1 450,00 EUR"}, RATE),
    ({"vat": "TVA (20 %) :   150,00 EUR", "gross": "Total TTC :   1 150,00 EUR"}, RATE),
    ({"net": "Total HT :   3 000,00 EUR", "gross": "Total TTC :   3 200,00 EUR"}, LINES),
    ({"net": "Total HT :   3 000,00 EUR", "vat": "TVA (20 %) :   600,00 EUR",
      "gross": "Total TTC :   3 600,00 EUR"}, LINES),
])
def test_one_figure_was_changed(change, code):
    assert _code(**change) == code


@pytest.mark.parametrize("net, vat, gross", [
    ("Montant H.T.   1 000,00 €", "Montant TVA 20,00 %   200,00 €", "Total facture T.T.C.   9 200,00 €"),
    ("Total hors taxes 1.000,00", "TVA à 20% 200,00", "Total 9.200,00"),
    ("Subtotal   €1,000.00", "VAT (20%)   €200.00", "Total   €9,200.00"),
    ("Total excl. VAT   1,000.00 EUR", "VAT 20%   200.00 EUR", "Total incl. VAT   9,200.00 EUR"),
    ("Total HT   CHF 1 000,00", "TVA 20 %   CHF 200,00", "Total TTC   CHF 1 200,10"),
    ("RIB FR76 3000   Total HT   1 000,00", "Banque du Test   TVA 20 %   200,00", "BIC TESTFRPP   Total TTC   9 200,00"),
])
def test_other_layouts_are_read(net, vat, gross):
    assert _code(net=net, vat=vat, gross=gross) == TOTALS


# Honest invoices whose visible sums do not follow the simple rule, or that we cannot read.
@pytest.mark.parametrize("change", [
    {"between": ["Frais de port   15,00 EUR"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Éco-participation   2,00 EUR"], "gross": "Total TTC   1 202,00 EUR"},
    {"between": ["Shipping   15.00"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Frais de port   15 €"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Frais de port   12,5 €"], "gross": "Total TTC   1 212,50 EUR"},
    {"between": ["Frais de port   15.- CHF"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Frais de port   €15"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Éco-participation   2"], "gross": "Total TTC   1 202,00 EUR"},
    {"between": ["Rabais commercial 10 %"], "vat": "TVA 20 %   180,00", "gross": "Total TTC   1 080,00"},
    {"after": ["Acompte versé   -300,00", "Net à payer   900,00"]},
    {"between": ["Frais de port   15 €"], "gross": "Total TTC   1 215,00 EUR"},             # no cents
    {"between": ["Frais de port   15"], "gross": "Total TTC   1 215,00 EUR"},
    {"between": ["Remise 10 %"], "gross": "Total TTC   1 080,00 EUR"},                     # no amount
    {"after": ["Net à payer   900,00"]},                    # a deposit that is not printed
    {"gross": "Net à payer TTC   900,00"},
    {"vat": "Acompte versé : 300,00 EUR", "gross": "Net à payer   700,00 EUR"},
    {"net": "Total HT   1 000,00", "between": ["Remise 10 %   100,00", "Total net HT   900,00"],
     "vat": "TVA 20 %   180,00", "gross": "Total TTC   1 080,00"},
    {"between": ["TVA 5,5 %   11,00"], "gross": "Total TTC   1 211,00 EUR"},                # two rates
    {"between": ["TVA 10 % sur 50,00 : 5,00"], "gross": "Total TTC   1 205,00 EUR"},
    {"vat": "TVA 20 %   100,00", "gross": "Total TTC   1 100,00", "after": ["Base taxable   500,00"]},
    {"vat": "TVA 20 %   100,00", "gross": "Total TTC   1 100,00", "after": ["Formation exonérée de TVA"]},
    {"vat": "TVA 20 %   0,00", "gross": "Total TTC   1 000,00"},                            # reverse charge
    {"vat": "TVA 20 %   120,00", "gross": "Total TTC   1 120,00"},                          # VAT on one line only
    {"items": ["Conseil et déplacements"], "vat": "TVA 20 %   120,00", "gross": "Total TTC   1 120,00"},
    {"net": "Total HT   CHF 1 000,02", "gross": "Total TTC   CHF 1 200,05"},                # 5 centimes
    {"vat": "TVA 20 %   200,01", "gross": "Total TTC   1 200,01"},                          # rounded line by line
    {"net": "Total HT   1 000,00   1 000,00"},
    {"net": "Total HT : -1 000,00", "vat": "TVA 20 % : -200,00", "gross": "Total TTC : -1 200,00"},
])
def test_totals_with_something_else_are_silent(change):
    assert _code(**change) is None


@pytest.mark.parametrize("place", ["between", "after"])
def test_charge_of_zero_explains_nothing(place):
    row = ["Frais de port   0,00 EUR"]
    assert _code(**{place: row}) is None
    assert _code(**{place: row, "gross": "Total TTC :   4 200,00 EUR"}) == TOTALS


@pytest.mark.parametrize("beside", [
    ["Frais de port   15,00 EUR"], ["Frais de port   15"], ["Frais de port   12,5 €"], ["Éco-participation   2,00 EUR"],
    ["Acompte versé   -300,00", "Net à payer   900,00"], ["Remise 10 %   100,00"], ["TVA 5,5 %   11,00"],
])
def test_what_is_printed_beside_does_not_explain_any_gap(beside):
    assert _code(after=beside, gross="Total TTC :   4 200,00 EUR") == TOTALS


@pytest.mark.parametrize("rows, gross", [
    # Charged or taken off for good, in the words of a legal notice
    (["Escompte pour paiement anticipé   -100,00", "TVA 20 %   180,00"], "1 080,00"),
    (["Escompte 10 % (paiement comptant)   -100,00", "TVA 20 %   180,00"], "1 080,00"),
    (["TVA 20 %   200,00", "Pénalités de retard   40,00"], "1 240,00"),
    # Written as a line of the table, under the net
    (["TVA 20 %   200,00", "Frais de port   1   10,00   10,00"], "1 210,00"),
    # Two rows that print the same amount
    (["TVA 20 %   200,00", "Éco-participation   5,00", "Consigne   5,00"], "1 210,00"),
    (["TVA 20 %   200,00", "Frais de port   200,00"], "1 400,00"),
    (["TVA 20 %   200,00", "Emballage   5,00", "Assurance   5,00"], "1 210,00"),       # words we do not know
    (["TVA 20 %   200,00", "Acompte   -300,00", "Acompte   -300,00"], "600,00"),
    (["TVA 10 %   66,67", "TVA 20 %   66,67"], "1 133,34"),
    # No amount for the percentage, on a word we do not know
    (["Réduction 10 %", "TVA 20 %   180,00"], "1 080,00"),
    (["Acompte de 50,00 € réglé par virement " + "le jour de la commande " * 13, "TVA 20 %   200,00"], "1 150,00"),
    (["TVA 20 %   200,00", "Acompte   300,00"], "900,00"),
    (["TVA 5,5 %   5,52", "TVA 20 %   180,00"], "1 185,49"),            # rounded one by one
    (["TVA 20 %   100,00", "TVA 10 %   50,00", "Total TVA   150,00"], "1 150,00"),
])
def test_honest_rows_between_the_net_and_the_total(rows, gross):
    assert _sums("Total HT   1 000,00", *rows, f"Total TTC   {gross}") is None


@pytest.mark.parametrize("deposit", ["Acompte versé   600,00", "Versement du 03/10/2026   600,00"])
def test_a_deposit_of_half_the_invoice_is_taken_off(deposit):
    """What is left to pay is as much as the deposit."""
    head = ["Total HT   1 000,00", "TVA 20 %   200,00", deposit]
    assert _sums(*head, "Total TTC   600,00") is None
    assert _sums(*head, "Total TTC   4 200,00") == TOTALS


def test_a_copy_of_the_page_does_not_count_twice():
    page = ["Total HT   1 000,00", "TVA 20 %   200,00", "Frais de port   10,00", "Total TTC   1 220,00"]
    assert check_rows(page).code == check_rows(page * 2).code == TOTALS


def test_the_vat_that_is_quoted_is_the_sum_of_the_rates():
    rows = ["Total HT   1 000,00", "TVA 10 %   50,00", "TVA 20 %   100,00", "Total TTC   9 150,00"]
    assert check_rows(rows).details == {"net": 1000.0, "vat": 150.0, "gross": 9150.0, "expected": 1150.0}
    assert check_rows([*rows[:3], "Total TVA   150,00", rows[3]]).details["vat"] == 150.0


def test_thousands_of_charges_are_read_fast():
    rows = [f"Frais {i} % {i}   {i},07" for i in range(1, 4000)]
    start = time.perf_counter()
    assert _sums("Total HT   1 000,00", *rows, "TVA 20 %   200,00", "Total TTC   9 200,00") is None
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("beside", [
    [f"Débours {n}   {n}0,00" for n in range(1, 9)],                          # so many sums that one always fits
    [f"Article {n}   {n},07" for n in range(1, 200)],
    ["Conditions   12,00   " + "x" * 300],                                     # too long to be read
], ids=["charges", "amounts", "long row"])
def test_too_much_to_know_what_explains_the_gap(beside):
    assert _code(between=beside, gross="Total TTC :   4 200,00 EUR") is None


# What the page prints beside the net, the total it makes, and a code when the total is another one.
@pytest.mark.parametrize("rows, total", [
    (["TVA 20 %   200,00", "Remise 10 %"], "1 080,00"),                        # what is taken off is not printed
    (["Total remise (- 8,5 %)   915,00", "TVA 20 %   183,00"], "1 098,00"),
    (["TVA 20 %   183,00", "Total remisé (- 8,5 %)   915,00"], "1 200,00"),    # VAT and total before the discount
    (["TVA 20 %"], "1 200,00"),                                                # the rate alone
    (["Taxes   200,00", "Paiements   {}", "Solde   0,00"], "1 200,00"),        # paid: the total again
    (["Frais de port   20,00"], "1 020,00"),                                   # no VAT at all
    (["Caution   1 000,00", "TVA 20 %   200,00"], "2 200,00"),                 # as much as the net
    (["TVA 20 %   200,00", "Frais de dossier   30,00", "Livraison   20,00", "Consigne   5,00"], "1 255,00"),
    (["TVA 20 %   200,00", "Aide ville   100,00", "Aide région   50,00", "Aide État   30,00"], "1 020,00"),       # unknown words
    (["TVA 20 %   200,00", "Échéance 1   400,00", "Échéance 2   400,00"], "400,00"),
    (["TVA 20 %   200,00", *["Prélèvement   90,00"] * 4], "840,00"),
    (["TVA 20 %   200,00", *(f"Prélèvement du 05/{month:02}   90,00" for month in range(1, 11))], "300,00"),
    (["TVA 10 % sur 500,00", "TVA 20 % sur 500,00"], "1 150,00"),
])
def test_the_page_explains_the_gap_or_not(rows, total):
    def code(gross):
        return _sums("Total HT   1 000,00", *(row.format(gross) for row in rows), f"Total TTC   {gross}")
    assert code(total) is None
    assert code("7" + total[1:]) == TOTALS


@pytest.mark.parametrize("beside", [["Remise 10 %", "TVA 20 %"], ["Acompte 30 %", "Retenue 5 %"]])
def test_rates_of_an_unknown_amount_keep_the_check_silent(beside):
    assert _sums("Total HT   1 000,00", *beside, "Total TTC   7 200,00") is None


@pytest.mark.parametrize("row, total", [("Frais de port   20,00", "1 420,00"), ("Divers   500,00", "2 200,00")])
def test_an_amount_counts_once(row, total):
    """The VAT added twice, the 500,00 added twice."""
    assert _sums("Total HT   1 000,00", "TVA 20 %   200,00", row, f"Total TTC   {total}") == TOTALS


def test_a_part_billed_is_no_more_than_the_whole():
    rows = ["Situation de travaux", "Total HT   1 000,00", "TVA 20 %   60,00", "Retenue de garantie   20,00"]
    assert _sums(*rows, "Total TTC   340,00") is None
    assert _sums(*rows, "Total TTC   4 200,00") == TOTALS


def test_a_total_that_adds_up_the_rows_above_it():
    """Four parts, the net of one of them only."""
    rows = ["Sous-total   100,00", "Peinture   200,00", "Carrelage   310,00", "Toiture   423,00", "Total TTC   1 033,00"]
    assert _sums(*rows) is None
    assert _sums(*rows[:4], "Total TTC   7 033,00") == TOTALS


BIG = {"net": "Total HT   3 000,00", "vat": "TVA 20 %   600,00", "gross": "Total TTC   3 600,00"}


@pytest.mark.parametrize("items", [
    [*ITEMS, "Forfait installation   2 000,00"],                        # no quantity
    [*ITEMS, "Forfait installation   2000"],                            # nor cents
    ["Forfait installation   2000", *ITEMS],
    ["Forfait installation   2 000 €", *ITEMS],
    [*ITEMS, "Audit   2   1000   2000"],
    ["Conseil   5   1 000,00   5 000,00", "Remise 40 %"],
    [*ITEMS, "Report   2 000,00"],                                      # carried over to the next page
    [*ITEMS, "Audit   10   250,00   2 000,00"],                         # 20 % off: not quantity x price
    ["Pack   1   3 000,00   3 000,00", "dont conseil   3   200,00   600,00"],
    ["Pack   1   3 000,00   3 000,00", "Option support   2   200,00   400,00"],
    ["Conseil   3   1 200,00   3 600,00"],                              # prices with VAT
    ["Relevé 1   3   333,33   999,99", "Relevé 2   3   333,33   999,99", "Relevé 3   3   333,34   1 000,02"],
])
def test_lines_that_are_not_the_whole_net_are_silent(items):
    assert _code(items=items, **BIG) is None


@pytest.mark.parametrize("row", ["Forfait installation   2000", "Forfait installation   2 000 €"])
def test_item_without_cents_above_the_lines_is_not_left_out(row):
    assert _code(items=[row, *ITEMS], **BIG) is None


@pytest.mark.parametrize("row", [
    "N° client   4521", "Numéro de facture   1042", "Invoice no.   1042", "Référence :   1042", "SIREN   552 081 317",
])
def test_identifier_does_not_hide_a_forged_net(row):
    assert check_rows([row, *HEAD, *ITEMS, *BIG.values()]).code == LINES
    assert check_rows([row, *ITEMS, *BIG.values()]).code == LINES               # no column titles
    assert check_rows([*ITEMS, row, *BIG.values()]).code == LINES               # repeated on page 2


@pytest.mark.parametrize("row", [
    "Tél. 01 23 45 67 89", "Paris, le 15 octobre 2026", "Date : 15.10.2026", "Client   4521", "SIRET 552 081 317 00025",
])
def test_header_numbers_do_not_hide_a_forged_net(row):
    assert check_rows([row, *HEAD, *ITEMS, *BIG.values()]).code == LINES


@pytest.mark.parametrize("row", [
    "Port   12,5 €", "Port   15.- CHF", "Port   CHF 15.-", "Remise   −200", "Vis   10   1,250 €   12,500 €",
    "Remise   -200", "Forfait   2000   20 %", "Forfait   2000 HT", "Forfait   2000,-", "Forfait   62,5",
    "Pompe réf. ABC   2000", "Forfait n° 3   2000", "Forfait client   2000", "Prestation octobre   2000", "Remise   2000",
])
def test_number_that_may_be_an_item_is_not_left_out(row):
    assert check_rows([*HEAD, row, *ITEMS, *BIG.values()]) is None
    assert check_rows([row, *HEAD, *ITEMS, *BIG.values()]) is None              # a first, smaller table


def test_endless_rows_are_not_read():
    start = time.monotonic()
    for row in ("n°" * 20_000 + "x 5", "5 " * 20_000 + "x", "1 234" * 20_000, "1 234" * 90 + " x", "9" * 300, "9" * 400):
        read_row(row)
    assert time.monotonic() - start < 10         # 47 s when they were


@pytest.mark.parametrize("where", ["before", "after"])
def test_percentage_discount_silences_the_lines(where):
    change = {"net": "Total HT   900,00", "vat": "TVA 20 %   180,00", "gross": "Total TTC   1 080,00"}
    assert _code(**change) == LINES
    rows = [*HEAD, *ITEMS, *change.values()]
    rows.insert(len(HEAD) if where == "before" else len(rows), "Remise 10 %")
    assert check_rows(rows) is None


def test_whole_amount_of_a_legal_notice_changes_nothing():
    assert _code("SAS au capital de 10 000 €", **BIG) == LINES


def test_invoice_with_xml_is_checked_too(tmp_path):
    path = _pdf(tmp_path, "Total TTC :   4 200,00 EUR")
    with fitz.open(path) as doc:
        doc.embfile_add("factur-x.xml", b"<CrossIndustryInvoice/>")
        doc.saveIncr()
    assert [flag.code for flag in analyze_arithmetic(extract_pdf_data(path)).flags] == [TOTALS]


@pytest.mark.parametrize("item", [
    "Support   2 h   200,00   20 %   400,00", "Support   2   200,00   400,00   20 %", "Support   2,00   200,00 €   400,00 €", "Kwh   1000   0,4000   400,00",
])
def test_lines_of_other_tables_are_read(item):
    assert _code(items=[ITEMS[0], item], **BIG) == LINES
    assert _code(items=[ITEMS[0], item]) is None


@pytest.mark.parametrize("net, vat, gross", [
    ("Total HT   CHF 1'000.00", "TVA 20 %   CHF 200.00", "Total TTC   CHF {}'200.00"),
    ("Subtotal   €1,000", "VAT (20%)   €200", "Total   €{},200"),
    ("Total HT   1.000 €", "TVA 20 %   200 €", "Total TTC   {}.200 €"),
])
def test_thousands_whatever_separates_them(net, vat, gross):
    items = ["Conseil   3   200,00   600,00", "Support   1,000   400,00   400,00"]
    assert _code(items=items, net=net, vat=vat, gross=gross.format(1)) is None
    assert _code(items=items, net=net, vat=vat, gross=gross.format(4)) == TOTALS


def test_whole_amounts_with_a_currency_are_read():
    assert _code(net="Total HT   1 000 €", vat="TVA 20 %   200 €", gross="Total TTC   4 200 €") == TOTALS
    assert _code(items=["Conseil   3   200 €   600 €", "Support   2   200 €   400 €"], **BIG) == LINES


def test_numbers_above_the_table_do_not_matter():
    assert _code("Date   Référence   Désignation   Qté   Prix   Montant", **BIG) == LINES
    assert check_rows(["Commande n° 1042", *HEAD, *ITEMS, *BIG.values()]).code == LINES


@pytest.mark.parametrize("rows", [
    [*ITEMS, NET, "TVA   200,00", GROSS, "30 % à la commande   360,00 €"],
    ["30 % à la commande   360,00 €", *ITEMS, NET, "TVA   200,00", GROSS],
    ["Acompte 30 % sur devis   1   1 000,00   1 000,00", NET, "TVA   200,00", GROSS],
    ["Travaux   1   1 000,00   100 %   1 000,00", NET, "TVA   200,00", GROSS],
    [*ITEMS, NET, "TVA   200,00", GROSS, "TVA acquittée sur les débits - Escompte : 0 %"],
    [*ITEMS, NET, "TVA   200,00", GROSS, "Solde de 70 % TVA incluse   840,00 €"],
    [*(f"{item}   0 %" for item in ITEMS), NET, "TVA   200,00", GROSS],
])
def test_percentage_that_is_no_vat_rate(rows):
    assert check_rows([*HEAD, *rows]) is None


def test_vat_added_to_an_exempt_invoice():
    assert _code(vat="TVA 0 %   200,00") == RATE


def test_rate_printed_on_the_lines_only():
    rows = [f"{item}   20 %" for item in ITEMS] + [NET, "TVA   400,00", "Total TTC   1 400,00"]
    assert check_rows([f"{HEAD[-1]}   TVA", *rows]).code == RATE
    assert check_rows([f"{HEAD[-1]}   Remise", *rows]) is None


@pytest.mark.parametrize("percent", ["0 %", "5 %", "100 %"])
def test_vat_column_of_the_summary_says_nothing_of_the_lines(percent):
    rows = [f"{item}   {percent}" for item in ITEMS] + [NET, "TVA   200,00", GROSS]
    summary = ["Taux TVA   Base HT   Montant TVA", "20,00   1 000,00   200,00"]
    assert check_rows([*HEAD, *rows, *summary]) is None


@pytest.mark.parametrize("percent", ["0 %", "100 %"])
def test_percentage_too_low_or_too_high_for_vat(percent):
    rows = [f"{item}   20,00   {percent}" for item in ITEMS] + [NET, "TVA   200,00", GROSS]
    assert check_rows([f"{HEAD[-1]}   TVA   Remise", *rows]) is None
    rows = [f"{item}   {percent}" for item in ITEMS] + [NET, "TVA   200,00", GROSS]
    assert check_rows([f"{HEAD[-1]}   TVA   Remise", *rows]) is None


def test_second_rate_in_a_summary_under_the_totals():
    items = ["Conseil   3   200,00   600,00", "Livres   2   200,00   400,00"]
    rows = [*HEAD, *items, NET, "TVA   142,00", "Total TTC   1 142,00", "TVA 20 %   600,00   120,00"]
    assert check_rows([*rows, "5,5 %   400,00   22,00"]) is None


@pytest.mark.parametrize("book", ["Livre   1   €1,000   €1,000   5.5 %", "Livre   1   1000   1000   5.5 %", "Livre   1000   5.5 %"])
def test_rate_of_a_line_we_cannot_read_counts(book):
    """Two rates: 1 000 at 20 % and 1 000 at 5.5 %. Then VAT on the first line only."""
    items = ["Conseil   5   200,00   1 000,00   20 %"]
    sums = {"net": "Total HT   2 000,00", "vat": "TVA   255,00", "gross": "Total TTC   2 255,00"}
    assert _code(items=[*items, book], **sums) is None
    sums = {"net": "Total HT   2 000,00", "vat": "TVA 20 %   200,00", "gross": "Total TTC   2 200,00"}
    assert _code(items=[*items, book.removesuffix("   5.5 %")], **sums) is None


def _sums(*rows):
    flag = check_rows(["Désignation   Qté   P.U.   Montant", *rows])
    return flag and flag.code


# Honest invoices whose lines are not the net: (rows, the rows of a forger, what is found then).
@pytest.mark.parametrize("honest, forged, code", [
    # A shop: lines with VAT, then what is added under the net
    (["Lampe   2   30,00   60,00", "Total HT   54,92", "TVA 20 %   10,98", "Frais de port   5,90", "Total TTC   65,90"],
     {1: "Total HT   94,92"}, TOTALS),
    (["Lampe   2   30,00   60,00", "Total HT   46,58", "TVA 20 %   9,32", "Frais de port   5,90", "Bon d'achat   -10,00", "Total TTC   55,90"],
     {0: "Lampe   2   50,00   100,00"}, LINES),
    (["Livre   1   10,55   10,55", "Lampe   2   30,00   60,00", "Total HT   64,92", "TVA 5,5 %   0,55", "TVA 20 %   10,98", "Frais de port   5,90",
      "Total TTC   76,45"], {1: "Lampe   3   30,00   90,00"}, LINES),
    # Added to the total, never to the net
    (["Nuitée   2   110,00   220,00", "Taxe de séjour   2   1,65   3,30", "Total HT   200,00", "TVA 10 %   20,00", "Total TTC   223,30"],
     {4: "Total TTC   323,30"}, TOTALS),
    (["Vidange   2   50,00   100,00", "Timbre fiscal   1   25,00   25,00", "Total HT   100,00", "TVA 20 %   20,00", "Total TTC   145,00"],
     {0: "Vidange   2   80,00   160,00"}, LINES),
    (["Honoraires   2   250,00   500,00", "Débours   75,00", "Total HT   500,00", "TVA 20 %   100,00", "Total TTC   675,00"], {}, None),
    (["Honoraires   2   250,00   500,00", "Sommes avancées pour vous", "Greffe   1   75,00   75,00", "Total HT   500,00", "TVA 20 %   100,00",
      "Total débours   75,00", "Total TTC   675,00"], {0: "Honoraires   3   250,00   750,00"}, LINES),
    # Printed, not added
    (["Peinture   2   250,00   500,00", "Nettoyage (facultatif)   1   80,00   80,00", "Total HT   500,00", "TVA 20 %   100,00", "Total TTC   600,00"],
     {4: "Total TTC   900,00"}, TOTALS),
    (["Révision   1   90,00   90,00", "Lavage offert   1   15,00   15,00", "Total HT   90,00", "TVA 20 %   18,00", "Total TTC   108,00"],
     {4: "Total TTC   208,00"}, TOTALS),
    (["Peinture   2   250,00   500,00", "PSE 1 vernis   1   80,00   80,00", "Total HT   500,00", "TVA 20 %   100,00", "Total TTC   600,00"], {}, None),
    (["Peinture   2   250,00   500,00", "Vernis, en supplément   1   80,00   80,00", "Total HT   500,00", "TVA 20 %   100,00", "Total TTC   600,00"],
     {}, None),
    # A work and its parts, another without; two days, then their sum
    (["Cloison   10   60,00   600,00", "Fourniture   10   25,00   250,00", "Pose   10   35,00   350,00", "Porte   1   200,00   200,00",
      "Total HT   800,00", "TVA 10 %   80,00", "Total TTC   880,00"], {3: "Porte   1   500,00   500,00"}, LINES),
    (["3 novembre   1   400,00   400,00", "4 novembre   1   400,00   400,00", "Prestation   2   400,00   800,00", "Trajet   1   50,00   50,00",
      "Total HT   850,00", "TVA 20 %   170,00", "Total TTC   1 020,00"], {2: "Prestation   3   400,00   1 200,00"}, LINES),
    (["Cloison   10   60,00   600,00", "Fourniture et pose   10   60,00   600,00", "Total HT   600,00", "TVA 10 %   60,00", "Total TTC   660,00"],
     {0: "Cloison   10   90,00   900,00"}, LINES),
    # The whole order, and the part billed now
    (["Situation de travaux", "Charpente   2   500,00   1 000,00", "Total HT   300,00", "TVA 20 %   60,00", "Total TTC   360,00"],
     {4: "Total TTC   960,00"}, TOTALS),
    (["Désignation   Qté   P.U.   Montant   Avancement", "Charpente   2   500,00   1 000,00   30 %", "Total HT   300,00", "TVA 20 %   60,00",
      "Total TTC   360,00"], {4: "Total TTC   960,00"}, TOTALS),
    (["Facture d'acompte", "Cuisine   1   5 000,00   5 000,00", "Total HT   1 500,00", "TVA 20 %   300,00", "Total TTC   1 800,00"],
     {4: "Total TTC   2 900,00"}, TOTALS),
    # A till: the VAT is in the first total
    (["Pain   2   6,00   12,00", "Sous-total   12,00", "TVA 20 %   2,00", "Total TTC   12,00"], {3: "Total TTC   42,00"}, TOTALS),
    (["Pain   2   6,00   12,00", "Sous-total   12,00", "TVA 20 %   2,00", "Total TTC   12,00"], {2: "TVA 20 %   5,00"}, TOTALS),
    # The hours of the table
    (["Cours   2   50,00   100,00", "Total   2,00", "Total HT   100,00", "TVA 20 %   20,00", "Net à payer   120,00"], {}, None),
    (["Total HT   1 000,00", "TVA 20 %   200,00", "Total   1 200,00"], {2: "Total   200,00"}, TOTALS),
    (["Total   1 200,00", "Total HT   1 000,00", "TVA 20 %   200,00"], {0: "Total   700,00"}, TOTALS),
    # Rounded line by line, the lines under the totals
    (["Total HT   70,21", "TVA 20 %   14,07", "Total TTC   84,28", *(f"Acte {letter}   1   10,03   10,03" for letter in "abcdefg")],
     {1: "TVA 20 %   24,07", 2: "Total TTC   94,28"}, RATE),
    # Rounded: to the euro, to 5 centimes, line by line
    (["Total HT   13 039 €", "TVA 20 %   2 608 €", "Total TTC   15 647 €"], {2: "Total TTC   18 647 €"}, TOTALS),
    (["Total HT   1 012 €", "TVA 5,5 %   56 €", "Total TTC   1 067 €"], {1: "TVA 5,5 %   76 €"}, TOTALS),
    (["Total HT   1'695.40 CHF", "TVA 8,1 %   137.35 CHF", "Total TTC   1'832.75 CHF"],
     {1: "TVA 8,1 %   237.35 CHF", 2: "Total TTC   1'932.75 CHF"}, RATE),
    ([f"Acte {letter}   10,03" for letter in "abcdefg"] + ["Total HT   70,21", "TVA 20 %   14,07", "Total TTC   84,28"],
     {8: "TVA 20 %   24,07", 9: "Total TTC   94,28"}, RATE),
])
def test_honest_layouts_and_their_forgery(honest, forged, code):
    assert _sums(*honest) is None
    assert _sums(*(forged.get(i, row) for i, row in enumerate(honest))) == code


@pytest.mark.parametrize("row", ["Déplacement offert   1   0,00   0,00"])
def test_a_free_line_does_not_hide_a_forgery(row):
    assert _code(items=[*ITEMS, row]) is None
    assert _code(items=[*ITEMS, row], **BIG) == LINES


@pytest.mark.parametrize("row", [
    "Pénalité de retard : 2 000,00 € par an", "Indemnité forfaitaire : 2 000,00 €", "Acompte déduit, voir facture d'acompte FA-12"])
def test_a_notice_under_the_totals_does_not_hide_a_forgery(row):
    assert _code(after=[row]) is None
    assert _code(after=[row], **BIG) == LINES


def test_two_equal_lines_are_two_lines():
    assert _printed_twice([400.0, 400.0], 0.02) == 0


def test_a_tax_we_cannot_name_does_not_explain_the_net():
    """Lines + tax + shipping make the total, whatever the subtotal says."""
    rows = ["Lamp   2   $300.00   $600.00", "Subtotal   $600.00", "Sales tax   $48.00", "Shipping   $12.00", "Total   $660.00"]
    assert _sums(*rows) is None
    assert _sums(rows[0], "Subtotal   $900.00", *rows[2:]) == LINES


def test_two_vat_rates_do_not_hide_a_net_changed_alone():
    """A VAT summary table gives the lines a way to the total: the net must have one too."""
    rows = ["Livre   1   10,00   10,00", "Lampe   2   30,00   60,00", "Total HT   70,00", "TVA 5,5 %   0,55",
            "TVA 20 %   12,00", "Total TTC   82,55", "Taux   Base HT   Montant TVA", "5,5 %   10,00   0,55",
            "20 %   60,00   12,00"]
    assert _sums(*rows) is None
    assert _sums(*rows[:2], "Total HT   90,00", *rows[3:]) == LINES


@pytest.mark.parametrize("net, vat, gross", [
    ("Total HT CHF   1 000,00", "TVA 8,1 %   81,00", "Total TTC CHF   {} 081,00"),
    ("Total HT (CHF)   1 000,00", "TVA 8,1 % (CHF)   81,00", "Total TTC (CHF)   {} 081,00"),
    ("Total HT   CHF   1'000.00", "TVA 8,1 %   CHF   81.00", "Total TTC   CHF   {}'081.00"),          # in its own column
    ("Subtotal   1,000.00", "TOTAL VAT 8.1%   81.00", "TOTAL GBP   {},081.00"),
    ("Subtotal USD   1,000.00", "VAT 8.1% USD   81.00", "Total USD   {},081.00"),
    ("Total HT EUR   1 000,00", "TVA 8,1 % EUR   81,00", "Total TTC EUR   {} 081,00"),
])
@pytest.mark.parametrize("others", [
    (),
    ("Total EUR   1 120,00", "Total USD   1 310,00"),                 # the same total, in the money of the customer
    ("SARL au capital de 10 000 €", "Indemnité forfaitaire pour frais de recouvrement : 40 €"),
])
def test_currency_in_the_label(net, vat, gross, others):
    others = [row for row in others if not row.startswith("Total EUR") or "EUR" not in net]
    others = [row for row in others if not row.startswith("Total USD") or "USD" not in net]
    assert _sums(net, vat, gross.format(1), *others) is None
    assert _sums(net, vat, gross.format(9), *others) == TOTALS


@pytest.mark.parametrize("rows", [
    # An invoice in dollars has to give its VAT in pounds: 1 000 + 158 is no sum
    ["Subtotal USD   1,000.00", "VAT 20% GBP   158.00", "Total USD   1,200.00"],
    ["Subtotal   $1,000.00", "VAT 20%   £158.00", "Total   $1,200.00"],
    ["All amounts in USD unless stated", "Subtotal   1,000.00", "VAT 20% (GBP)   158.00", "Total   1,200.00"],
    ["Subtotal   1,000.00", "VAT 20% (GBP)   158.00", "Total USD   1,200.00"],
    ["Total HT CHF   1'000.00", "TVA 8,1 % CHF   81.00", "Total EUR   1 120.00"],
])
def test_two_currencies_are_never_added(rows):
    assert _sums(*rows) is None


@pytest.mark.parametrize("currency", ["€", "EUR", "CHF"])
@pytest.mark.parametrize("recap", ["200,00", "1 000,00"])          # the VAT, or the net, added up again
def test_a_recap_total_does_not_set_the_total_aside(recap, currency):
    assert _sums("Total HT   1 000,00", "TVA 20 %   200,00", f"Total   {recap}",
                 f"Total TTC   1 200,00 {currency}") is None


@pytest.mark.parametrize("rows", [
    ["Total HT   1 000,00", "TVA 8,1 %   81,00", "Total TTC   1 981,00", "Total CHF   1 100,00"],
    ["Subtotal   1,000.00", "VAT 20%   200.00", "Total   9,200.00", "Total USD   1,310.00"],
    ["Total USD/EUR   1,200.00", "Subtotal   1,000.00", "VAT EUR   200.00", "Total EUR   4,200.00"],
    ["Total   2,00", "Total HT   100,00", "TVA 20 %   20,00", "Total TTC CHF   920,00"],              # 2 hours
    ["Total TTC CHF   9 081,00", "Total HT   1 000,00", "TVA 8,1 %   81,00"],
    ["Subtotal USD   1,000.00", "VAT 20%   200.00", "Total   9,200.00", "Total EUR   1 120,00"],
    ["Total HT EUR   1 000,00", "TVA 20 %   200,00 €", "Total TTC   9 200,00 €", "Total USD   1 310,00"],      # EUR is €
])
def test_a_second_total_does_not_hide_a_forged_one(rows):
    assert _sums(*rows) == TOTALS


def test_support_is_not_shipping():
    """Whole words only: "support" holds "port"."""
    assert _code("Support technique inclus   0,00", gross="Total TTC :   4 200,00 EUR") == TOTALS
    assert _code("Port   10,00", gross="Total TTC :   1 210,00 EUR") is None


@pytest.mark.parametrize("net, vat, gross", [
    ("Total HTVA   1 000,00 €", "TVA 21 %   210,00 €", "Total TVAC   {} 210,00 €"),                             # Belgium
    ("Total HT   Fr. 1'000.00", "TVA 8,1 %   Fr. 81.00", "Total TTC   Fr. {}'081.00"),                        # Switzerland
    ("Nettobetrag   300,00 €", "MwSt. 19 %   57,00 €", "Gesamtbetrag   {}57,00 €"),                      # Germany
    ("Summe netto: 300,00 €", "USt. gesamt: 57,00 €", "Summe inkl. USt: {}57,00 €"),
    ("Rechnungssumme   ohne   USt.   300,00", "Steuerbetrag in EUR   57,00", "Bruttosumme   {}57,00"),
    ("Nettobetrag   300,00 €", "zzgl. MwSt. 19 %   57,00 €", "Gesamtbetrag   {}57,00 €"),
    ("Nettobetrag   300,00 €", "zuzüglich 19 % Umsatzsteuer   57,00 €", "Gesamtbetrag   {}57,00 €"),
    ("Nettobetrag   300,00 €", "zzgl.   19 %   USt.   57,00 €", "Gesamtbetrag   {}57,00 €"),
    ("Base imponible   1.000,00 €", "IVA 21 %   210,00 €", "Total factura   {}.210,00 €"),                    # Spain
    ("Base imponible   1.000,00 €", "Cuota IVA 21 %   210,00 €", "Importe total   {}.210,00 €"),
    ("Imponibile   € 1.000,00", "IVA 22 %   € 220,00", "Totale fattura   € {}.220,00"),                      # Italy
    ("Imponibile   € 1.000,00", "Imposta 22 %   € 220,00", "Totale   € {}.220,00"),
    ("Subtotaal   1.000,00 €", "BTW 21 %   210,00 €", "Totaal incl. btw   {}.210,00 €"),                      # the Netherlands
    ("TOTAL   HT   (Euros)   1 000,00", "TVA 20 %   200,00", "TOTAL   TTC   (Euros)   {} 200,00"),            # one word per column
])
def test_labels_of_other_countries(net, vat, gross):
    honest, forged = (3, 6) if "57,00" in vat else (1, 9)
    assert _sums(net, vat, gross.format(honest)) is None
    assert _sums(net, vat, gross.format(forged)) == TOTALS


@pytest.mark.parametrize("rows", [
    ["Nettobetrag   300,00", "Versandkosten   4,50", "MwSt. 19 %   57,00", "Gesamtbetrag   361,50"],
    ["Nettobetrag   300,00", "MwSt. 19 %   57,00", "Gesamtbetrag   357,00", "abzgl. 2 % Skonto   7,14", "Zahlbetrag   349,86"],
    ["Gesamtbetrag der Rabatte   0,00", "Gesamtbetrag netto   300,00", "MwSt. 19 %   57,00", "Gesamtbetrag   357,00"],
    ["Base imponible   4.000,00", "IVA 21 %   840,00", "IRPF -15 %   -600,00", "Total factura   4.240,00"],
    # Two charges of the same amount, and one above the net
    ["Nettobetrag   300,00", "MwSt. 19 %   57,00", "Versand   5,00", "Nachnahme   5,00", "Gesamtbetrag   367,00"],
    ["Versandkosten   4,50", "Nettobetrag   300,00", "MwSt. 19 %   57,00", "Gesamtbetrag   361,50"],
    ["Total netto   300.00", "MWST 8.1 %   24.30", "Verpackung   9.--", "Total inkl. MWST   333.30"],
    ["Total netto   Fr. 300.00", "MWST 8.1 %   Fr. 24.30", "Total   Fr. 324.35"],                       # rounded up to 5 centimes
    # The sum of a section, on a page whose total has a name we do not know
    ["Summe   200,00", "Nettobetrag   300,00", "MwSt. 19 %   57,00", "Gesamtforderung   357,00"],
    ["Totale   800,00", "Imponibile   1.000,00", "IVA 22 %   220,00", "Totale documento   1.220,00"],
    ["Totaal   3.160,00", "Subtotaal   2.960,00", "BTW 21 %   621,60", "Eindbedrag   3.581,60"],
    ["Nettobetrag   300,00", "MwSt. 7 %   7,00", "MwSt. 19 %   38,00", "Summe   45,00", "Endpreis   345,00"],
    ["Nettobetrag   4.070,00", "MwSt. 19 %   773,30", "Rechnungsendsumme   4.843,30", "Bisher berechnet", "Summe   12.210,00"],
    ["Netto 19 %   110,00", "MwSt. 19 %   20,90", "Netto 7 %   110,00", "MwSt. 7 %   7,70", "Gesamtbetrag   248,60"],
    ["Imponibile   1.480,00", "IVA 22 %   325,60", "Imposta di bollo   2,00", "Totale   1.807,60"],
    ["Total HT   1 000,00", "TVA 20 %   200,00", "Solde   TTC   (EUR)   700,00"],
])
def test_honest_invoices_of_other_countries(rows):
    assert _sums(*rows) is None


def test_too_many_amounts_to_know_what_explains_the_gap():
    lines = [f"Artikel {name}   {amount},00" for name, amount in zip("ABCDEFG", range(20, 90, 10))]
    assert _sums(*lines, "Versandkosten   4,50", "Nettobetrag   350,00", "MwSt. 19 %   66,50", "Gesamtbetrag   421,00") is None


def test_other_amounts_do_not_hide_a_total_changed_abroad():
    lines = [f"Artikel {name}   {amount},00" for name, amount in zip("ABCDEFGHI", range(20, 110, 10))]
    rows = [*lines, "Nettobetrag   547,00", "MwSt. 19 %   103,93"]
    assert _sums(*rows, "Gesamtbetrag   650,93") is None
    assert _sums(*rows, "Gesamtbetrag   950,93") == TOTALS


def test_a_total_changed_into_the_net_is_not_explained_by_the_vat():
    assert _sums("Nettobetrag   300,00", "MwSt. 19 %   57,00", "Bruttobetrag   300,00") == TOTALS


@pytest.mark.parametrize("label", ["Summe zzgl. MwSt.", "Summe   zzgl. MwSt.", "Summe   zzgl.   MwSt.", "zzgl. Versand"])
def test_plus_vat_after_another_word_is_not_the_vat(label):
    """The sum before VAT, read as the VAT, would break the totals of an honest invoice."""
    assert read_row(f"{label}   300,00 €").kind == "other"
    assert _sums("Nettobetrag   300,00 €", f"{label}   300,00 €", "MwSt. 19 %   57,00 €", "Gesamtbetrag   357,00 €") is None


@pytest.mark.parametrize("kind, labels", {
    "net": "nettosumme, gesamtnetto, betrag netto, zwischensumme, betrag exkl. mwst, importe imponible, importo imponibile",
    "total": "gesamtsumme, endbetrag, endsumme, rechnungsbetrag, rechnungsendbetrag",
    "gross": "bruttobetrag, gesamtbrutto",
    "vat": "bedrag btw",
    "due": "zu zahlender betrag, zahlbetrag, importe total a pagar, totale da pagare, te betalen",
}.items())
def test_words_of_other_countries(kind, labels):
    assert {label: _label_kind(label) for label in labels.split(", ")} == dict.fromkeys(labels.split(", "), kind)


@pytest.mark.parametrize("net, gross", [("Nettobetrag", "Gesamtbetrag"), ("Netto", "Brutto")])
def test_the_lines_of_other_countries_are_not_added(net, gross):
    """An option, a part of the line above, a set: we do not know these words."""
    for line in ("Eventualposition Tapete   1   80,00   80,00", "davon Anfahrt   1   20,00   20,00"):
        assert _sums("Regal   2   150,00   300,00", line, f"{net}   300,00", "MwSt. 19 %   57,00", f"{gross}   357,00") is None


@pytest.mark.parametrize("rows, code", [
    (["Voir www.exemple.fr.   Total HT   1 000,00", "TVA 20 %   200,00 €", "Total TTC   9 200,00 €"], TOTALS),    # not francs
    (["Chaise   2   100,00   200,00", "Table   1   300,00   300,00", "Total HT   900,00", "TVA totale   180,00",
      "Total TTC   1 080,00"], LINES),
])
def test_french_invoices_read_as_before(rows, code):
    assert _sums(*rows) == code


def _pdf(tmp_path, gross=GROSS, scan=False):
    doc = fitz.open()
    page = doc.new_page()
    if scan:
        pixmap = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 60, 80))
        pixmap.clear_with(255)
        page.insert_image(page.rect, pixmap=pixmap)
    for i, row in enumerate([*HEAD, *ITEMS, NET, VAT, gross, *FOOT]):
        for x, cell in zip((45, 300, 360, 460), row.split("   ")):
            page.insert_text((x, 80 + 22 * i), cell, fontsize=9)
    path = tmp_path / "invoice.pdf"
    doc.save(path)
    return str(path)


def test_edited_total_leaves_genuine(tmp_path):
    path = _pdf(tmp_path, "Total TTC :   4 200,00 EUR")
    flag, = analyze_arithmetic(extract_pdf_data(path)).flags
    assert (flag.code, flag.severity) == (TOTALS, "critical")
    assert "4\u202f200,00" in SENTENCE_TEMPLATES_FR[TOTALS](flag) and "4,200.00" in SENTENCE_TEMPLATES[TOTALS](flag)
    assert TrustyFileAnalyzer().analyze(path).band == "REVIEW"


def test_honest_invoice_and_scan_are_silent(tmp_path):
    assert analyze_arithmetic(extract_pdf_data(_pdf(tmp_path))).flags == []
    scan = _pdf(tmp_path, "Total TTC :   1 208,00 EUR", scan=True)              # a 0 misread by an OCR
    assert analyze_arithmetic(extract_pdf_data(scan)).flags == []


def test_sentence_of_the_rate_and_lines():
    rate = check_rows(["Total HT 1 000,00", "TVA 5,5 % 200,00", "Total TTC 1 200,00"])
    assert "5,5 % de 1\u202f000,00 donne 55,00" in SENTENCE_TEMPLATES_FR[RATE](rate)
    lines = check_rows([*ITEMS, *BIG.values()])
    assert "1\u202f000,00" in SENTENCE_TEMPLATES_FR[LINES](lines)
