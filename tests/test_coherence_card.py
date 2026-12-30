"""Coherence module: the arithmetic of a card statement. Names, dates and amounts are made up."""
import time

import fitz
import pytest

from src.modules.coherence.card_statement import check_card_statement, check_written_sum
from src.modules.coherence.sheet import Sheet, read_sheet

SUMMARY = ("900,00", "900,00", "350,00", "350,00")
ROWS = [("12 mars", "Paiement recu", "900,00"), ("", "", "CR"), ("13 mars", "Train", "250,00"), ("15 mars", "Restaurant", "100,00"),
        ("Total des depenses pour C. Martin", "", "350,00")]


def _statement(rows=ROWS, summary=SUMMARY, column=560):
    """The page of a card statement: the line of balances, then the operations, their amounts aligned on the right."""
    page = fitz.open().new_page()

    def write(right, y, text):
        page.insert_text((right - fitz.get_text_length(text, fontsize=9), y), text, fontsize=9)

    for right, title in zip((140, 230, 320, 410), ("Solde precedent", "Nouveau credit", "Nouveau debit", "Nouveau solde")):
        write(right, 80, title)
    for right, text in zip((140, 150, 230, 240, 320, 330, 410), "0-1+2=3"):
        write(right, 95, summary[int(text)] if text.isdigit() else text)
    for i, (first, label, amount, *place) in enumerate(rows):
        page.insert_text((60, 130 + 14 * i), first, fontsize=9)
        page.insert_text((260, 130 + 14 * i), label, fontsize=9)
        write(place[0] if place else column, 130 + 14 * i, amount)
    return read_sheet(page.parent)


def _with(changes: dict[int, str]) -> list[tuple]:
    return [(*row[:2], changes.get(i, row[2]), *row[3:]) for i, row in enumerate(ROWS)]


CHANGED = _with({3: "1 100,00"})


@pytest.mark.parametrize("rows, summary, found", [
    (CHANGED, SUMMARY, "350,00"),                                                        # an operation
    ([*ROWS[:4], ("17 mars", "Musee", "80,00"), ROWS[4]], SUMMARY, "350,00"),            # a row added
    (_with({4: "1 350,00"}), SUMMARY, "1 350,00"),                                       # the total
    ([*ROWS[:3], (*CHANGED[3], 572), ROWS[4]], SUMMARY, "350,00"),                       # typed in place: it sticks out
    (ROWS, ("900,00", "900,00", "1 350,00", "1 350,00"), "1 350,00"),                    # the line of balances
    ([*ROWS[:3], ("Total page 1", "", "250,00"), CHANGED[3], ROWS[4]], SUMMARY, "350,00"),           # on the second page
    ([("12 mars", "Paiement recu", "-900,00"), *CHANGED[2:]], SUMMARY, "350,00"),        # the payment marked in its cell
    ([("12 mars", "Paiement recu", "900,00 CR", 570), *CHANGED[2:]], SUMMARY, "350,00"),
], ids=["operation", "row added", "total", "in place", "summary", "second page", "minus", "mark in the cell"])
def test_a_value_that_contradicts_the_two_others(rows, summary, found):
    flag = check_card_statement(_statement(rows, summary))
    assert flag.details == {"kind": "list_total", "found": found, "page": 0}


REFUND = [*ROWS[:4], ("16 mars", "Remboursement", "35,00"), ("", "", "CR")]
REFUNDED = ("900,00", "935,00", "350,00", "315,00")


@pytest.mark.parametrize("rows, summary", [
    (ROWS, SUMMARY),
    ([*REFUND, ("Total des depenses", "", "315,00")], REFUNDED),                         # taken off the total
    ([*REFUND, ("Total des depenses", "", "350,00")], REFUNDED),                         # or not
    ([*REFUND[4:], *ROWS[:4], ("Total des depenses", "", "315,00")], REFUNDED),          # before the payment
    ([*ROWS[:4], ("16 mars", "Remboursement", "35,00 CR", 570), ("Total", "", "315,00")], REFUNDED),
    ([*ROWS[:4], ("16 mars", "Remboursement", "35,00-", 563), ("Total", "", "315,00")], REFUNDED),
    ([*ROWS[:3], ("Total carte A", "", "250,00"), ROWS[3], ("Total carte B", "", "100,00"), ("Total", "", "350,00")], SUMMARY),
    ([*ROWS[:3], ("Total page 1", "", "250,00"), ROWS[3], ("Total", "", "350,00")], SUMMARY),        # it goes on
    ([*ROWS, ("16 mars", "Retrait", "50,00"), ("Total especes", "", "50,00")], SUMMARY),        # counted elsewhere
    ([*ROWS, ("Total des frais", "", "12,00", 500)], SUMMARY),                           # another table, below
    ([*ROWS, ("Total des frais de 2026", "", "48,00")], SUMMARY),                        # a recap, in the same column
], ids=["right", "refund taken off", "refund left in", "refund first", "mark in the cell", "minus", "two cards", "two pages", "withdrawals", "other table", "recap"])
def test_a_statement_that_adds_up(rows, summary):
    assert check_card_statement(_statement(rows, summary)) is None


FEES = [("18 mars", "Frais", "12,00"), ("19 mars", "Interets", "3,00")]


@pytest.mark.parametrize("debits", ["350,00", "362,00", "365,00"], ids=["not counted", "one counted", "all counted"])
def test_a_fee_after_the_total_with_no_total_of_its_own(debits):
    assert check_card_statement(_statement([*ROWS, *FEES], ("900,00", "900,00", debits, debits))) is None


@pytest.mark.parametrize("rows, debits, found", [
    ([*ROWS, *FEES], "1 365,00", "1 365,00"),                                            # the line of balances
    ([*ROWS[:4], ("Total", "", "1 350,00"), *FEES], "365,00", "1 350,00"),               # the total
], ids=["summary", "total"])
def test_a_changed_value_is_still_seen_with_a_fee_after_the_total(rows, debits, found):
    flag = check_card_statement(_statement(rows, ("900,00", "900,00", debits, debits)))
    assert flag.details == {"kind": "list_total", "found": found, "page": 0}


@pytest.mark.parametrize("rows, summary", [
    ([*CHANGED[:4], ("Dont frais", "", "3,00"), ROWS[4]], SUMMARY),                      # an amount without a date
    ([*ROWS[:2], ("13 mars", "Solde precedent", "900,00"), *ROWS[2:]], SUMMARY),         # a balance among the operations
    ([ROWS[0], *ROWS[2:]], SUMMARY),                                                     # the payment is not marked
    ([*ROWS[:4], ("16 mars", "Remboursement", "-35,00"), ("Total", "", "315,00")], ("900,00", "900,00", "315,00", "315,00")),
    ([ROWS[0], *CHANGED[2:4], *[("16 mars", "Remboursement", "-1,00")] * 9, ROWS[4]], ("900,00", "9,00", "350,00", "1 241,00")),
    (_with({3: "1 100,00", 4: "500,00"}), SUMMARY),                                      # nothing agrees
    (CHANGED[:4], SUMMARY),                                                              # no total
], ids=["no date", "balance", "payment", "refund not counted", "many refunds", "all differ", "no total"])
def test_a_statement_that_cannot_be_read_for_sure(rows, summary):
    assert check_card_statement(_statement(rows, summary)) is None


def test_a_written_sum():
    assert check_written_sum(_statement()) is None
    flag = check_written_sum(_statement(summary=("900,00", "900,00", "350,00", "1 350,00")))
    assert flag.details == {"kind": "product", "found": "1 350,00", "page": 0}


def test_a_written_sum_with_a_credit_mark_under_it():
    assert check_written_sum(Sheet(("900,00 - 1 200,00 + 100,00 = 200,00\ncr",))) is None


@pytest.mark.parametrize("text", [
    "12,50 x 2 + 3,00 = 28,00", "12,50 x 2 + 3,00 + 1,00 = 29,00", "(100,00 + 20,00) - 10,00 + 5,00 = 115,00", "20,00 % x 1 000,00 + 50,00 = 250,00",
    "1,125 + 2,00 + 3,00 = 6,13", "100 + 2,00 + 3,00 = 105,00", "10,00 + 5,00 = 30,00 / 2,00", "300,00 - 500,00 = 200,00 CR",
    "Lot 4 260,00 + 100,00 = 360,00", "10,00 + 20,00 +\n30,00 + 40,00 = 100,00",
    "1,00 + 1,00 + 1,00 + 1,00 + 1,00 + 1,00 + 1,00 = 7,00",
])
def test_a_part_of_a_calculation_is_not_judged(text):
    assert check_written_sum(Sheet((text.lower(),))) is None


@pytest.mark.parametrize("text", ["1 234,00 - " * 17 + "=", "1,11+" * 39 + "=", "1 111 111 111 " * 14 + "=", "1,11 = " * 28, "1,11 - " * 5000 + "="],
                         ids=["minus", "plus", "digits", "equal", "long"])
def test_hostile_rows_are_read_fast(text):
    hostile = Sheet(tuple("\n".join([text] * 200) for _ in range(20)))
    start = time.perf_counter()
    assert check_written_sum(hostile) is check_card_statement(hostile) is None
    assert time.perf_counter() - start < 5
