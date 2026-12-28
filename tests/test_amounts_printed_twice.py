"""The same amount printed twice must agree (issue #146): in words and in
figures, as net pay and as bank transfer, as operations, totals and balances."""

import fitz
import pytest

from src.extractors.pdf_extractor import PDFData, PDFMetadata
from src.modules.amount_words import check_amount_in_words, french_number
from src.modules.arithmetic import analyze_arithmetic
from src.modules.bank_statement import check_bank_statement
from src.modules.content import analyze_content
from src.modules.page_rows import normalize
from src.modules.payslip import analyze_payslip
from src.modules.payslip.checks import check_transfer
from src.scoring import create_analysis_result
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR


# --- in words and in figures ---------------------------------------------------

@pytest.mark.parametrize("words, value", [
    ("zero", 0), ("seize", 16), ("dix-sept", 17), ("vingt et un", 21), ("soixante et onze", 71),
    ("soixante-dix-neuf", 79), ("quatre-vingts", 80), ("quatre-vingt-dix-neuf", 99), ("septante-deux", 72),
    ("cent", 100), ("deux cents", 200), ("douze cents", 1200), ("mille", 1000),
    ("sept cent trente-cinq", 735), ("trois mille quatre cent vingt", 3420), ("quatre-vingt mille", 80_000),
    ("deux millions trois cent mille un", 2_300_001),
])
def test_french_numbers(words, value):
    assert french_number(words) == value


@pytest.mark.parametrize("words", [
    "cent vingt cent", "deux trois", "trente vingt", "vingt cent", "mille mille", "mille millions", "et", "vingt et"])
def test_words_that_are_not_a_number(words):
    assert french_number(words) is None


@pytest.mark.parametrize("text, figures", [
    ("la somme de sept cent trente-cinq euros (755,00 EUR)", 755.0),
    ("la somme de sept\ncent trente-cinq euros (1 735,00 €)", 1735.0),
    ("la somme de mille deux cents euros (1'950.00 EUR)", 1950.0),
    ("Arrêtée la présente facture à la somme de mille deux cents euros. Total TTC 1’950.00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros. Total TTC 220,00", None),
    # The next line is not the rest of the sum, whatever it starts with.
    ("Arrêtée la présente facture à la somme de cent vingt euros\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\net payable sous 30 jours\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nUn escompte est possible\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nConditions de paiement\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nAvec nos sentiments distingués\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nPayable dans nos centres\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nCantine scolaire\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nMontant ventilé\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nMontants arrondis au centime\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nCT du véhicule\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\n150,00\nCT du véhicule", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros\nMontant en centimes\n150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros TTC 150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros TTC : 1 500,00 EUR", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros TTC 150 €", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros TTC et payable à réception. 150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros TTC, 30 jours. 150,00", None),
    ("Arrêtée la présente facture à la somme de cent vingt euros HT et payable à réception. 150,00", None),
])
def test_words_that_disagree(text, figures):
    flag, = check_amount_in_words(text)
    assert (flag.code, flag.severity) == ("CONTENT_AMOUNT_WORDS_MISMATCH", "critical")
    assert flag.details["figures"] == figures


@pytest.mark.parametrize("text", [
    "la somme de sept cent trente-cinq euros (735,00 EUR)",
    "entre quatre-vingt-dix Euros (90€) et trois mille Euros (3 000€)",
    "douze euros et cinquante centimes (12,50 €)",
    "mille euros (1 500 € charges comprises)",          # the brackets say something else
    "cent vingt cent euros (735,00 EUR)",               # misread words
    "cinq (6) cartes",
    "Arrêtée la présente facture à cent vingt euros. Total TTC : 120,00",
    "Une remise de cent euros. Total TTC : 120,00",     # an ordinary sentence, no figures next to it
    "Arrêtée la présente facture à cent vingt euros\nQté 1\n120,00",        # two lines, not 1 120
    "Arrêtée la présente facture à cent vingt euros. Total : 120.00",
    "Arrêtée la présente facture à mille deux cents euros. Total : 1,200.00",
    "Arrêtée la présente facture à mille deux cents euros. Total : 1'200.00",
    "Arrêtée la présente facture à mille deux cents euros. Total : 1’200.00",
    "la somme de mille deux cents euros (1'200.00 EUR)",
    "la somme de cent vingt euros (120.00 EUR)",
    "la somme de cemt vingt euros (120,00 EUR)",                          # unknown word
    "la somme de deux milliards cent euros (2 000 000 100 EUR)",
    "la somme de quatre-vimgt-dix euros (90 €)",
    "Arrêtée la présente facture à cent vingt euros et 50 centimes. 120,50",
    "Arrêtée la présente facture à cent vingt euros 50 centimes. 120,50",
    "Arrêtée la présente facture à cent vingt euros et cinquante cemtimes. 120,50",
    "la somme de cent vingt euros et 50 centimes (120,50 EUR)",
    "Arrêtée la présente facture à cent vingt euros\net 50 centimes. 120,50",             # cents on the next line
    "Arrêtée la présente facture à cent vingt euros TTC et 50 cts. 120,50",               # after "TTC"
    "Arrêtée la présente facture à cent vingt euros TTC\net cinquante centimes. 120,50",
    "Arrêtée la présente facture à cent vingt euros hors taxes et cinquante centimes. 120,50",
    "Arrêtée la présente facture à cent vingt euros TTC et cinquante cts 120,50",
    "Arrêtée la présente facture à cent vingt euros,\n50 cts. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net cinquante centimes. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net 50cts. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net cinquante cemtimes. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net cinquamte centirnes. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net cinquante centmes. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net vingt-cinq oentimes. 120,25",
    "Arrêtée la présente facture à cent vingt euros\n50 cent1mes. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net 5O centimes. 120,50",             # the letter O
    "Arrêtée la présente facture à cent vingt euros\nel cinquante centimes. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net dlx centimes. 120,10",
    "Arrêtée la présente facture à cent vingt euros\net 5O cts. 120,50",
    "Arrêtée la présente facture à cent vingt euros\nct 50 centimes. 120,50",
    "Arrêtée la présente facture à cent vingt euros\net SO centimes. 120,50",
])
def test_words_that_agree_or_are_unclear(text):
    assert check_amount_in_words(text) == []


# --- net pay and bank transfer ----------------------------------------------------

NET = "NET PAYÉ EN EUROS   2 964,14"


def _transfer(*lines):
    return check_transfer(list(lines), normalize(" ".join(lines)))


@pytest.mark.parametrize("line", [
    "Virement de 2 313,14 EUR sur votre compte bancaire", "Virement du net payé :   2 313,14"])
def test_transfer_is_not_the_net_paid(line):
    flag = _transfer(NET, line)
    assert (flag.code, flag.severity) == ("PAYSLIP_TRANSFER_MISMATCH", "critical")
    assert flag.details == {"transfer": 2313.14, "net_paid": 2964.14}


@pytest.mark.parametrize("lines", [
    ("Virement de 2 964,14 EUR sur votre compte bancaire",),
    ("Virement le 30/10/2026",),                                              # no amount
    ("Virement de 2 000,00 EUR", "Virement de 964,14 EUR"),                   # two accounts
    ("Virement de 2 000,00 EUR", "Virement de 964,14 EUR sur votre livret"),
    ("Virement de 2 000,00 EUR", "964,14 EUR par virement sur un autre compte"),
    ("Virement de 2 313,14 EUR", "Acompte versé le 15"),                      # an advance explains it
    ("Virement de 2 313,14 EUR", "Solde par chèque"),
    ("Frais de virement international 12,00 EUR",),                           # another meaning
])
def test_transfer_that_agrees_or_is_unclear(lines):
    assert _transfer(NET, *lines) is None


# --- bank statement ------------------------------------------------------------------

OPENING = ("", "Ancien solde créditeur au 01/10/2026", "", "1 500,00")
OPERATIONS = [("02/10/2026", "Loyer", "750,00", ""), ("05/10/2026", "Salaire", "", "1 650,00"),
              ("09/10/2026", "Carte TOTAL ACCESS", "86,40", "")]
TOTAL = ("", "Total des mouvements", "836,40", "1 650,00")
CLOSING = ("", "Nouveau solde créditeur au 31/10/2026", "", "2 313,60")


def _statement(tmp_path, operations=OPERATIONS, opening=OPENING, total=TOTAL, closing=CLOSING, extra=(),
               after_total=(), header=("Date", "Libellé", "Débit", "Crédit")):
    """A one-page statement. Cells after the label: debit, credit, then two
    free places, right-aligned at x = 380 and x = 501 (between the columns)."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((45, 60), "BANQUE DU TEST - RELEVE DE COMPTE")
    rows = [header, opening, *operations, *extra, total, *after_total, closing]
    for i, row in enumerate(r for r in rows if r):
        y = 100 + 20 * i
        page.insert_text((45, y), row[0], fontsize=9)
        page.insert_text((120, y), row[1], fontsize=9)
        for right, cell in zip((460, 548, 380, 501), row[2:]):
            page.insert_text((right - fitz.get_text_length(cell, fontsize=9), y), cell, fontsize=9)
    path = tmp_path / "statement.pdf"
    doc.save(path)
    doc.close()
    return str(path)


def _codes(path):
    return [f.code for f in check_bank_statement(path)]


def test_statement_that_adds_up(tmp_path):
    assert _codes(_statement(tmp_path)) == []


def test_forgotten_total(tmp_path):
    operations = [OPERATIONS[0], ("05/10/2026", "Salaire", "", "2 650,00"), OPERATIONS[2]]
    flag, = check_bank_statement(_statement(tmp_path, operations, closing=(*CLOSING[:3], "3 313,60")))
    assert (flag.code, flag.severity) == ("ARITH_BANK_TOTALS_MISMATCH", "critical")
    assert flag.details == {"side": "credit", "operations": 2650.0, "printed": 1650.0}


def test_amount_moved_to_the_other_column(tmp_path):
    operations = [("02/10/2026", "Loyer", "", "750,00"), *OPERATIONS[1:]]
    assert _codes(_statement(tmp_path, operations)) == ["ARITH_BANK_TOTALS_MISMATCH"]


def test_forgotten_closing_balance(tmp_path):
    flag, = check_bank_statement(_statement(tmp_path, closing=(*CLOSING[:3], "9 313,60")))
    assert flag.code == "ARITH_BANK_BALANCE_MISMATCH"
    assert flag.details == {"expected": 2313.6, "printed": 9313.6}


def test_overdrawn_account(tmp_path):
    opening = ("", "Ancien solde débiteur", "1 500,00", "")
    closing = ("", "Nouveau solde débiteur", "686,40", "")
    assert _codes(_statement(tmp_path, opening=opening, closing=closing)) == []


def test_total_printed_on_one_side_only(tmp_path):
    assert _codes(_statement(tmp_path, total=("", "Total des débits", "836,40", ""))) == []


@pytest.mark.parametrize("label", ["Total des frais du mois", "Total carte au 31/10", "Total des virements", "Total des prélèvements à venir"])
def test_total_of_a_part_of_the_operations(tmp_path, label):
    assert _codes(_statement(tmp_path, total=None, after_total=[("", label, "12,50", "")])) == []


@pytest.mark.parametrize("label", ["Total", "Totaux au 31/10/2026", "Total de la période", "Total des débits et crédits", "Total général EUR", "Total à débiter",
                                   "Total des opérations d'octobre", "Total des mouvements au 31 octobre 2026", "Total des écritures", "Totaux mensuels"])
def test_total_of_all_the_operations(tmp_path, label):
    assert _codes(_statement(tmp_path, total=("", label, "836,40", "1 650,00"))) == []
    assert _codes(_statement(tmp_path, total=("", label, "136,40", "1 650,00"))) == ["ARITH_BANK_TOTALS_MISMATCH"]


def test_purchases_less_refunds(tmp_path):
    """A card statement: one figure for the two columns."""
    operations = [("02/10/2026", "Achat", "100,00", ""), ("05/10/2026", "Avoir", "", "30,00")]
    for total, codes in (("70,00", []), ("90,00", ["ARITH_BANK_TOTALS_MISMATCH"])):
        path = _statement(tmp_path, operations, opening=None, total=("", "Total à prélever", total, ""), closing=None)
        assert _codes(path) == codes


@pytest.mark.parametrize("label", ["Report", "À nouveau", "À nouveau au 01/10", "Solde au 01/10/2026", "Solde reporté"])
def test_opening_balance_printed_as_an_operation(tmp_path, label):
    opening = ("01/10/2026", label, "", "1 500,00")
    assert _codes(_statement(tmp_path, opening=opening)) == []
    assert _codes(_statement(tmp_path, opening=opening, closing=(*CLOSING[:3], "9 313,60"))) == ["ARITH_BANK_BALANCE_MISMATCH"]


def test_ledger_with_equal_totals(tmp_path):
    """The balances are counted too: 836,40 + 2 313,60 = 1 500,00 + 1 650,00."""
    total = ("", "Totaux", "3 150,00", "3 150,00")
    assert _codes(_statement(tmp_path, total=total)) == []
    # the salary and the last balance were raised, not the totals
    operations = [OPERATIONS[0], ("05/10/2026", "Salaire", "", "2 650,00"), OPERATIONS[2]]
    assert _codes(_statement(tmp_path, operations, total=total, closing=(*CLOSING[:3], "3 313,60"))) == ["ARITH_BANK_TOTALS_MISMATCH"]


def test_running_balance_column_is_ignored(tmp_path):
    operations = [(*row, balance) for row, balance in zip(OPERATIONS, ("99,00", "98,00", "97,00"))]
    header = ("Date", "Libellé", "Débit", "Crédit", "Solde")
    assert _codes(_statement(tmp_path, operations, header=header)) == []


def test_reversal_line(tmp_path):
    operations = [*OPERATIONS, ("12/10/2026", "Annulation salaire", "", "-50,00")]
    path = _statement(tmp_path, operations, total=(*TOTAL[:3], "1 600,00"), closing=(*CLOSING[:3], "2 263,60"))
    assert _codes(path) == []


def test_more_reversals_than_credits(tmp_path):
    """Credits: 100,00 then -300,00. The total includes the opening balance."""
    operations = [("02/10/2026", "Remise", "", "100,00"), ("05/10/2026", "Annulation salaire", "", "-300,00")]
    assert _codes(_statement(tmp_path, operations, total=("", "Total", "", "1 300,00"),
                             closing=(*CLOSING[:3], "1 300,00"))) == []


def test_more_reversals_than_debits(tmp_path):
    """Overdrawn by 1 500, debits 100,00 then -300,00: the account owes 1 300."""
    operations = [("02/10/2026", "Loyer", "100,00", ""), ("05/10/2026", "Annulation loyer", "-300,00", "")]
    assert _codes(_statement(tmp_path, operations, opening=("", "Ancien solde débiteur", "1 500,00", ""),
                             total=("", "Total", "1 300,00", ""),
                             closing=("", "Nouveau solde débiteur", "1 300,00", ""))) == []


@pytest.mark.parametrize("debit, total, closing, codes", [
    ("-500,00", "2 000,00", "2 000,00", []),
    ("-500,00", "2 000,00", None, []),
    ("-500,00", "2 000,00", "1 000,00", ["ARITH_BANK_BALANCE_MISMATCH"]),       # the closing balance was edited
    ("-1 000,00", "500,00", "2 500,00", ["ARITH_BANK_TOTALS_MISMATCH"]),        # the debit was
])
def test_debits_with_a_minus_and_the_opening_balance_in_the_total(tmp_path, debit, total, closing, codes):
    """Overdrawn by 1 500, one debit of 500: 2 000 owed."""
    path = _statement(tmp_path, [("02/10/2026", "Loyer", debit, "")], opening=("", "Ancien solde débiteur", "1 500,00", ""),
                      total=("", "Total", total, ""), closing=closing and ("", "Nouveau solde débiteur", closing, ""))
    assert _codes(path) == codes


def test_opening_balance_only_counts_in_its_own_column(tmp_path):
    """Debits raised from 500 to 1 000, the total left behind. 1 500 - 1 000 = 500 is a coincidence."""
    path = _statement(tmp_path, [("02/10/2026", "Loyer", "1 000,00", "")], total=("", "Total", "500,00", ""),
                      closing=(*CLOSING[:3], "500,00"))
    assert _codes(path) == ["ARITH_BANK_TOTALS_MISMATCH"]


@pytest.mark.parametrize("total", ["-836,40", "836,40"])
def test_debits_printed_with_a_minus(tmp_path, total):
    operations = [(date, label, debit and f"-{debit}", credit) for date, label, debit, credit in OPERATIONS]
    assert _codes(_statement(tmp_path, operations, total=(*TOTAL[:2], total, TOTAL[3]))) == []


def test_dash_in_an_empty_column(tmp_path):
    """It means "nothing": the statement is still read."""
    operations = [tuple(cell or "-" for cell in row) for row in OPERATIONS]
    assert _codes(_statement(tmp_path, operations)) == []
    assert _codes(_statement(tmp_path, operations[1:])) == ["ARITH_BANK_TOTALS_MISMATCH"]


@pytest.mark.parametrize("opening, total, closing", [
    (OPENING, ("", "Total", "836,40", "3 150,00"), CLOSING),
    (("", "Ancien solde débiteur", "1 500,00", ""), ("", "Total", "2 336,40", "1 650,00"),
     ("", "Nouveau solde débiteur", "686,40", "")),
    (("", "Ancien solde", "", "-1 500,00"), ("", "Total", "836,40", "150,00"), ("", "Nouveau solde", "", "-686,40")),
])
def test_total_that_includes_the_opening_balance(tmp_path, opening, total, closing):
    assert _codes(_statement(tmp_path, opening=opening, total=total, closing=closing)) == []
    wrong = tuple("9 313,60" if cell.endswith(",40") or cell.endswith(",60") else cell for cell in closing)
    assert _codes(_statement(tmp_path, opening=opening, total=total, closing=wrong)) == ["ARITH_BANK_BALANCE_MISMATCH"]


@pytest.mark.parametrize("label", ["Nouveau solde au 31/10/2026", "Nouveau solde débiteur"])
def test_negative_balance_in_the_credit_column(tmp_path, label):
    opening = ("", "Ancien solde", "", "-1 500,00")
    assert _codes(_statement(tmp_path, opening=opening, closing=("", label, "", "-686,40"))) == []


@pytest.mark.parametrize("change", [
    {"extra": [("", "Sous-total", "750,00", "")]},
    {"extra": [("", "Report", "", "10,00")]},
    {"opening": None, "extra": [("12/10/2026", "Solde au 12/10/2026", "", "10,00")]},      # not where the statement starts
    {"extra": [("", "Frais sans date", "5,00", "")]},
    {"extra": [("", "Ancien solde créditeur", "", "10,00")]},      # a second account
    {"opening": ("", "Ancien solde débiteur", "", "1 500,00")},    # wrong column for its label
    {"extra": [("12/10/2026", "Frais", "", "", "", "5,00")]},      # between two columns
    {"extra": [("12/10/2026", "Frais", "5,00 (1)", "")]},          # a figure we cannot read
    {"extra": [("12/10/2026", "Annulation", "", "50,00", "", "-")]},    # "-    50,00": a minus?
    {"extra": [("12/10/2026", "CB NEW BALANCE PARIS", "89,90", "")]},   # the shop, or the balance?
    {"after_total": [("12/10/2026", "Frais", "5,00", "")]},        # another table
    {"after_total": [("Date", "Libellé", "", "", "Débit", "Crédit")]},
    {"total": None},
    {"header": ("Date", "Libellé", "Montant", "Devise")},
])
def test_unclear_statements_are_skipped(tmp_path, change):
    """Every one of these also has a wrong closing balance: only silence is right."""
    assert _codes(_statement(tmp_path, closing=(*CLOSING[:3], "9 313,60"), **change)) == []


def test_statement_that_cannot_be_read(tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 broken")
    assert _codes(str(tmp_path / "broken.pdf")) == []


# --- verdict and sentences ------------------------------------------------------------

def test_each_module_reports_it_and_alone_it_gives_review(tmp_path):
    """Wired in its module, and never enough on its own for a fraud band."""
    def data(text="", path=""):
        return PDFData(file_path=path, file_hash="h", page_count=1, metadata=PDFMetadata(), text_by_page=[text])
    words = data("cent vingt euros (150,00 EUR)")
    statement = data("Débit Crédit", _statement(tmp_path, closing=(*CLOSING[:3], "9 313,60")))
    payslip = data(f"{NET}\nVirement de 2 313,14 EUR")
    for module, code in [(analyze_content(words), "CONTENT_AMOUNT_WORDS_MISMATCH"),
                         (analyze_arithmetic(statement), "ARITH_BANK_BALANCE_MISMATCH"),
                         (analyze_payslip(payslip), "PAYSLIP_TRANSFER_MISMATCH")]:
        assert [f.code for f in module.flags] == [code]
        assert create_analysis_result("h", [module], document_type="attestation").band == "REVIEW"


def test_sentences_quote_the_amounts(tmp_path):
    flags = [
        *check_amount_in_words("cent vingt euros (150,00 EUR)"),
        *check_amount_in_words("Arrêtée la présente facture à cent vingt euros"),
        _transfer(NET, "Virement de 2 313,14 EUR"),
        *check_bank_statement(_statement(tmp_path, closing=(*CLOSING[:3], "9 313,60"))),
        *check_bank_statement(_statement(tmp_path, OPERATIONS[:2])),
    ]
    expected = ["150,00", "120,00", "2\u202f313,14", "9\u202f313,60", "débit"]
    assert len(flags) == len(expected)
    for flag, part in zip(flags, expected):
        assert part in SENTENCE_TEMPLATES_FR[flag.code](flag)
        assert SENTENCE_TEMPLATES[flag.code](flag).endswith(".")
