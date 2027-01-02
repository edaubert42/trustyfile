"""Signal 4 (overlay) — row-level revision diff.

Each test builds a small PDF, edits it in an INCREMENTAL save (so the earlier
revision is still in the file), and checks what `_signal_revision_value_changed`
reports. No dependency on the gitignored samples/ corpus: these run in CI.
"""
from types import SimpleNamespace

import fitz
import pytest

from src.modules.overlay import revision_diff
from src.modules.overlay.revision_diff import _signal_revision_value_changed, row_pairs
from src.modules.overlay.revision_diff.row_values import _is_value_change
from src.modules.shared.iban import iban_spans
from src.summary import get_flag_sentence

LINES = [
    "FACTURE N 2026-0412",
    "Atelier Exemple SAS",
    "8 rue des Lilas, 69003 Lyon",
    "Client :",
    "Alice Martin",
    "11 allee des Peupliers, 35000 Rennes",
    "Date : 14/10/2026",
    "Montant HT : 1 000,00 EUR",
    "TVA 20 % : 200,00 EUR",
    "Total TTC : 1 200,00 EUR",
    "Net a payer : 1 200,00 EUR",
]


def _base(path, lines=LINES):
    """Write a one-page PDF, one line every 18 pt, and return its path."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    for i, text in enumerate(lines):
        page.insert_text((60, 80 + 18 * i), text, fontname="helv", fontsize=12)
    doc.save(str(path))
    doc.close()
    return path


def _replace(page, old, new, bold=False, occurrence=0):
    """Really remove `old` (redaction) and type `new` at the same spot."""
    rect = page.search_for(old)[occurrence]
    page.add_redact_annot(rect, fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
    page.insert_text((rect.x0, rect.y1 - rect.height * 0.22), new,
                     fontsize=12, fontname="hebo" if bold else "helv")


def _flags(path):
    raw = path.read_bytes()
    return _signal_revision_value_changed(SimpleNamespace(file_path=str(path)), raw)


def test_amount_retyped_wider_is_caught_with_full_amount(tmp_path):
    # Bold retype is wider than the original: "EUR" moves ~4 pt to the right.
    # The old word-by-word pairing rejected this (neighbour not at the same
    # spot); the row diff sees "1 200,00" -> "4 200,00" on a stable page.
    pdf = _base(tmp_path / "a.pdf")
    doc = fitz.open(str(pdf))
    _replace(doc[0], "1 200,00 EUR", "4 200,00 EUR", bold=True)
    doc.saveIncr()
    doc.close()

    flags = _flags(pdf)
    assert [f.code for f in flags] == ["OVERLAY_REVISION_VALUE_CHANGED"]
    assert flags[0].details["old_value"] == "1 200,00"
    assert flags[0].details["new_value"] == "4 200,00"
    assert flags[0].details["delta"] == pytest.approx(3000.0)


def test_swiss_amount_is_reported_in_full(tmp_path):
    """The flag used to say that "1'" became "9'", a change of 8."""
    path = _base(tmp_path / "swiss.pdf", [*LINES[:-2], "Total TTC : 1'200.00 CHF"])
    doc = fitz.open(path)
    _replace(doc[0], "1'200.00", "9'200.00")
    doc.saveIncr()
    doc.close()
    flag, = _flags(path)
    assert (flag.details["old_value"], flag.details["new_value"]) == ("1'200.00", "9'200.00")
    assert flag.details["delta"] == 8000.0


def test_one_of_two_repeated_totals_changed_is_still_caught(tmp_path):
    # "1 200,00 EUR" is printed twice (Total TTC + Net a payer). The forger
    # edits only the first: the old text still exists once in the new
    # revision, but it existed TWICE before — a copy was removed.
    pdf = _base(tmp_path / "b.pdf")
    doc = fitz.open(str(pdf))
    _replace(doc[0], "1 200,00 EUR", "4 200,00 EUR", occurrence=0)
    doc.saveIncr()
    doc.close()

    codes = [f.code for f in _flags(pdf)]
    assert codes == ["OVERLAY_REVISION_VALUE_CHANGED"]


def test_name_and_address_change_is_one_text_flag(tmp_path):
    pdf = _base(tmp_path / "c.pdf")
    doc = fitz.open(str(pdf))
    _replace(doc[0], "Alice Martin", "Bernard Martin")
    _replace(doc[0], "11 allee des Peupliers, 35000 Rennes",
             "27 boulevard du Port Royal, 44000 Nantes")
    doc.saveIncr()
    doc.close()

    flags = _flags(pdf)
    assert [f.code for f in flags] == ["OVERLAY_REVISION_TEXT_CHANGED"]
    assert flags[0].severity == "high"                  # SOFT, never HARD
    olds = [i["old"] for i in flags[0].details["instances"]]
    assert olds == ["Alice", "11 allee des Peupliers, 35000 Rennes"]
    for inst in flags[0].details["instances"]:          # one preview box per row
        assert inst["page"] == 0 and len(inst["bbox"]) == 4


def test_rows_pushed_down_by_an_inserted_line_are_not_reported(tmp_path):
    # Real case (invoice_FRW): a company line is inserted under the client's
    # name, every following line moves down one row. Only the line that
    # really disappeared may be reported — not the ones that merely moved.
    lines = LINES[:6] + ["", ""] + LINES[6:]            # spare room at the bottom
    old = _base(tmp_path / "old.pdf", lines)
    doc = fitz.open(str(old))
    page = doc[0]
    # Remove the address row and the date row, re-type: new company line, then the
    # address one row LOWER (where the date was), then the date one row lower still.
    for text in ("11 allee des Peupliers, 35000 Rennes", "Date : 14/10/2026"):
        page.add_redact_annot(page.search_for(text)[0], fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
    y_addr = 80 + 18 * 5
    page.insert_text((60, y_addr), "ATELIER FORMATION", fontname="helv", fontsize=12)
    page.insert_text((60, y_addr + 18), "11 allee des Peupliers, 35000 Rennes",
                     fontname="helv", fontsize=12)
    page.insert_text((60, y_addr + 36), "Date : 14/10/2026", fontname="helv", fontsize=12)
    doc.saveIncr()
    doc.close()

    assert _flags(old) == []     # nothing was removed: rows only moved / were added


def test_added_text_only_is_not_reported(tmp_path):
    # A "PAYE" stamp added in a later revision: nothing was replaced or removed.
    pdf = _base(tmp_path / "d.pdf")
    doc = fitz.open(str(pdf))
    doc[0].insert_text((400, 260), "PAYE le 20/10/2026", fontname="helv", fontsize=12)
    doc.saveIncr()
    doc.close()

    assert _flags(pdf) == []


def test_reflowed_page_is_not_diffed(tmp_path):
    # Second revision is a different document written over the first (a
    # generator reusing the file): same row heights, new text on 8 rows out
    # of 11. Only 3 rows are stable (27 % < 75 %), so the reflow guard refuses
    # to diff — a row-by-row comparison here would invent eight "changes".
    pdf = _base(tmp_path / "e.pdf")
    doc = fitz.open(str(pdf))
    page = doc[0]
    for text in LINES[3:]:
        page.add_redact_annot(page.search_for(text)[0], fill=(1, 1, 1))
    page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
    for i in range(3, len(LINES)):
        page.insert_text((60, 80 + 18 * i), f"Ligne {i} contenu {i * 37} nouveau",
                         fontname="helv", fontsize=12)
    doc.saveIncr()
    doc.close()

    assert _flags(pdf) == []


_TABLE = ["Avis d'impot 2026", "Foyer Exemple", "Annee des revenus : N-1", "Payable en ligne", "Salaires 27 480",
          "Deduction 2 748", "Revenu global 24 732", "Revenu imposable 24 732", "Impot 1 472"]
_REDONE = [("27 480", "47 480"), ("2 748", "4 748"), ("24 732", "42 732"), ("24 732", "42 732"), ("1 472", "5 872")]


@pytest.mark.parametrize("line, more, reported", [
    ("Etabli a Lyon", [], 5),
    ("Etabli le 02/05/2026", [("02/05/2026", "02/06/2026")], 0),        # the next month, saved over the last
    ("Periode : mai", [("mai", "juin")], 0),
    ("Autres revenus", [("Autres revenus", "Autres revenus 800")], 0),  # a form filled in another day
    ("Autres revenus 0,00", [("0,00", "800,00")], 0),
    ("Etabli le 3 mai 2026", [("3 mai", "17 mai")], 0),                 # only the day changes
    ("Etabli le 17 sept. 2026", [("sept.", "oct.")], 0),                # an abbreviated month
    ("Issued May 3, 2026", [("May 3", "May 17")], 0),
    ("Acompte 27 000", [("27 000", "47 480")], 6),                      # a round sum raised
    ("Acompte 27'000", [("27'000", "47'480")], 6),
    ("Frais 18.74", [("18.74", "37.48")], 6),                           # cents after a dot, not a day and its month
    ("Frais 12.05", [("12.05", "24.50")], 6),
    ("Periode du 15.05", [("15.05", "15.06")], 0),
    ("Periode 04.26", [("04.26", "05.26")], 0),                         # April 2026
    ("Period ending 04.15", [("04.15", "04.30")], 0),
    ("Frais 10.00", [("10.00", "12.00")], 6),
    ("Semaine 14", [("14", "15")], 0),
    ("KW 14 2026", [("KW 14", "KW 15")], 0),
    ("Semaine no 52", [("52", "1")], 0),                                # the first week of the next year
    ("Heures par semaine : 35", [("35", "39")], 6),                     # how many, not which one
    ("Trimestre : 45,50", [("45,50", "91,00")], 6),                     # what it costs, not which one
    ("Quarter Q1", [("Q1", "Q2")], 0),
    ("2e trimestre", [("2e", "3e")], 0),
    ("Releve du 15.05 : 18.40", [("15.05", "15.06"), ("18.40", "21.50")], 0),
])
def test_every_sum_of_a_table_redone(tmp_path, line, more, reported):
    """Half of the rows change, each keeps its words: not a page laid out again."""
    path = _base(tmp_path / "table.pdf", [*_TABLE, line])
    with fitz.open(str(path)) as doc:
        for old, new in [*_REDONE, *more]:
            _replace(doc[0], old, new)
        doc.saveIncr()
    assert [flag.code for flag in _flags(path)] == ["OVERLAY_REVISION_VALUE_CHANGED"] * reported


def test_nearly_every_row_of_the_page_redone(tmp_path):
    """A price list whose sums are all doubled: only its title, its seller and its foot stay."""
    rows = [f"Article {name} {10 + i},50" for i, name in enumerate("ABCDEFGHIJ")]
    path = _base(tmp_path / "list.pdf", ["Devis Exemple", "Atelier Exemple", *rows, "Merci de votre confiance"])
    with fitz.open(str(path)) as doc:
        for i in range(10):
            _replace(doc[0], f"{10 + i},50", f"{20 + 2 * i + 1},00")
        doc.saveIncr()
    assert [flag.code for flag in _flags(path)] == ["OVERLAY_REVISION_VALUE_CHANGED"] * 10


def test_date_change_has_no_money_delta(tmp_path):
    # money_value() reads "14/10/2026" as 14.0: a date change used to be
    # reported as "a change of +0.00". Dates carry no delta.
    pdf = _base(tmp_path / "f.pdf")
    doc = fitz.open(str(pdf))
    _replace(doc[0], "14/10/2026", "14/10/2025")
    doc.saveIncr()
    doc.close()

    flags = _flags(pdf)
    assert [f.code for f in flags] == ["OVERLAY_REVISION_VALUE_CHANGED"]
    assert "delta" not in flags[0].details
    assert "change of" not in flags[0].message


@pytest.mark.parametrize("old, new, expected", [
    ("1 200,00", "4 200,00", True),
    ("14/03/1992", "14/03/ 1998", True),
    ("200,00 EUR", "900,00 EUR", True),      # currency words allowed
    ("35000 Rennes", "44000 Nantes", False),  # town names are words
    ("Alice", "Bernard", False),            # no digit at all
])
def test_is_value_change(old, new, expected):
    assert _is_value_change(old, new) is expected


# --- the later revision also moves the page (#181) ----------------------------

IBAN_LINE = "IBAN : FR76 3000 6000 0112 3456 7890 189"
INVOICE = LINES + [IBAN_LINE, "Merci de votre confiance"]


def _rewritten(path, lines, shift=4, first_moved=0, original=INVOICE):
    """Save `original`, then a second revision that prints `lines` instead,
    `shift` pt lower from line `first_moved` on."""
    _base(path, original)
    doc = fitz.open(str(path))
    page = doc[0]
    page.add_redact_annot(page.rect)
    page.apply_redactions()
    for i, text in enumerate(lines):
        y = 80 + 18 * i + (shift if i >= first_moved else 0)
        page.insert_text((60, y), text, fontname="helv", fontsize=12)
    doc.saveIncr()
    doc.close()
    return path


def _with(old, new):
    return [line.replace(old, new) for line in INVOICE]


@pytest.mark.parametrize("first_moved", [0, INVOICE.index(IBAN_LINE)],
                         ids=["whole page", "last lines only"])
@pytest.mark.parametrize("new_iban", ["FR03 3000 4028 3700 0105 4321 944",
                                      "GB29 NWBK 6016 1331 9268 19"])
def test_iban_replaced_on_a_page_that_moved(tmp_path, new_iban, first_moved):
    lines = _with("FR76 3000 6000 0112 3456 7890 189", new_iban)
    flags = _flags(_rewritten(tmp_path / "g.pdf", lines, first_moved=first_moved))

    assert [f.code for f in flags] == ["OVERLAY_REVISION_VALUE_CHANGED"]   # one IBAN, one flag
    assert flags[0].details["old_value"] == "FR76 3000 6000 0112 3456 7890 189"
    assert flags[0].details["new_value"] == new_iban
    assert "delta" not in flags[0].details                                 # an IBAN is no amount


@pytest.mark.parametrize("old, new", [("Net a payer : 1 200,00", "Net a payer : 9 200,00"),
                                      ("14/10/2026", "14/10/2025")])
def test_amount_or_date_replaced_on_a_page_that_moved(tmp_path, old, new):
    flags = _flags(_rewritten(tmp_path / "h.pdf", _with(old, new)))
    assert [f.code for f in flags] == ["OVERLAY_REVISION_VALUE_CHANGED"]


def test_two_neighbouring_lines_replaced_on_a_page_that_moved(tmp_path):
    bare = "FR76 3000 6000 0112 3456 7890 189"            # no label between the values
    invoice = [*LINES[:4], "1 200,00", bare, "Merci de votre confiance", "A bientot"]
    forged = [*LINES[:4], "9 200,00", "FR03 3000 4028 3700 0105 4321 944", *invoice[6:]]
    flags = _flags(_rewritten(tmp_path / "j.pdf", forged, original=invoice))

    assert [f.details["old_value"] for f in flags] == ["1 200,00", bare]


@pytest.mark.parametrize("old, new, moved, total", [
    (["450,00", "1 200,00"], ["1 300,00"], [], "1 300,00"),
    (["1 200,00", "450,00"], ["1 300,00"], [], "1 300,00"),
    (["1 200,00"], ["450,00", "1 300,00"], [], "1 300,00"),
    (["200,00", "1 200,00"], ["9 200,00"], [], "9 200,00"),
    (["200,00", "1 200,00"], ["9 200,00", "A regler"], [], "9 200,00"),
    (["451,00", "1 200,00"], ["9 451,50"], ["451,00"], "9 451,50"),
], ids=["line above removed", "line below removed", "line added", "removed line inside the total",
        "as many lines", "line moved to the end"])
def test_replaced_total_is_not_mixed_up_with_its_neighbour(tmp_path, old, new, moved, total):
    end = ["Merci de votre confiance", "A bientot"]
    flags = _flags(_rewritten(tmp_path / "m.pdf", [*LINES, *new, *end, *moved],
                              original=[*LINES, *old, *end]))

    assert [(f.details["old_value"], f.details["new_value"]) for f in flags] == [
        ("1 200,00", total)]


def test_as_many_amounts_replaced_are_paired_in_order(tmp_path):
    end = ["Merci de votre confiance", "A bientot"]
    flags = _flags(_rewritten(tmp_path / "n.pdf", [*LINES, "250,00", "180,00", *end],
                              original=[*LINES, "100,00", "300,00", *end]))

    assert [(f.details["old_value"], f.details["new_value"]) for f in flags] == [
        ("100,00", "250,00"), ("300,00", "180,00")]


def test_rows_of_a_rewritten_page_are_not_paired(monkeypatch):
    # Pairing compares every old row with every new one: seconds on a dense page.
    def fail(*args):
        raise AssertionError("paired")
    monkeypatch.setattr(row_pairs, "_replaced_pairs", fail)
    old, new = ([{"cy": 10.0 * i, "words": [], "toks": [f"{kind}{i}"]} for i in range(9)]
                for kind in ("a", "b"))
    assert row_pairs._rows_by_order(old, new) == (0, [])


def test_text_change_does_not_hide_an_iban_on_moved_lines(tmp_path):
    lines = _with("3000 6000 0112 3456 7890 189", "3000 4028 3700 0105 4321 944")
    lines[1] = "Client : Societe Autre"                    # reworded, not moved
    flags = _flags(_rewritten(tmp_path / "k.pdf", lines,
                              first_moved=INVOICE.index(IBAN_LINE)))

    assert sorted(f.code for f in flags) == ["OVERLAY_REVISION_TEXT_CHANGED",
                                             "OVERLAY_REVISION_VALUE_CHANGED"]


@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
def test_iban_of_the_same_bank_is_one_change(tmp_path, shift):
    old, new = "GB29 NWBK 6016 1331 9268 19", "GB45 NWBK 6016 1331 9269 19"
    invoice = [*LINES, f"IBAN : {old}", "Merci de votre confiance"]
    lines = [*LINES, f"IBAN : {new}", "Merci de votre confiance"]
    flags = _flags(_rewritten(tmp_path / "l.pdf", lines, shift=shift, original=invoice))

    assert [(f.details["old_value"], f.details["new_value"]) for f in flags] == [(old, new)]


OLD_IBAN, NEW_IBAN = "FR76 3000 6000 0112 3456 7890 189", "FR03 3000 4028 3700 0105 4321 944"


def _iban_line_flags(path, old, new, shift):
    end = ["Merci de votre confiance", "A bientot"]
    return _flags(_rewritten(path, [*LINES, new, *end], shift=shift, original=[*LINES, old, *end]))


@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
@pytest.mark.parametrize("old, new", [
    (f"IBAN:{OLD_IBAN}".replace(" ", ""), f"IBAN:{NEW_IBAN}".replace(" ", "")),
    (f"IBAN:{OLD_IBAN}", f"IBAN:{NEW_IBAN}"),
    (f"{OLD_IBAN} AAAAFRPP", f"{NEW_IBAN} BBBBFRPP"),
    (f"({OLD_IBAN}) Atelier Exemple", f"({NEW_IBAN}) Garage Modele"),
    ("IBAN : GB29 NWBK 6016 1331 9268 19", "IBAN : GB11 ABCD 6016 1331 9268 77"),
    ("IBAN : NL91 ABNA 0417 1643 00", "IBAN : 1234 5678 9012"),
], ids=["label glued", "label glued, spaced", "BIC too", "holder too", "wrong control digits",
        "account without IBAN"])
def test_iban_replaced_with_letters_around_it(tmp_path, old, new, shift):
    flags = _iban_line_flags(tmp_path / "o.pdf", old, new, shift)
    values = [f for f in flags if f.code == "OVERLAY_REVISION_VALUE_CHANGED"]

    assert len(values) == 1
    assert "delta" not in values[0].details


@pytest.mark.parametrize("old, new", [
    ("Total:1 200,00", "Total:9 200,00"),
    ("Virement 1 200,00", "Cheque 9 200,00"),
    ("Loyer:850 EUR", "Loyer:950 EUR"),
    ("Total : 200,00", "Total : 9 200,00"),
    ("Echeance:14/11/2026", "Echeance:14/12/2026"),
    ("Le 14/11/2026 Lyon", "Le 14/12/2026 Nantes"),
    ("Le 14 novembre 2026", "Le 14 decembre 2026"),
], ids=["amount, label glued", "amount, word changed too", "no cents", "digit added", "date, label glued",
        "date, word changed too", "month"])
@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
def test_amount_or_date_replaced_with_letters_around_it(tmp_path, old, new, shift):
    codes = [f.code for f in _iban_line_flags(tmp_path / "q.pdf", old, new, shift)]
    assert codes.count("OVERLAY_REVISION_VALUE_CHANGED") == 1


@pytest.mark.parametrize("old, new", [
    (f"IBAN:{OLD_IBAN}", f"RIB:{OLD_IBAN}"),
    (f"{OLD_IBAN}/AAAAFRPP", f"{OLD_IBAN}/BBBBFRPP"),
    (f"{OLD_IBAN} AAAAFRPP", f"{OLD_IBAN} BBBBFRPP"),
    ("35000 Rennes", "44000 Nantes"),
    ("Tel 01.23.45.67.89 Rennes", "Tel 02.34.56.78.90 Nantes"),
], ids=["label glued", "BIC glued", "BIC", "town", "phone"])
def test_text_reworded_around_a_value_is_no_value_change(tmp_path, old, new):
    in_place = _iban_line_flags(tmp_path / "r.pdf", old, new, shift=0)
    assert [f.code for f in in_place] == ["OVERLAY_REVISION_TEXT_CHANGED"]
    assert _iban_line_flags(tmp_path / "s.pdf", old, new, shift=4) == []


def _found(old: list, new: list[tuple[float, str]]) -> list[tuple[str, str]]:
    """(old value, new value) of each value change, from lines or (height, line) pairs."""
    def rows(lines):
        words = [(60 + 50 * i, y, 100 + 50 * i, y + 12, word)
                 for y, line in lines for i, word in enumerate(line.split())]
        return SimpleNamespace(get_text=lambda _: words)

    flags = revision_diff._diff_revision_page(
        rows(old if isinstance(old[0], tuple) else [(18 * i, line) for i, line in enumerate(old)]),
        rows(new), 0, False)
    return [(f.details["old_value"], f.details["new_value"])
            for f in flags if "VALUE" in f.code]


def test_new_value_goes_to_the_line_with_its_label():
    # The removed line has the same length as the new one, but another label.
    old = [*LINES, "Frais : 1 450,00", "Total : 950,00", "Merci"]
    new = [*LINES, "Total : 1 800,00", "Merci"]
    assert _found(old, [(18 * i + 4, line) for i, line in enumerate(new)]) == [
        ("950,00", "1 800,00")]


def test_same_value_replaced_in_place_and_on_a_moved_line():
    old = [*LINES, "Solde : 850,00", "Reste a payer : 850,00"]
    new = [(18 * i, line) for i, line in enumerate([*LINES, "Solde : 950,00"])]
    new.append((new[-1][0] + 24, "Reste a payer : 950,00"))
    assert _found(old, new) == [("850,00", "950,00")] * 2


def test_digits_of_a_number_do_not_choose_its_line():
    # "300" looks like "1300", but the numbers were retyped where they stood.
    old = [*LINES, "1200", "300", "Merci"]
    new = [*LINES, "1300", "200", "Merci"]
    assert _found(old, [(18 * i, line) for i, line in enumerate(new)]) == [
        ("1200", "1300"), ("300", "200")]


def test_two_old_lines_brought_together_on_one():
    # Two columns 3.2 pt apart are two rows; retyped 1.6 pt from each, they are one.
    y = 18 * len(LINES)
    old = [*((18 * i, line) for i, line in enumerate(LINES)),
           (y, "Date : 14/10/2026"), (y + 3.2, "_ _ _ _ Total : 950,00")]
    new = [*old[:-2], (y + 1.6, "Date : 14/11/2026 _ Total : 1 800,00")]
    assert sorted(_found(old, new)) == [("14/10/2026", "14/11/2026"), ("950,00", "1 800,00")]


@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
def test_other_spaces_are_no_change(shift):
    old, new = [*LINES, "Lot 4 : 8 411"], [*LINES, "Lot 4: 8411"]
    assert _found(old, [(18 * i + shift, line) for i, line in enumerate(new)]) == []


def test_line_that_moved_up_replaces_no_value():
    # The fees were removed, so the total is now printed at their height.
    old = [*LINES, "Frais : 164,82", "Solde : 857,36"]
    assert _found(old, [(18 * i, line) for i, line in enumerate([*LINES, old[-1]])]) == []


@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
def test_line_copied_over_another_replaces_its_value(shift):
    # The salary line was copied over the rent: it is still printed at its place too.
    old = [*LINES, "Salaire : 1 000,00", "Loyer : 800,00", "Merci"]
    new = [*LINES, "Salaire : 1 000,00", "Salaire : 1 000,00", "Merci"]
    assert _found(old, [(18 * i + shift, line) for i, line in enumerate(new)]) == [
        ("800,00", "1 000,00")]


@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
def test_value_replaced_on_a_line_that_changed_place(shift):
    old = [*LINES, "Frais : 100,00", "Solde : 900,00", "Merci"]
    new = [*LINES, "Solde : 900,00", "Frais : 150,00", "Merci"]
    assert _found(old, [(18 * i + shift, line) for i, line in enumerate(new)]) == [
        ("100,00", "150,00")]


@pytest.mark.parametrize("removed, added", [
    ("Lot 3 : 45,00", "Lot 4 : 90,00"), ("12345", "67890"), ("45,00", "90,00"),
    ("45,00 EUR", "90,00 EUR"), ("14/10/2026", "02/11/2026"), ("14/10/2026 45,00", "02/11/2026 90,00"),
    ("1 x 45,00 EUR", "1 x 90,00 EUR"), ("Le 14/10/2026", "Le 02/11/2026"), ("HT : 45,00", "HT : 90,00")])
@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
def test_line_added_elsewhere_does_not_replace_a_removed_one(removed, added, shift):
    old, new = [*LINES[:3], removed, *LINES[3:]], [*LINES, added]
    assert _found(old, [(18 * i + shift, line) for i, line in enumerate(new)]) == []


@pytest.mark.parametrize("label", ["HT :", "1 x", "Frais :"])
@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
def test_value_replaced_where_it_was_whatever_its_label(label, shift):
    old, new = ([*LINES[:3], f"{label} {value}", *LINES[3:]] for value in ("45,00", "90,00"))
    assert _found(old, [(18 * i + shift, line) for i, line in enumerate(new)]) == [("45,00", "90,00")]


def test_unchanged_value_does_not_explain_a_removed_line():
    # The last line lost its neighbour above and had one of its two amounts replaced.
    old = [*LINES, "Remise 50,00", "Solde 100,00 950,00"]
    new = [*LINES, "Solde 100,00 1 800,00"]
    assert _found(old, [(18 * i, line) for i, line in enumerate(new)]) == [("950,00", "1 800,00")]


def test_same_label_wins_over_a_line_of_the_same_length():
    # The label is glued in the new revision: "Total:" is still closer to "Total :".
    old = [*LINES, "Frais : 1 450,00", "Lot 3 : 7 200,00", "Lot 4 : 950,00", "Merci"]
    new = [*LINES, "Lot 4: 1 800,00", "Merci"]
    assert _found(old, [(18 * i + 4, line) for i, line in enumerate(new)]) == [
        ("950,00", "1 800,00")]


def test_tight_lines_whose_boxes_overlap_are_both_reported():
    # Lines 8 pt apart with boxes 12 pt high: a value of one line touches the next one.
    def page(*lines):
        return [(8 * i, line) for i, line in enumerate([*LINES, *lines])]
    assert _found(page("Solde 850,00", "Date 14/10/2026"),
                  page("Solde 950,00", "Date 14/11/2026")) == [
        ("850,00", "950,00"), ("14/10/2026", "14/11/2026")]


@pytest.mark.parametrize("line, after", [("Total:1 200,00", "Total:1"), (IBAN_LINE, "IBAN : FR76 3000")],
                         ids=["amount", "IBAN"])
@pytest.mark.parametrize("shift", [0, 4], ids=["in place", "page moved"])
def test_stamp_over_a_value_is_no_change(tmp_path, line, after, shift):
    # The stamp starts between two words of the value, which stay where they were.
    lines = [*LINES, line, "Merci de votre confiance", "A bientot"]
    pdf = _rewritten(tmp_path / "w.pdf", lines, shift=shift, original=lines)
    doc = fitz.open(str(pdf))
    x = 60 + fitz.get_text_length(after, fontname="helv", fontsize=12) + 1
    doc[0].insert_text((x, 80 + 18 * len(LINES) + shift), "PAYE", fontname="helv", fontsize=12)
    doc.saveIncr()
    doc.close()

    assert _flags(pdf) == []


def test_dates_of_a_period_are_compared_by_their_place(tmp_path):
    flags = _iban_line_flags(tmp_path / "v.pdf", "Du 01/01/2025 au 01/01/2026",
                             "Du 01/01/2026 au 01/01/2027", shift=4)
    assert [(f.details["old_value"], f.details["new_value"]) for f in flags] == [
        ("01/01/2025", "01/01/2026")]                      # 01/01/2026 is still printed


@pytest.mark.parametrize("old, new, reported", [
    ("No12 rue de la Paix", "No14 rue de la Gare", []),    # 15 characters, as an IBAN of Norway
    ("SIRET 123 456 789 00012", "SIRET 987 654 321 00012", ["123 456 789 00012"]),
], ids=["address", "number alone"])
def test_bare_number_on_a_page_that_moved(tmp_path, old, new, reported):
    flags = _iban_line_flags(tmp_path / "u.pdf", old, new, shift=4)
    assert [f.details["old_value"] for f in flags] == reported


def test_same_iban_respaced_on_a_page_that_moved_is_not_reported(tmp_path):
    line = f"IBAN:{OLD_IBAN}"
    assert _iban_line_flags(tmp_path / "p.pdf", line, line.replace(" ", ""), shift=4) == []


def test_amount_replaced_in_place_does_not_hide_an_iban_on_moved_lines(tmp_path):
    lines = _with("Net a payer : 1 200,00", "Net a payer : 9 200,00")
    lines[INVOICE.index(IBAN_LINE)] = f"IBAN : {NEW_IBAN}"
    flags = _flags(_rewritten(tmp_path / "t.pdf", lines, first_moved=INVOICE.index(IBAN_LINE)))

    assert [f.details["new_value"] for f in flags] == ["9 200,00", NEW_IBAN]


@pytest.mark.parametrize("text, expected", [
    ("IBAN:NL91 ABNA 0417 1643 00/AAAANL2A", ["NL91 ABNA 0417 1643 00"]),
    ("RIBFR7630006000011234567890189", ["FR7630006000011234567890189"]),
    ("GB29-NWBK-6016-1331-9268-19", ["GB29-NWBK-6016-1331-9268-19"]),
    ("NL91 ABNA 0417 1643", []),                           # too short
    ("SE20 8DT London", []),                               # a postcode
    ("No12 rue de la Paix", []),                           # the right length, but words
])
def test_iban_spans(text, expected):
    assert [text[start:end] for start, end in iban_spans(text)] == expected


@pytest.mark.parametrize("lines", [
    INVOICE,
    _with("1 200,00", "1200,00"),                               # same amount, spaced otherwise
    INVOICE[:3] + ["contact@atelier.example"] + INVOICE[3:],    # one line more
    _with("Client :", "Facture a :"),                           # a label reworded
    [f"Ligne {i} contenu {i * 37}" for i in range(13)],         # another document
], ids=["same text", "respaced", "line added", "label", "other document"])
def test_honest_new_layout_is_not_reported(tmp_path, lines):
    assert _flags(_rewritten(tmp_path / "i.pdf", lines)) == []


def _removed(tmp_path, lines, edit):
    """What the flag says was removed, after `edit(page)` saved as a second revision."""
    path = _base(tmp_path / "paid.pdf", lines)
    with fitz.open(str(path)) as doc:
        edit(doc[0])
        doc.saveIncr()
    flags = [flag for flag in _flags(path) if flag.code == "OVERLAY_REVISION_TEXT_CHANGED"]
    return flags, [c["old"] for f in flags for c in f.details["instances"] if not c["new"]]


@pytest.mark.parametrize("line, reported", [
    ("FACTURE ACQUITTEE", True), ("Facture réglée le 12/03/2026", True), ("PAID", True), ("Paid in full", True),
    ("Balance due: $0.00", True), ("Reste à payer : 0,00 EUR", True), ("Solde : 0", True), ("ANNULÉE", True),
    ("MENTION : FACTURE DEJA REGLEE PAR CHEQUE", True), ("Statut : Payée", True), ("Status: paid", True),
    ("Note : payable sous 30 jours", False), ("Statut : en attente", False),
    ("Merci de votre confiance", False), ("Paid holidays are included", False), ("Collection soldée", False),
    ("In case of cancellation, amounts paid are kept", False), ("Solde : 120,00 EUR", False),
])
def test_paid_mention_taken_off_by_a_revision(tmp_path, line, reported):
    flags, removed = _removed(tmp_path, [*LINES, line], lambda page: _replace(page, line, ""))
    assert [text.replace("$ ", "$") for text in removed] == ([line] if reported else [])
    if flags:
        assert f'The mention "{removed[0]}" was removed' in get_flag_sentence(flags[0], "en")
        assert "a été retirée" in get_flag_sentence(flags[0], "fr")
        x0, y0, x1, y1 = flags[0].details["instances"][0]["bbox"]
        assert y1 - y0 < 30 and x1 - x0 < 300              # the line, not the page


def test_three_paid_lines_taken_off_together(tmp_path):
    lines = ["PAID", "Paid on 12/03/2026 by card", "Balance due: 0.00"]
    _, removed = _removed(tmp_path, [*LINES, *lines], lambda page: [_replace(page, li, "") for li in lines[::-1]])
    assert removed == lines


@pytest.mark.parametrize("old, new, y", [
    ("Paid", "Paid on 12/03/2026 by card", None),       # a fuller mention
    ("FACTURE ACQUITTEE", "FACTURE ACQUITTEE", 80),     # moved next to the title
    ("Solde : 0,00 EUR", "Solde : 960,00 EUR", None),   # reported as a changed amount
])
def test_paid_mention_still_on_the_page(tmp_path, old, new, y):
    def edit(page):
        _replace(page, old, "" if y else new)
        if y:
            page.insert_text((380, y), new, fontname="helv", fontsize=12)
    assert _removed(tmp_path, [*LINES, old], edit)[1] == []


def test_paid_mention_of_a_page_taken_away(tmp_path):
    """Page 1 taken away: page 2 is the copy of the invoice without the mention."""
    path = tmp_path / "two.pdf"
    with fitz.open(str(_base(tmp_path / "paid.pdf", [*LINES, "PAID"]))) as doc:
        doc.insert_pdf(fitz.open(str(_base(tmp_path / "copy.pdf"))))
        doc.save(str(path))
    with fitz.open(str(path)) as doc:
        doc.delete_page(0)
        doc.saveIncr()
    assert _flags(path) == []
