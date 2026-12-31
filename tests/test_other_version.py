"""Another version of the page, still in the file (src/modules/structure/versions/other_version.py, issue #196)."""

import io
import time
import zipfile

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.modules.structure.versions.other_version import check_other_versions
from src.modules.structure.versions.page_compare import MAX_WORK, page_changes
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

OLD, NEW = "FR76 3000 6000 0112 3456 7890 189", "DE89 3704 0044 0532 0130 00"


def _lines(iban=OLD, number="2026-1042"):
    return ["ATELIER MODELE SAS - 12 rue des Lilas, 21000 Dijon", f"Facture n° {number}",
            "Date de la facture : 12/05/2026", "Client : Exemple Conseil SARL, 4 place du Marché, Lyon",
            "Pose de menuiseries intérieures, fourniture comprise     1 000,00 EUR",
            "TVA 20 %     200,00 EUR", "Total TTC     1 200,00 EUR",
            f"IBAN : {iban}", "Paiement à trente jours, sans escompte pour paiement anticipé"]


def _document(*pages) -> fitz.Document:
    doc = fitz.open()
    for lines in pages:
        page = doc.new_page()
        for row, line in enumerate(lines):
            page.insert_text((50, 80 + 24 * row), line, fontsize=11)
    return doc


def _pdf(lines) -> bytes:
    return _document(lines).tobytes()


def _codes(tmp_path, data: bytes, revised=False):
    path = tmp_path / "file.pdf"
    path.write_bytes(data)
    return check_other_versions(str(path), revised)


def _unlisted(old_lines, tree="[{page} 0 R]", shown=None) -> bytes:
    """Two pages in the file, the second one listed alone (or as `tree` says)."""
    doc = _document(old_lines, shown or _lines(NEW))
    old, page = doc.page_xref(0), doc.page_xref(1)
    root = int(doc.xref_get_key(doc.pdf_catalog(), "Pages")[1].split()[0])
    doc.xref_set_key(root, "Kids", tree.format(old=old, page=page))
    doc.xref_set_key(root, "Count", "1")
    return doc.tobytes()


def _defined_twice(line=7, was=OLD, now=NEW) -> bytes:
    """The content of the page is in the file twice under one number.

    `line` says `now` on the page, and `was` in the other definition.

    The other one is written over a stream of the same length nothing uses, so
    that the table of the file stays right.
    """
    doc = _document(_lines(NEW))
    xref = doc[0].get_contents()[line]  # one content per line of text, 7 is the IBAN
    old = doc.xref_stream(xref).replace(_hex(now), _hex(was))
    twin = b"\n%d 0 obj\n<</Length %d>>\nstream\n%s\nendstream\nendobj\n" % (xref, len(old), old)
    room = doc.get_new_xref()
    doc.update_object(room, "<<>>")
    doc.update_stream(room, b"#" * len(twin), compress=False)
    return doc.tobytes().replace(b"#" * len(twin), twin)


def _hex(text: str) -> bytes:
    return text.encode().hex().encode()


def test_earlier_page_nothing_leads_to(tmp_path):
    [flag] = _codes(tmp_path, _unlisted(_lines()))
    assert (flag.code, flag.severity) == ("STRUCT_OTHER_PAGE_VERSION", "critical")
    assert (flag.details["old_value"], flag.details["new_value"]) == (OLD, NEW)
    assert flag.details["instances"][0]["page"] == 0


def test_content_defined_twice_in_one_revision(tmp_path):
    [flag] = _codes(tmp_path, _defined_twice())
    assert (flag.code, flag.details["old_value"]) == ("STRUCT_OTHER_PAGE_VERSION", OLD)


def _loose(old_lines, *pages) -> bytes:
    """The shown pages, and the content of `old_lines` that nothing leads to."""
    doc = _document(*pages)
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, _document(old_lines)[0].read_contents())
    return doc.tobytes()


def test_content_of_someone_else_is_not_an_earlier_version(tmp_path):
    """The name differs: a hidden page, counted once, not proof of modification."""
    page, other = (_lines() + [f"Attestation remise à {name} Matricule {n}"]
                   for n, name in enumerate(["Camille Durand", "Sacha Morel"]))
    [flag] = _codes(tmp_path, _loose(other, page, page))
    assert (flag.code, flag.details["count"]) == ("STRUCT_HIDDEN_PAGE", 1)


def _two_contents(old_lines, lines) -> bytes:
    """The page has two /Contents keys: readers follow the second one."""
    doc = fitz.open(stream=_loose(old_lines, lines), filetype="pdf")
    first = b"/Contents %d 0 R" % (doc.xref_length() - 1)
    # Written over another key of the same length: the table of the file stays right.
    spare = b"/Spare(" + b"x" * (len(first) - 8) + b")"
    page = doc.page_xref(0)
    doc.update_object(page, "<<" + spare.decode() + doc.xref_object(page, compressed=True)[2:])
    data = doc.tobytes()
    assert data.count(spare) == 1
    return data.replace(spare, first)


def test_name_changed_in_a_content_the_page_itself_names(tmp_path):
    """Neither of the two contents can be the page of someone else."""
    was, now = "Modele Etudes", "Exemple Conseil"
    old = [line.replace(now, was) for line in _lines()]
    for data in (_two_contents(old, _lines()), _defined_twice(3, was, now)):
        [flag] = _codes(tmp_path, data)
        assert (flag.code, flag.details["old_value"], flag.details["new_value"]) == (
            "STRUCT_OTHER_PAGE_VERSION", was, now)


def test_text_only_removed_is_not_another_value(tmp_path):
    page = _lines()
    for old in (page + ["Exemplaire de travail à relire avant envoi"], page[:4] + ["Projet"] + page[4:]):
        for data in (_unlisted(old, shown=page), _loose(old, page), _attached(_pdf(old), "listed", page)):
            assert _codes(tmp_path, data) == []


@pytest.mark.parametrize("amount", ["200,00", "9 200,00"])
def test_number_whose_first_digits_changed_is_another_value(tmp_path, amount):
    """The amount 1 200,00 is two words: without the first one, it is another amount."""
    page = [line.replace("1 200,00", amount) for line in _lines()]
    [flag] = _codes(tmp_path, _unlisted(_lines(), shown=page))
    assert flag.code == "STRUCT_OTHER_PAGE_VERSION"
    assert (flag.details["old_value"], flag.details["new_value"]) == ("1 200,00", amount)


def _saved_again(tmp_path, data: bytes, change) -> bytes:
    """`data` after `change(doc)` and an incremental save."""
    source = tmp_path / "source.pdf"
    source.write_bytes(data)
    with fitz.open(source) as doc:
        change(doc)
        doc.saveIncr()
    return source.read_bytes()


def test_earlier_content_nothing_leads_to(tmp_path):
    data = _loose(_lines(), _lines(NEW))
    assert [f.code for f in _codes(tmp_path, data)] == ["STRUCT_OTHER_PAGE_VERSION"]
    # A save that changes the title only does not hide it.
    data = _saved_again(tmp_path, data, lambda doc: doc.set_metadata({"title": "Facture"}))
    assert [f.code for f in _codes(tmp_path, data, revised=True)] == ["STRUCT_OTHER_PAGE_VERSION"]


def test_content_replaced_by_a_normal_save_is_silent(tmp_path):
    """The revision diff compares it: the earlier revision showed it."""
    def replace(doc):
        xref = doc.get_new_xref()
        doc.update_object(xref, "<<>>")
        doc.update_stream(xref, _document(_lines(NEW))[0].read_contents())
        doc[0].set_contents(xref)
    data = _saved_again(tmp_path, _pdf(_lines()), replace)
    assert NEW in fitz.open(stream=data, filetype="pdf")[0].get_text()
    assert _codes(tmp_path, data, revised=True) == []


def test_page_with_its_own_text_is_no_longer_listed(tmp_path):
    [flag] = _codes(tmp_path, _unlisted(["Conditions particulières acceptées par le client le jour de la commande"]))
    assert (flag.code, flag.severity) == ("STRUCT_HIDDEN_PAGE", "critical")
    assert flag.details["text"].startswith("Conditions particulières")


def test_batch_cut_into_files_is_not_an_earlier_version(tmp_path):
    """One certificate per person: the pages of the others stay in the file."""
    doc = _document(*(_lines(number=f"2026-{n}") for n in range(2001, 2005)), _lines())
    root = int(doc.xref_get_key(doc.pdf_catalog(), "Pages")[1].split()[0])
    doc.xref_set_key(root, "Kids", f"[{doc.page_xref(4)} 0 R]")
    doc.xref_set_key(root, "Count", "1")
    [flag] = _codes(tmp_path, doc.tobytes())
    assert (flag.code, flag.details["count"]) == ("STRUCT_HIDDEN_PAGE", 4)


def test_two_different_pages_with_the_same_words_are_not_two_versions(tmp_path):
    """Same words in another order: close by count, not the same page."""
    [flag] = _codes(tmp_path, _unlisted(list(reversed(_lines(NEW)))))
    assert flag.code == "STRUCT_HIDDEN_PAGE"


@pytest.mark.parametrize("people", [2, 3])
def test_small_batch_cut_to_one_page_is_not_an_earlier_version(tmp_path, people):
    names = ["Camille Durand", "Sacha Morel", "Alix Bernard"][:people]
    doc = _document(*(_lines() + [f"Attestation remise à {name} Matricule {n}"]
                      for n, name in enumerate(names)))
    root = int(doc.xref_get_key(doc.pdf_catalog(), "Pages")[1].split()[0])
    doc.xref_set_key(root, "Kids", f"[{doc.page_xref(0)} 0 R]")
    doc.xref_set_key(root, "Count", "1")
    [flag] = _codes(tmp_path, doc.tobytes())
    assert (flag.code, flag.details["count"]) == ("STRUCT_HIDDEN_PAGE", people - 1)


def test_page_removed_by_a_normal_save_is_silent(tmp_path):
    source = tmp_path / "source.pdf"
    _document(_lines(), _lines(NEW)).save(source)
    with fitz.open(source) as doc:
        doc.delete_page(0)
        doc.saveIncr()
    assert _codes(tmp_path, source.read_bytes(), revised=True) == []


def test_named_template_of_a_form_is_not_a_hidden_page(tmp_path):
    doc = _document(["Annexe à ajouter au formulaire si la place manque pour répondre"], _lines())
    template, page = doc.page_xref(0), doc.page_xref(1)
    root = int(doc.xref_get_key(doc.pdf_catalog(), "Pages")[1].split()[0])
    doc.xref_set_key(root, "Kids", f"[{page} 0 R]")
    doc.xref_set_key(root, "Count", "1")
    doc.xref_set_key(template, "Type", "/Template")
    doc.xref_set_key(doc.pdf_catalog(), "Names", f"<</Templates<</Names[(annexe) {template} 0 R]>>>>")
    assert _codes(tmp_path, doc.tobytes()) == []


def test_unreadable_attachment_does_not_hide_the_others(tmp_path):
    doc = _document(_lines(NEW))
    doc.embfile_add("casse.pdf", b"%PDF-1.7 nothing")
    doc.embfile_add("facture.pdf", _pdf(_lines()))
    [flag] = _codes(tmp_path, doc.tobytes())
    assert flag.code == "STRUCT_ATTACHED_OTHER_VERSION"


def test_unreadable_zip_entry_does_not_hide_the_others(tmp_path):
    archive = io.BytesIO(_pdf(_lines(NEW)))
    with zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED) as packed:
        packed.writestr("casse.txt", b"abcdefgh", compress_type=zipfile.ZIP_STORED)
        packed.writestr("facture.pdf", _pdf(_lines()))
    # The first entry no longer matches its checksum.
    [flag] = _codes(tmp_path, archive.getvalue().replace(b"abcdefgh", b"ABCDEFGH"))
    assert flag.code == "STRUCT_ATTACHED_OTHER_VERSION"


def _attached(data: bytes, how: str, shown=None) -> bytes:
    doc = _document(shown or _lines(NEW))
    if how == "listed":
        doc.embfile_add("facture.pdf", data)
    elif how == "associated":
        stream, spec = doc.get_new_xref(), doc.get_new_xref()
        doc.update_object(stream, "<</Type/EmbeddedFile>>")
        doc.update_stream(stream, data)
        doc.update_object(spec, f"<</Type/Filespec/F(source.pdf)/EF<</F {stream} 0 R>>>>")
        doc.xref_set_key(doc.pdf_catalog(), "AF", f"[{spec} 0 R]")
    elif how == "other key":  # /UF alone, the file stored as it is
        stream, spec = doc.get_new_xref(), doc.get_new_xref()
        doc.update_object(stream, "<</Type/EmbeddedFile>>")
        doc.update_stream(stream, data, compress=False)
        doc.update_object(spec, f"<</Type/Filespec/UF(source.pdf)/EF<</UF {stream} 0 R>>>>")
        doc.xref_set_key(doc.pdf_catalog(), "AF", f"[{spec} 0 R]")
    elif how == "annotation":
        doc[0].add_file_annot((500, 60), data, "facture.pdf")
    else:
        archive = io.BytesIO(doc.tobytes())
        with zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED) as packed:
            packed.writestr("facture.pdf", data)
        return archive.getvalue()
    return doc.tobytes()


@pytest.mark.parametrize("how", ["listed", "associated", "other key", "annotation", "zip"])
def test_attached_pdf_is_the_same_document_with_other_values(tmp_path, how):
    [flag] = _codes(tmp_path, _attached(_pdf(_lines()), how))
    assert (flag.code, flag.details["old_value"]) == ("STRUCT_ATTACHED_OTHER_VERSION", OLD)


@pytest.mark.parametrize("attached", [_lines(NEW), _lines(OLD, number="2026-0998")],
                         ids=["the same document", "an earlier invoice"])
def test_honest_attachment_is_silent(tmp_path, attached):
    for how in ("listed", "other key", "annotation"):
        assert _codes(tmp_path, _attached(_pdf(attached), how)) == []


@pytest.mark.parametrize("now", [NEW, "FR76 3000 6000 0112 3456 7890 180"], ids=["valid", "wrong control digits"])
def test_attached_original_whose_account_changed_with_the_bank_name(tmp_path, now):
    """"Banque X IBAN Y" changes as one piece: the name does not hide the account."""
    def lines(bank, iban):
        return _lines()[:7] + [f"Banque : {bank} IBAN {iban}"]
    data = _attached(_pdf(lines("Modele Nord", OLD)), "listed", lines("Exemple Sud", now))
    [flag] = _codes(tmp_path, data)
    assert flag.code == "STRUCT_ATTACHED_OTHER_VERSION" and flag.details["old_value"].endswith(OLD[-3:])


def test_attached_copy_with_another_stamp_is_silent(tmp_path):
    """The same invoice attached as its original: no amount nor account changed."""
    data = _attached(_pdf(_lines(NEW) + ["ORIGINAL"]), "listed", _lines(NEW) + ["DUPLICATA"])
    assert _codes(tmp_path, data) == []


def test_batch_left_as_loose_contents_is_not_an_earlier_version(tmp_path):
    """Three vouchers that differ by the amount alone, their page objects gone."""
    doc = _document(_lines())
    for amount in ("1 300,00", "1 400,00", "1 500,00"):
        xref = doc.get_new_xref()
        doc.update_object(xref, "<<>>")
        voucher = [line.replace("1 200,00", amount) for line in _lines()]
        doc.update_stream(xref, _document(voucher)[0].read_contents())
    [flag] = _codes(tmp_path, doc.tobytes())
    assert (flag.code, flag.details["count"]) == ("STRUCT_HIDDEN_PAGE", 3)


def test_copies_of_one_earlier_content_are_one_leftover(tmp_path):
    doc = _document(_lines(NEW))
    for _ in range(3):
        xref = doc.get_new_xref()
        doc.update_object(xref, "<<>>")
        doc.update_stream(xref, _document(_lines())[0].read_contents())
    [flag] = _codes(tmp_path, doc.tobytes())
    assert flag.code == "STRUCT_OTHER_PAGE_VERSION"


def test_honest_leftovers_are_silent(tmp_path):
    assert _codes(tmp_path, _pdf(_lines())) == []
    # The same text again, a page still to be filled in, a page number added afterwards.
    for old in (_lines(NEW), _lines(NEW)[:-1] + ["Paiement à trente jours, sans escompte pour paiement"],
                [line.replace(NEW, "-") for line in _lines(NEW)]):
        assert _codes(tmp_path, _unlisted(old)) == []


def test_long_run_of_digits_is_read_once(tmp_path):
    """A signature is one run of digits: reading it again from each digit took 20 seconds."""
    doc = _document(_lines())
    doc.update_object(doc.get_new_xref(), f"<</Contents<{'0123456789' * 40_000}>>>")
    start = time.perf_counter()
    assert _codes(tmp_path, doc.tobytes()) == []
    assert time.perf_counter() - start < 5


def test_copy_is_not_a_hidden_page_once_the_budget_is_spent(tmp_path, monkeypatch):
    monkeypatch.setattr("src.modules.structure.versions.other_version.MAX_WORK", 0)
    assert _codes(tmp_path, _cut_to_last(_lines(), _lines())) == []


def test_page_not_compared_with_every_shown_page_is_silent(tmp_path, monkeypatch):
    """The draft of page 2 looks like page 1 with another number, until page 2 is tried."""
    first, second = _lines(number="2026-1041"), _lines()
    doc = _document(second + ["Projet"], first, second)
    root = int(doc.xref_get_key(doc.pdf_catalog(), "Pages")[1].split()[0])
    doc.xref_set_key(root, "Kids", f"[{doc.page_xref(1)} 0 R {doc.page_xref(2)} 0 R]")
    doc.xref_set_key(root, "Count", "2")
    assert _codes(tmp_path, doc.tobytes()) == []
    monkeypatch.setattr("src.modules.structure.versions.other_version.MAX_WORK", 2_000)  # one comparison costs about 1 400
    assert _codes(tmp_path, doc.tobytes()) == []


def _unfinished_streams() -> bytes:
    """A second definition of the content where "stream" comes back and never ends."""
    data = _pdf(_lines())
    xref = fitz.open(stream=data, filetype="pdf")[0].get_contents()[0]
    return data.replace(b"\nxref\n", b"\n%d 0 obj\n<<>>\n%s\nxref\n" % (xref, b"stream\n" * 60_000), 1)


def _one_word_repeated() -> bytes:
    return _cut_to_last(*[[f"{'a b ' * 40}{n}"] * 25 for n in range(12)])


def _brackets() -> bytes:
    """One long word that could be a blank to fill in, until its last letter."""
    return _unlisted(_lines() + ["<" * 2_000 + ">" * 2_000 + "a"], shown=_lines() + ["b"])


def _many_attachments() -> bytes:
    """30 dense pages that share one content, and 40 attached files alike."""
    def pages(*lines):
        doc = _document(["Facture n° 2026-1042", *lines])
        for row in range(90):
            doc[0].insert_text((20, 130 + 7 * row), " ".join(f"m{row * 20 + n}" for n in range(20)), fontsize=3)
        keys = {key: doc.xref_get_key(doc[0].xref, key)[1] for key in ("Contents", "Resources")}
        for _ in range(29):
            page = doc.new_page()
            for key, value in keys.items():
                doc.xref_set_key(page.xref, key, value)
        return doc
    # A line only added is not another value: every attached file is read.
    doc, attached = pages("Exemplaire client"), pages().tobytes(deflate=True)
    for number in range(40):
        doc.embfile_add(f"{number}.pdf", attached + b"\n%%%d" % number)
    return doc.tobytes()


@pytest.mark.parametrize("build", [_unfinished_streams, _one_word_repeated, _brackets, _many_attachments])
def test_hostile_file_does_not_hold_the_analysis(tmp_path, build):
    data = build()
    start = time.perf_counter()
    _codes(tmp_path, data)
    assert time.perf_counter() - start < 20  # each took from 35 seconds to minutes


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7 nothing", _pdf(_lines())[:900]])
def test_broken_file_is_silent(tmp_path, data):
    assert _codes(tmp_path, data) == []


def test_hidden_page_sentences(tmp_path):
    text = "Conditions particulières acceptées par le client le jour de la commande"
    [flag] = _codes(tmp_path, _unlisted([text]))
    for templates in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR):
        assert text in templates[flag.code](flag)


def test_verdict_and_sentences(tmp_path):
    path = tmp_path / "file.pdf"
    for data, bands in ((_defined_twice(), {"SUSPICIOUS"}),
                        (_attached(_pdf(_lines()), "listed"), {"REVIEW", "SUSPICIOUS"})):
        path.write_bytes(data)
        result = TrustyFileAnalyzer(enable_external=False).analyze(str(path))
        assert result.band in bands
        flag = next(f for m in result.modules for f in m.flags if "OTHER" in f.code and "VERSION" in f.code)
        for templates in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR):
            assert OLD in templates[flag.code](flag) and NEW in templates[flag.code](flag)


def _cut_to_last(*pages) -> bytes:
    """Every page is in the file, the last one alone is listed."""
    doc = _document(*pages)
    root = int(doc.xref_get_key(doc.pdf_catalog(), "Pages")[1].split()[0])
    doc.xref_set_key(root, "Kids", f"[{doc.page_xref(len(pages) - 1)} 0 R]")
    doc.xref_set_key(root, "Count", "1")
    return doc.tobytes()


@pytest.mark.parametrize("old, new", [
    ("Facture n° 2026-1042", "Facture n° 2026-1043"),
    ("Date de la facture : 12/05/2026", "Date de la facture : 12/06/2026"),
    ("Période : mai 2026", "Période : juin 2026"),
    ("Période : mai 2026", "Période : mai 2027"),
    ("Le 12-May-2026", "Le 12-Jun-2026"),
    ("Reçu n° 4411", "Reçu n° 4412"),
    ("Place 12, billet 88120", "Place 13, billet 88121"),
    ("Camille Durand 12 rue Verte", "Sacha Morel 8 rue Verte"),
    ("Remis à Camille, le jour même", "Remis à Sacha, le jour même"),
    ("Camille de la Tour", "Sacha Morel"),
    ("Votre conseiller : 01 02 03 04 05", "Votre conseiller : 01 02 03 04 06"),
    ("Présence à la séance du 12.05", "Présence à la séance du 13.05"),
    ("Billet 88120 · Placement libre", "Billet 88121 · Placement libre"),
    ("IBAN BE68 5390 0754 7034 DURAND CAMILLE", "IBAN BE68 5390 0754 7034 MOREL SACHA"),
    ("IBAN AT61 1904 3002 3457 3201 DURAND", "IBAN AT61 1904 3002 3457 3201 MOREL"),
    ("TVA BE0403170701 DURA", "TVA BE0403170701 NOEL"),
    ("Billet 88120 EUR 30.00", "Billet 88121 EUR 30.00"),
    ("Surface 45,50 m2", "Surface 62,00 m2"),
    ("Colis 12,50 € 3,00 kg", "Colis 12,50 € 4,00 kg"),
    ("Billet 88120 EUR 30.00", "Billet 88120 EUR 90.00"),
    ("Billet 88120 ·", "Billet 88121 ·"),
    ("Durée 151,67 H", "Durée 140,00 H"),
    ("Séjour 2,50 nuits", "Séjour 3,50 nuits"),
    ("Versé 30.00 EUR 12.05", "Versé 30.00 EUR 13.05"),
    ("Dossier 88120 34000 MONTPELLIER 12", "Dossier 88121 34000 MONTPELLIER 12"),
    ("BIC : BERTRAND", "BIC : ISABELLE"),
    ("Billet No42 12.05.2026 20h", "Billet No43 12.05.2026 20h"),
    ("TVA FR40 303 265 045 DURAND LEA 88120", "TVA FR40 303 265 045 MOREAU LEO 88121"),
    ("BIC :          CAROLINE DURAND", "BIC :          NATHALIE DURAND"),
    ("88120 21000 33612345678 12", "88121 34000 33698765432 14"),
    ("Client : Camille Durand", "Client : Camille"),
    ("Client : Camille", "Client : Camille Durand"),
    ("Retour : -", "Retour : 12/06/2026"),
    ("Remis à [Camille Durand]", "Remis à [Sacha Morel]"),
], ids=["number", "date", "month", "year", "short month", "receipt", "ticket", "address", "comma", "particle", "phone", "day", "dot",
        "name after an IBAN", "short name after an IBAN",
        "name after a VAT number", "number before the currency", "surface", "weight after a price",
        "currency between two numbers", "dot after a number", "hours", "nights", "day after a price", "town",
        "name after BIC", "No for number", "VAT number in groups", "name in the column after BIC",
        "row of numbers", "name cut short", "name longer",
        "blank filled in", "name in brackets"])
def test_other_document_of_a_series_is_not_an_earlier_version(tmp_path, old, new):
    """Two invoices or payslips of one person, cut to one page: the amounts differ too."""
    page = [*_lines()[:1], *_lines()[2 if "Facture" in old else 1:], old]
    other = [line.replace("1 200,00", "1 350,00") for line in page[:-1]] + [new]
    [flag] = _codes(tmp_path, _cut_to_last(other, page))
    assert (flag.code, flag.details["count"]) == ("STRUCT_HIDDEN_PAGE", 1)


@pytest.mark.parametrize("old, new", [
    ("Code BIC/SWIFT : AGRIFRPP", "Code BIC/SWIFT : DEUTDEFF"),
    ("BIC: AGRIFRPPXXX", "BIC: BNPAFRPPXXX"),
    ("TVA FR40303265045 IBAN BE68 5390 0754 7034", "TVA FR40303265045 IBAN BE71 0961 2345 6769"),
    ("RIB 30006 00001 12345678901 89", "RIB 30004 00831 00001234567 55"),
    ("Net à payer 950,00 €", "Net à payer 1 950,00 €"),
    ("Total due 200.00 USD", "Total due 900.00 USD"),
    ("Total due $ 200.00", "Total due $ 900.00"),
    ("Total due 1,200.00", "Total due 9,200.00"),
    ("Montant 950,00 HT", "Montant 990,00 HT"),
    ("Net 950,00 Euros", "Net 990,00 Euros"),
    ("Net 950,00 EUR 12/06/2026", "Net 990,00 EUR 12/06/2026"),
    ("Remise -150,00 EUR", "Remise -950,00 EUR"),
    ("IBAN FR76-3000-6000-0112-3456-7890-189", "IBAN DE89-3704-0044-0532-0130-00"),
    ("FR76    3000    6000    0112    3456    7890    189", "DE89    3704    0044    0532    0130    00"),
    ("Soit neuf cent cinquante euros", "Soit deux mille cinquante euros"),
    ("Soit neuf euros et vingt centimes", "Soit neuf euros et trente centimes"),
], ids=["bic", "bic 11", "iban after a VAT number", "rib", "euros", "currency after", "currency before",
        "thousands", "no currency", "currency in full", "date after the currency", "negative",
        "iban with dashes", "iban in boxes", "words", "cents"])
def test_account_or_amount_changed_alone_is_an_earlier_version(tmp_path, old, new):
    [flag] = _codes(tmp_path, _unlisted(_lines() + [old], shown=_lines() + [new]))
    assert flag.code == "STRUCT_OTHER_PAGE_VERSION"


@pytest.mark.parametrize("old, new", [
    (["Prime 0,00 EUR", "Net 1 250,00 EUR"], ["Prime 500,00 EUR", "Net 1 750,00 EUR"]),
    (["Net 350,00 EUR", "Soit cent euros"], ["Net 950,00 EUR", "Soit neuf cent euros"]),
], ids=["zero", "words"])
def test_amount_filled_in_or_made_longer_is_still_an_amount(tmp_path, old, new):
    [flag] = _codes(tmp_path, _unlisted(_lines() + old, shown=_lines() + new))
    assert flag.code == "STRUCT_OTHER_PAGE_VERSION"


def test_amount_with_a_no_break_space_is_read():
    """French invoices write the thousands with U+202F, which Python calls not printable."""
    def words(total):
        line = ["Facture", "du", "mois", "de", "mai", "Total", "TTC", total, "EUR"]
        return [(40 * place, 0, 40 * place + 30, 10, text) for place, text in enumerate(line)]
    _, found, other, _ = page_changes(words("1\u202f200,00"), [words("9\u202f200,00")], [MAX_WORK])
    assert not other and [(change["old"], change["new"]) for change in found] == [("1\u202f200,00", "9\u202f200,00")]


@pytest.mark.parametrize("blank", ["{{client}}", "[NOM]", "________"])
def test_model_to_fill_in_is_not_an_earlier_version(tmp_path, blank):
    old = [line.replace("Exemple Conseil SARL", blank) for line in _lines()]
    assert _codes(tmp_path, _loose(old, _lines())) == []


def test_iban_group_that_looks_like_a_year_stays_a_value(tmp_path):
    [flag] = _codes(tmp_path, _unlisted(_lines("FR14 2004 1010 0505 0001 3M02 606"),
                                        shown=_lines("FR07 2023 1010 0505 0001 3M02 606")))
    assert flag.code == "STRUCT_OTHER_PAGE_VERSION"


def test_account_with_wrong_control_digits_is_not_read_as_an_account(tmp_path):
    """Nothing tells it from a reference of the same length: no proof, the page is still reported."""
    [flag] = _codes(tmp_path, _unlisted(_lines(), shown=_lines("FR76 3000 6000 0112 3456 7890 180")))
    assert flag.code == "STRUCT_HIDDEN_PAGE"


def _mail(data: bytes) -> bytes:
    return b"Subject: facture\r\nContent-Transfer-Encoding: binary\r\n\r\n" + data


def _stored_zip(data: bytes) -> bytes:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as packed:
        packed.writestr("facture.pdf", data)
    return archive.getvalue()


@pytest.mark.parametrize("wrap", [bytes, _mail, _stored_zip], ids=["pdf", "mail", "zip"])
@pytest.mark.parametrize("compress", [False, True])
def test_earlier_invoice_attached_uncompressed_is_silent(tmp_path, compress, wrap):
    """The objects of the attached file have the same numbers as those of this one."""
    doc = _document(_lines())
    stream, spec = doc.get_new_xref(), doc.get_new_xref()
    doc.update_object(stream, "<</Type/EmbeddedFile>>")
    doc.update_stream(stream, wrap(_pdf(_lines(NEW, number="2026-0998"))), compress=compress)
    doc.update_object(spec, f"<</Type/Filespec/F(avant.pdf)/EF<</F {stream} 0 R>>>>")
    doc.xref_set_key(doc.pdf_catalog(), "AF", f"[{spec} 0 R]")
    assert _codes(tmp_path, doc.tobytes()) == []


def test_number_with_digits_added_in_front_is_another_value(tmp_path):
    old = [line.replace("1 200,00", "200,00") for line in _lines()]
    [flag] = _codes(tmp_path, _unlisted(old, shown=_lines()))
    assert flag.code == "STRUCT_OTHER_PAGE_VERSION"
    assert (flag.details["old_value"], flag.details["new_value"]) == ("200,00", "1 200,00")


def test_quantity_added_in_another_column_is_text_only_added(tmp_path):
    old = [line.replace("1 200,00", "200,00") for line in _lines()]
    page = [line.replace("200,00", "3          200,00") if "Total" in line else line for line in old]
    assert _codes(tmp_path, _unlisted(old, shown=page)) == []


def test_blank_pages_and_copies_are_not_hidden_pages(tmp_path):
    assert _codes(tmp_path, _cut_to_last([], [], [], _lines())) == []
    assert _codes(tmp_path, _cut_to_last(*[_lines()] * 4)) == []


def test_many_versions_of_a_page_are_a_batch(tmp_path):
    """Vouchers on one model, where neither a name nor a date nor a number tells them apart."""
    pages = [_lines()[2:] + [f"Bon d'une valeur de {n}0,00 EUR"] for n in range(2, 6)]
    [flag] = _codes(tmp_path, _cut_to_last(*pages))
    assert (flag.code, flag.details["count"]) == ("STRUCT_HIDDEN_PAGE", 3)
