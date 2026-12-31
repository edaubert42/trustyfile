"""What a generator prints when a value is missing. Every document here is made up."""

import time
from types import SimpleNamespace

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.kind_sentences import SENTENCES
from src.modules.visual.leftovers import CODE, KINDS, check_leftovers


def _found(*pages: str) -> list[tuple[str, str]]:
    return [(flag.details["kind"], flag.details["found"])
            for flag in check_leftovers(SimpleNamespace(text_by_page=list(pages)))]


def _pdf(tmp_path, *rows: str) -> str:
    """A page with one row per text, its cells cut by "|"."""
    path = tmp_path / "file.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        for i, row in enumerate(rows):
            for j, cell in enumerate(row.split("|")):
                page.insert_text((50 + 130 * j, 80 + 20 * i), cell, fontsize=11)
        doc.set_metadata({"producer": "Acme Letters 3"})        # with no name, the origin is to check
        doc.save(path)
    return str(path)


@pytest.mark.parametrize("page, kind, found", [
    ("Virement\nnull\n1 250,00", "empty_value", "null"),
    ("Référence : undefined", "empty_value", "undefined"),
    ("Bonjour undefined,", "empty_value", "undefined"),
    ("TVA\nNaN €", "empty_value", "NaN"),
    ("Total\n#REF!", "empty_value", "#REF!"),
    ("3 rue Haute\n«Adresse_2»\n35000 Rennes", "template_field", "Adresse_2"),
    ("Madame «Prénom» «Nom»,", "template_field", "Prénom"),
    ("Dear {{ client.name }},", "template_field", "client.name"),
    ("Total : ${total_ttc}", "template_field", "total_ttc"),
    ("gérant de [Nom de\nvotre entreprise]", "template_field", "Nom de votre entreprise"),
    ("[Your Company Name]", "template_field", "Your Company Name"),
    ("Conditions : Lorem ipsum\ndolor sit amet", "filler", "Lorem ipsum dolor"),
    ("Image 'C:/docs/logo.png' not found.", "missing_image", "Image 'C:/docs/logo.png' not found."),
    ("Image not found or type unknown", "missing_image", "Image not found or type unknown"),
    ("Loyer : 1 745,00 ?\nCharges 68,00 ?", "lost_euro", "1 745,00 ?"),
    ("Son salaire brut s'élève à :\n3 148,00 ?", "lost_euro", "3 148,00 ?"),
    ("Facture (PROV14)", "draft_number", "(PROV14)"),
    ("reÃ§u nÂ° 7, le 14 dÃ©cembre", "broken_accents", "reÃ§u"),
])
def test_a_leftover_is_quoted(page, kind, found):
    assert _found("Page 1", page) == [(kind, found)]


@pytest.mark.parametrize("page", [
    "La clause est null et non avenue.",
    "This transfer shall be\nnull\nand void.",
    "Betrag in Buchstaben\neins\nzwei\nnull",               # 120, digit by digit
    "Génotype\nGSTM1 : null",
    "1 Nan fromage\n3,50",
    "Votre compte «marie_75» est actif.",
    "Pièces jointes : «Releve_2026», «Attestation_CAF»",
    "Cochez la case «Nom», puis «Adresse»",
    "né à [Ville], demeurant [Adresse]\nla société [Société]",      # a judgment without the names
    "[Localité 3], [Adresse 1]",
    "[Company stamp]\n[nom illisible]\n[Montant en lettres]",       # a sworn translation
    "[adresse masquée]\n[Name withheld]\n[address omitted]",
    "[email protected]",
    "{{s1|signature|180|60}}\n{{signature}}\n{{date}}\n{{client_signature}}",   # where to sign, for an e-signature service
    "Chemin : ${JAVA_HOME}",
    "Nous remplaçons le lorem ipsum par vos textes.",
    "Le faux texte\nLorem ipsum dolor sit amet",
    "Image non disponible\nImage not available\nImage not found when I open the app",
    "Avez-vous bien reçu notre virement de\n50,00 ?",
    "BROUILLON - Facture (PROV3)",
    "Module (PROV101)",
    "M. JosÃ© Lefort\n3 allÃ©e de l'Ã‰glise",               # the customer's name came broken from elsewhere
    "«CAFÉ», NAÇÃO, IRMÃ",
])
def test_an_honest_look_alike_is_silent(page):
    assert _found(page) == []


@pytest.mark.parametrize("rows, found", [
    (["12/11/2026|Garage|######", "Total|######|2 322,54"], "######"),
    (["########|Garage|45,00"], "########"),
    (["TOTAL 45,00", "##########", "TICKET DU 12/11/2026", "##########"], None),    # separators
    (["####|DUPLICATA|####", "12,00"], None),                                       # a frame
    (["45,00", "Carte|########|0042 VISA"], None),                                  # a hidden card number
    (["Carte|####|####|####|1234", "45,00"], None),
])
def test_a_narrow_column_is_a_cell_of_a_row(tmp_path, rows, found):
    flags = check_leftovers(extract_pdf_data(_pdf(tmp_path, *rows)))
    assert [flag.details["found"] for flag in flags] == ([found] if found else [])


def test_a_draft_that_says_so_on_another_page_is_silent():
    assert _found("Facture (PROV14)", "Facture provisoire") == []


def test_a_technical_text_may_explain_them():
    page = "Documentation technique de l'API\nendpoint, json, payload, schema\nVille :\nnull\n{{ client.name }}"
    assert _found(page) == []
    assert _found("Ville :\nnull\n{{ client.name }}") != []


@pytest.mark.parametrize("page, found", [("Dear undefined,", "undefined"), ("Total\nNaN €", "NaN")])
def test_the_word_void_elsewhere_does_not_hide_a_leftover(page, found):
    terms = "The warranty is void if the seal is broken.\nAny other agreement is\nnull\nand void."
    assert _found(terms, page) == [("empty_value", found)]


def test_every_kind_has_its_sentence():
    assert SENTENCES[CODE].keys() == {*KINDS, "broken_accents", "lost_euro", "narrow_column"}


@pytest.mark.parametrize("page", ["12,00 ?\n" * 50_000, "null " * 100_000, "[nom" + " a" * 200_000, "{{ a_" * 100_000,
                                  "Ã©a " * 100_000, "1 " * 200_000, "image '" + "a" * 400_000, "facture (" * 50_000,
                                  "«nom_" * 100_000])
def test_a_hostile_page_is_read_fast(page):
    start = time.perf_counter()
    _found(page)
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize("line, band", [("«Adresse_2»", "REVIEW"), ("Bâtiment B", "GENUINE")])
def test_a_leftover_asks_for_a_check(tmp_path, line, band):
    path = _pdf(tmp_path, "Banque des Falaises", "Madame Ondine Marchal", "3 rue Haute", line, "35000 Rennes",
                "Votre demande de prêt a reçu un accord de principe de notre comité.",
                "Cet accord est valable trois mois à compter de ce jour.")
    assert TrustyFileAnalyzer().analyze(path).band == band
