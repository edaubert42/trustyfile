"""Tests for the keyword document-type classifier (audit item 24)."""
import time

import fitz
import pytest

from src.document_type import DECLARABLE_TYPES, detect_document_type


class FakePDFData:
    def __init__(self, text: str):
        self.text_by_page = [text]


def test_clear_winner_classifies():
    text = "facture total ttc tva iban montant dû"
    assert detect_document_type(FakePDFData(text)) == "invoice"


def test_tie_returns_unknown():
    """3 invoice keywords vs 3 certificate keywords -> ambiguous -> unknown.

    Previously max() silently took the first dict key (audit item 24: the
    docstring promised tie->unknown; now the code delivers it).
    """
    text = ("facture iban échéance "                       # 3 invoice hits
            "certificat certifie que homologation")        # 3 certificate hits
    assert detect_document_type(FakePDFData(text)) == "unknown"


# Over 120 characters, so the keywords that follow sit outside the title area
_FILLER = "Bonjour, veuillez trouver ci-dessous les informations demandées lors de notre " \
          "échange de la semaine dernière, comme convenu ensemble. "


def test_below_min_keywords_unknown():
    assert detect_document_type(FakePDFData(_FILLER + "facture tva")) == "unknown"


def test_empty_text_unknown():
    assert detect_document_type(FakePDFData("")) == "unknown"


# --- Pattern signals (PATTERNS) ---------------------------------------------

# Visible text of a real restaurant invoice typed in Word (2026-11-12). It
# never says "facture" and has no "total" line, so keywords alone found 2
# signals ("tva", "siret") and it fell into "unknown".
REPAS_DE_GROUPE = (
    "3,rue Saint-Saëns 29 200 BREST Siret : 789397759 00018 "
    "IRD Délégation Régionale Occitanie Numéro de Siret : 18000602500134 "
    "Numéro de TVA intracommunautaire : FR75180006025 "
    "FC A21012026 REPAS DE GROUPE du 21 JANVIER 2026 "
    "15 repas complets 375.14 Euros HT 10 % 293.25 euros TVA 10% 29.33 euros "
    "KERRAC'H SOCIETE sarl - RCS BREST B 789 397 759 - siege 3, rue Saint Saens"
)


def test_invoice_without_the_word_facture_is_an_invoice():
    assert detect_document_type(FakePDFData(REPAS_DE_GROUPE)) == "invoice"


def test_ht_inside_a_word_is_not_a_signal():
    # "light", "https", "night" contain "ht"; only "siret" and "tva" count
    text = "https://example.org light night siret tva"
    assert detect_document_type(FakePDFData(text)) == "unknown"


def test_amount_and_legal_form_alone_do_not_make_an_invoice():
    # A tax or legal notice can quote euros and name a SAS: 2 signals, not 3
    text = "Le loyer est de 1 200,00 euros, versé à la société Exemple SAS."
    assert detect_document_type(FakePDFData(text)) == "unknown"


_UK_PUB = ("The Crown Pub Ltd 12 High Street London. Group dinner 21 January 2026. "
           "15 set menus £375.14 Net £312.62 VAT 20% £62.52. "
           "Registered in England No 01234567. VAT Reg No GB123456789")


def test_english_receipt_without_the_word_invoice_is_an_invoice():
    # No word "invoice", but a bill number: the invoice identity
    assert detect_document_type(FakePDFData("Bill No 4471 " + _UK_PUB)) == "invoice"


# --- Invoice identity (word or number) ---------------------------------------

def test_accounting_signals_without_word_or_number_are_not_an_invoice():
    # VAT, amounts, Ltd, register: also a price grid. No identity -> unknown
    assert detect_document_type(FakePDFData(_UK_PUB)) == "unknown"


def test_price_grid_is_not_an_invoice():
    text = ("1 août 2025 Electricité - Option tarifaire Base. Abonnement mensuel (€) "
            "Prix HT 12,50 € TVA 20% 2,50 €. TotalEnergies SA RCS Nanterre 542 051 180")
    assert detect_document_type(FakePDFData(text)) == "unknown"


def test_invoice_number_without_the_word_facture_is_enough():
    assert detect_document_type(FakePDFData(REPAS_DE_GROUPE)) == "invoice"
    assert "facture" not in REPAS_DE_GROUPE.lower()


def test_us_bill_with_sales_tax_is_an_invoice():
    text = "Acme Supplies LLC. Bill 2026-118. 3 widgets $120.00 Sales tax 8.25% $9.90"
    assert detect_document_type(FakePDFData(text)) == "invoice"


def test_vat_inside_a_word_is_not_a_signal():
    # "private", "elevator", "activate" contain "vat"; "incl" is not "inc"
    text = "private elevator activate incl. siret tva"
    assert detect_document_type(FakePDFData(text)) == "unknown"


# --- Whole-word keywords, titles (2026-11-12 rework) -------------------------

def test_short_keyword_inside_a_word_does_not_count():
    # "api" in "rapide", "rest" in "restaurant", "table" in "acceptable"
    text = _FILLER + "un paiement rapide au restaurant, un prix acceptable, figure"
    assert detect_document_type(FakePDFData(text)) == "unknown"


def test_keyword_listed_in_two_languages_counts_once():
    # "attestation" is in the French and the English list
    text = _FILLER + "attestation attestation bonne foi"
    assert detect_document_type(FakePDFData(text)) == "unknown"


def test_verb_avoir_is_not_a_credit_note():
    text = _FILLER + "vous devez avoir une facture et un siret"
    assert detect_document_type(FakePDFData(text)) == "unknown"
    assert detect_document_type(FakePDFData(_FILLER + "Avoir n° 12 facture siret")) == "invoice"


def test_title_plus_one_keyword_classifies():
    text = "ATTESTATION D'ASSURANCE La compagnie certifie garantir M. Dupont. " + _FILLER \
           + "je soussigné"
    assert detect_document_type(FakePDFData(text)) == "attestation"


def test_document_that_names_itself_is_classified():
    # Title word ("facture", also a keyword) + title bonus = the 3-point minimum
    assert detect_document_type(FakePDFData("FACTURE " + _FILLER)) == "invoice"


def test_short_paper_is_named_by_its_heading():
    page = "Agence Exemple\n" + _FILLER + "\n{}\nLoyer : 690,00"
    assert detect_document_type(FakePDFData(page.format("QUITTANCE DE LOYER"))) == "attestation"
    # A sentence that quotes one is not a heading
    assert detect_document_type(FakePDFData(page.format("Quittance de loyer à fournir."))) == "unknown"


def test_received_in_a_letter_opening_is_not_a_title():
    text = "Nous avons bien reçu votre courrier du 3 mars. " + _FILLER
    assert detect_document_type(FakePDFData(text)) == "unknown"


def test_title_beats_keywords_quoted_from_another_genre():
    # A technical spec that describes invoice fields
    text = ("Spécifications Techniques Date : 17/06/2024 interopérabilité " + _FILLER
            + "facture numéro de facture")
    assert detect_document_type(FakePDFData(text)) == "technical"


# --- Bank statements and official records (2026-11-13) ----------------------
# Both were "unknown" (capped at REVIEW) instead of an issued type: a known
# forged driving-licence record stayed REVIEW 73.

def test_english_bank_statement_is_a_bank_statement():
    text = ("Customer service information " + _FILLER + "Your Regular Checking "
            "Account summary Beginning balance on July 31 $54.11 Deposits and other "
            "additions 0.00 Withdrawals and other subtractions Ending balance $54.11")
    assert detect_document_type(FakePDFData(text)) == "bank_statement"


_BANK_FOOT = "BANQUE EXEMPLE SA RCS PARIS 732 829 320 N° TVA FR44732829320 IBAN BIC TVA 20% facture HT TTC solde 12,00 EUR"


@pytest.mark.parametrize("text", [
    f"M. EXEMPLE\n1 rue Haute\n{_FILLER}\nRELEVE DE COMPTE\nSOLDE PRECEDENT 120,00\nNOUVEAU SOLDE 87,50\n{_BANK_FOOT}",
    f"{_FILLER}\nExtrait de vos comptes n° 3\nDate Valeur Débit Crédit\n03/02 12,00\n{_BANK_FOOT}",
    f"{_FILLER}\nDATE OPERATION DEBIT euros CREDIT euros\nSOLDE CREDITEUR AU 02.02.2026 120,00\nSOLDE DEBITEUR AU 02.03.2026 8,10\n{_BANK_FOOT}",
], ids=["name and balances", "name and columns", "columns and balances"])
def test_statement_whose_foot_reads_like_an_invoice(text):
    assert detect_document_type(FakePDFData(text)) == "bank_statement"


@pytest.mark.parametrize("line", ["Solde précédent 120,00\nNouveau solde 87,50", "Paid by debit or credit card", "RELEVE DE COMPTE joint"])
def test_invoice_with_one_sign_of_a_statement(line):
    text = f"{_FILLER}\nVotre facture\n{line}\nTotal HT 10,00 EUR TVA 20% Total TTC 12,00 EUR\nSIRET 732 829 320 00074"
    assert detect_document_type(FakePDFData(text)) == "invoice"


@pytest.mark.parametrize("text, kind", [
    (f"{_FILLER}\nATTESTATION\nJe soussigné, gérant de EXEMPLE SARL, certifie... SIRET TVA IBAN 500,00 EUR facture HT", "attestation"),
    (f"{_FILLER}\nATTESTATION D’HEBERGEMENT\nLa société atteste loger... SIRET TVA IBAN 500,00 EUR facture HT", "attestation"),
    ("EXTRAIT KBIS\nImmatriculation principale au registre du commerce et des sociétés\nLe greffe SARL 1 000,00 EUR RCS", "official_record"),
    ("DIRECTION GENERALE DES FINANCES PUBLIQUES\nCFE 2026 mise en recouvrement\nSIRET 1 200,00 EUR SARL", "tax_document"),
    (f"URSSAF\n{_FILLER}\nCotisations et contributions sociales SIRET TVA 1 200,00 EUR HT SARL solde", "tax_document"),
    (f"ATTESTATION DE REGULARITE\n{_FILLER}\nbonne foi finances publiques impots.gouv.fr numéro fiscal", "attestation"),
    ("Urssaf\nDéclaration de cotisations\nCotisations sociales SIRET 1 200,00 EUR SARL", "tax_document"),
])
def test_french_official_papers(text, kind):
    assert detect_document_type(FakePDFData(text)) == kind


def test_words_of_a_gentle_kind_keep_their_accents():
    text = f"{_FILLER}\nRéférences : dossier 12\nLe résumé de vos droits\nFigure 1"       # not "references", "resume"
    assert detect_document_type(FakePDFData(text)) == "unknown"


def test_title_of_a_gentle_kind_does_not_break_a_tie():
    text = f"CONDITIONS GÉNÉRALES\n{_FILLER}\nfacture total ttc tva mentions légales"
    assert detect_document_type(FakePDFData(text)) == "unknown"


def test_title_of_a_gentle_kind_keeps_its_accents():
    text = f"CONDITIONS GENERALES\n{_FILLER}\nArticle 1\nArticle 2"
    assert detect_document_type(FakePDFData(text)) == "unknown"


def test_attestation_named_in_a_sentence_is_not_the_document():
    text = f"{_FILLER}\nLe client certifie avoir joint son attestation de TVA.\nfacture total ttc tva iban montant dû"
    assert detect_document_type(FakePDFData(text)) == "invoice"


def test_french_bank_statement_is_a_bank_statement():
    text = ("RELEVÉ DE COMPTE n° 11 du 01/10/2026 au 31/10/2026 " + _FILLER
            + "Date d'opération Date de valeur Libellé Débit Crédit "
            "Ancien solde 1 204,10 Nouveau solde créditeur 980,55")
    assert detect_document_type(FakePDFData(text)) == "bank_statement"


def test_invoice_with_bank_details_stays_an_invoice():
    # Payment details at the foot of an invoice name an account, not a statement
    text = ("FACTURE n° FA-2026-118 " + _FILLER + "Total HT 100,00 € TVA 20% "
            "Total TTC 120,00 € Titulaire du compte : ACME SARL Numéro de compte 0001")
    assert detect_document_type(FakePDFData(text)) == "invoice"


def test_driving_licence_record_is_an_official_record():
    text = ("1/5 Relevé d'information intégral (RII) du permis de conduire " + _FILLER
            + "système national des permis de conduire solde de points Numéro (NEPH)")
    assert detect_document_type(FakePDFData(text)) == "official_record"


def test_subject_line_names_a_letter_as_an_attestation():
    # France Travail letter: the address block pushes "Objet" past the title area
    text = ("KCX2 FT56 Page 1/1 M. DUPONT JEAN 1 RUE DE LA PAIX 75002 PARIS " + _FILLER
            + "Objet : Attestation Monsieur DUPONT, France Travail certifie que vous "
            "avez été admis au bénéfice de l'allocation.")
    assert detect_document_type(FakePDFData(text)) == "attestation"


def test_subject_line_on_a_later_page_is_not_a_title():
    pages = FakePDFData(_FILLER + "nous restons à votre disposition")
    pages.text_by_page.append("Annexe Objet : Attestation de la banque")
    assert detect_document_type(pages) == "unknown"


# --------------------------------------------------------------------------
# Declared type (upload form and API)
# --------------------------------------------------------------------------


def test_declarable_types_are_all_issued_genres():
    # The safety rule of the picker: declaring a type may only bring the
    # strict rules of issued documents, never the leniency of an article.
    from src.document_type import DECLARABLE_TYPES
    from src.scoring.modification import ISSUED_DOCUMENT_TYPES

    assert set(DECLARABLE_TYPES) <= ISSUED_DOCUMENT_TYPES


def _plain_pdf(tmp_path) -> str:
    import fitz

    path = str(tmp_path / "doc.pdf")
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Bonjour, voici le document demandé.")
    doc.save(path)
    doc.close()
    return path


def test_declared_type_replaces_the_detection(tmp_path):
    from src.analyzer import TrustyFileAnalyzer

    path = _plain_pdf(tmp_path)
    analyzer = TrustyFileAnalyzer(enable_external=False)
    assert analyzer.analyze(path).document_type == "unknown"
    assert analyzer.analyze(path, document_type="payslip").document_type == "payslip"


def test_undeclarable_type_falls_back_to_the_detection(tmp_path):
    from src.analyzer import TrustyFileAnalyzer

    path = _plain_pdf(tmp_path)
    result = TrustyFileAnalyzer(enable_external=False).analyze(path, document_type="scientific")
    assert result.document_type == "unknown"


def test_legal_terms_at_the_foot_of_an_invoice_do_not_change_its_type():
    invoice = "FACTURE N° FA-2026-7\nSIRET 1\nTotal HT 100,00 €\nTVA 20 % 20,00 €\nTotal TTC 120,00 €\nIBAN\nÉchéance\n"
    terms = ("notice d'information conditions générales mentions légales règlement intérieur modalités en vigueur "
             "préambule cgu cgv article 1 article 2 conformément terms and conditions legal notice privacy policy")
    assert detect_document_type(FakePDFData(invoice + terms)) == "invoice"


def test_identity_paper_declared_as_an_invoice_keeps_its_mrz_checks(tmp_path):
    """The document number does not match its check digit, whatever type is declared."""
    from src.analyzer import TrustyFileAnalyzer

    doc = fitz.open()
    lines = ["PASSEPORT", "Nom : ERIKSSON", "Nationalité : UTO", "Date de naissance : 12/08/1974",
             "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", "L898902C35UTO7408122F1204159ZE184226B<<<<<10"]
    page = doc.new_page()
    for number, line in enumerate(lines):
        page.insert_text((40, 80 + 24 * number), line, fontname="cour", fontsize=11)
    path = str(tmp_path / "passport.pdf")
    doc.save(path)
    result = TrustyFileAnalyzer(enable_external=False).analyze(path, document_type="invoice")
    assert "MRZ_DOC_NUMBER_CHECK_FAIL" in [flag.code for module in result.modules for flag in module.flags]


def test_no_type_the_uploader_can_choose_lightens_a_flag():
    from src.scoring.weights import DOC_TYPE_CODE_MULTIPLIERS

    assert not set(DECLARABLE_TYPES) & set(DOC_TYPE_CODE_MULTIPLIERS)


def test_scan_declared_as_an_invoice_stays_blind_with_an_mrz_on_it(tmp_path, monkeypatch):
    """A scanned invoice with the copy of a passport: the MRZ says nothing of the invoice."""
    from src import analyzer as analyzer_module
    from src.models import ModuleResult

    monkeypatch.setattr(analyzer_module, "is_likely_identity_doc", lambda pdf_data: True)
    monkeypatch.setattr(analyzer_module, "analyze_identity", lambda pdf_data: ModuleResult(
        module="identity", flags=[], score=100, confidence=1.0, details={"mrz_found": True}))
    pixels = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 400, 600), False)
    pixels.clear_with(240)
    doc = fitz.open()
    doc.new_page().insert_image((0, 0, 595, 842), pixmap=pixels, keep_proportion=False)
    path = str(tmp_path / "scan.pdf")
    doc.save(path)
    analyzer = analyzer_module.TrustyFileAnalyzer(enable_external=False)
    assert analyzer.analyze(path, document_type="invoice").band == "UNVERIFIABLE"
    assert analyzer.analyze(path).band != "UNVERIFIABLE"          # taken for an identity paper


def test_undeclared_id_scan_with_a_hidden_text_copy_keeps_the_mrz_exemption(tmp_path, monkeypatch):
    """Detected "unknown", text under the picture, MRZ read by OCR: readable."""
    from src import analyzer as analyzer_module
    from src.models import ModuleResult

    monkeypatch.setattr(analyzer_module, "is_likely_identity_doc", lambda pdf_data: True)
    monkeypatch.setattr(analyzer_module, "analyze_identity", lambda pdf_data: ModuleResult(
        module="identity", flags=[], score=100, confidence=1.0,
        details={"mrz_found": True, "mrz_source": "ocr"}))
    pixels = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 400, 600), False)
    pixels.clear_with(240)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image((0, 0, 595, 842), pixmap=pixels, keep_proportion=False)
    for number in range(8):
        page.insert_text((40, 80 + 24 * number), "lorem ipsum dolor sit amet consectetur", render_mode=3)
    path = str(tmp_path / "scan.pdf")
    doc.save(path)
    analyzer = analyzer_module.TrustyFileAnalyzer(enable_external=False)
    assert "coverage" not in [module.module for module in analyzer.analyze(path).modules]
    declared = analyzer.analyze(path, document_type="invoice")
    assert "coverage" in [module.module for module in declared.modules]


@pytest.mark.parametrize("foot", [
    "Attestation employeur\nL'employeur certifie exact ce bulletin",
    "Ancien solde 1 Nouveau solde 2 débit crédit",
    "Cotisations et contributions sociales\nCode de la sécurité sociale\nImpôt sur le revenu\nRevenus",
])
def test_a_payslip_keeps_its_checks_whatever_is_written_at_its_foot(foot):
    text = "BULLETIN DE PAIE\nSalaire de base 2000,00\nNet imposable 1600,00\n" + foot
    assert detect_document_type(FakePDFData(text)) == "payslip"


def test_a_payslip_without_its_name_is_not_an_urssaf_notice():
    text = ("Salaire brut\nNet imposable\nNet social\nMatricule 12\nCotisations et contributions\n"
            "Cotisations sociales\nContributions sociales\nCode de la sécurité sociale")
    assert detect_document_type(FakePDFData(text)) == "payslip"


@pytest.mark.parametrize("text, kind", [
    ("Facture\nTotal TTC 88,00 € TVA 10%\nAttestation de TVA à retourner\nJe soussigné certifie", "invoice"),
    ("Facture mobile\nRelevé des opérations\nAncien solde 10 €\nNouveau solde 20 €\nTotal TTC 20 € TVA 20%", "invoice"),
    ("Documentation technique API\nendpoint JSON XML\nAttestation de vigilance\nLe service certifie", "technical"),
    (_FILLER + "\nEntreprise certifiée\nAttestation de conformité gaz", "unknown"),
    ("CONTRAT\nSociété immatriculée au registre du commerce et des sociétés, greffe du tribunal", "unknown"),
], ids=["VAT attestation", "phone bill", "guide", "certified company", "contract"])
def test_words_of_another_paper_do_not_change_the_kind(text, kind):
    assert detect_document_type(FakePDFData(text)) == kind


@pytest.mark.parametrize("text, kind", [
    ("AVIS DE TAXES FONCIÈRES 2026\nNuméro fiscal", "tax_document"),
    ("Relevé - Compte Courant\nDate Débit Crédit", "bank_statement"),
    ("Greffe du Tribunal de Commerce de Paris\n1 quai de la Corse\nExtrait Kbis", "official_record"),
])
def test_other_french_titles(text, kind):
    assert detect_document_type(FakePDFData(text)) == kind


def test_a_page_of_blank_lines_is_read_fast():
    start = time.perf_counter()
    detect_document_type(FakePDFData("\n" * 50_000 + "x"))
    assert time.perf_counter() - start < 5
