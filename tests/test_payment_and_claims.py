"""What a page says about payment and signature, against the rest of the file (issue #131)."""

import time

import fitz
import pytest

from src.analyzer import TrustyFileAnalyzer
from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.content import check_foreign_iban
from src.modules.visual.payment_qr import Transfer, check_payment_qr, parse_payment_qr
from src.modules.structure.signatures.claim import check_signature_claim, find_signature_claim
from src.modules.structure import analyze_structure
from src.modules.visual import analyze_visual
from tests.test_qr_extraction import _make_pdf_with_qr

IBAN = "FR76 3000 6000 0112 3456 7890 189"
OTHER = "FR03 3000 4028 3700 0105 4321 944"
LITHUANIA = "LT68 3250 0001 1101 0010"


def _payload(iban=IBAN, amount="EUR1200.00", version="002"):
    return f"BCD\n{version}\n1\nSCT\nBNPAFRPPXXX\nATELIER NOVALIS SAS\n{iban}\n{amount}\n\nFA-2026-1042"


def _codes(flags):
    return [flag.code for flag in flags]


# =============================================================================
# Payment QR code
# =============================================================================

@pytest.mark.parametrize("payload", [
    _payload(version="003"),
    _payload(iban="FR76 3000 6000 0112 3456 7890 188"),     # wrong check digits
    _payload(iban="ZZ76 3000 6000 0112 3456 7890 189"),
    _payload(iban=""),
    "BCD\n002\n1\nSCT",
    "bcd\n002\n1\nSCT\n\nNOVALIS\n" + IBAN,
    "https://pay.example.com",
    "",
])
def test_not_a_payment_code(payload):
    assert parse_payment_qr(payload) is None


@pytest.mark.parametrize("payload, amount", [
    (_payload(amount=""), None),
    (_payload(amount="USD12.00"), None),
    (_payload(amount="EUR12"), "12.00"),
    (_payload().replace("\n", "\r\n"), "1200.00"),
])
def test_amount_of_a_payment_code(payload, amount):
    transfer = parse_payment_qr(payload)
    assert transfer.iban == IBAN.replace(" ", "")
    assert (transfer.amount and str(transfer.amount)) == amount


@pytest.mark.parametrize("text, expected", [
    (f"Total TTC 1 200,00 EUR\nIBAN : {OTHER}", ["VISUAL_QR_EPC_IBAN_MISMATCH"]),
    (f"Total TTC 4 200,00 EUR\nIBAN : {IBAN}", ["VISUAL_QR_EPC_AMOUNT_MISMATCH"]),
    (f"Total TTC 1 200,00 EUR\nIBAN : {IBAN}", []),
    (f"Total TTC 1.200,00 EUR\nIBAN : {OTHER}\nou {IBAN}", []),                 # two accounts
    ("Total TTC 1 200,00 EUR\nIBAN : FR76 XXXX XXXX XXXX 189", []),             # masked
    (f"Total TTC 2 000,00 EUR\nReste à payer : 1200 €\nIBAN : {IBAN}", []),     # a deposit was paid
    (f"Total TTC 2 000,00 EUR\nReste à payer : 1 200€00\nIBAN : {IBAN}", []),
    (f"Total TTC 1.200,00 EUR\nIBAN : {IBAN}", []),
    (f"Total TTC\n1200\nTVA 200,00\nIBAN : {IBAN}", []),
    (f"Echéance 15/10/2026 1 200,00 EUR\nIBAN : {IBAN}", []),
    (f"Total TTC 41 200,00 EUR\nIBAN : {IBAN}", ["VISUAL_QR_EPC_AMOUNT_MISMATCH"]),     # a digit added
    (f"Total TTC 1 200 000,00 EUR\nIBAN : {IBAN}", ["VISUAL_QR_EPC_AMOUNT_MISMATCH"]),
    ("Scannez pour payer", []),                                                 # the page prints no amount
    ("FR76\n3000 6000\n0112 3456\n7890 189\n1 200,00 " + OTHER, []),            # cut in table cells
])
def test_page_against_the_payment_code(text, expected):
    assert _codes(check_payment_qr([(0, _payload())], text)) == expected


@pytest.mark.parametrize("total, printed", [
    ("4 200,00", False), ("4.200,00", False), ("4,200.00", False), ("200 500,00", False),
    ("1 234 200,00", False), ("4\xa0200,00", False), ("-4 200,00", False), ("2026 4 200,00", False),
    ("200,00", True), ("4\n200,00", True),                      # two lines: two numbers
    # after a year, a date, a time, another amount
    ("2026 200,00", True), ("15/10/2026 200,00", True), ("15.10.2026 200,00", True),
    ("15/10/26 200,00", True), ("15.10.26 200,00", True), ("12:30 200,00", True), ("2,50 200,00", True),
    ("..........200,00", True), ("200 TTC", True), ("€200.", True), ("200 net", True), ("200,50", False),
    ("4\u2009200,00", False), ("200,-", True), ("....200.", True), ("200.\u2013", True), ("1\u2009234\u2009200,00", False),
])
def test_a_piece_of_a_longer_amount_is_not_it(total, printed):
    flags = check_payment_qr([(0, _payload(amount="EUR200.00"))], f"Total TTC {total} EUR\nIBAN : {IBAN}")
    assert (not flags) is printed


@pytest.mark.parametrize("amount, line", [
    ("1200", "Net à payer 1200"), ("1200", "Amount due 1200"), ("1200", "Net à payer 1 200 avant le 15/10"),
    ("50", "Net à payer 50"), ("50", "Reste à régler : 50"), ("1200", "Montant dû 1200"),
    ("1200", "Loyer 1200"), ("1200", "Net 1200"), ("1200", "Montant net 1200"), ("50", "Montant net 50"),
    ("1200", "Amount due 1200 may be paid"), ("1200", "Total 1200 main d'œuvre"), ("1200", "Total 1200 / mois"),
    ("50", "Total 50 main d'œuvre"),
    ("1200", "Total 1200EUR"), ("50", "Total : 50EUR"), ("1200", "1200TTC"), ("50", "Reste 50€"),
    ("62.50", "Total 62,5 €"), ("2000", "Loyer mars 2000 TTC"), ("15", "€15 October 2026"),
    ("59.90", "Abonnement 59€90 mois"), ("850.12", "Total 850€12 mars 2026"), ("2000", "Loyer mars 2000,-"),
    ("20", "Amount due 20 may incur late fees"), ("20", "€20 may incur late fees"), ("20", "AMOUNT DUE 20 MAY BE PAID"),
    ("20", "Amount due 20 may be paid"), ("2000", "Loyer mars 2000,00 EUR"), ("2000", "Loyer mars 2000 EUR"),
    ("850.12", "Total 850,12 mars 2026"), ("59.90", "Abonnement 59,90 mois"), ("15", "Total 15,00 octobre"), ("200", "Remise 100 Total 200 net"),
])
def test_whole_amount_after_its_label(amount, line):
    assert check_payment_qr([(0, _payload(amount=f"EUR{amount}"))], f"Acompte 7,00\n{line}\nIBAN : {IBAN}") == []


@pytest.mark.parametrize("amount, page", [
    ("20", "TVA 20 % : 700,00\nTotal TTC 4 200,00"),
    ("15", "Le 15/10/2026\nTotal TTC 4 200,00"),
    ("2026", "Le 15/10/2026\nTotal TTC 4 200,00"),
    ("30", "Payable sous 30 jours\nTotal TTC 4 200,00"),
    ("30", "Terms: Net 30\nTotal TTC 4 200,00"),
    ("15", "Facture du 15 octobre 2026\nTotal TTC 4 200,00"),
    ("15", "Solde 15 octobre\nTotal TTC 4 200,00"),
    ("2026", "Le 15 octobre 2026\nTotal TTC 4 200,00"),
    ("15", "Payment due 15th October\nTotal TTC 4 200,00"),
    ("15", "Payment due 15-10-2026\nTotal TTC 4 200,00"),
    ("15", "Payment due 15 May\nTotal TTC 4 200,00"),
    ("15", "Payment due 15 May by bank transfer\nTotal TTC 4 200,00"),
    ("15", "Total TTC 4 200,00 € 15/10/2026\nTotal TTC 4 200,00"),
    ("30", "Total TTC 4 200,00 EUR 30 jours\nTotal TTC 4 200,00"),
    ("20", "TVA 20,00 %\nTotal TTC 4 200,00"),
    ("20", "TVA.....20,00 %\nTotal TTC 4 200,00"),
    ("15", "Payment due.....15 May\nTotal TTC 4 200,00"),
    ("15", "Payment due 15 may 2026\nTotal TTC 4 200,00"),
    ("15", "Payment due 15 May 2026\nTotal TTC 4 200,00"),
    ("2026", "October 15, 2026, due 2026-10-15\nTotal TTC 4 200,00"),
    ("189", "Total TTC 4 200,00"),                              # the last group of the IBAN
])
def test_a_rate_or_a_date_is_not_the_amount(amount, page):
    flags = check_payment_qr([(0, _payload(amount=f"EUR{amount}.00"))], f"{page} EUR\nIBAN : {IBAN}")
    assert _codes(flags) == ["VISUAL_QR_EPC_AMOUNT_MISMATCH"]


def test_a_date_with_dots_is_not_the_amount():
    flags = check_payment_qr([(0, _payload(amount="EUR15.10"))], f"Le 15.10.2026\nTotal 4 200,00 EUR\nIBAN : {IBAN}")
    assert _codes(flags) == ["VISUAL_QR_EPC_AMOUNT_MISMATCH"]


def test_thin_spaces_and_copies_of_the_code():
    codes = [(0, _payload()), (1, _payload())]
    assert check_payment_qr(codes, f"Total TTC 1\u2009200,00 EUR\nIBAN : {IBAN}") == []
    assert _codes(check_payment_qr(codes, f"Total TTC 1 200,00 EUR\nIBAN : {OTHER}")) == ["VISUAL_QR_EPC_IBAN_MISMATCH"]


def test_code_that_leaves_the_amount_open():
    assert check_payment_qr([(0, _payload(amount=""))], f"Total 50,00 EUR {IBAN}") == []


def test_real_qr_code_of_an_edited_invoice(tmp_path):
    """The account was replaced on the page: the document asks for a check."""
    path = tmp_path / "invoice.pdf"
    _make_pdf_with_qr(path, _payload(), f"FACTURE FA-2026-1042  Total TTC : 1 200,00 EUR  IBAN : {OTHER}")
    flag, = [f for f in analyze_visual(extract_pdf_data(str(path))).flags if "EPC" in f.code]
    assert (flag.code, flag.details["qr_iban"]) == ("VISUAL_QR_EPC_IBAN_MISMATCH", IBAN.replace(" ", ""))
    assert TrustyFileAnalyzer().analyze(str(path)).band == "REVIEW"


# =============================================================================
# French company paid only abroad
# =============================================================================

ISSUER = "ATELIER NOVALIS SAS\nSIRET : 552 081 317 00018   TVA intracommunautaire : FR03552081317\n"


@pytest.mark.parametrize("above", [
    "", "Service client : 01 23 45 67 89\n", "N° client : C-1042\n", "Client : 1042\n", "Client n° 1042\n",
    "Client : C-1042\n", "Client - Réf. C1042\n", "Customer ID: 1042\n", "Customer ID\n1042\n",
    "Client n° 1042 - Commande 77\n", "Facture FA-2026-0044\n", "Facture FA-2026-0044 du 15/10/2026\n",
    "Facture n° 0044 du 15/10/2026\n", "Facture n° 0044 15/10/2026\n",
    "Facture n° 0044 15-10-2026\n", "Facture n° 0044 - 15-10-2026\n", "Facture n° 0044 2026-10-15\n",
    "0044 100.00 20.00 120.00\n", "0044 2 50.00 100.00\n", "Facture n° 0044 15/10/26 1200\n",
    "Facture 0044 - 100.00 20.00 120.00\n", "Facture 0044\u00a0100.00 20.00 120.00\n",
    "Tél. 01 40 00 44 10 / 06 12 34 56 78\n", "Tél. 01 40 00 41 10 - 06 12 34 56 78\n",
    "Facture mobile n° 0044 15/10/2026\n", "Fax :\nFacture n° 0044 15-10-2026\n",
    "Facture n° 0047 15/10/2026\n", "Facture 00423/2026/001\n", "0044 1200.00 240.00 1440.00\n",
    "Facture 0044/2026 - 15/10/2026\n", "Facture 0044/2026/001\n", "Facture 0044-2026-001\n",
    "Facture 0044 - 15-10-2026\n", "Facture 0044 2026-10-15\n", "Facture n° 0044 1200.00 240.00\n", "Régularisation +410,00 €\n", "Port +44.50 EUR\n",
])
@pytest.mark.parametrize("vat", ["TVA de 20 %\n", "TVA incluse, "])
def test_french_company_paid_abroad(above, vat):
    flag, = check_foreign_iban(above + ISSUER + f"{vat}IBAN : {LITHUANIA}")
    assert flag.code == "CONTENT_FOREIGN_IBAN_FR_ISSUER"
    assert flag.severity == "medium"
    assert flag.details["iban"] == LITHUANIA.replace(" ", "")


def test_foreign_iban_cut_over_lines_is_no_vat_number():
    flag, = check_foreign_iban(f"{ISSUER}TVA incluse\n" + LITHUANIA.replace(" ", "\n"))
    assert flag.code == "CONTENT_FOREIGN_IBAN_FR_ISSUER"


@pytest.mark.parametrize("text", [
    ISSUER + f"IBAN : {IBAN}",
    ISSUER + f"IBAN : {IBAN}\nor {LITHUANIA}",
    ISSUER + f"IBAN : {LITHUANIA} ou {IBAN}",
    ISSUER + f"{LITHUANIA} {IBAN}",
    ISSUER,
    f"TVA intracommunautaire : FR03552081317\nIBAN : {LITHUANIA}",              # no SIRET: a buyer
    f"SIRET : 552 081 317 00018\nIBAN : {LITHUANIA}",
    ISSUER.replace("FR03552081317", "FR40732829320") + f"IBAN : {LITHUANIA}",   # two companies
    f"{ISSUER}IBAN\n{IBAN.replace(' ', chr(10))}\nou {LITHUANIA}",                # a French account too, in cells
    # foreign suppliers, the French numbers are the buyer's
    f"Muster GmbH\nVAT number\nDE123456789\n{ISSUER}IBAN : {LITHUANIA}",
    f"Muster GmbH\nVAT number\nDE\n123456789\n{ISSUER}IBAN : {LITHUANIA}",
    f"Muster GmbH, USt-IdNr. DE 123 456 789\n{ISSUER}IBAN : {LITHUANIA}",
    f"Muster AG, CHE-123.456.789 MWST\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel. 0041 44.000.00.00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Acme Ltd, +44 (0)20 7946 0958\n{ISSUER}IBAN : {LITHUANIA}",
    f"Muster AG, Tel. +41 44/000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel. +41\u00a044\u00a0000\u202f00\u00a000\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel. 0041 31.310.20.30\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tél. n° 0041 44 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, 0041 44 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AS, +47-22-10-20-30\n{ISSUER}IBAN : {LITHUANIA}",
    f"Acme Ltd, 0044 1632 960123\n{ISSUER}IBAN : {LITHUANIA}",
    f"Acme Ltd, Tel. 0044 (0)20 7946 0958\n{ISSUER}IBAN : {LITHUANIA}",
    f"Muster AS, 0047 22 10 20 30\n{ISSUER}IBAN : {LITHUANIA}",
    f"Muster AG, 00423 230 00 00\n{ISSUER}IBAN : {LITHUANIA}",
    f"Muster AG, 0041445551234\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Telefon 0041 44/555 12 34\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel. 0041 044 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel. 0041 (044) 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel/0041 44 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel. 00 41 44 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG\nBahnhofstrasse 12\n00 41 44 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel +41445551234\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel.0041 44 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Muster AG, Tel. +41 44 000 00 00\n{ISSUER}IBAN : CH93 0076 2011 6238 5295 7",
    f"Acme Inc, New York\nBill to:\n{ISSUER}IBAN : {LITHUANIA}",
    f"Acme Inc, New York\nBilling address\n{ISSUER}IBAN : {LITHUANIA}",
    *(f"Acme Inc, New York\nClient : {name}\n{ISSUER}IBAN : {LITHUANIA}"
      for name in ("Novalis", "ID Logistics", "Code Rousseau", "No Limit", "Réfrigération 2000 SARL",
                   "Nova3D SARL", "ID3 Technologies")),
])
def test_foreign_iban_is_silent(text):
    assert check_foreign_iban(text) == []


# =============================================================================
# Signature claimed, not there
# =============================================================================

CLAIM = "Document signé électroniquement (signature qualifiée eIDAS / PAdES)."


@pytest.mark.parametrize("text", [
    CLAIM,
    "Document signé électroniquement (signature qualifiée eIDAS), toute modification l'annule.",
    "Devis et annexes signés électroniquement (signature qualifiée eIDAS).",
    "Les documents sont signés électroniquement (signature qualifiée eIDAS).",
    "This is an electronically signed document (eIDAS).",
    "Digitally signed with a valid qualified certificate",
    "Document signé électroniquement (signature qualifiée eIDAS), il a la même valeur qu'un original.",
    "Devis n° 1042 signé électroniquement (signature qualifiée eIDAS)",
    "ATELIER NOVALIS Document signé électroniquement (signature qualifiée eIDAS)",
    "Le présent contrat est signé électroniquement (eIDAS) et a la même valeur qu'un original.",
    "Contrat de location signé électroniquement (signature qualifiée eIDAS)",
    "Bon de commande n° 77 signé électroniquement (signature qualifiée eIDAS)",
    "Ce document est dûment signé électroniquement (signature qualifiée eIDAS).",
    "Ce document a été approuvé et signé électroniquement (signature qualifiée eIDAS).",
    "Ce contrat est daté et signé électroniquement (signature qualifiée eIDAS).",
    "Document signé électroniquement (signature qualifiée eIDAS), vérifiez-la sur notre site.",
    "Electronically signed document (eIDAS qualified signature)",
    "This document is digitally signed to guarantee its authenticity (eIDAS qualified signature)",
    "This digitally signed invoice holds a qualified certificate",
    "This contract has been digitally signed as an original (eIDAS qualified signature)",
    "This agreement was duly digitally signed (eIDAS qualified signature)",
    "Ceci est un document signé électroniquement (signature qualifiée eIDAS).",
    "Le client a lu et signé électroniquement (signature qualifiée eIDAS).",
    "Ce document signé électroniquement au sens du règlement eIDAS a la même valeur qu'un original.",
    "Document signe electroniquement (signature qualifiee eIDAS / PAdES).",
    "IBAN : FR76 3000\nContrat signé numériquement, certificat délivré\npar Autorité de Certification X",
    "Ce relevé est revêtu d'une signature électronique qualifiée",
    "Contrat signé numériquement.\nCertificat délivré par Autorité de Certification X",
    "Signé électroniquement par A. Martin (signature qualifiée eIDAS)",
    "Signé électroniquement par É. Martin (signature qualifiée eIDAS)",
    "Signé électroniquement par E\N{COMBINING ACUTE ACCENT}. Martin (signature qualifiée eIDAS)",
    "Votre facture\nSigné électroniquement par Jean\nDupont (signature qualifiée\nEIDAS)",
    "This document was digitally signed with a qualified certificate",
    "Document signé électroniquement (signature qualifiée eIDAS)\nMerci de votre confiance",
    "Facture signée électroniquement, certificat délivré par X\nConditions acceptées par le client",
])
def test_signature_claims(text):
    assert find_signature_claim(text)


@pytest.mark.parametrize("text", [
    "Les documents signés électroniquement au sens du règlement eIDAS ont la même valeur qu'un écrit.",
    "Un document signé électroniquement au sens du règlement eIDAS a la même valeur qu'un écrit.",
    "Merci de nous retourner un exemplaire signé électroniquement (signature qualifiée eIDAS).",
    "Merci de nous retourner le contrat daté et signé électroniquement (signature qualifiée eIDAS).",
    "Vérifiez que le contrat est signé électroniquement (signature qualifiée eIDAS).",
    "We require a digitally signed copy (eIDAS qualified signature).",
    "Devis signé électroniquement (signature qualifiée eIDAS) à retourner avant le 15/10",
    "Electronically signed documents (eIDAS) are kept for ten years.",
    "Le mandat de prélèvement SEPA a été signé électroniquement (signature qualifiée eIDAS).",
    "Nos factures sont signées électroniquement (signature qualifiée eIDAS).",
    "Les documents contractuels sont signés électroniquement (signature qualifiée eIDAS).",
    "The order form has been electronically signed (eIDAS qualified signature).",
    "Le contrat signé électroniquement (signature qualifiée eIDAS) vous sera envoyé.",
    "Nos contrats signés électroniquement au sens du règlement eIDAS ont la même valeur qu'un écrit.",
    "Documents electronically signed under eIDAS have the same legal effect.",
    "Nous rappelons que les contrats signés électroniquement (eIDAS) engagent les parties.",
    "Any contract electronically signed under eIDAS is valid.",
    "Tout document signé électroniquement au sens du règlement eIDAS a la même valeur qu'un écrit.",
    "Electronically signed documents under eIDAS have the same legal effect.",
    "Signature du client :",
    "Signé électroniquement par A. Martin le 15/10/2026",
    "Certificat de travail signé électroniquement par A. Martin",
    "Le contrat peut être signé électroniquement au moyen d'une signature qualifiée (eIDAS).",
    "Les parties conviennent que le contrat signé électroniquement (règlement eIDAS) a la même valeur.",
    "Selon votre devis signé électroniquement (eIDAS) le 12/03",
    "Le règlement eIDAS définit la signature électronique qualifiée.",
    "This contract may be electronically signed under eIDAS.",
    "Signé électroniquement par A. Martin. Une signature qualifiée est possible sur demande.",
    "Signé électroniquement par É. Martin. Une signature qualifiée est possible sur demande.",
    "Signé électroniquement par A. Martin\nLe règlement eIDAS définit la signature qualifiée",
    "Le contrat peut être\nsigné électroniquement (eIDAS)",
    "Document signé électroniquement\nMerci de votre confiance, signature qualifiée sur demande",
])
def test_rules_and_plain_mentions_are_not_claims(text):
    assert find_signature_claim(text) is None


@pytest.mark.parametrize("piece", ["1-", "1/", "d'1'", "de 1-", "document ", "a b, "])
def test_hostile_text_before_a_claim_is_read_quickly(piece):
    start = time.monotonic()
    find_signature_claim(piece * 60 + "x signé électroniquement (eIDAS)")
    find_signature_claim(piece * 60 + "signé électroniquement (eIDAS)")
    assert time.monotonic() - start < 5


def test_scan_with_a_stamp_is_silent():
    assert check_signature_claim([CLAIM, "", "", ""]) == []


def _claim_codes(path):
    return "STRUCT_CLAIMED_SIG_MISSING" in _codes(analyze_structure(extract_pdf_data(str(path))).flags)


def test_claim_without_a_signature(tmp_path):
    _make_pdf_with_qr(tmp_path / "claim.pdf", "x", CLAIM)
    assert _claim_codes(tmp_path / "claim.pdf")


@pytest.mark.parametrize("value, flagged", [
    ("null", True),                                             # an empty field
    ("<</Type /SigFieldLock /Action /All>>", True),
    ("<</Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached>>", False),
])
def test_claim_with_a_signature_field(tmp_path, value, flagged):
    _make_pdf_with_qr(tmp_path / "claim.pdf", "x", CLAIM)
    doc = fitz.open(tmp_path / "claim.pdf")
    field, signature = doc.get_new_xref(), doc.get_new_xref()
    doc.update_object(signature, value)
    doc.update_object(field, f"<</Type/Annot/Subtype/Widget/FT/Sig/T(s)/Rect[0 0 0 0]/V {signature} 0 R>>")
    doc.xref_set_key(doc[0].xref, "Annots", f"[{field} 0 R]")
    doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"<</Fields[{field} 0 R]/SigFlags 3>>")
    doc.save(tmp_path / "field.pdf")
    assert _claim_codes(tmp_path / "field.pdf") is flagged
