"""Coherence module: numbers that carry their own proof, bank details that contradict each other.

Every number here is made up; those said to be right were computed.
"""

import time
from types import SimpleNamespace

import fitz
import pytest
from stdnum import iban

from src.analyzer import TrustyFileAnalyzer
from src.modules.coherence import analyze_coherence
from src.modules.coherence.bank_details import rib_key

BNP = "FR76 3000 4004 1200 0102 6354 851"          # 30004 is BNP Paribas
SOGE = "FR76 3000 3015 2700 0204 1773 694"         # 30003 is Société Générale


def _account(bank: str) -> str:
    """The IBAN of an invented account at this bank, its key and control digits right."""
    account = f"{bank}0002000102635485{rib_key(bank, '00020', '00102635485'):02d}"
    return iban.format("FR" + iban.calc_check_digits("FR00" + account) + account)


OTHER = _account("14707")       # a regional bank


def _found(tmp_path, *lines: str) -> list[tuple[str, str]]:
    path = tmp_path / "file.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        for i, line in enumerate(lines):
            for j, cell in enumerate(line.split("|")):
                page.insert_text((40 + 130 * j, 60 + 18 * i), cell, fontsize=9)
        doc.save(path)
    result = analyze_coherence(SimpleNamespace(file_path=str(path)))
    assert result.confidence == 1
    return [(flag.details["kind"], flag.details["found"]) for flag in result.flags]


# --- check digits ---------------------------------------------------------------

@pytest.mark.parametrize("right, wrong", [
    ("N° TVA : BE 0428.759.497", "N° TVA : BE 0428.759.479"),               # two digits swapped
    ("USt-IdNr. DE 276 551 909", "USt-IdNr. DE 276 551 902"),
    ("VAT Reg No GB 727 2558 21", "VAT Reg No GB 727 2558 12"),
    ("MWST-Nr. CHE-482.193.752 MWST", "MWST-Nr. CHE-482.193.725 MWST"),
    ("N° TVA : CHE-482.193.752", "N° TVA : CHE-482.193.725"),
    ("ICS : FR31ZZZ48217A", "ICS : FR31ZZZ48271A"),
    ("Mandat FR31ZZZ48217AK7R31M04X", "Mandat FR31ZZZ48271AK7R31M04X"),     # the reference is glued to it
    ("Gläubiger-ID DE98ZZZ09999999999", "Gläubiger-ID DE98ZZZ09999999989"),
    ("Numéro fiscal : 30 12 458 771 329", "Numéro fiscal : 30 12 458 771 204"),
    ("RPPS 10003876546", "RPPS 10003976546"),
    ("+++202/6001/84795+++", "+++202/6001/84759+++"),
    ("CH44 3199 9123 0008 8901 2 - 21 00000 00003 13947 14300 09017",
     "CH44 3199 9123 0008 8901 2 - 21 00000 00003 13947 14300 09071"),
])
def test_a_number_carries_its_own_proof(tmp_path, right, wrong):
    assert _found(tmp_path, "Facture F-7", right) == []
    (kind, number), = _found(tmp_path, "Facture F-7", wrong)
    assert kind == "check_digit" and number in wrong


@pytest.mark.parametrize("line", [
    "USt-IdNr. DE123456789",                        # the number of a template
    "USt-IdNr. DE987654321",
    "VAT no 727 2558 22",                           # "no" is not Norway
    "TVA de 1 234 567.89",                          # "de" is not Germany
    "TVA de 20 % : 276 551 902",
    "USt-IdNr. DE 2765519",                         # cut short: read badly, or by the reader's eye only
    "Commande DE 276 551 902",                      # not said to be a VAT number
    "RPPS 0000000000000",
    "Colis 21 00000 00003 13947 14300 09071",       # no Swiss account: not a payment reference
    "Tél. 04 78 12 34 56 - TVA non applicable, art. 293 B du CGI",
])
def test_a_number_that_proves_nothing(tmp_path, line):
    assert _found(tmp_path, "Facture F-7", line) == []


# --- bank details ---------------------------------------------------------------

def _rib(iban: str, key: str = "") -> str:
    digits = "".join(iban.split())[4:]
    return f"{digits[:5]}|{digits[5:10]}|{digits[10:21]}|{key or digits[21:]}"


TITLES = "Code banque|Code guichet|N° de compte|Clé RIB"


@pytest.mark.parametrize("lines, kinds", [
    ((TITLES, _rib(BNP), f"IBAN {BNP}", "BIC BNPAFRPPXXX"), []),
    ((TITLES, _rib(SOGE), f"IBAN {BNP}", "BIC BNPAFRPPXXX"), ["rib_iban"]),
    ((TITLES, _rib(BNP, "17"), f"IBAN {BNP}"), ["rib_key"]),
    ((f"IBAN {BNP}", "BIC AGRIFRPP842"), ["bic_bank"]),
    ((f"IBAN {BNP}", "BIC : DERIDEFFXXX"), ["bic_country"]),
    # the bank of the IBAN is not in our list, the BIC is: every code of that bank is known
    ((f"IBAN {OTHER}", "BIC BNPAFRPPXXX"), ["bic_bank"]),
    ((f"IBAN {OTHER}", "BIC BNPAFRPPXXX", f"IBAN {OTHER}"), ["bic_bank"]),
    ((f"IBAN {OTHER}", "BIC CCBPFRPPXXX"), []),
    ((f"IBAN {OTHER}", "BIC CMCIFR2A"), []),                         # a BIC shared by many banks
    ((f"IBAN {_account('11498')}", "BIC BNPAFRPPXXX"), []),          # the other codes of a bank
    ((f"IBAN {_account('41329')}", "BIC BNPAFRPPXXX"), []),
    ((f"IBAN {_account('10011')}", "BIC PSSTFRPPXXX"), []),
    ((f"IBAN {_account('18873')}", "BIC PSSTFRPPXXX"), []),
    # the BIC may be the one of another account
    ((f"IBAN {OTHER}", "BIC CCBPFRPPXXX", "BIC BNPAFRPP"), []),
    ((f"IBAN {OTHER}", "Votre compte FR76 3000 4*** **** ****", "BIC BNPAFRPP"), []),
    ((f"IBAN {OTHER}", "Compte ********1234", "BIC BNPAFRPP"), []),
    ((f"IBAN {OTHER}", "Votre banque : BIC BNPAFRPP"), []),
    ((f"IBAN {OTHER}", "Mandat SEPA, débiteur : BIC BNPAFRPP"), []),
    ((f"IBAN {OTHER}", "Montant prélevé sur le compte BIC BNPAFRPP"), []),
    ((f"À régler à notre factor, IBAN {OTHER}", "BIC BNPAFRPP"), []),
    ((f"IBAN {OTHER}", "IBAN DE89 3704 0044 0532 0130 00", "BIC BNPAFRPP"), []),
    # both banks are known: a reference or the same account, masked, is not a second one
    ((f"IBAN {BNP}", "Contrat FR2024000123456789", "BIC SOGEFRPP"), ["bic_bank"]),
    ((f"IBAN {BNP}", "Compte FR76 3000 4*** ****", "BIC SOGEFRPP"), ["bic_bank"]),
    ((f"IBAN {BNP}", "Débit FR76 3000 3*** ****", "BIC SOGEFRPP"), []),
    ((f"IBAN {BNP.replace('0', 'O')}",), ["iban_letters"]),
    # the IBAN of a bank with a code of its own for each region says nothing here
    (("IBAN FR14 2004 1010 0505 0001 3M02 606", "BIC PSSTFRPPPAR"), []),
    # a bank of Monaco under a French IBAN
    ((f"IBAN {BNP}", "BIC : BNPAMCM1XXX"), []),
    # a direct debit: the RIB is the customer's, the IBAN the issuer's
    (("Le montant sera prélevé sur le compte ci-dessous", TITLES, _rib(SOGE), f"Notre IBAN {BNP}"), []),
    (("Mode de règlement : prélèvement", TITLES, _rib(SOGE), f"Notre IBAN {BNP}"), []),
    (("Prélèvement à la source", TITLES, _rib(SOGE), f"IBAN {BNP}"), ["rib_iban"]),
    # two parties, two accounts
    ((f"Mandat SEPA - IBAN du débiteur {BNP}", TITLES, _rib(SOGE)), []),
    ((f"IBAN {BNP}", f"IBAN {SOGE}", "BIC SOGEFRPP"), []),
    ((f"IBAN {BNP}", "Banque correspondante : intermediary bank", "SWIFT CRLYFRPP"), []),
])
def test_bank_details(tmp_path, lines, kinds):
    assert [kind for kind, _ in _found(tmp_path, "Facture F-7", *lines)] == kinds


def test_the_key_of_an_account_with_letters():
    assert rib_key("20041", "01005", "0500013m026") == 6


# --- in the analysis ------------------------------------------------------------

def test_a_wrong_number_asks_for_a_check(tmp_path):
    """REVIEW, never lower: the issuer may have mistyped it."""
    path = tmp_path / "facture.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        for i, line in enumerate(("Facture F-7", "Pose d'une porte", "Total TTC 900,00 EUR", f"IBAN {BNP}", "BIC AGRIFRPP842")):
            page.insert_text((50, 60 + 20 * i), line, fontsize=10)
        doc.save(path)
    result = TrustyFileAnalyzer(enable_external=False).analyze(str(path))
    codes = {flag.code for module in result.modules for flag in module.flags}
    assert "COHERENCE_BANK_DETAILS" in codes and result.band == "REVIEW"


def test_a_hostile_file_is_read_fast(tmp_path):
    lines = [f"iban {BNP} bic agrifrpp 12345 12345 abcdefghijk " * 3 for _ in range(40)]
    path = tmp_path / "file.pdf"
    with fitz.open() as doc:
        for _ in range(60):
            page = doc.new_page(width=2000)
            for i, line in enumerate(lines):
                page.insert_text((20, 40 + 18 * i), line, fontsize=8)
        doc.save(path)
    start = time.monotonic()
    analyze_coherence(SimpleNamespace(file_path=str(path)))
    assert time.monotonic() - start < 10
