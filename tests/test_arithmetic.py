"""
Line-item arithmetic consistency detector (module: arithmetic).

Two local-only checks:
  T  visible totals-block identity   HT + VAT ~= TTC   (all PDFs)
  X  embedded e-invoice XML          basis+tax=grand (internal) + visible-vs-XML
Both SOFT in v1. Hard gate: zero new flags on the legitimate corpus. See
docs/superpowers/specs/2026-07-09-arithmetic-consistency-design.md.
"""
import fitz
import pytest

from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.arithmetic import analyze_arithmetic
from src.modules.arithmetic.einvoice_iban import check_iban, _xml_ibans
from src.modules.arithmetic.einvoice_totals import (
    internal_check,
    cross_check,
    check_due,
    TOLERANCE,
)
from src.modules.arithmetic.einvoice_xml import xml_totals
from src.modules.shared import visible_total
from src.modules.shared.visible_total import read_totals, read_visible_total
from src.scoring import create_analysis_result
from src.summary import get_flag_sentence


def _grand_total(text):
    """The only grand total of a plain text, None when there is none or several."""
    values = {reading.value for reading in read_totals(text) if reading.kind != "other"}
    return values.pop() if len(values) == 1 else None


# Canonical mod-97-valid test IBANs (differ from each other).
IBAN_A = "GB82WEST12345698765432"
IBAN_B = "DE89370400440532013000"

# --- Minimal valid CII (Factur-X) monetary summation, namespace-robust target ---
CII_NS = "urn:un:unece:uncefact:data:standard:CrossIndustryInvoice:100"
RAM = "urn:un:unece:uncefact:data:standard:ReusableAggregateBusinessInformationEntity:100"


def _cii_xml(basis, tax, grand, due=None, prepaid=None, ibans=None, debtor_ibans=None,
             type_code=None, header="ExchangedDocument"):
    """A minimal CII document carrying the header monetary summation, with the
    same namespace shape as real Factur-X. `due`/`prepaid`/`ibans` optional;
    each entry in `ibans` becomes a PayeePartyCreditorFinancialAccount/IBANID
    (the payee account — "where to pay"). Each entry in `debtor_ibans` becomes a
    PayerPartyDebtorFinancialAccount/IBANID (the SEPA direct-debit customer
    account — a DIFFERENT account that must never be compared to the visible
    creditor IBAN). `type_code` adds the document header `header` carrying it
    (380 = invoice, 381 = credit note)."""
    header_el = (f'<rsm:{header}><ram:TypeCode>{type_code}</ram:TypeCode></rsm:{header}>'
                 if type_code is not None else '')
    due = grand if due is None else due
    prepaid_el = f'<ram:TotalPrepaidAmount>{prepaid}</ram:TotalPrepaidAmount>' if prepaid is not None else ''
    iban_el = "".join(
        f'<ram:SpecifiedTradeSettlementPaymentMeans>'
        f'<ram:PayeePartyCreditorFinancialAccount><ram:IBANID>{i}</ram:IBANID>'
        f'</ram:PayeePartyCreditorFinancialAccount>'
        f'</ram:SpecifiedTradeSettlementPaymentMeans>'
        for i in (ibans or [])
    ) + "".join(
        f'<ram:SpecifiedTradeSettlementPaymentMeans>'
        f'<ram:PayerPartyDebtorFinancialAccount><ram:IBANID>{i}</ram:IBANID>'
        f'</ram:PayerPartyDebtorFinancialAccount>'
        f'</ram:SpecifiedTradeSettlementPaymentMeans>'
        for i in (debtor_ibans or [])
    )
    return (
        f'<rsm:CrossIndustryInvoice xmlns:rsm="{CII_NS}" xmlns:ram="{RAM}">'
        f'{header_el}'
        f'<rsm:SupplyChainTradeTransaction><ram:ApplicableHeaderTradeSettlement>'
        f'{iban_el}'
        f'<ram:SpecifiedTradeSettlementHeaderMonetarySummation>'
        f'<ram:LineTotalAmount>{basis}</ram:LineTotalAmount>'
        f'<ram:TaxBasisTotalAmount>{basis}</ram:TaxBasisTotalAmount>'
        f'<ram:TaxTotalAmount currencyID="EUR">{tax}</ram:TaxTotalAmount>'
        f'<ram:GrandTotalAmount>{grand}</ram:GrandTotalAmount>'
        f'{prepaid_el}'
        f'<ram:DuePayableAmount>{due}</ram:DuePayableAmount>'
        f'</ram:SpecifiedTradeSettlementHeaderMonetarySummation>'
        f'</ram:ApplicableHeaderTradeSettlement></rsm:SupplyChainTradeTransaction>'
        f'</rsm:CrossIndustryInvoice>'
    ).encode("utf-8")


def _pdf(tmp_path, name, lines, xml=None):
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    y = 700
    for ln in lines:
        page.insert_text(fitz.Point(56, y), ln, fontname="helv", fontsize=11)
        y += 16
    if xml is not None:
        doc.embfile_add("factur-x.xml", xml)
    doc.set_metadata({"producer": "ReportLab PDF Library", "creationDate": "D:20250115103000"})
    p = str(tmp_path / name)
    doc.save(p)
    doc.close()
    return p


def _codes(pdf_path):
    r = analyze_arithmetic(extract_pdf_data(pdf_path))
    return {f.code for f in r.flags}


# =============================================================================
# Visible grand-total extraction (feeds the XML cross-check only)
# =============================================================================
def test_grand_total_picks_ttc():
    assert _grand_total("Total HT 100,00\nTVA 20,00\nTotal TTC 120,00") == pytest.approx(120.0)


def test_grand_total_ambiguous_is_none():
    # Two DIFFERENT grand-labeled values -> ambiguous -> None (cross-check skips).
    assert _grand_total("Total TTC 120,00\nTotal 999,00") is None


def test_grand_total_none_when_no_label():
    assert _grand_total("Merci de votre confiance\nArticle A 10,00") is None


# =============================================================================
# NO visible-text totals identity check (removed as FP-unsafe — see review)
# =============================================================================
def test_no_totals_identity_flag_on_shipping_charge(tmp_path):
    # Legit invoice with a document-level shipping charge: goods 100 + shipping 10
    # = base 110, VAT 20% = 22, total 132 (internally correct). The old visible
    # HT+VAT=TTC check false-flagged this (100+22 != 132). It must NOT fire now.
    p = _pdf(tmp_path, "shipping.pdf",
             ["Sous-total: 100,00", "Frais de livraison: 10,00",
              "TVA (20%): 22,00", "Total TTC: 132,00"])
    assert _codes(p) == set(), _codes(p)


def test_no_totals_identity_flag_on_deposit_amount_due(tmp_path):
    # Legit deposit invoice showing the reduced amount due ("Net à payer"), not the
    # grand total. The old check false-flagged this (100+20 != 70). No flag now.
    p = _pdf(tmp_path, "deposit_text.pdf",
             ["Total HT: 100,00", "TVA (20%): 20,00", "Net a payer: 70,00"])
    assert _codes(p) == set(), _codes(p)


# =============================================================================
# Check X — embedded XML
# =============================================================================
def test_xml_totals_parses_summation():
    t = xml_totals(_cii_xml("100.00", "4.90", "104.90"))
    assert t is not None
    assert t["basis"] == pytest.approx(100.0)
    assert t["tax"] == pytest.approx(4.90)
    assert t["grand"] == pytest.approx(104.90)
    assert t["due"] == pytest.approx(104.90)


def test_xml_internal_consistent_no_flag():
    assert internal_check(xml_totals(_cii_xml("100.00", "4.90", "104.90"))) is None


def test_xml_internal_inconsistent_flags():
    # basis + tax != grand inside the XML itself.
    flag = internal_check(xml_totals(_cii_xml("100.00", "4.90", "204.90")))
    assert flag is not None and flag.code == "ARITH_XML_INTERNAL_INCONSISTENT"


def test_xml_cross_check_match_no_flag():
    # visible 104,90 equals GrandTotal -> no flag.
    t = xml_totals(_cii_xml("100.00", "4.90", "104.90"))
    assert cross_check(104.90, t) is None


def test_xml_cross_check_mismatch_flags():
    # visible 204,90 matches NONE of the XML totals -> mismatch.
    t = xml_totals(_cii_xml("100.00", "4.90", "104.90"))
    flag = cross_check(204.90, t)
    assert flag is not None and flag.code == "ARITH_XML_VISIBLE_MISMATCH"


def test_xml_cross_check_deposit_guard_no_flag():
    # THE deposit guard (real mustang_Facture_F20180027 shape): grand=110 but
    # due=100 (10 prepaid). A visible "100,00" equals DuePayable, so it must
    # match the XML total SET and NOT flag, even though it != GrandTotal.
    t = xml_totals(_cii_xml("100.00", "10.00", "110.00", due="100.00", prepaid="10.00"))
    assert cross_check(100.00, t) is None
    # and the grand (110) also clears
    assert cross_check(110.00, t) is None


def test_malformed_xml_no_crash_no_flag():
    assert xml_totals(b"<not-xml") is None
    assert xml_totals(b"") is None


def test_xxe_and_entity_bomb_are_defused():
    # SECURITY: adversarial embedded XML must not expand entities (billion-laughs
    # DoS) or resolve external references (XXE local-file exfiltration, which
    # would also break the no-external-service guarantee). defusedxml blocks
    # both; xml_totals must return None (no crash, no expansion, no flag).
    bomb = (b'<?xml version="1.0"?>\n'
            b'<!DOCTYPE lolz [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;">]>\n'
            b'<r>&b;</r>')
    xxe = (b'<?xml version="1.0"?>\n'
           b'<!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]><r>&x;</r>')
    assert xml_totals(bomb) is None
    assert xml_totals(xxe) is None


# =============================================================================
# IBAN cross-check (visible payment account vs embedded XML)
# =============================================================================
def test_xml_ibans_keeps_valid_drops_mandate_id():
    # A real IBAN and a non-IBAN mandate ID ("FRDEBIT") both live in IBANID tags;
    # only the checksum-valid IBAN survives.
    ibans = _xml_ibans(_cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A, "FRDEBIT"]))
    assert ibans == {IBAN_A}


def test_iban_disjoint_flags_mismatch():
    # The visible payment account (IBAN_B) shares NOTHING with the machine payment
    # account (IBAN_A) -> payment-redirection signature -> flag.
    xml = _cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A])
    f = check_iban(f"Paiement par virement\nIBAN : {IBAN_B}\nMerci", xml)
    assert f is not None and f.code == "ARITH_IBAN_MISMATCH"


def test_iban_overlap_no_flag():
    # The XML account IS shown visibly (plus an extra account) -> not disjoint ->
    # no flag (multi-account invoices where the real account still appears).
    xml = _cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A])
    assert check_iban(f"IBAN principal : {IBAN_A}\nIBAN secondaire : {IBAN_B}", xml) is None


IBAN_FR = "FR7630006000011234567890189"


@pytest.mark.parametrize("accounts", [[IBAN_B, IBAN_A], [IBAN_A, IBAN_B]], ids=["first", "last"])
def test_second_account_of_the_xml_is_flagged(tmp_path, accounts):
    """The page is untouched and one account matches: accounting software pays the other one."""
    path = _pdf(tmp_path, "second.pdf", ["Facture 2026-07", f"IBAN : {IBAN_A}", "Total TTC 120,00"],
                xml=_cii_xml("100.00", "20.00", "120.00", ibans=accounts))
    flag = _flag(path, "ARITH_IBAN_MISMATCH")
    assert flag.details["hidden_ibans"] == [IBAN_B]
    assert _codes(path) == {"ARITH_IBAN_MISMATCH"}
    for sentence in (get_flag_sentence(flag, "fr"), get_flag_sentence(flag, "en")):
        assert IBAN_B in sentence and IBAN_A not in sentence


def test_every_account_printed_is_verified(tmp_path):
    """The honest twin: two banks in the footer, both in the XML."""
    path = _pdf(tmp_path, "two_banks.pdf", [f"IBAN : {IBAN_A}", f"IBAN : {IBAN_B}", "Total TTC 120,00"],
                xml=_cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_B, IBAN_A]))
    assert _codes(path) == {"ARITH_XML_CONSISTENT"}


@pytest.mark.parametrize("printed", [
    "IBAN FR76 3000 6000 0112\n3456 7890 189", "RIB : 30006 00001 12345678901 89",
    "IBAN FR76.3000.6000.0112.3456.7890.189",
], ids=["cut over two lines", "national form", "dots"])
def test_account_printed_another_way_is_printed(printed):
    xml = _cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A, IBAN_FR])
    assert check_iban(f"IBAN : {IBAN_A}\n{printed}", xml) is None
    # The same page with no other IBAN: a second account of the XML is still seen.
    second = _cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_B, IBAN_FR])
    assert check_iban(printed, second).details["hidden_ibans"] == [IBAN_B]
    assert check_iban(printed, _cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_FR])) is None


def test_iban_space_formatting_normalized():
    # Visible IBAN printed in grouped form matches the XML electronic form.
    grouped = "GB82 WEST 1234 5698 7654 32"
    xml = _cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A])
    assert check_iban(f"IBAN: {grouped}", xml) is None


def test_iban_no_visible_iban_skips():
    xml = _cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A])
    assert check_iban("Facture sans coordonnees bancaires", xml) is None


IBAN_LT = "LT353250012345678901"           # invented account, valid key


def _seller(xml, country="FR", vat="FR03552081317"):
    """The same XML, CII or UBL, with a seller."""
    if b"CrossIndustryInvoice" in xml:
        return xml.replace(b"<ram:ApplicableHeaderTradeSettlement>", (
            f"<ram:ApplicableHeaderTradeAgreement><ram:SellerTradeParty><ram:PostalTradeAddress><ram:CountryID>{country}"
            f"</ram:CountryID></ram:PostalTradeAddress><ram:SpecifiedTaxRegistration><ram:ID schemeID=\"VA\">{vat}"
            f"</ram:ID></ram:SpecifiedTaxRegistration></ram:SellerTradeParty></ram:ApplicableHeaderTradeAgreement>"
            f"<ram:ApplicableHeaderTradeSettlement>").encode())
    return xml.replace(b"<cac:PaymentMeans>", (
        f"<cac:AccountingSupplierParty><cac:Party><cac:PostalAddress><cac:Country><cbc:IdentificationCode>{country}"
        f"</cbc:IdentificationCode></cac:Country></cac:PostalAddress><cac:PartyTaxScheme><cbc:CompanyID>{vat}"
        f"</cbc:CompanyID></cac:PartyTaxScheme></cac:Party></cac:AccountingSupplierParty><cac:PaymentMeans>").encode())


def _invoice_xml(syntax, *ibans, **seller):
    if syntax == "ubl":
        return _seller(_ubl_xml(iban=ibans[0]), **seller)
    return _seller(_cii_xml("100.00", "20.00", "120.00", ibans=ibans), **seller)


NO_ACCOUNT = ["Facture 2026-07", "Coordonnées bancaires dans le fichier Factur-X", "Total TTC 120,00"]


@pytest.mark.parametrize("syntax, ibans", [("cii", [IBAN_LT]), ("ubl", [IBAN_LT]), ("cii", [IBAN_LT, IBAN_FR])],
                         ids=["cii", "ubl", "written before the French one"])
def test_foreign_account_only_in_the_xml_is_flagged(tmp_path, syntax, ibans):
    path = _pdf(tmp_path, "hidden.pdf", NO_ACCOUNT, xml=_invoice_xml(syntax, *ibans))
    assert _codes(path) == {"ARITH_XML_HIDDEN_IBAN"}
    flag = _flag(path, "ARITH_XML_HIDDEN_IBAN")
    assert all(IBAN_LT in get_flag_sentence(flag, lang) for lang in ("fr", "en"))
    assert create_analysis_result("0" * 64, [analyze_arithmetic(extract_pdf_data(path))]).band == "REVIEW"


def test_foreign_account_of_a_company_french_by_its_page(tmp_path):
    """The XML does not name the seller: the SIRET and the VAT number of the page do."""
    lines = [*NO_ACCOUNT, "SIRET 552 081 317 00018", "TVA FR03552081317"]
    for iban, code in ((IBAN_LT, "ARITH_XML_HIDDEN_IBAN"), (IBAN_FR, "ARITH_XML_CONSISTENT")):
        path = _pdf(tmp_path, "by_page.pdf", lines, xml=_cii_xml("100.00", "20.00", "120.00", ibans=[iban]))
        assert _codes(path) == {code}


@pytest.mark.parametrize("iban, seller, printed", [
    (IBAN_FR, {}, ""),                                                  # a French account
    (IBAN_B, {"country": "DE", "vat": "DE123456789"}, ""),              # a German company, at home
    (IBAN_B, {"country": "DE"}, ""),                                    # the same, with a French VAT number
    (IBAN_LT, {}, "Compte 32500 12345 678901"),                         # printed, without its first letters
])
def test_honest_page_without_iban_is_verified(tmp_path, iban, seller, printed):
    path = _pdf(tmp_path, "hidden_ok.pdf", [*NO_ACCOUNT, printed], xml=_invoice_xml("cii", iban, **seller))
    assert _codes(path) == {"ARITH_XML_CONSISTENT"}
    assert _flag(path, "ARITH_XML_CONSISTENT").details["iban_verified"] is False


def test_scan_with_a_foreign_account_in_the_xml_is_not_flagged():
    """No text at all: nobody can say that the page hides the account."""
    assert check_iban(" \n", _invoice_xml("cii", IBAN_LT)) is None


def test_iban_no_xml_iban_skips():
    # XML has no valid IBAN (only a mandate id) -> nothing to compare against.
    xml = _cii_xml("100.00", "20.00", "120.00", ibans=["FRDEBIT"])
    assert check_iban(f"IBAN : {IBAN_B}", xml) is None


def test_iban_debtor_only_xml_skips():
    # SEPA direct-debit invoice: the structured account is the customer's DEBTOR
    # account (PayerPartyDebtorFinancialAccount). The visible footer shows the
    # vendor's CREDITOR account for reference. These are legitimately different
    # accounts -> must NOT be compared, so no flag.
    xml = _cii_xml("100.00", "20.00", "120.00", debtor_ibans=[IBAN_A])
    assert check_iban(f"Prelevement SEPA. IBAN vendeur : {IBAN_B}", xml) is None


def test_xml_ibans_ignores_debtor_account():
    # Only the payee/creditor account is "where to pay"; a debtor account must be
    # excluded from the comparison set entirely.
    xml = _cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A], debtor_ibans=[IBAN_B])
    assert _xml_ibans(xml) == {IBAN_A}


def test_xml_ibans_blank_id_no_raise():
    # A blank / placeholder IBANID must not crash the mod-97 validator; it yields
    # an empty set (the whole check then skips) instead of raising ValueError.
    for bad in ("   ", "N/A", ""):
        xml = _cii_xml("100.00", "20.00", "120.00", ibans=[bad])
        assert _xml_ibans(xml) == set()


def test_analyze_flags_iban_mismatch(tmp_path):
    # End-to-end: an e-invoice whose visible IBAN was swapped, XML untouched.
    p = _pdf(tmp_path, "iban_swap.pdf",
             ["Facture 2025-07", f"IBAN : {IBAN_B}", "Total TTC 120,00"],
             xml=_cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A]))
    assert "ARITH_IBAN_MISMATCH" in _codes(p)


def test_analyze_clean_einvoice_matching_iban_no_flag(tmp_path):
    p = _pdf(tmp_path, "iban_ok.pdf",
             ["Facture 2025-07", f"IBAN : {IBAN_A}", "Total TTC 120,00"],
             xml=_cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A]))
    assert "ARITH_IBAN_MISMATCH" not in _codes(p)


class TestVisibleIbans:
    """visible_ibans must never FABRICATE an IBAN out of ordinary prose. The
    original implementation brute-forced every trim length from the regex's
    full greedy capture down to 15 chars against mod-97, accepting the first
    hit -- up to ~20 coincidental-collision attempts per match, which turned
    reference numbers / VAT / SIRET strings on ordinary invoices into fake
    IBANs (false ARITH_IBAN_MISMATCH on legitimate documents). The fix tries
    exactly ONE length per candidate: its country's canonical ISO 13616 IBAN
    length (see 2026-07-12 review)."""

    def test_visible_ibans_reference_number_prose_is_not_an_iban(self):
        """Regression (2026-07-12 review): the length brute-force fabricated
        'AB123456789012345POURVO' from this text -> false ARITH_IBAN_MISMATCH."""
        from src.modules.shared.iban import visible_ibans
        text = ("Facture 2025-0421. Reference AB123456789012345 pour votre "
                "commande. Merci de votre confiance.")
        assert visible_ibans(text) == set()

    def test_visible_ibans_trailing_prose_truncated_to_canonical_length(self):
        """The greedy regex swallows ' merci'; canonical-length truncation
        recovers the true IBAN (this was the original false negative)."""
        from src.modules.shared.iban import visible_ibans
        assert visible_ibans("Payez sur IBAN DE89370400440532013000 merci") == \
            {"DE89370400440532013000"}


# =============================================================================
# Full module + wiring
# =============================================================================
def test_analyze_never_raises_on_plain_pdf(tmp_path):
    p = _pdf(tmp_path, "plain.pdf", ["Facture 2025-01", "Merci de votre confiance"])
    r = analyze_arithmetic(extract_pdf_data(p))
    assert r.module == "arithmetic"
    assert r.flags == []


def test_analyze_flags_xml_visible_mismatch(tmp_path):
    # visible total 204,90 printed, but embedded XML says grand 104,90.
    p = _pdf(tmp_path, "xmledit.pdf",
             ["Total HT 100,00", "TVA 4,90", "Total TTC 204,90"],
             xml=_cii_xml("100.00", "4.90", "104.90"))
    codes = _codes(p)
    assert "ARITH_XML_VISIBLE_MISMATCH" in codes, codes


def test_analyze_clean_einvoice_no_flag(tmp_path):
    # visible matches XML AND HT+VAT=TTC -> clean of TAMPER flags; the
    # machine-verified consistency itself earns the positive flag.
    p = _pdf(tmp_path, "clean_ei.pdf",
             ["Total HT 100,00", "TVA 4,90", "Total TTC 104,90"],
             xml=_cii_xml("100.00", "4.90", "104.90"))
    assert _codes(p) == {"ARITH_XML_CONSISTENT"}


# =============================================================================
# Positive signal — ARITH_XML_CONSISTENT (visible layer matches embedded XML)
# =============================================================================
def test_consistent_einvoice_earns_positive_flag(tmp_path):
    # XML internally consistent AND the visible total cross-matches -> the
    # document has machine-verified integrity evidence (genuine direction).
    p = _pdf(tmp_path, "positive.pdf",
             ["Facture", "Total TTC 120,00"],
             xml=_cii_xml("100.00", "20.00", "120.00"))
    from src.extractors.pdf_extractor import extract_pdf_data
    r = analyze_arithmetic(extract_pdf_data(p))
    consistent = [f for f in r.flags if f.code == "ARITH_XML_CONSISTENT"]
    assert len(consistent) == 1
    assert consistent[0].severity == "medium"  # 0.7 nats genuine


def test_no_positive_flag_when_internal_check_fails(tmp_path):
    p = _pdf(tmp_path, "bad_internal.pdf",
             ["Facture", "Total TTC 130,00"],
             xml=_cii_xml("100.00", "20.00", "130.00"))  # 100+20 != 130
    assert "ARITH_XML_CONSISTENT" not in _codes(p)


def test_no_positive_flag_when_visible_mismatches(tmp_path):
    p = _pdf(tmp_path, "bad_cross.pdf",
             ["Facture", "Total TTC 999,00"],
             xml=_cii_xml("100.00", "20.00", "120.00"))
    assert "ARITH_XML_CONSISTENT" not in _codes(p)


def test_no_positive_flag_without_cross_layer_evidence(tmp_path):
    # XML alone (no visible total, no visible IBAN) proves nothing about the
    # VISIBLE layer -> no positive flag (a fraudster could leave the XML
    # untouched and edit only what the human sees).
    p = _pdf(tmp_path, "no_cross.pdf",
             ["Facture sans total apparent"],
             xml=_cii_xml("100.00", "20.00", "120.00"))
    assert "ARITH_XML_CONSISTENT" not in _codes(p)


def test_iban_match_alone_earns_positive_flag(tmp_path):
    # No visible grand total, but the visible IBAN matches the XML payee IBAN
    # -> cross-layer integrity evidence exists.
    p = _pdf(tmp_path, "iban_positive.pdf",
             ["Facture", f"IBAN : {IBAN_A}"],
             xml=_cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A]))
    assert "ARITH_XML_CONSISTENT" in _codes(p)


def test_no_positive_flag_when_iban_mismatches(tmp_path):
    p = _pdf(tmp_path, "iban_bad.pdf",
             ["Facture", f"IBAN : {IBAN_B}", "Total TTC 120,00"],
             xml=_cii_xml("100.00", "20.00", "120.00", ibans=[IBAN_A]))
    codes = _codes(p)
    assert "ARITH_IBAN_MISMATCH" in codes
    assert "ARITH_XML_CONSISTENT" not in codes


def test_analyze_flags_xml_internal_inconsistent(tmp_path):
    # The embedded XML itself doesn't add up (basis+tax != grand) -> internal flag.
    # No visible totals block, so ONLY the XML-internal check should speak.
    p = _pdf(tmp_path, "xml_internal.pdf", ["Facture 2025-07"],
             xml=_cii_xml("100.00", "4.90", "204.90"))
    codes = _codes(p)
    assert "ARITH_XML_INTERNAL_INCONSISTENT" in codes, codes
    assert "ARITH_XML_VISIBLE_MISMATCH" not in codes  # no visible total to compare


def test_analyze_deposit_einvoice_no_flag(tmp_path):
    # Prepaid deposit: XML grand=110 but due=100 (10 prepaid), the page shows the
    # amount DUE (100,00). Visible 100 matches DuePayable in the XML total set, and
    # HT+VAT=TTC on the shown net/tax/total -> a fully legit invoice, no flag.
    p = _pdf(tmp_path, "deposit.pdf",
             ["Total HT 100,00", "TVA 10,00", "Total TTC 110,00", "Net à payer 100,00"],
             xml=_cii_xml("100.00", "10.00", "110.00", due="100.00", prepaid="10.00"))
    codes = _codes(p)
    assert "ARITH_XML_VISIBLE_MISMATCH" not in codes, codes
    assert "ARITH_XML_INTERNAL_INCONSISTENT" not in codes, codes


# --- Real-corpus detection (samples are gitignored; skip when absent) ----------
import os

# Was samples/legitimate/real/mustang_gnuaccounting_505.pdf until that folder
# became legitimate/web/zugferd/ under the reference corpus's own file names.
_REAL = ("samples/legitimate/web/zugferd/"
         "ZUGFeRDv1__correct__Mustangproject__MustangGnuaccountingBeispielRE-20170509_505.pdf")


@pytest.mark.skipif(not os.path.exists(_REAL), reason="real invoice sample not present")
def test_real_einvoice_clean_visible_edit_detected(tmp_path):
    # Headline scenario on a REAL Factur-X/ZUGFeRD invoice: a forger cleanly edits
    # the visible grand total (571,04 -> 671,04) but leaves the embedded XML
    # (571.04). The visible/machine amounts now disagree -> cross-check fires.
    # Whole-line redact+reinsert keeps the "label: amount" on one row so the
    # visible total stays extractable (a bare-number reinsert would split it).
    doc = fitz.open(_REAL)
    page = doc[0]
    needle = "Gesamtbetrag: 571,04 €"
    rects = page.search_for(needle)
    assert rects, "sample layout changed: inline total not found"
    r = rects[0]
    page.add_redact_annot(r, fill=(1, 1, 1))
    page.apply_redactions()
    page.insert_text(fitz.Point(r.x0, r.y1 - 2), "Gesamtbetrag: 671,04 €",
                     fontname="helv", fontsize=10)
    p = str(tmp_path / "real_edit.pdf")
    doc.save(p)
    doc.close()
    codes = _codes(p)
    assert "ARITH_XML_VISIBLE_MISMATCH" in codes, codes


@pytest.mark.skipif(not os.path.exists(_REAL), reason="real invoice sample not present")
def test_real_einvoice_untouched_no_flag():
    # The same real e-invoice, unmodified, must produce no TAMPER flag —
    # and now earns the machine-verified consistency positive signal.
    assert _codes(_REAL) == {"ARITH_XML_CONSISTENT"}


# =============================================================================
# UBL (OASIS / Peppol) — the second EN 16931 syntax (audit item 17)
# =============================================================================

UBL_NS = 'xmlns="urn:oasis:names:specification:ubl:schema:xsd:Invoice-2"'
CAC = 'xmlns:cac="urn:oasis:names:specification:ubl:schema:xsd:CommonAggregateComponents-2"'
CBC = 'xmlns:cbc="urn:oasis:names:specification:ubl:schema:xsd:CommonBasicComponents-2"'


def _ubl_xml(payable="120.00", tax_excl="100.00", tax_incl="120.00",
             tax="20.00", iban="FR7630006000011234567890189",
             root="Invoice", extra_tax_total=None,
             tax_currency="EUR", lmt_currency="EUR") -> bytes:
    """Minimal UBL invoice with document-level totals, tax and payee IBAN.

    `extra_tax_total`, if given, is an (amount, currencyID) pair rendered as a
    SECOND document-level TaxTotal sibling of the first -- the BT-111
    accounting-currency duplicate that a compliant UBL invoice may carry
    alongside the tax-currency TaxTotal, and which must be excluded from the
    summed `tax` rather than added to it. Its currencyID may be None to omit
    the attribute entirely.

    `tax_currency`/`lmt_currency` default to "EUR" (byte-identical to the
    original hardcoded template) and may be set to None to omit the
    currencyID attribute on, respectively, the PRIMARY document-level
    TaxTotal/TaxAmount and the LegalMonetaryTotal's three amounts.
    """
    ns = UBL_NS.replace("Invoice-2", f"{root}-2")

    def _attr(currency):
        return f' currencyID="{currency}"' if currency else ""

    extra_tt = (
        f'<cac:TaxTotal><cbc:TaxAmount{_attr(extra_tax_total[1])}>'
        f'{extra_tax_total[0]}</cbc:TaxAmount></cac:TaxTotal>'
        if extra_tax_total is not None else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<{root} {ns} {CAC} {CBC}>
  <cbc:ID>UBL-TEST-1</cbc:ID>
  <cac:PaymentMeans>
    <cac:PayeeFinancialAccount>
      <cbc:ID>{iban}</cbc:ID>
    </cac:PayeeFinancialAccount>
  </cac:PaymentMeans>
  <cac:TaxTotal>
    <cbc:TaxAmount{_attr(tax_currency)}>{tax}</cbc:TaxAmount>
  </cac:TaxTotal>
  {extra_tt}
  <cac:InvoiceLine>
    <cac:TaxTotal>
      <cbc:TaxAmount currencyID="EUR">999.99</cbc:TaxAmount>
    </cac:TaxTotal>
  </cac:InvoiceLine>
  <cac:LegalMonetaryTotal>
    <cbc:TaxExclusiveAmount{_attr(lmt_currency)}>{tax_excl}</cbc:TaxExclusiveAmount>
    <cbc:TaxInclusiveAmount{_attr(lmt_currency)}>{tax_incl}</cbc:TaxInclusiveAmount>
    <cbc:PayableAmount{_attr(lmt_currency)}>{payable}</cbc:PayableAmount>
  </cac:LegalMonetaryTotal>
</{root}>""".encode()


class TestUblTotals:
    def test_ubl_totals_parsed(self):
        """UBL LegalMonetaryTotal maps into the same dict as CII."""
        totals = xml_totals(_ubl_xml())
        assert totals is not None
        assert totals["basis"] == 100.00
        assert totals["tax"] == 20.00
        assert totals["grand"] == 120.00
        assert totals["due"] == 120.00
        assert 120.00 in totals["totals"] and 100.00 in totals["totals"]

    def test_ubl_line_level_taxtotal_ignored(self):
        """The InvoiceLine TaxTotal (999.99) must NOT pollute the document tax."""
        totals = xml_totals(_ubl_xml())
        assert totals["tax"] == 20.00

    def test_ubl_accounting_currency_taxtotal_excluded(self):
        """BT-111: a second document-level TaxTotal in the accounting currency
        (here USD, alongside the EUR LegalMonetaryTotal) is a duplicate of the
        tax-currency TaxTotal, NOT an additional amount -- it must be excluded
        from the summed `tax`, not summed into it (20.00 + 22.50 = 42.50 would
        be wrong)."""
        xml = _ubl_xml(extra_tax_total=("22.50", "USD"))
        totals = xml_totals(xml)
        assert totals is not None
        assert totals["tax"] == 20.00

    @pytest.mark.parametrize("extra, currency, tax_incl", [
        (("15.00", None), None, "120.00"),      # the accounting currency, which nothing names
        (("15.00", "USD"), "EUR", "120.00"),    # the accounting currency
        (("20.00", None), None, "120.00"),      # the same one twice
        (("5.50", None), None, "125.50"),       # one per VAT rate
        (("20.00", "EUR"), "EUR", "140.00"),    # one per VAT rate, equal by chance
    ])
    def test_ubl_several_honest_taxtotals_are_verified(self, tmp_path, extra, currency, tax_incl):
        xml = _ubl_xml(extra_tax_total=extra, tax_currency=currency, lmt_currency=currency,
                       tax_incl=tax_incl, payable=tax_incl)
        path = _pdf(tmp_path, "taxes.pdf", [f"Total TTC {tax_incl.replace('.', ',')}"], xml=xml)
        assert _codes(path) == {"ARITH_XML_CONSISTENT"}

    @pytest.mark.parametrize("extra, currency", [
        (("15.00", None), None), (("140.00", "USD"), "EUR"), (None, None)],
        ids=["no currency", "adds up in another currency", "one"])
    def test_ubl_taxtotals_that_never_add_up_are_flagged(self, tmp_path, extra, currency):
        """100 + 20 (or 15, or 35) is not 240."""
        xml = _ubl_xml(extra_tax_total=extra, tax_currency=currency, lmt_currency=currency,
                       tax_incl="240.00", payable="240.00")
        assert _codes(_pdf(tmp_path, "taxes.pdf", ["Total TTC 240,00"], xml=xml)) == {"ARITH_XML_INTERNAL_INCONSISTENT"}

    @pytest.mark.parametrize("unreadable", [b"", b"n/a"])
    @pytest.mark.parametrize("xml, element", [
        (_ubl_xml(tax_incl="240.00", payable="240.00"), b'<cbc:TaxAmount currencyID="EUR">'),
        (_cii_xml("100.00", "20.00", "240.00"), b'<ram:TaxTotalAmount currencyID="EUR">')], ids=["ubl", "cii"])
    def test_unreadable_tax_total_does_not_stop_the_check(self, xml, element, unreadable):
        assert element + b"20.00" in xml
        only = xml.replace(element + b"20.00", element + unreadable)
        if element.startswith(b"<cbc"):
            block = b"<cac:TaxTotal>" + element + unreadable + b"</cbc:TaxAmount></cac:TaxTotal>"
            both = xml.replace(b"<cac:TaxTotal>", block + b"<cac:TaxTotal>", 1)
        else:
            both = xml.replace(element, element + unreadable + b"</ram:TaxTotalAmount>" + element, 1)
        assert both != xml
        for forged in (only, both):
            assert internal_check(xml_totals(forged)).code == "ARITH_XML_INTERNAL_INCONSISTENT"
        # The honest twins: an exempt invoice, and one that adds up.
        assert internal_check(xml_totals(only.replace(b"240.00", b"100.00"))) is None
        assert internal_check(xml_totals(both.replace(b"240.00", b"120.00"))) is None

    def test_vat_left_out_of_the_xml_is_flagged(self):
        """No VAT total means no VAT: 100 is not 240."""
        xml = _cii_xml("100.00", "140.00", "240.00").replace(b'<ram:TaxTotalAmount currencyID="EUR">140.00</ram:TaxTotalAmount>', b"")
        assert internal_check(xml_totals(xml)).code == "ARITH_XML_INTERNAL_INCONSISTENT"
        assert internal_check(xml_totals(xml.replace(b"240.00", b"100.00"))) is None

    @pytest.mark.parametrize("currency", [b"<ram:InvoiceCurrencyCode>EUR</ram:InvoiceCurrencyCode>", b""])
    def test_cii_accounting_currency_written_first(self, currency):
        xml = _cii_xml("100.00", "20.00", "120.00").replace(
            b"<ram:TaxTotalAmount", b'<ram:TaxTotalAmount currencyID="GBP">17.20</ram:TaxTotalAmount><ram:TaxTotalAmount', 1).replace(
            b"<ram:SpecifiedTradeSettlementHeader", currency + b"<ram:SpecifiedTradeSettlementHeader", 1)
        assert xml_totals(xml)["tax"] == 20.0

    def test_ubl_internal_inconsistency_flagged(self):
        """100 + 20 != 130 -> ARITH_XML_INTERNAL_INCONSISTENT."""
        totals = xml_totals(_ubl_xml(tax_incl="130.00", payable="130.00"))
        flag = internal_check(totals)
        assert flag is not None and flag.code == "ARITH_XML_INTERNAL_INCONSISTENT"

    def test_ubl_internal_consistency_clears(self):
        assert internal_check(xml_totals(_ubl_xml())) is None

    def test_ubl_creditnote_root_recognized(self):
        totals = xml_totals(_ubl_xml(root="CreditNote"))
        assert totals is not None and totals["grand"] == 120.00

    def test_ubl_without_taxinclusive_skips(self):
        """No grand total -> None (nothing to check), same as CII."""
        xml = _ubl_xml().replace(
            b"<cbc:TaxInclusiveAmount currencyID=\"EUR\">120.00</cbc:TaxInclusiveAmount>", b"")
        assert xml_totals(xml) is None


class TestUblIbans:
    def test_ubl_payee_iban_extracted(self):
        assert _xml_ibans(_ubl_xml()) == {"FR7630006000011234567890189"}

    def test_ubl_invalid_iban_filtered(self):
        """A non-mod-97 ID under PayeeFinancialAccount is dropped."""
        assert _xml_ibans(_ubl_xml(iban="FR7630006000011234567890000")) == set()

    def test_ubl_iban_mismatch_flag(self):
        """Visible IBAN disjoint from UBL payee IBAN -> ARITH_IBAN_MISMATCH."""
        text = "Payez sur IBAN DE89370400440532013000 merci"
        flag = check_iban(text, _ubl_xml())
        assert flag is not None and flag.code == "ARITH_IBAN_MISMATCH"

    def test_ubl_iban_overlap_clears(self):
        text = "IBAN FR76 3000 6000 0112 3456 7890 189"
        assert check_iban(text, _ubl_xml()) is None


# =============================================================================
# Totals laid out as a table: label in one column, value in another (issue #122)
# =============================================================================

def _table_pdf(tmp_path, rows, xml, xml_name="factur-x.xml", extra=()):
    """An invoice whose rows are tuples of cells, one table column per cell.

    Every row is drawn on one baseline; PyMuPDF's plain text still puts each
    cell on its own line, which is what hid the visible total.
    """
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    y = 500
    for cells in rows:
        for x, cell in zip((56, 250, 350, 450), cells):
            if cell:
                page.insert_text(fitz.Point(x, y), cell, fontname="helv", fontsize=11)
        y += 18
    for line in extra:
        page.insert_text(fitz.Point(56, y), line, fontname="helv", fontsize=11)
        y += 18
    doc.embfile_add(xml_name, xml)
    path = str(tmp_path / "table.pdf")
    doc.save(path)
    doc.close()
    return path


def _flag(pdf_path, code):
    result = analyze_arithmetic(extract_pdf_data(pdf_path))
    return next((f for f in result.flags if f.code == code), None)


FR_ROWS = [("Total HT :", "", "", "3 000,00 EUR"), ("TVA 20 % :", "", "", "600,00 EUR")]


class TestTwoColumnTotal:
    CII = _cii_xml("3000.00", "600.00", "3600.00", ibans=[IBAN_A])
    UBL = _ubl_xml(payable="3600.00", tax_excl="3000.00", tax_incl="3600.00",
                   tax="600.00", iban=IBAN_A)

    def test_plain_text_alone_misses_the_total(self, tmp_path):
        """The bug: the label and its value are on two lines of plain text."""
        path = _table_pdf(tmp_path, [("TOTAL TTC :", "", "", "3 600,00 EUR")], self.CII)
        text = extract_pdf_data(path).text_by_page[0]
        assert "TOTAL TTC :\n3 600,00 EUR" in text
        assert _grand_total(text) is None
        assert read_visible_total(path, text, lambda value: False, set()) == (3600.0, False)

    @pytest.mark.parametrize("xml, name", [(CII, "factur-x.xml"), (UBL, "invoice.xml")],
                             ids=["cii", "ubl"])
    def test_edited_total_is_flagged_even_when_the_iban_matches(self, tmp_path, xml, name):
        path = _table_pdf(tmp_path, FR_ROWS + [("TOTAL TTC :", "", "", "4 600,00 EUR")],
                          xml, name, extra=[f"IBAN : {IBAN_A}"])
        flag = _flag(path, "ARITH_XML_VISIBLE_MISMATCH")
        assert flag is not None and flag.severity == "critical"
        assert flag.details["visible"] == 4600.0
        assert _flag(path, "ARITH_XML_CONSISTENT") is None

    @pytest.mark.parametrize("xml, name", [(CII, "factur-x.xml"), (UBL, "invoice.xml")],
                             ids=["cii", "ubl"])
    def test_genuine_total_is_verified(self, tmp_path, xml, name):
        path = _table_pdf(tmp_path, FR_ROWS + [("TOTAL TTC :", "", "", "3 600,00 EUR")],
                          xml, name, extra=[f"IBAN : {IBAN_A}"])
        assert _codes(path) == {"ARITH_XML_CONSISTENT"}
        assert _flag(path, "ARITH_XML_CONSISTENT").details == {
            "total_verified": True, "iban_verified": True}

    @pytest.mark.parametrize("vat_label", ["Total TVA", "Total taxes", "VAT total"])
    def test_vat_total_row_neither_hides_nor_replaces_the_total(self, tmp_path, vat_label):
        vat_row = (vat_label, "", "", "600,00 EUR")
        forged = _table_pdf(tmp_path, [vat_row, ("Total TTC", "", "", "4 600,00 EUR")], self.CII)
        assert _codes(forged) == {"ARITH_XML_VISIBLE_MISMATCH"}
        # The VAT total alone is not read as a grand total contradicting the XML.
        assert _codes(_table_pdf(tmp_path, [vat_row], self.CII)) == set()

    @pytest.mark.parametrize("row", [
        ("Total", "3 000,00", "600,00", "3 600,00"),     # net | VAT | gross recap
        ("Total TTC", "Acompte", "", "50,00"),           # the amount is the other label's
        ("Total", "3", "600,00", ""),                    # 3 items, or 3 600,00?
    ])
    def test_unclear_row_stays_silent(self, tmp_path, row):
        assert _codes(_table_pdf(tmp_path, [row], self.CII)) == set()

    @pytest.mark.parametrize("label", [
        "Total remise", "TVA totale", "Total remise TTC", "Total remises T.T.C.",
        "Total (HT)", "Total H.T.", "Total net", "Total facture TVA", "Total (TVA)",
    ])
    def test_other_total_is_not_the_grand_total(self, tmp_path, label):
        """The real total has a label we do not know: stay silent."""
        rows = [(label, "", "", "50,00 EUR"), ("Net TTC", "", "", "3 600,00 EUR")]
        assert "ARITH_XML_VISIBLE_MISMATCH" not in _codes(_table_pdf(tmp_path, rows, self.CII))

    @pytest.mark.parametrize("label", [
        "Total", "Total en EUR", "Total incl. VAT", "Total inkl. MwSt.",
        "Total (TTC)", "Total T.T.C.", "Total T.T.C", "TOTAL GÉNÉRAL TTC",
        "Total général T.T.C.", "Total EUR TTC", "Total facture TTC",
        "Total de la facture", "Total net TTC", "Total toutes taxes comprises",
        "Montant total (TTC)", "Total à régler", "Total due", "Invoice total",
    ])
    def test_grand_total_label_is_read(self, tmp_path, label):
        row = (label, "", "", "4 600,00 EUR")
        path = _table_pdf(tmp_path, [row], self.CII)
        assert _codes(path) == {"ARITH_XML_VISIBLE_MISMATCH"}
        # Next to an untouched inline total, the forged one is never verified.
        path = _table_pdf(tmp_path, [row], self.CII, extra=["Net a payer : 3 600,00 EUR"])
        assert _codes(path) == set()

    def test_two_different_totals_are_never_verified(self, tmp_path):
        """A forged two-column total next to an untouched inline one."""
        path = _table_pdf(tmp_path, [("Total TTC", "", "", "4 600,00 EUR")], self.CII,
                          extra=["Net a payer : 3 600,00 EUR"])
        assert _codes(path) == set()

    def test_two_different_totals_keep_the_inline_mismatch(self, tmp_path):
        path = _table_pdf(tmp_path, [("Net a payer", "", "", "3 600,00 EUR")], self.CII,
                          extra=["Total TTC : 4 600,00 EUR"])
        assert _codes(path) == {"ARITH_XML_VISIBLE_MISMATCH"}

    def test_net_total_on_the_same_row_does_not_hide_a_forged_total(self, tmp_path):
        """`Total HT` and the forged `Total TTC` share a baseline; the untouched
        `Net a payer` sits in two columns below."""
        rows = [("Total HT : 3 000,00", "Total TTC : 4 600,00", "", ""),
                ("Net a payer", "", "", "3 600,00 EUR")]
        assert _codes(_table_pdf(tmp_path, rows, self.CII)) == {"ARITH_XML_VISIBLE_MISMATCH"}

    def test_net_and_grand_total_in_four_cells_of_one_row(self, tmp_path):
        forged = [("Total HT", "3 000,00", "Total TTC", "4 600,00")]
        assert _codes(_table_pdf(tmp_path, forged, self.CII)) == {"ARITH_XML_VISIBLE_MISMATCH"}
        genuine = [("Total HT", "3 000,00", "Total TTC", "3 600,00")]
        assert _codes(_table_pdf(tmp_path, genuine, self.CII)) == {"ARITH_XML_CONSISTENT"}

    @pytest.mark.parametrize("row", [
        ("Total TTC : 4 600,00", "", "Net a payer : 3 600,00", ""),
        ("Total TTC", "4 600,00", "Net a payer", "3 600,00"),
    ], ids=["label and value together", "one cell each"])
    def test_two_totals_on_one_row_are_never_verified(self, tmp_path, row):
        assert _codes(_table_pdf(tmp_path, [row], self.CII)) == set()

    IBAN = f"IBAN : {IBAN_A}"

    @pytest.mark.parametrize("rows, lines", [
        ([("Total TTC", "", "", "3 600,00 EUR")], ["Total commande : 4 600,00 EUR"]),
        ([("Total TTC", "", "", "3 600,00 EUR"), ("Total commande", "", "", "4 600,00 EUR")], []),
        ([("Total TTC", "", "", "4 600,00 EUR")], ["Net a payer : 3 600,00 EUR"]),
        ([], ["Total : 1 200,00 EUR", "Total de votre facture : 3 600,00 EUR"]),
        ([("Total TTC", "", "", "3 600,00 EUR")], ["Total : 1 200,00 EUR"]),
    ], ids=["inline order total", "order total in columns", "two named totals",
            "section sum first", "inline section sum"])
    def test_totals_that_disagree_conclude_nothing(self, tmp_path, rows, lines):
        """One may be forged, one may be an honest section sum. No alarm, and no
        bonus either, although the IBAN matches."""
        assert _codes(_table_pdf(tmp_path, rows, self.CII, extra=[*lines, self.IBAN])) == set()

    def test_deposit_invoice_is_verified(self, tmp_path):
        """Two totals, both in the XML: the grand total and what is left to pay."""
        xml = self.CII.replace(b"<ram:DuePayableAmount>3600.00", b"<ram:DuePayableAmount>2600.00")
        assert xml != self.CII
        rows = [("Total TTC", "", "", "3 600,00 EUR"), ("Net a payer", "", "", "2 600,00 EUR")]
        assert _codes(_table_pdf(tmp_path, rows, xml)) == {"ARITH_XML_CONSISTENT"}

    @pytest.mark.parametrize("label", ["Total remise", "Total des remises", "Total discount"])
    def test_discount_line_is_not_a_total(self, tmp_path, label):
        """Verified when the XML states the discount too, else nothing is said."""
        rows, lines = [("Total TTC", "", "", "3 600,00 EUR")], [f"{label} : 50,00 EUR", self.IBAN]
        assert _codes(_table_pdf(tmp_path, rows, self.CII, extra=lines)) == set()
        xml = self.CII.replace(b"<ram:GrandTotalAmount>",
                               b"<ram:AllowanceTotalAmount>50.00</ram:AllowanceTotalAmount>"
                               b"<ram:GrandTotalAmount>", 1)
        assert xml != self.CII
        assert _codes(_table_pdf(tmp_path, rows, xml, extra=lines)) == {"ARITH_XML_CONSISTENT"}

    @pytest.mark.parametrize("line", [
        "Total remise : 50,00 EUR Total TTC : 4 600,00 EUR",
        "Total HT : 3 000,00 EUR Total TTC : 4 600,00 EUR",
        "Total remise déduite : 4 600,00 EUR",
        "Total TTC (TVA 20,00 % incluse) : 4 600,00 EUR",
        "Total : 4 600,00 EUR (HT : 3 000,00 EUR)",
        "Total 4 600,00 EUR TTC dont TVA 600,00 EUR",
        "Total avec TVA : 4 600,00 EUR",
        "Total net de remise : 4 600,00 EUR",
        "Montant T.T.C. : 4 600,00 EUR",
        "Gesamtbetrag mit MwSt. : 4 600,00 EUR",
        "Gesamtbetrag (enthält 19 % MwSt.) 4 600,00 EUR",
        "Gesamtbetrag MwSt. inkl. 4 600,00 EUR",
        "Total 4 600,00 EUR TVA comprise",
        "Total TTC 4 600,00 TVA 20 % 600,00",
        "Total TTC 4 600,00 TVA à 20 % 600,00",
        "Total TTC 4 600,00 € TVA 20 % : 600,00 €",
        "Total TTC 4 600,00 € TVA (20 %) 600,00 €",
        "Total 4 600,00 TTC 600,00 TVA",
        "Total 4 600,00 € TTC / 3 000,00 € HT",
        "Total : 4 600,00 TTC (3 000,00 HT, 600,00 TVA)",
        "Gesamtbetrag 4 600,00 EUR MwSt. 19 % : 600,00 EUR",
        "Gesamtbetrag 4 600,00 EUR (MwSt. enthalten)",
        # No tax takes half of an invoice: whatever the label, a total.
        "Total TVA et port compris 4 600,00 EUR",
        "Total moins remise : 4 600,00 EUR",
        "Escompte : néant Total : 4 600,00 EUR",
        "Gesamtbetrag samt MwSt. : 4 600,00 EUR",
    ])
    def test_forged_total_on_a_line_that_names_another_sum(self, tmp_path, line):
        path = _table_pdf(tmp_path, [], self.CII, extra=[line, self.IBAN])
        assert _codes(path) == {"ARITH_XML_VISIBLE_MISMATCH"}

    @pytest.mark.parametrize("line", [
        "TVA totale : 600,00 EUR", "Montant total de la TVA : 600,00 EUR",
        "Total TVA (20,00 %) : 600,00 EUR", "Total 3 000,00 EUR HT",
        "Total TVA : 600,00 EUR TTC : 3 600,00 EUR", "Total 3 000,00 HT 3 600,00 TTC",
        "Total 3 000,00 HT 600,00 TVA 3 600,00 TTC", "Total TTC 3 000,00 600,00 3 600,00",
        "Total HT 3 000,00 TVA 600,00 TTC 3 600,00",
        "Total HT 3 000,00 + TVA 600,00 = 3 600,00 TTC", "Total HT / TTC : 3 000,00 / 3 600,00",
        "Total : 3 600,00 EUR (HT : 3 000,00 EUR, TVA : 600,00 EUR)",
    ])
    def test_vat_and_net_sums_are_not_a_second_total(self, tmp_path, line):
        path = _table_pdf(tmp_path, [("Total TTC", "", "", "3 600,00 EUR")], self.CII,
                          extra=[line, self.IBAN])
        assert _codes(path) == {"ARITH_XML_CONSISTENT"}

    @pytest.mark.parametrize("line", [
        "Total 3 000,00 HT 4 600,00 TTC",       # which one is the total?
        "Total 3 000,00 HT 600,00 TVA 4 600,00 TTC",
        "Total TTC 3 000,00 600,00 4 600,00",
        "Total TVA : 600,00 EUR TTC : 4 600,00 EUR",
        "Total HT : 3 000,00 EUR TTC : 4 600,00 EUR",
        "Total HT 3 000,00 + TVA 600,00 = 4 600,00 TTC",
        "Total HT 3 000,00 TVA 600,00 4 600,00 TTC",
        "Total HT 3 000,00 4 600,00 TTC",
        "Total HT / TTC : 3 000,00 / 4 600,00",
        "Total TVA : 1 600,00 EUR",             # a VAT sum the XML does not know
        "Total remise 5 % : 4 600,00 EUR",      # a label nobody expects
    ])
    def test_unexplained_amount_prevents_any_bonus(self, tmp_path, line):
        """No alarm: an honest page can print it. No bonus either, although the
        real total and the IBAN match."""
        path = _table_pdf(tmp_path, [("Total TTC", "", "", "3 600,00 EUR")], self.CII,
                          extra=[line, self.IBAN])
        assert _codes(path) == set()

    @pytest.mark.parametrize("quantity", ["12,50 h", "12,50 heures", "12,50"])
    def test_hours_in_a_total_row_are_not_the_total(self, tmp_path, quantity):
        row = ("Total", quantity, "3 000,00 EUR", "")
        assert "ARITH_XML_VISIBLE_MISMATCH" not in _codes(_table_pdf(tmp_path, [row], self.CII))
        path = _table_pdf(tmp_path, [], self.CII, extra=[f"Total {quantity} 3 000,00 EUR"])
        assert "ARITH_XML_VISIBLE_MISMATCH" not in _codes(path)

    def test_discount_next_to_a_forged_total_does_not_hide_it(self, tmp_path):
        path = _table_pdf(tmp_path, [("Total TTC", "", "", "4 600,00 EUR")], self.CII,
                          extra=["Total remise : 50,00 EUR"])
        assert _codes(path) == {"ARITH_XML_VISIBLE_MISMATCH"}

    @pytest.mark.parametrize("total, codes", [
        ("3 600,00 TTC", {"ARITH_XML_CONSISTENT"}), ("4 600,00 TTC", set())])
    def test_net_vat_and_gross_in_one_row(self, tmp_path, total, codes):
        row = ("Total", "3 000,00 HT", "600,00 TVA", total)
        assert _codes(_table_pdf(tmp_path, [row], self.CII, extra=[self.IBAN])) == codes

    @pytest.mark.parametrize("line", [
        "Gesamtbetrag 2 600,00 EUR (MwSt. 19 %)", "Gesamtbetrag 2 600,00 EUR (19 % MwSt.)",
        "Gesamtbetrag nach Steuern : 2 600,00", "Total after tax: 2 600,00",
        "Total TTC 2 600,00 EUR TVA 20 %", "Total 2 600,00 € + VAT", "Total 2 600,00 (ex VAT)",
        "Gesamtbetrag nach 19 % MwSt. : 2 600,00", "Total after all taxes: 2 600,00",
        "Total remise incluse : 2 600,00", "Total avec remise : 2 600,00",
        "Net amount due : 2,600.00", "Escompte : néant Total : 2 600,00",
    ])
    def test_lowered_total_next_to_a_vat_word(self, tmp_path, line):
        path = _table_pdf(tmp_path, [], self.CII, extra=[line, self.IBAN])
        assert _codes(path) == {"ARITH_XML_VISIBLE_MISMATCH"}

    @pytest.mark.parametrize("line", [
        "Total remise : 5 000,00 EUR", "Total discount: 5 000,00", "Remise totale : 5 000,00", "Total brut HT : 8 600,00 EUR",
        "Total brut avant remise : 8 600,00",
    ])
    def test_discount_above_the_total_is_not_a_forged_total(self, tmp_path, line):
        """8 600 less 5 000: a discount has no upper bound, unlike a tax."""
        rows = [("Net TTC", "", "", "3 600,00")]          # an honest total no anchor reads
        assert _codes(_table_pdf(tmp_path, rows, self.CII, extra=[line, self.IBAN])) == set()

    @pytest.mark.parametrize("cells", [
        ("MwSt.-Gesamtbetrag", "", "", "600,00"), ("VAT amount due", "", "", "600,00"),
        ("Steuergesamtbetrag", "", "", "600,00"), ("TVA", "", "Montant total", "600,00"),
        ("TVA : 20 %", "", "Total", "600,00"), ("TVA : taux normal", "", "Total", "600,00"),
    ])
    def test_vat_sum_named_before_the_anchor_is_not_a_total(self, tmp_path, cells):
        rows = [cells, ("Rechnungsbetrag", "", "", "3 600,00")]
        assert _codes(_table_pdf(tmp_path, rows, self.CII, extra=[self.IBAN])) == {
            "ARITH_XML_CONSISTENT"}

    @pytest.mark.parametrize("cells, codes", [
        (("Escompte : néant", "", "Total", "4 600,00"), {"ARITH_XML_VISIBLE_MISMATCH"}),
        (("Escompte : néant", "", "Total", "2 600,00"), {"ARITH_XML_VISIBLE_MISMATCH"}),
        (("Escompte : 0 %", "", "Total", "2 600,00"), {"ARITH_XML_VISIBLE_MISMATCH"}),
        (("Escompte : 2 % sous 8 jours", "", "Total", "4 600,00"), {"ARITH_XML_VISIBLE_MISMATCH"}),
        (("Remise : fidélité", "", "Total", "50,00"), set()),
        (("Remise", "", "Total", "5 000,00"), set()),
        (("Remise :", "", "Montant total", "50,00"), set()),
    ])
    def test_discount_in_the_cell_before_the_total(self, tmp_path, cells, codes):
        """No discount, or an amount above every sum of the XML: this is a total."""
        rows = [cells, ("Rechnungsbetrag", "", "", "3 600,00")]
        assert _codes(_table_pdf(tmp_path, rows, self.CII, extra=[self.IBAN])) == codes

    @pytest.mark.parametrize("rows, codes", [
        # The real total has a label no anchor reads: no alarm, but no bonus either,
        # a total lowered to 3 000,00 would look the same.
        ([("Total", "", "", "3 000,00"), ("Net TTC", "", "", "3 660,00")], set()),
        ([("Total : 3 000,00",), ("Net TTC", "", "", "3 660,00")], set()),
        ([("Total", "", "", "3 000,00"), ("Total TTC", "", "", "3 660,00")],
         {"ARITH_XML_CONSISTENT"}),
        ([("Total", "", "", "3 000,00"), ("Total TTC", "", "", "4 660,00")],
         {"ARITH_XML_VISIBLE_MISMATCH"}),
        ([("Total TTC", "", "", "3 000,00")], {"ARITH_XML_VISIBLE_MISMATCH"}),
        # Next to the goods, a bare total can be a section sum, or the sum before a discount.
        ([("Total", "", "", "1 200,00"), ("Total", "", "", "3 000,00"),
          ("Net TTC", "", "", "3 660,00")], set()),
        ([("Total : 1 200,00",), ("Total", "", "", "3 000,00")], set()),
        ([("Total", "", "", "5 000,00"), ("Total", "", "", "3 000,00"),
          ("Net TTC", "", "", "3 660,00")], set()),
        ([("Total", "", "", "3 000,00"), ("Total", "", "", "3 660,00")],
         {"ARITH_XML_CONSISTENT"}),
    ])
    def test_total_before_a_shipping_charge(self, tmp_path, rows, codes):
        """3 000 of goods + 50 of shipping: the XML states 3 000 as LineTotalAmount."""
        xml = _cii_xml("3050.00", "610.00", "3660.00", ibans=[IBAN_A]).replace(
            b"<ram:LineTotalAmount>3050.00", b"<ram:LineTotalAmount>3000.00")
        path = _table_pdf(tmp_path, [*rows, ("Frais de port", "", "", "50,00")], xml,
                          extra=[self.IBAN])
        assert _codes(path) == codes

    def test_vat_number_on_the_row_of_a_forged_total_does_not_hide_it(self, tmp_path):
        row = ("USt-IdNr. DE123456789", "", "Gesamtbetrag", "4 600,00")
        assert _codes(_table_pdf(tmp_path, [row], self.CII)) == {"ARITH_XML_VISIBLE_MISMATCH"}

    def test_unidentified_total_alone_is_read(self, tmp_path):
        path = _table_pdf(tmp_path, [], self.CII, extra=["Total commande : 4 600,00 EUR"])
        assert _codes(path) == {"ARITH_XML_VISIBLE_MISMATCH"}

    def test_unreadable_file_falls_back_to_the_plain_text(self, tmp_path):
        """The total can still contradict the XML, it cannot be verified."""
        assert read_visible_total(
            str(tmp_path / "gone.pdf"), "Total TTC 120,00", lambda value: False, set()) == (120.0, True)
        assert read_visible_total(
            str(tmp_path / "gone.pdf"), "Total TTC 120,00", lambda value: True, set()) == (120.0, False)

    def test_a_failed_reading_is_not_a_verified_total(self, tmp_path, monkeypatch):
        path = _table_pdf(tmp_path, [("Total TTC", "", "", "3 600,00 EUR")], self.CII,
                          extra=[self.IBAN])
        assert _codes(path) == {"ARITH_XML_CONSISTENT"}

        def fail(*args):
            raise RuntimeError("simulated")
        monkeypatch.setattr(visible_total, "read_totals", fail)
        assert _codes(path) == set()


@pytest.mark.parametrize("line, expected", [
    ("Total TTC -233,47 \u20ac", -233.47),
    ("Total TTC   \u2212233,47", -233.47),       # true minus sign
    ("Grand total -\u20ac1,233.47", -1233.47),
    ("Gesamtbetrag   8,79-", -8.79),           # minus written after the amount
    ("Total TTC - 233,47", 233.47),            # a separator, not a sign
    ("Total   TTC   233,47", 233.47),          # widely spaced words
    ("Total tax included 120.00", 120.0),      # a grand total, not the VAT sum
    ("Total TVA comprise 120,00", 120.0),
])
def test_grand_total_line_reading(line, expected):
    assert _grand_total(line) == expected


@pytest.mark.parametrize("line, kind, values", [
    ("Total TTC : 120,00 EUR", "to pay", {120.0}),
    ("Total général : 120,00 EUR", "total", {120.0}),
    ("Total commande : 120,00 EUR", "unknown", {120.0}),
    ("Total T.V.A. : 20,00", "other", {20.0}),
    ("Gesamtbetrag der Umsatzsteuer   20,00", "other", {20.0}),
    ("Gesamtbetrag der gesetzlichen MwSt.   20,00", "other", {20.0}),
    ("Gesamtbetrag der enthaltenen MwSt.   20,00", "other", {20.0}),
    ("Gesamtbetrag 19 % MwSt.   20,00", "other", {20.0}),
    ("Gesamtbetrag   20,00 MwSt.", "other", {20.0}),
    ("Gesamtbetrag 20,00 CHF MwSt.", "other", {20.0}),
    ("Total 20.00 £ VAT", "other", {20.0}),
    ("Total 20,00 euros de TVA", "other", {20.0}),
    ("Gesamtbetrag der Umsatzsteuer nach Steuersatz : 20,00", "other", {20.0}),
    ("Gesamtbetrag nach MwSt.-Satz : 20,00", "other", {20.0}),
    ("Total 20,00 EUR TVA 20 %", "other", {20.0}),
    ("Total taxes et contributions : 45,00", "other", {45.0}),      # an energy bill
    ("Gesamtbetrag nach Steuern : 120,00", "to pay", {120.0}),
    ("Total après taxes : 120,00", "unknown", {120.0}),
    ("Total remises TTC : 20,00", "other", {20.0}),
    ("Total remises, TVA incluse : 20,00", "other", {20.0}),
    ("Total Umsatzsteuer   20,00", "other", {20.0}),
    ("Gesamtbetrag einschließlich MwSt.   120,00", "to pay", {120.0}),
    ("Gesamtbetrag der Rechnung mit MwSt.   120,00", "to pay", {120.0}),
    ("Sous-total TTC : 50,00", None, set()),    # one per section, unknown to the XML
    # HT and TVA written after their amounts: 90,00 is a net sum, not the total.
    ("Total 90,00 HT 18,00 TVA", "other", {90.0, 18.0}),
    ("Total 90,00 HT 18,00 TVA 20 % 108,00 TTC", "other", {90.0, 18.0, 108.0}),
    ("Gesamtbetrag inkl. MwSt.   120,00 EUR", "to pay", {120.0}),
    ("Total   100,00   20,00   120,00", "other", {100.0, 20.0, 120.0}),
    ("Total H.T. : 100,00", None, set()),       # net totals are left out
])
def test_kind_of_a_total_line(line, kind, values):
    assert {(r.kind, r.value) for r in read_totals(line, largest_sum=120.0)} == {(kind, value) for value in values}


def test_very_long_line_is_read():
    """No recursion error on a hostile line."""
    readings = read_totals("Total 7,00" + " HT 1,00" * 3000)
    assert {(r.kind, r.value) for r in readings} == {("total", 7.0), ("other", 1.0)}


def test_no_amount_of_a_total_line_disappears():
    readings = read_totals("Total TTC : 120,00 (HT : 100,00) soit 787,15 francs")
    assert {(r.kind, r.value) for r in readings} == {
        ("to pay", 120.0), ("other", 100.0), ("other", 787.15)}


class TestCreditNotes:
    ROW = [("Total TTC", "", "", "-120,00 EUR")]

    @pytest.mark.parametrize("header", ["ExchangedDocument", "HeaderExchangedDocument"])
    def test_cii_381_negative_page_matches_positive_xml(self, tmp_path, header):
        xml = _cii_xml("100.00", "20.00", "120.00", type_code="381", header=header)
        assert _codes(_table_pdf(tmp_path, self.ROW, xml)) == {"ARITH_XML_CONSISTENT"}

    @pytest.mark.parametrize("code", ["261", "396", "502"])  # self-billed, factored
    def test_other_credit_note_codes(self, tmp_path, code):
        xml = _cii_xml("100.00", "20.00", "120.00", type_code=code)
        assert _codes(_table_pdf(tmp_path, self.ROW, xml)) == {"ARITH_XML_CONSISTENT"}

    def test_ubl_creditnote_negative_page_matches_positive_xml(self, tmp_path):
        path = _table_pdf(tmp_path, self.ROW, _ubl_xml(root="CreditNote"), "credit.xml")
        assert _codes(path) == {"ARITH_XML_CONSISTENT"}

    def test_ubl_invoice_type_381_is_a_credit_note(self, tmp_path):
        xml = _ubl_xml().replace(
            b"<cac:", b"<cbc:InvoiceTypeCode>381</cbc:InvoiceTypeCode><cac:", 1)
        assert xml_totals(xml)["credit_note"] is True
        path = _table_pdf(tmp_path, self.ROW, xml, "invoice.xml")
        assert _codes(path) == {"ARITH_XML_CONSISTENT"}

    def test_edited_credit_note_is_still_flagged(self, tmp_path):
        xml = _cii_xml("100.00", "20.00", "120.00", type_code="381")
        path = _table_pdf(tmp_path, [("Total TTC", "", "", "-920,00 EUR")], xml)
        assert _codes(path) == {"ARITH_XML_VISIBLE_MISMATCH"}

    def test_correction_with_negative_totals_on_both_sides(self, tmp_path):
        """Rechnungskorrektur (384): the sign is kept, so it matches as is."""
        xml = _cii_xml("-7.67", "-1.12", "-8.79", type_code="384")
        path = _table_pdf(tmp_path, [("Bruttobetrag", "", "", "-8,79")], xml)
        assert _codes(path) == {"ARITH_XML_CONSISTENT"}

    def test_plain_invoice_gets_no_sign_tolerance(self):
        """380, or a tax's own TypeCode reading 381, is not a credit note."""
        invoice = _cii_xml("100.00", "20.00", "120.00", type_code="380")
        stray = _cii_xml("100.00", "20.00", "120.00", type_code="381", header="TradeTax")
        for xml in (invoice, stray):
            flag = cross_check(-120.0, xml_totals(xml))
            assert flag is not None and flag.code == "ARITH_XML_VISIBLE_MISMATCH"


@pytest.mark.parametrize("label", [
    "Gesamtbetrag der Zuschl\u00e4ge", "Gesamtbetrag der Abschl\u00e4ge",
    "Gesamtbetrag   der   Abschl\u00e4ge",       # words spaced like columns
])
def test_german_charge_and_allowance_lines_are_not_the_total(tmp_path, label):
    xml = _cii_xml("100.00", "19.00", "119.00")
    charge = (label, "", "", "-9,07")
    assert _codes(_table_pdf(tmp_path, [charge], xml)) == set()
    # Next to the real total, they do not make it ambiguous either.
    total = ("Bruttobetrag", "", "", "119,00")
    assert _codes(_table_pdf(tmp_path, [charge, total], xml)) == {"ARITH_XML_CONSISTENT"}


class TestAmountDueAboveTheTotal:
    """The accounting software pays the amount due of the XML."""

    @staticmethod
    def _path(tmp_path, *lines, syntax="cii", due="4800.00", grand="1200.00", basis="1000.00", tax="200.00"):
        xml = (_cii_xml(basis, tax, grand, due=due) if syntax == "cii"
               else _ubl_xml(payable=due, tax_excl=basis, tax_incl=grand, tax=tax))
        return _pdf(tmp_path, "due.pdf", ["Total HT : 1 000,00 EUR", "TVA 20 % : 200,00 EUR", *lines], xml=xml)

    @pytest.mark.parametrize("syntax", ["cii", "ubl"])
    @pytest.mark.parametrize("line", ["TOTAL TTC : 1 200,00 EUR", "TOTAL TTC : 1 200,00 EUR    Client n° 4800"])
    def test_not_printed_is_flagged(self, tmp_path, syntax, line):
        path = self._path(tmp_path, line, syntax=syntax)
        assert _codes(path) == {"ARITH_XML_VISIBLE_MISMATCH"}
        flag = _flag(path, "ARITH_XML_VISIBLE_MISMATCH")
        assert "4 800,00" in get_flag_sentence(flag, "fr").replace("\u202f", " ").replace("\xa0", " ")
        assert "4,800.00" in get_flag_sentence(flag, "en")

    @pytest.mark.parametrize("due_line", [
        "Net a payer : 4 800,00 EUR", "Net a payer 4800 EUR", "Zahlbetrag 4.800,00", "Amount due EUR 4,800.00",
        "A payer CHF 4'800.-", "Net a payer .......4 800,00", "Net a payer . . . .4.800,00"])
    def test_earlier_balance_printed_is_clean(self, tmp_path, due_line):
        path = self._path(tmp_path, "TOTAL TTC : 1 200,00 EUR", "Solde anterieur : 3 600,00 EUR", due_line)
        assert "ARITH_XML_VISIBLE_MISMATCH" not in _codes(path)

    @pytest.mark.parametrize("due", ["200.00", "0.00", "1200.40"], ids=["deposit", "paid", "rounded"])
    def test_other_honest_amounts_due_are_verified(self, tmp_path, due):
        assert _codes(self._path(tmp_path, "TOTAL TTC : 1 200,00 EUR", due=due)) == {"ARITH_XML_CONSISTENT"}

    def test_negative_correction_with_nothing_due(self):
        totals = xml_totals(_cii_xml("-7.67", "-1.12", "-8.79", due="0.00"))
        assert check_due("Bruttobetrag -8,79", totals) is None

    def test_page_that_speaks_of_other_sums_is_not_compared(self):
        """A scan, or the XML of another invoice: cross_check reads the total when there is one."""
        assert check_due("Facture 2026-07", xml_totals(_cii_xml("1000.00", "200.00", "1200.00", due="4800.00"))) is None


class TestPrintedSumsNextToAnXml:
    def _codes(self, tmp_path, rows, xml):
        return _codes(_table_pdf(tmp_path, [(label, "", "", amount) for label, amount in rows], xml))

    @pytest.mark.parametrize("syntax", ["cii", "ubl"])
    def test_page_that_does_not_add_up_is_flagged(self, tmp_path, syntax):
        """The total was changed on both sides, the net and the VAT only in the XML."""
        xml = (_cii_xml("2000.00", "400.00", "2400.00") if syntax == "cii"
               else _ubl_xml(payable="2400.00", tax_excl="2000.00", tax_incl="2400.00", tax="400.00"))
        rows = [("Total HT", "1 000,00"), ("TVA 20 %", "200,00"), ("Total TTC", "2 400,00")]
        assert self._codes(tmp_path, rows, xml) == {"ARITH_VISIBLE_TOTALS_MISMATCH"}

    def test_page_that_adds_up_is_verified(self, tmp_path):
        rows = [("Total HT", "2 000,00"), ("TVA 20 %", "400,00"), ("Total TTC", "2 400,00")]
        assert self._codes(tmp_path, rows, _cii_xml("2000.00", "400.00", "2400.00")) == {"ARITH_XML_CONSISTENT"}

    def test_charge_known_to_the_xml_is_clean(self, tmp_path):
        """The net printed is the goods, and "Portes" is not a word we read as a charge."""
        xml = _cii_xml("1050.00", "210.00", "1260.00").replace(
            b"<ram:LineTotalAmount>1050.00", b"<ram:ChargeTotalAmount>50.00</ram:ChargeTotalAmount><ram:LineTotalAmount>1000.00")
        rows = [("Portes 50 euros", ""), ("Total HT", "1 000,00"), ("TVA 20 %", "210,00"), ("Total TTC", "1 260,00")]
        assert self._codes(tmp_path, rows, xml) == {"ARITH_XML_CONSISTENT"}

    LINE_ROWS = [("Conseil", "3", "200,00", "600,00"), ("Support", "2", "150,00", "300,00"),
                 ("Total HT", "", "", "1 000,00"), ("TVA 20 %", "", "", "200,00"), ("Total TTC", "", "", "1 200,00")]

    @pytest.mark.parametrize("syntax", ["cii", "ubl"])
    def test_lines_that_do_not_add_up_are_flagged(self, tmp_path, syntax):
        """The XML states the net and the total, not what the lines of the page add up to."""
        xml = (_cii_xml("1000.00", "200.00", "1200.00") if syntax == "cii"
               else _ubl_xml(payable="1200.00", tax_excl="1000.00", tax_incl="1200.00", tax="200.00"))
        assert _codes(_table_pdf(tmp_path, self.LINE_ROWS, xml)) == {"ARITH_VISIBLE_LINES_MISMATCH"}

    def test_charge_between_the_lines_and_the_net_is_clean(self, tmp_path):
        """The XML states both the lines total and the net: its charge separates them."""
        xml = _cii_xml("1000.00", "200.00", "1200.00").replace(
            b"<ram:LineTotalAmount>1000.00",
            b"<ram:ChargeTotalAmount>100.00</ram:ChargeTotalAmount><ram:LineTotalAmount>900.00")
        assert _codes(_table_pdf(tmp_path, self.LINE_ROWS, xml)) == {"ARITH_XML_CONSISTENT"}

    def test_one_wrong_figure_gives_one_finding(self, tmp_path):
        rows = [("Total HT", "1 000,00"), ("TVA 20 %", "200,00"), ("Total TTC", "9 200,00")]
        assert self._codes(tmp_path, rows, _cii_xml("1000.00", "200.00", "1200.00")) == {"ARITH_XML_VISIBLE_MISMATCH"}


class TestCreditNoteXmlUnderAnInvoice:
    CII = _cii_xml("1000.00", "200.00", "1200.00", type_code="381")

    @staticmethod
    def _page(tmp_path, *lines, xml=CII):
        return _pdf(tmp_path, "type.pdf", [*lines, "Total HT 1 000,00", "TVA 20 % 200,00"], xml=xml)

    @pytest.mark.parametrize("xml", [CII, _ubl_xml(payable="1200.00", tax_excl="1000.00", tax_incl="1200.00",
                                                   tax="200.00", root="CreditNote")], ids=["cii", "ubl"])
    @pytest.mark.parametrize("title", ["FACTURE N° FA-2026-118", "FACTURE", "Facture à régler n° 118", "Invoice no. 118", "Rechnung 2026-118"])
    def test_invoice_page_is_flagged(self, tmp_path, title, xml):
        path = self._page(tmp_path, title, "Crédit Agricole, paiement sans avoir à rappeler", "Total TTC 1 200,00", xml=xml)
        assert _codes(path) == {"ARITH_XML_DOC_TYPE_MISMATCH"}
        assert create_analysis_result("0" * 64, [analyze_arithmetic(extract_pdf_data(path))]).band == "REVIEW"

    @pytest.mark.parametrize("line", [
        "Merci d'avoir choisi nos services", "Merci de l'avoir réglée", "Vous pensez avoir payé",
        "avoir 30 jours pour régler", "Après avoir lu nos conditions", "MERCI D'AVOIR CHOISI NOS SERVICES",
        "Le paiement doit avoir lieu sous 30 jours", "Le client peut avoir plusieurs contrats",
        "Vous souhaitez avoir de plus amples informations", "Afin de suivre, avoir votre numéro",
        "Vous souhaitez avoir votre facture par e-mail", "Il est utile d'avoir d'autres informations"])
    def test_the_verb_to_have_is_no_credit_note(self, tmp_path, line):
        path = self._page(tmp_path, "FACTURE N° FA-2026-118", line, "Total TTC 1 200,00")
        assert _codes(path) == {"ARITH_XML_DOC_TYPE_MISMATCH"}

    @pytest.mark.parametrize("title", [
        "AVOIR", "Avoir AV-12", "Montant de l'avoir", "Cet avoir sera déduit", "AVOIR - AV-12", "FACTURE AVOIR",
        "Bon d'avoir", "Type : avoir", "Un avoir de 50,00 sera déduit", "Total avoir", "Avoir pour retour de marchandise", "Avoir émis le 12 mars",
        "AVOIR N° AV-12", "Facture d'avoir n° 12", "Avoir sur facture n° 118", "Note de crédit 12", "CREDIT NOTE 12",
        "Credit memo no. 12", "Gutschrift Nr. 12", "Stornorechnung 12", "Rechnungskorrektur Nr. 12",
        "Facture rectificative n° 12", "Annulation de la facture n° 118", "Creditnota 12"])
    def test_real_credit_note_is_verified(self, tmp_path, title):
        path = self._page(tmp_path, title, "Facture n° FA-2026-118 du 3 mars", "Total TTC 1 200,00")
        assert _codes(path) == {"ARITH_XML_CONSISTENT"}

    def test_page_that_does_not_say_what_it_is_gets_nothing(self, tmp_path):
        """The title may be a picture: no finding, and no finding in its favour either."""
        assert _codes(self._page(tmp_path, "Total TTC 1 200,00")) == set()
