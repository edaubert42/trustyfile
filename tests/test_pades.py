"""PAdES: offline PDF signature verification (src/modules/structure/signatures/pades.py).

Every signed PDF here is built in the test: a throwaway CA signs a seal
certificate for a fictitious company, pyHanko signs a PyMuPDF invoice with
it, and the test hands that CA to the verifier as its only trust root. So CI
checks the whole chain (integrity, coverage, diff after signing, trust,
signer on the page) without any real document.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fitz
import pytest
from asn1crypto import x509 as asn1_x509
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID

from src.modules.structure.signatures import pades
from src.modules.structure.signatures.pades import company_identifiers, signer_on_page, verify_signatures
from src.modules.structure.signatures.removed import check_removed_signature
from src.modules.structure.signatures import check_signature, verify_signature

# Fictitious issuer: the textbook SIREN of the demo invoice. FR VAT key 44.
SIREN = "732829320"
VAT = "FR44732829320"
COMPANY = "EXEMPLE SERVICES SAS"


# --- Test PKI ---------------------------------------------------------------

def _name(common_name: str, org: str | None = None, org_id: str | None = None) -> x509.Name:
    attrs = [x509.NameAttribute(NameOID.COUNTRY_NAME, "FR"),
             x509.NameAttribute(NameOID.COMMON_NAME, common_name)]
    if org:
        attrs.append(x509.NameAttribute(NameOID.ORGANIZATION_NAME, org))
    if org_id:
        attrs.append(x509.NameAttribute(NameOID.ORGANIZATION_IDENTIFIER, org_id))
    return x509.Name(attrs)


def _cert(subject, issuer, key, issuer_key, *, ca: bool) -> x509.Certificate:
    now = datetime.now(timezone.utc)
    builder = (x509.CertificateBuilder()
               .subject_name(subject).issuer_name(issuer)
               .public_key(key.public_key())
               .serial_number(x509.random_serial_number())
               .not_valid_before(now - timedelta(days=1))
               .not_valid_after(now + timedelta(days=30))
               .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
               .add_extension(x509.KeyUsage(
                   digital_signature=not ca, content_commitment=False,
                   key_encipherment=False, data_encipherment=False, key_agreement=False,
                   key_cert_sign=ca, crl_sign=ca, encipher_only=False,
                   decipher_only=False), critical=True))
    return builder.sign(issuer_key, hashes.SHA256())


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    """A test CA and a seal certificate for COMPANY, as PEM files + the CA root."""
    out = tmp_path_factory.mktemp("pki")
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = _name("Test Qualified CA")
    ca = _cert(ca_name, ca_name, ca_key, ca_key, ca=True)

    seal_key = ec.generate_private_key(ec.SECP256R1())
    seal = _cert(_name(COMPANY, COMPANY, f"VATFR-{VAT[2:]}"), ca_name, seal_key, ca_key, ca=False)

    pem = serialization.Encoding.PEM
    (out / "ca.pem").write_bytes(ca.public_bytes(pem))
    (out / "seal.pem").write_bytes(seal.public_bytes(pem))
    (out / "seal.key").write_bytes(seal_key.private_bytes(
        pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    root = asn1_x509.Certificate.load(ca.public_bytes(serialization.Encoding.DER))
    return {"dir": out, "roots": (root,)}


def _invoice(path: Path, issuer_line: str) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "FACTURE N° 2026-0042", fontsize=14)
    page.insert_text((72, 100), issuer_line)
    page.insert_text((72, 120), "Total TTC 1 200,00 EUR")
    doc.save(path)
    doc.close()


def _sign(pki, src: Path, dst: Path, field: str = "Seal") -> None:
    from pyhanko.pdf_utils.incremental_writer import IncrementalPdfFileWriter
    from pyhanko.sign import signers

    signer = signers.SimpleSigner.load(
        str(pki["dir"] / "seal.key"), str(pki["dir"] / "seal.pem"),
        ca_chain_files=[str(pki["dir"] / "ca.pem")])
    with open(src, "rb") as fh:
        writer = IncrementalPdfFileWriter(fh)
        with open(dst, "wb") as out:
            signers.sign_pdf(writer, signers.PdfSignatureMetadata(field_name=field),
                             signer=signer, output=out)


@pytest.fixture(scope="module")
def signed(pki, tmp_path_factory):
    """An invoice naming COMPANY by its SIREN, signed by COMPANY's seal."""
    out = tmp_path_factory.mktemp("signed")
    _invoice(out / "plain.pdf", f"{COMPANY} - SIREN {SIREN[:3]} {SIREN[3:6]} {SIREN[6:]}")
    _sign(pki, out / "plain.pdf", out / "signed.pdf")
    return out / "signed.pdf"


# --- Reading the certificate's identity ------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("VAT-FR03552081317", ("FR03552081317", "552081317")),   # EDF's LuxTrust form
    ("VATFR-03552081317", ("FR03552081317", "552081317")),   # ETSI form
    ("NTRFR-552081317", ("552081317",)),
    ("VATDE-123456789", ("DE123456789",)),
    ("PSDFR-ACPR-12345", ()),                                # not a company id
    (None, ()),
])
def test_company_identifiers(raw, expected):
    assert company_identifiers(raw) == expected


def _check(**overrides) -> pades.SignatureCheck:
    base = dict(intact=True, valid=True, trusted=True, cert_expired=False,
                whole_file=True, untouched=True, modified_after=False,
                signer=COMPANY, organisation=COMPANY,
                identifiers=(VAT, SIREN), signed_at=None)
    return pades.SignatureCheck(**{**base, **overrides})


@pytest.mark.parametrize("page, expected", [
    (f"SIREN {SIREN[:3]} {SIREN[3:6]} {SIREN[6:]}", True),
    ("N° TVA FR 44 732 829 320", True),
    (f"Siège : {COMPANY.title()}, Paris", True),          # exact name, any case
    ("IBAN FR76 3000 6000 0173 2829 3200 180", False),    # digits inside a longer number
    ("Autre Société SARL - SIREN 552 081 317", False),
])
def test_signer_on_page(page, expected):
    assert signer_on_page(_check(), page) is expected


# An invoice names two companies: only the issuer's signature proves something.
OTHER = "Atelier Novalis SAS\nSIRET 552 081 317 66522\n"
ADDRESS = "12 rue des Lilas\n75011 PARIS\n"
LINES = "Prestation de conseil  1 000,00\nTotal TTC  1 200,00 EUR\n"


@pytest.mark.parametrize("page", [
    f"{OTHER}Facturé à :\n{COMPANY}\n{ADDRESS}SIREN {SIREN}\n{LINES}",
    f"{OTHER}Client : {COMPANY}\n{ADDRESS}{LINES}",
    f"{OTHER}Facturé à\n{COMPANY} au capital de 10 000 €\n{ADDRESS}{LINES}",
    f"{OTHER}Bill to\n{COMPANY}\n{ADDRESS}VAT {VAT}\n{LINES}",
    # billed and delivered to the same company
    f"{OTHER}Facturé à\n{COMPANY}\n{ADDRESS}Livré à\n{COMPANY}\n{ADDRESS}{LINES}",
    f"{OTHER}{LINES}N° TVA client : FR44 732 829 320\n",
    f"{OTHER}{LINES}N° TVA client\nFR44 732 829 320\n",
    # no label above the address: common in France, where it shows through the envelope
    f"{OTHER}{COMPANY}\n{ADDRESS}{LINES}",
    f"{OTHER}{COMPANY}\n{ADDRESS}SIREN {SIREN}\n{LINES}",
    f"Émetteur\n{OTHER}{COMPANY}\n{ADDRESS}{LINES}",
    f"{COMPANY}\n{ADDRESS}{LINES}Atelier Novalis SAS au capital de 5 000 € - RCS Paris 552 081 317\n",
])
def test_the_customer_is_not_the_issuer(page):
    assert not signer_on_page(_check(), page)


@pytest.mark.parametrize("page", [
    f"{COMPANY}\n{ADDRESS}Facturé à :\n{OTHER}{LINES}",
    # the customer first, then the issuer
    f"Facturé à\n{OTHER}{ADDRESS}Émetteur\n{COMPANY}\nSIREN {SIREN}\n{LINES}",
    # a short invoice: the legal footer is close to the customer's block
    f"{COMPANY}\nClient\nMartin Conseil\nSIREN 552 081 317\n{LINES}{COMPANY} au capital de 10 000 € - {SIREN} RCS Paris\n",
    # both numbers, the customer's without a label
    f"{OTHER}{LINES}{COMPANY} au capital de 10 000 € - SIREN {SIREN}\n",
    f"{COMPANY}\n{ADDRESS}{LINES}N° TVA client : FR03 552 081 317\n",
    f"{COMPANY}\n{ADDRESS}{LINES}N° TVA client\nFR03552081317\n",
    f"{COMPANY}\n{ADDRESS}SIRET 732 829 320 00074\n{LINES}",
    # "Service client" is the issuer's
    f"Service client {COMPANY} : 01 99 00 12 34\nMartin Conseil\n{LINES}",
])
def test_the_issuer_is_found_next_to_its_customer(page):
    assert signer_on_page(_check(), page)


def test_a_customer_named_capital_is_not_on_a_legal_line():
    check = _check(organisation="EXEMPLE CAPITAL")
    assert not signer_on_page(check, f"{OTHER}Facturé à\nEXEMPLE CAPITAL\n{ADDRESS}{LINES}")


def test_a_certificate_without_a_company_number_goes_by_the_name():
    """The number printed may be the signer's own: nothing says it is another company."""
    page = f"{COMPANY}\nSIREN {SIREN}\n{LINES}"
    assert signer_on_page(_check(identifiers=()), page)
    assert not signer_on_page(_check(identifiers=()), f"{OTHER}Facturé à\n{COMPANY}\n{LINES}")


def test_short_organisation_name_does_not_match_alone():
    """A 3-letter O= would match too much text; identifiers still work."""
    assert not signer_on_page(_check(organisation="EDF", identifiers=()), "Facture EDF")


# --- Real signatures, built here --------------------------------------------

def test_valid_trusted_signature(pki, signed):
    [check] = verify_signatures(str(signed), roots=pki["roots"])
    assert (check.intact, check.valid, check.trusted) == (True, True, True)
    assert check.whole_file and check.untouched and not check.modified_after
    assert check.identifiers == (VAT, SIREN)
    assert signer_on_page(check, fitz.open(signed)[0].get_text())


def test_unknown_ca_is_not_trusted(signed):
    [check] = verify_signatures(str(signed), roots=())
    assert check.intact and check.valid and not check.trusted


def test_text_added_after_signing_is_a_modification(pki, signed, tmp_path):
    edited = tmp_path / "edited.pdf"
    edited.write_bytes(signed.read_bytes())
    doc = fitz.open(edited)
    doc[0].insert_text((72, 140), "Remise exceptionnelle -1 000,00 EUR")
    doc.saveIncr()
    doc.close()

    [check] = verify_signatures(str(edited), roots=pki["roots"])
    assert check.intact                  # the signed revision itself is untouched
    assert check.modified_after and not check.untouched


def _edited(path: Path, out: Path, change) -> str:
    """The same file with a change appended after its signature."""
    out.write_bytes(path.read_bytes())
    doc = fitz.open(out)
    change(doc)
    doc.saveIncr()
    return str(out)


def _round_the_page(doc):
    """What an honest server does when it saves the file again: "595" becomes "595.01"."""
    doc.xref_set_key(doc[0].xref, "MediaBox", "[0 0 595.01 842]")


def _on_paper_only(note, field=None):
    """A note a reader sees once printed: flags NoView and Print."""
    doc = note.parent.parent
    doc.xref_set_key(note.xref, "F", "36")
    if field:
        doc.xref_set_key(note.xref, "FT", field)


def test_file_saved_again_that_shows_the_same_page(pki, signed, tmp_path):
    [check] = verify_signatures(_edited(signed, tmp_path / "again.pdf", _round_the_page), roots=pki["roots"])
    assert check.valid and not check.modified_after
    assert not check.untouched                              # nor a proof that it is the issuer's file


@pytest.mark.parametrize("change", [
    lambda doc: doc[0].draw_rect(fitz.Rect(70, 108, 300, 124), color=None, fill=(1, 1, 1)),       # hides the total
    lambda doc: doc[0].draw_line((72, 118), (74, 112), color=(0, 0, 0.6), width=0.5),
    lambda doc: doc.embfile_add("facture.xml", b"<total>9200.00</total>", filename="facture.xml"),
    lambda doc: doc.new_page(),
    lambda doc: _on_paper_only(doc[0].add_freetext_annot(fitz.Rect(72, 108, 250, 124), "Total TTC 9 200,00 EUR")),
    lambda doc: _on_paper_only(doc[0].add_freetext_annot(fitz.Rect(72, 108, 250, 124), "Total TTC 9 200,00 EUR"), "/Sig"),
    lambda doc: doc[0].insert_text((72, 140), "Total TTC 9 200,00 EUR", oc=doc.add_ocg("paper", on=False)),
], ids=["covered", "one stroke", "attached file", "page", "printed note", "printed signature box", "layer switched off"])
def test_what_a_reader_sees_changed(pki, signed, tmp_path, change):
    def both(doc):
        change(doc)
        _round_the_page(doc)
    [check] = verify_signatures(_edited(signed, tmp_path / "edited.pdf", both), roots=pki["roots"])
    assert check.intact and check.modified_after


def _printed_note(doc):
    """A note already in the file when it is signed, seen on paper only."""
    _on_paper_only(doc[0].add_freetext_annot(fitz.Rect(72, 200, 250, 216), "Total TTC 1 200,00 EUR"))


def _other_drawing(doc):
    """Another drawing under the same number: the note itself is not written again."""
    note = next(doc[0].annots())
    drawing = int(doc.xref_get_key(note.xref, "AP/N")[1].split()[0])
    doc.update_stream(drawing, doc.xref_stream(drawing).replace(b"1", b"9"))


def _new_object(doc, text: str) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, text)
    return xref


def _drawn_line(doc):
    """A line of the page kept in its own drawing: "Acompte -600,00"."""
    with fitz.open() as other:
        other.new_page().insert_text((72, 200), "Acompte verse -600,00 EUR")
        doc[0].show_pdf_page(doc[0].rect, other)


def _drawing(doc) -> int:
    return next(xref for xref, *_ in doc[0].get_xobjects() if b"Tj" in doc.xref_stream(xref) or b"TJ" in doc.xref_stream(xref))


def _note(**entries):
    """A box that calls itself a signature, with no size, and is not one."""
    def add(doc):
        xref = _new_object(doc, "<</Type/Annot/FT/Sig/F 4/Rect[90 118 90 118]" + "".join(f"/{key}{value}" for key, value in entries.items()) + ">>")
        doc.xref_set_key(doc[0].xref, "Annots", f"[{' '.join(f'{x} 0 R' for x, *_ in doc[0].annot_xrefs())} {xref} 0 R]")
    return add


@pytest.mark.parametrize("before, change", [
    (_drawn_line, lambda doc: doc.xref_set_key(_drawing(doc), "Filter", "null")),       # the line cannot be read any more
    (_drawn_line, lambda doc: doc.xref_set_key(_drawing(doc), "Subtype", "(/Form)")),
    (lambda doc: None, _note(Subtype="/Text", Contents="(Total TTC corrige : 9 200,00 EUR)")),
    (_printed_note, _other_drawing),
    (lambda doc: None, lambda doc: doc.xref_set_key(doc.pdf_catalog(), "OpenAction", "<</S/JavaScript/JS(app.alert\\(1\\))>>")),
    (lambda doc: None, lambda doc: doc.xref_set_key(doc.pdf_catalog(), "AF", f"[{_new_object(doc, '<</Type/Filespec/F(a.xml)>>')} 0 R]")),
    (lambda doc: doc[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 200, 250, 216), "uri": "https://a.example/pay"}),
     lambda doc: doc.xref_set_key(doc[0].get_links()[0]["xref"], "A/URI", "(https://b.example/pay)")),
], ids=["unreadable drawing", "text for a name", "false signature box", "drawing of a note", "script", "attached file", "link"])
def test_what_no_picture_of_the_page_shows_changed(pki, tmp_path, before, change):
    plain, signed = tmp_path / "plain.pdf", tmp_path / "signed.pdf"
    _invoice(plain, COMPANY)
    with fitz.open(plain) as doc:
        before(doc)
        plain.write_bytes(doc.tobytes())
    _sign(pki, plain, signed)
    [check] = verify_signatures(_edited(signed, tmp_path / "edited.pdf", change), roots=pki["roots"])
    assert check.intact and check.modified_after


def test_second_signature_on_a_file_saved_again(pki, signed, tmp_path):
    """The box of a signature that takes no place on the page changes nothing on it."""
    again, twice = tmp_path / "again.pdf", tmp_path / "twice.pdf"
    _edited(signed, again, _round_the_page)
    _sign(pki, again, twice, field="Signature2")
    first, second = verify_signatures(str(twice), roots=pki["roots"])
    assert not first.modified_after and not second.modified_after


def test_file_that_viewers_must_repair_has_changed(pki, signed, tmp_path):
    """Each viewer repairs a file its own way: one may show the signed page, another one the false page."""
    again = Path(_edited(signed, tmp_path / "again.pdf", _round_the_page))
    raw = again.read_bytes()
    size = raw.rindex(b"/Size ")
    again.write_bytes(raw[:size] + re.sub(rb"/Size \d+", b"/Size 3", raw[size:]))
    [check] = verify_signatures(str(again), roots=pki["roots"])
    assert check.modified_after


def test_key_written_twice_shows_another_page(pki, signed, tmp_path):
    """pyHanko keeps the first /Contents of a page, viewers show the last one: the false total."""
    def second_contents(doc):
        page = doc[0]
        false = page.read_contents().replace(b"1 200,00".hex().encode(), b"9 200,00".hex().encode())
        xref = _new_object(doc, "<<>>")
        doc.update_stream(xref, false)
        doc.xref_set_key(page.xref, "ZZZZZZZZ", f"{xref} 0 R")

    forged = Path(_edited(signed, tmp_path / "forged.pdf", second_contents))
    # Same length, so every byte offset in the file stays valid.
    forged.write_bytes(forged.read_bytes().replace(b"/ZZZZZZZZ", b"/Contents"))
    with fitz.open(forged) as doc:
        assert "9 200,00" in doc[0].get_text() and not doc.is_repaired

    [check] = verify_signatures(str(forged), roots=pki["roots"])
    assert check.intact and check.modified_after


def test_root_written_twice_in_the_trailer(pki, signed, tmp_path):
    """The same trick on the whole document: another catalog for the viewers than for pyHanko."""
    again = Path(_edited(signed, tmp_path / "again.pdf", _round_the_page))
    with fitz.open(again) as doc:
        catalog = doc.pdf_catalog()
        pages = doc.xref_get_key(catalog, "Pages")[1]
    raw = again.read_bytes()
    other = max(int(n) for n in re.findall(rb"(\d+) 0 obj", raw)) + 1
    # A catalog with one more thing to run, listed by a last update whose trailer names both.
    offset = len(raw) + 1
    obj = f"\n{other} 0 obj\n<</Type/Catalog/Pages {pages}/OpenAction<</S/JavaScript/JS(1)>>>>\nendobj\n".encode()
    previous = int(raw.rsplit(b"startxref", 1)[1].split()[0])
    table = (f"xref\n{other} 1\n{offset:010d} 00000 n \ntrailer\n"
             f"<</Size {other + 1}/Prev {previous}/Root {catalog} 0 R/Root {other} 0 R>>\n"
             f"startxref\n{len(raw) + len(obj)}\n%%EOF\n").encode()
    again.write_bytes(raw + obj + table)
    with fitz.open(again) as doc:
        assert doc.pdf_catalog() == other and not doc.is_repaired

    [check] = verify_signatures(str(again), roots=pki["roots"])
    assert check.modified_after


def test_too_many_objects_to_compare(pki, signed, tmp_path, monkeypatch):
    monkeypatch.setattr(pades, "MAX_STEPS", 10)
    [check] = verify_signatures(_edited(signed, tmp_path / "again.pdf", _round_the_page), roots=pki["roots"])
    assert check.modified_after


def test_signature_that_leaves_bytes_out_is_no_reference(pki, signed, tmp_path, monkeypatch):
    """The bytes left out may hold anything: the version it signed is not known."""
    from pyhanko.sign.validation.pdf_embedded import EmbeddedPdfSignature
    from pyhanko.sign.validation.status import SignatureCoverageLevel
    monkeypatch.setattr(EmbeddedPdfSignature, "evaluate_signature_coverage", lambda self: SignatureCoverageLevel.CONTIGUOUS_BLOCK_FROM_START)
    [check] = verify_signatures(_edited(signed, tmp_path / "again.pdf", _round_the_page), roots=pki["roots"])
    assert check.modified_after


@pytest.fixture
def timestamped(signed, tmp_path):
    """The signed invoice, with the document timestamp that keeps its signature valid for years (B-LTA)."""
    from asn1crypto import keys
    from pyhanko.pdf_utils.incremental_writer import IncrementalPdfFileWriter
    from pyhanko.sign import signers
    from pyhanko.sign.timestamps.dummy_client import DummyTimeStamper

    der, key, name = serialization.Encoding.DER, rsa.generate_private_key(65537, 2048), _name("Test Clock")
    clock = DummyTimeStamper(
        asn1_x509.Certificate.load(_cert(name, name, key, key, ca=False).public_bytes(der)),
        keys.PrivateKeyInfo.load(key.private_bytes(der, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())))
    path = tmp_path / "timestamped.pdf"
    with open(signed, "rb") as fh, open(path, "wb") as out:
        signers.PdfTimeStamper(clock).timestamp_pdf(IncrementalPdfFileWriter(fh), "sha256", output=out)
    assert b"/DocTimeStamp" in path.read_bytes()
    return path


def test_document_timestamp_added_after_the_signature(pki, timestamped):
    [check] = verify_signatures(str(timestamped), pki["roots"])
    assert check.intact and check.valid and check.trusted
    assert check.untouched and not check.whole_file and not check.modified_after


@pytest.mark.parametrize("incremental", [True, False])
def test_text_added_to_a_timestamped_file_is_a_modification(pki, timestamped, tmp_path, incremental):
    doc = fitz.open(timestamped)
    doc[0].insert_text((72, 140), "Total TTC 9 200,00 EUR")
    path = timestamped if incremental else tmp_path / "saved_again.pdf"
    doc.save(path, incremental=incremental, encryption=fitz.PDF_ENCRYPT_KEEP)
    [check] = verify_signatures(str(path), pki["roots"])
    assert check.modified_after


def test_signed_bytes_changed_is_a_modification(pki, signed, tmp_path):
    raw = signed.read_bytes()
    # One byte of the Producer, written in the first (signed) revision. Same
    # length, so every byte offset in the file stays valid.
    producer = b"/Producer(MuPDF"
    assert producer in raw[:raw.index(b"%%EOF")]
    forged = tmp_path / "forged.pdf"
    forged.write_bytes(raw.replace(producer, b"/Producer(MuXDF", 1))

    [check] = verify_signatures(str(forged), roots=pki["roots"])
    assert not check.intact and check.modified_after


def test_signature_emptied_or_removed(signed, tmp_path):
    """signatures/removed.py on a file really signed."""
    assert check_removed_signature(str(signed)) == []

    raw = signed.read_bytes()
    value = re.search(rb"/Contents\s*<([0-9A-Fa-f]{200,})>", raw)[1]
    emptied = tmp_path / "emptied.pdf"
    emptied.write_bytes(raw.replace(value, b"0" * len(value)))
    removed = tmp_path / "removed.pdf"
    with fitz.open(signed) as doc:
        doc.xref_set_key(doc.pdf_catalog(), "AcroForm", "<</Fields[]/SigFlags 3>>")
        doc.xref_set_key(doc[0].xref, "Annots", "null")
        doc.save(removed, garbage=1)
    for path, trace in ((emptied, "emptied"), (removed, "form")):
        [flag] = check_removed_signature(str(path))
        assert (flag.code, flag.details["trace"]) == ("STRUCT_SIGNATURE_REMOVED", trace)


def test_unsigned_and_unreadable_files(tmp_path):
    plain = tmp_path / "plain.pdf"
    _invoice(plain, "Nobody")
    assert verify_signatures(str(plain), roots=()) == []
    junk = tmp_path / "junk.pdf"
    junk.write_bytes(b"not a pdf")
    assert verify_signatures(str(junk), roots=()) is None


def test_certificate_made_by_the_signer(pki, signed, tmp_path):
    """Anyone can write any company in such a certificate."""
    key, name = ec.generate_private_key(ec.SECP256R1()), _name(COMPANY, COMPANY)
    pem = serialization.Encoding.PEM
    cert = _cert(name, name, key, key, ca=False).public_bytes(pem)
    for file in ("seal.pem", "ca.pem"):
        (tmp_path / file).write_bytes(cert)
    (tmp_path / "seal.key").write_bytes(key.private_bytes(
        pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    _sign({"dir": tmp_path}, signed.parent / "plain.pdf", tmp_path / "self.pdf")

    [flag] = check_signature(verify_signature(str(tmp_path / "self.pdf")))
    assert flag.code == "STRUCT_SIGNATURE_SELF_SIGNED"
    assert _analyse(tmp_path / "self.pdf")[0].band != "GENUINE"
    [flag] = check_signature(verify_signature(str(signed)))
    assert flag.code == "STRUCT_SIGNATURE_NOT_TRUSTED"          # an authority nobody knows

    # The client signs after the issuer, with a certificate of their own
    _sign({"dir": tmp_path}, signed, tmp_path / "both.pdf", field="Client")
    [flag] = check_signature(verify_signature(str(tmp_path / "both.pdf")))
    assert flag.code == "STRUCT_SIGNATURE_NOT_TRUSTED"


# --- From the summary to one flag -------------------------------------------

def _info(**overrides) -> dict:
    base = {"has_signature": True, "checked": True, "count": 1, "is_invalid": False,
            "modified_after": False, "is_valid": True, "is_trusted": True,
            "issuer_verified": True, "cert_expired": False,
            "signer": COMPANY, "signed_at": None}
    return {**base, **overrides}


@pytest.mark.parametrize("overrides, expected", [
    ({}, ("STRUCT_SIGNATURE_ISSUER_VERIFIED", "medium")),
    ({"issuer_verified": False}, ("STRUCT_SIGNATURE_TRUSTED", "low")),
    ({"issuer_verified": False, "cert_expired": True}, ("STRUCT_SIGNATURE_TRUSTED_EXPIRED", "low")),
    ({"issuer_verified": False, "is_trusted": False}, ("STRUCT_SIGNATURE_NOT_TRUSTED", "medium")),
    ({"issuer_verified": False, "is_trusted": False, "self_signed": True},
     ("STRUCT_SIGNATURE_SELF_SIGNED", "medium")),
    ({"modified_after": True}, ("STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING", "high")),
    ({"is_invalid": True, "is_valid": False, "issuer_verified": False},
     ("STRUCT_SIGNATURE_INVALID", "high")),
    ({"checked": False}, ("STRUCT_SIGNATURE_UNVERIFIABLE", "low")),
    ({"count": 0}, ("STRUCT_SIGNATURE_UNVERIFIED", "low")),
])
def test_check_signature_picks_the_strongest_finding(overrides, expected):
    [flag] = check_signature(_info(**overrides))
    assert (flag.code, flag.severity) == expected


def test_no_signature_no_flag():
    assert check_signature({"has_signature": False}) == []


# --- Through the whole analyzer ---------------------------------------------

@pytest.fixture
def trust_test_ca(monkeypatch, pki):
    monkeypatch.setattr(pades, "eutl_roots", lambda: pki["roots"])


def _analyse(path: Path):
    from src.analyzer import TrustyFileAnalyzer
    result = TrustyFileAnalyzer(enable_external=False, enable_qr_scan=False).analyze(str(path))
    return result, {f.code for m in result.modules for f in m.flags}


def test_issuer_signed_invoice_is_genuine(trust_test_ca, signed):
    result, codes = _analyse(signed)
    assert "STRUCT_SIGNATURE_ISSUER_VERIFIED" in codes, codes
    assert result.band == "GENUINE", (result.band, result.trust_score, codes)


def test_invoice_signed_by_another_company_is_not_issuer_verified(trust_test_ca, pki, tmp_path):
    """Any qualified seal can sign anything: the page must name the signer."""
    plain, other = tmp_path / "plain.pdf", tmp_path / "other.pdf"
    _invoice(plain, "Autre Société SARL - SIREN 552 081 317")
    _sign(pki, plain, other)
    _, codes = _analyse(other)
    assert "STRUCT_SIGNATURE_ISSUER_VERIFIED" not in codes
    assert "STRUCT_SIGNATURE_TRUSTED" in codes, codes


def test_invoice_signed_by_its_customer_is_not_issuer_verified(trust_test_ca, pki, tmp_path):
    plain, forged = tmp_path / "plain.pdf", tmp_path / "forged.pdf"
    doc = fitz.open()
    page = doc.new_page()
    for row, line in enumerate(f"FACTURE N° 2026-0042\n{OTHER}Facturé à :\n{COMPANY}\n{LINES}".splitlines()):
        page.insert_text((72, 72 + 20 * row), line)
    doc.save(plain)
    _sign(pki, plain, forged)
    _, codes = _analyse(forged)
    assert "STRUCT_SIGNATURE_ISSUER_VERIFIED" not in codes
    assert "STRUCT_SIGNATURE_TRUSTED" in codes, codes


def test_invoice_edited_after_signing_is_suspicious(trust_test_ca, signed, tmp_path):
    edited = tmp_path / "edited.pdf"
    edited.write_bytes(signed.read_bytes())
    doc = fitz.open(edited)
    doc[0].insert_text((72, 140), "Remise exceptionnelle -1 000,00 EUR")
    doc.saveIncr()
    doc.close()

    result, codes = _analyse(edited)
    assert "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING" in codes, codes
    assert "STRUCT_SIGNATURE_ISSUER_VERIFIED" not in codes
    assert result.band == "SUSPICIOUS", (result.band, result.trust_score, codes)


# --- The bundled trust store ------------------------------------------------

def test_bundled_store_matches_its_index():
    index = json.loads((pades.EUTL_DIR / "index.json").read_text())
    files = sorted(p.name for p in pades.EUTL_DIR.glob("*.der"))
    assert files == sorted(index["certs"]) and index["count"] == len(files)
    assert len(pades.eutl_roots()) == len(files)
    # EDF's issuer: the store must not silently lose the CA real invoices use.
    assert any("LuxTrust Global Qualified CA 3" in s for s in index["certs"].values())
    # Website-only CAs are filtered out (scripts/fetch_eutl_certs.py).
    assert not any("Website Authentication" in s for s in index["certs"].values())


# --- What the issuer's whole-file signature outweighs (user decision 2026-11-14)

def _result(*flags):
    from src.models import Flag, ModuleResult
    from src.scoring import create_analysis_result

    modules = [ModuleResult(module=module, flags=[Flag(severity=sev, code=code, message=code)],
                            score=50, confidence=1.0)
               for module, sev, code in flags]
    return create_analysis_result("hash", modules, document_type="invoice")


ISSUER = ("structure", "medium", "STRUCT_SIGNATURE_ISSUER_VERIFIED")


def test_issuer_signature_outweighs_soft_page_findings():
    """The EDF case: a weight suffix read as a font change, an ELA region."""
    result = _result(ISSUER, ("fonts", "high", "FONTS_MIDLINE_CHANGE"),
                     ("forensics", "high", "FORENSICS_ELA_MAJOR_EDIT"),
                     ("structure", "high", "STRUCT_XMP_EDITOR_MISMATCH"))
    assert result.band == "GENUINE", (result.band, result.trust_score)


def test_without_the_signature_the_same_findings_count():
    result = _result(("fonts", "high", "FONTS_MIDLINE_CHANGE"),
                     ("forensics", "high", "FORENSICS_ELA_MAJOR_EDIT"))
    assert result.band != "GENUINE"


def test_proof_of_modification_still_wins_over_the_signature():
    result = _result(ISSUER, ("fonts", "high", "FONTS_MIDWORD_CHANGE"))
    assert result.band == "SUSPICIOUS", (result.band, result.trust_score)


def test_hard_tamper_evidence_still_wins_over_the_signature():
    result = _result(ISSUER, ("overlay", "critical", "OVERLAY_COVER_AND_RETYPE_CONFIRMED"))
    assert result.band != "GENUINE", (result.band, result.trust_score)


def test_outweighed_findings_are_not_given_as_reasons():
    """The reader must not see 'authentic' next to 'the text was modified'."""
    from src.models import Flag
    from src.summary import top_reasons

    sig = Flag(severity="medium", code="STRUCT_SIGNATURE_ISSUER_VERIFIED", message="")
    font = Flag(severity="high", code="FONTS_MIDLINE_CHANGE", message="")
    midword = Flag(severity="high", code="FONTS_MIDWORD_CHANGE", message="")
    assert top_reasons([font, sig]) == []
    assert top_reasons([font]) == [font]
    assert top_reasons([midword, font, sig]) == [midword]
