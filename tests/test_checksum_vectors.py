"""One contract, two implementations: the checksum validators in Python and JS.

The /outils pages (IBAN, SIRET, SIREN checkers) run in the visitor's browser,
so their validators are a JavaScript *reimplementation* of the Python ones in
src/modules/content/check_digits.py. Two implementations of the same rule drift silently —
until the same number gets two different answers on the same site. This file
pins both to tests/fixtures/checksum_vectors.json:

- the Python tests run every vector through is_valid_iban / is_valid_siret /
  is_valid_siren;
- the Node test runs the same vectors through tools/checksums.js (the exact
  script the pages inline) and is skipped, not failed, when `node` is absent
  locally. GitHub's ubuntu runners ship Node, so CI always runs it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import zlib
from pathlib import Path

import pytest
from stdnum.eu import at_02
from stdnum.fr import nif

from src.modules.content import (
    is_valid_french_vat,
    is_valid_iban,
    is_valid_nir,
    is_valid_rib,
    is_valid_siren,
    is_valid_siret,
    validate_rib_key,
    validate_siret_checksum,
)
from src.modules.identity.check_digits import is_valid_mrz

ROOT = Path(__file__).resolve().parent.parent
VECTORS_PATH = ROOT / "tests" / "fixtures" / "checksum_vectors.json"
CHECKSUMS_JS = ROOT / "public" / "tools" / "checksums.js"

VECTORS = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))["vectors"]
PYTHON_VALIDATORS = {
    "iban": is_valid_iban,
    "siret": is_valid_siret,
    "siren": is_valid_siren,
    "vat": is_valid_french_vat,
    "nir": is_valid_nir,
    "rib": is_valid_rib,
    "mrz": is_valid_mrz,
    "nif": nif.is_valid,
    "ics": at_02.is_valid,
}


def _vector_id(vector: dict) -> str:
    return f"{vector['kind']}:{vector['input'] or '<empty>'}"


@pytest.mark.parametrize("vector", VECTORS, ids=_vector_id)
def test_python_validator_agrees_with_the_contract(vector):
    validator = PYTHON_VALIDATORS[vector["kind"]]
    assert validator(vector["input"]) is vector["valid"], vector["note"]
    if "rib_ok" in vector:
        # French RIB key: True / False, or None when the check does not apply.
        assert validate_rib_key(vector["input"]) is vector["rib_ok"], vector["note"]


def test_contract_covers_the_rib_key_both_ways():
    outcomes = {v["rib_ok"] for v in VECTORS if "rib_ok" in v}
    assert outcomes == {True, False, None}


def test_contract_covers_every_kind_both_ways():
    """A fixture with only valid rows (or only one kind) would prove nothing."""
    for kind in PYTHON_VALIDATORS:
        outcomes = {v["valid"] for v in VECTORS if v["kind"] == kind}
        assert outcomes == {True, False}, f"{kind}: need both valid and invalid vectors"


class TestLaPosteException:
    """SIREN 356 000 000 has its own SIRET rule (INSEE): digit sum % 5 == 0.

    Only the head office 35600000000048 happens to satisfy Luhn as well.
    Before 2026-08-28 the validator knew nothing of this, so every La Poste
    invoice with an establishment SIRET would have been flagged as forged.
    """

    def test_head_office_passes_luhn(self):
        assert validate_siret_checksum("35600000000048") is True

    def test_establishment_passes_only_through_the_mod_5_rule(self):
        # Luhn total for this number is 48 (not a multiple of 10); digit sum 45.
        assert validate_siret_checksum("35600000049837") is True

    def test_mod_5_rule_still_rejects_a_mutated_number(self):
        assert validate_siret_checksum("35600000049838") is False

    def test_mod_5_rule_does_not_leak_to_other_companies(self):
        # 55208131700003 (an EDF-prefixed number) fails Luhn; its digit sum is
        # 35, a multiple of 5 — and it must stay invalid because
        # it is not a La Poste number.
        assert sum(int(c) for c in "55208131700003") % 5 == 0
        assert validate_siret_checksum("55208131700003") is False


def _checksums_as_commonjs(tmp_path: Path) -> Path:
    """Copy tools/checksums.js under a .cjs name so Node loads it as CommonJS.

    Node picks the module system of a .js file from the nearest package.json,
    even one outside the repo: a parent folder declaring "type": "module"
    makes it load the file as an ES module, where `module.exports` does not
    exist and the require() below gets nothing. A .cjs name is unambiguous.
    """
    copy = tmp_path / "checksums.cjs"
    copy.write_text(CHECKSUMS_JS.read_text(encoding="utf-8"), encoding="utf-8")
    return copy


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_validator_agrees_with_the_contract(tmp_path):
    """Run tools/checksums.js over the same vectors under Node."""
    assert CHECKSUMS_JS.exists(), "run scripts/build_guides.py to generate tools/checksums.js"
    harness = """
        const checks = require(process.argv[1]);
        const vectors = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8')).vectors;
        const fn = { iban: checks.ibanCheck, siret: checks.siretCheck, siren: checks.sirenCheck, vat: checks.vatCheck, nir: checks.nirCheck, rib: checks.ribCheck, mrz: checks.mrzCheck, nif: checks.nifCheck, ics: checks.icsCheck };
        const out = vectors.map(v => {
          const r = fn[v.kind](v.input);
          return { kind: v.kind, input: v.input, valid: r.ok, rib_ok: r.ribKeyOk === undefined ? 'absent' : r.ribKeyOk };
        });
        process.stdout.write(JSON.stringify(out));
    """
    completed = subprocess.run(
        ["node", "-e", harness, str(_checksums_as_commonjs(tmp_path)), str(VECTORS_PATH)],
        capture_output=True, text=True, timeout=30, check=True,
    )
    results = json.loads(completed.stdout)
    mismatches = [
        (r["kind"], r["input"], r["valid"], v["valid"])
        for r, v in zip(results, VECTORS)
        if r["valid"] is not v["valid"]
    ]
    assert not mismatches, f"JS disagrees with the contract (kind, input, js, expected): {mismatches}"
    rib_mismatches = [
        (r["input"], r["rib_ok"], v["rib_ok"])
        for r, v in zip(results, VECTORS)
        if "rib_ok" in v and r["rib_ok"] is not v["rib_ok"]
    ]
    assert not rib_mismatches, f"JS RIB key disagrees (input, js, expected): {rib_mismatches}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_iban_details_are_consistent(tmp_path):
    """The extras the IBAN page shows (country, length, RIB key) are sane."""
    harness = """
        const c = require(process.argv[1]);
        const a = c.ibanCheck('FR76 3000 6000 0112 3456 7890 189');
        const b = c.ibanCheck('DE89370400440532013000');
        const s = c.sirenCheck('552081317');
        const v = c.vatCheck('FR04 552 081 317');
        process.stdout.write(JSON.stringify({a, b, s, v}));
    """
    out = json.loads(subprocess.run(
        ["node", "-e", harness, str(_checksums_as_commonjs(tmp_path))], capture_output=True, text=True, timeout=30, check=True,
    ).stdout)
    assert out["a"]["country"] == "FR" and out["a"]["lengthOk"] is True and out["a"]["ribKeyOk"] is True
    assert out["a"]["formatted"] == "FR76 3000 6000 0112 3456 7890 189"
    assert out["b"]["country"] == "DE" and out["b"]["lengthOk"] is True and out["b"]["ribKeyOk"] is None
    # FR VAT key for EDF's SIREN is 03 (FR03552081317), the formula check_digits.py uses
    assert out["s"]["vatKey"] == "03"
    # The VAT page explains a wrong key by showing the one the SIREN implies.
    assert out["v"]["ok"] is False and out["v"]["sirenOk"] is True and out["v"]["expectedKey"] == "03"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_rib_and_mrz_details_are_consistent(tmp_path):
    """What the RIB and MRZ pages show beyond valid/invalid: computed key, IBAN, format."""
    harness = """
        const c = require(process.argv[1]);
        const compute = c.ribCheck('30006 00001 12345678901');
        const wrong = c.ribCheck('30006 00001 12345678901 88');
        const td1 = c.mrzCheck('IDFRAX4RTBPFW46<<<<<<<<<<<<<<<\\n9007138F3002119FRA<<<<<<<<<<<6\\nMARTIN<<MAELYS<GAELLE<MARIE<<<');
        const old = c.mrzCheck('IDFRADOUEL<<<<<<<<<<<<<<<<<<<<932013 0506932020438CHRISTIANE<<NI2906209F3');
        const nir13 = c.nirCheck('1 85 05 78 006 084');
        const typo = c.mrzCheck('IDFRAX4RTBPFW45<<<<<<<<<<<<<<<\\n9007138F3002119FRA<<<<<<<<<<<6\\nMARTIN<<MAELYS<GAELLE<MARIE<<<');
        process.stdout.write(JSON.stringify({compute, wrong, td1, old, typo, nir13}));
    """
    out = json.loads(subprocess.run(
        ["node", "-e", harness, str(_checksums_as_commonjs(tmp_path))], capture_output=True, text=True, timeout=30, check=True,
    ).stdout)
    # 21 characters: the calculator gives the key and the IBAN it completes.
    assert out["compute"]["reason"] == "compute" and out["compute"]["expectedKey"] == "89"
    assert out["compute"]["iban"] == "FR76 3000 6000 0112 3456 7890 189"
    assert out["wrong"]["reason"] == "checksum" and out["wrong"]["expectedKey"] == "89"
    assert out["td1"]["format"] == "TD1" and out["td1"]["birth"] == "900713" and out["td1"]["expiry"] == "300211"
    assert out["old"]["format"] == "FR1988" and out["old"]["expiry"] is None
    assert [ch["field"] for ch in out["old"]["checks"]] == ["number", "birth", "composite"]
    # A wrong check digit: the page can say which digit was expected (the "calculator" use).
    number = out["typo"]["checks"][0]
    assert number["field"] == "number" and number["ok"] is False and number["expected"] == 6
    # 13 characters, no key: the NIR page computes it (the placeholder's key is 91).
    assert out["nir13"]["reason"] == "compute" and out["nir13"]["expectedKey"] == "91"
    assert out["nir13"]["formatted"] == "1 85 05 78 006 084 91"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_nif_and_ics_details_are_consistent(tmp_path):
    """Calculator mode on 10-digit NIF and expectedKey / FR length on SEPA ICS."""
    harness = """
        const c = require(process.argv[1]);
        const nifCalc = c.nifCheck('30 23 217 600');
        const nifBad = c.nifCheck('3023217600054');
        const icsOk = c.icsCheck('FR46 ZZZ 005002');
        const icsBad = c.icsCheck('FR47ZZZ005002');
        const icsLongFr = c.icsCheck('FR30ZZZ0050021');
        process.stdout.write(JSON.stringify({nifCalc, nifBad, icsOk, icsBad, icsLongFr}));
    """
    out = json.loads(subprocess.run(
        ["node", "-e", harness, str(_checksums_as_commonjs(tmp_path))], capture_output=True, text=True, timeout=30, check=True,
    ).stdout)
    assert out["nifCalc"]["reason"] == "compute" and out["nifCalc"]["expectedKey"] == "053"
    assert out["nifCalc"]["formatted"] == "30 23 217 600 053"
    assert out["nifBad"]["ok"] is False and out["nifBad"]["reason"] == "checksum" and out["nifBad"]["expectedKey"] == "053"
    assert out["icsOk"]["ok"] is True and out["icsOk"]["lengthOk"] is True and out["icsOk"]["formatted"] == "FR46 ZZZ 005002"
    assert out["icsBad"]["ok"] is False and out["icsBad"]["reason"] == "checksum" and out["icsBad"]["expectedKey"] == "46"
    assert out["icsLongFr"]["expectedLength"] == 13 and out["icsLongFr"]["lengthOk"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_pdf_metadata_inspector_on_real_pdfs(tmp_path):
    """inspectPdfBytes handles clean PDFs, incremental updates, online editors and non-PDFs."""
    import fitz

    pikepdf = pytest.importorskip("pikepdf")
    clean_path = tmp_path / "clean.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Clean invoice")
    doc.set_metadata({
        "producer": "LibreOffice 24.8",
        "creator": "Writer (test)",
        "author": "Alice",
        "title": "Facture 2026",
        "creationDate": "D:20260601100000Z",
        "modDate": "D:20260601100500Z",
    })
    doc.save(clean_path)
    doc.close()

    incr_path = tmp_path / "incr.pdf"
    incr_path.write_bytes(clean_path.read_bytes())
    doc2 = fitz.open(incr_path)
    doc2[0].insert_text((72, 100), "Added line")
    doc2.saveIncr()
    doc2.close()

    editor_path = tmp_path / "editor.pdf"
    doc3 = fitz.open()
    doc3.new_page().insert_text((72, 72), "Edited invoice")
    doc3.set_metadata({
        "producer": "iLovePDF",
        "creationDate": "D:20260601100000Z",
        "modDate": "D:20260602143000Z",
    })
    doc3.save(editor_path)
    doc3.close()

    not_pdf_path = tmp_path / "not.pdf"
    not_pdf_path.write_bytes(b"Hello, this is plain text, not a PDF.")

    # Synthetic PDF exercising UTF-16BE hex Info field, XMP fallback and /ByteRange + /Sig.
    xmp = (
        b"<pdf:Producer>Canva</pdf:Producer>"
        b"<xmp:CreatorTool>Canva Web</xmp:CreatorTool>"
        b"<xmp:CreateDate>2026-06-01T10:00:00Z</xmp:CreateDate>"
        b"<xmp:ModifyDate>2026-06-01T12:00:00Z</xmp:ModifyDate>"
    )
    body = (
        b"%%PDF-1.7\n"
        b"1 0 obj <</Type /Catalog /Metadata 3 0 R>> endobj\n"
        b"2 0 obj <</Title <FEFF0046006100630074007500720065>>> endobj\n"
        b"3 0 obj <</Type /Metadata /Subtype /XML /Length %d>>\nstream\n%s\nendstream endobj\n"
        b"4 0 obj <</ByteRange [0 1 2 3] /Type /Sig>> endobj\n" % (len(xmp), xmp)
    )
    xmp_hex_path = tmp_path / "xmp_hex.pdf"
    xmp_hex_path.write_bytes(body + b"trailer <</Root 1 0 R /Info 2 0 R>>\n%%EOF\n")

    encrypted_path = tmp_path / "encrypted.pdf"
    doc4 = fitz.open(clean_path)
    doc4.save(encrypted_path, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner")
    doc4.close()

    # The same keys in a bookmark, a comment and an attached stream: none is the document's.
    other_path = tmp_path / "other_objects.pdf"
    doc5 = fitz.open(clean_path)
    doc5.set_toc([[1, "Bookmark title", 1]])
    doc5[0].add_text_annot((72, 200), "note").set_info(title="Comment author", modDate="D:20301231000000Z")
    attached = doc5.get_new_xref()
    doc5.update_object(attached, "<<>>")
    doc5.update_stream(
        attached,
        b"9 0 obj <</Title (Attached) /ModDate (D:20301231000000Z)>> endobj "
        b"<xmp:ModifyDate>2030-12-31T00:00:00Z</xmp:ModifyDate>",
        compress=False,
    )
    doc5.save(other_path)
    doc5.close()

    linear_path = tmp_path / "linear.pdf"
    with pikepdf.open(clean_path) as pdf:
        pdf.save(linear_path, linearize=True)

    no_meta_path = tmp_path / "no_meta.pdf"
    doc6 = fitz.open()
    doc6.new_page()
    doc6.set_metadata({})
    doc6.save(no_meta_path)
    doc6.close()

    harness = """
        const fs = require('fs');
        const c = require(process.argv[1]);
        const inspect = p => c.inspectPdfBytes(fs.readFileSync(p));
        process.stdout.write(JSON.stringify({
          clean: inspect(process.argv[2]),
          incr: inspect(process.argv[3]),
          editor: inspect(process.argv[4]),
          notPdf: inspect(process.argv[5]),
          xmpHex: inspect(process.argv[6]),
          encrypted: inspect(process.argv[7]),
          other: inspect(process.argv[8]),
          linear: inspect(process.argv[9]),
          noMeta: inspect(process.argv[10]),
        }));
    """
    out = json.loads(subprocess.run(
        [
            "node", "-e", harness, str(_checksums_as_commonjs(tmp_path)),
            str(clean_path), str(incr_path), str(editor_path), str(not_pdf_path), str(xmp_hex_path),
            str(encrypted_path), str(other_path), str(linear_path), str(no_meta_path),
        ],
        capture_output=True, text=True, timeout=30, check=True,
    ).stdout)

    assert out["clean"]["ok"] is True
    assert out["clean"]["revisions"] == 1
    assert out["clean"]["producer"] == "LibreOffice 24.8"
    assert out["clean"]["creator"] == "Writer (test)"
    assert out["clean"]["author"] == "Alice"
    assert out["clean"]["title"] == "Facture 2026"
    assert out["clean"]["creationDate"] == "2026-06-01 10:00"
    assert out["clean"]["modDate"] == "2026-06-01 10:05"
    assert out["clean"]["warnings"] == []

    assert out["incr"]["ok"] is True
    assert out["incr"]["revisions"] == 2
    assert "revisions" in out["incr"]["warnings"]

    assert out["editor"]["ok"] is True
    assert out["editor"]["producer"] == "iLovePDF"
    assert out["editor"]["editorMatch"].lower() == "ilovepdf"
    assert "editor" in out["editor"]["warnings"]
    assert "dates" in out["editor"]["warnings"]

    assert out["notPdf"]["ok"] is False
    assert out["notPdf"]["reason"] == "format"

    assert out["xmpHex"]["ok"] is True
    assert out["xmpHex"]["title"] == "Facture"
    assert out["xmpHex"]["producer"] == "Canva"
    assert out["xmpHex"]["creator"] == "Canva Web"
    assert out["xmpHex"]["signed"] is True
    assert out["xmpHex"]["encrypted"] is False
    assert "editor" in out["xmpHex"]["warnings"]
    assert "dates" in out["xmpHex"]["warnings"]

    assert out["encrypted"]["encrypted"] is True
    assert "unread" in out["encrypted"]["warnings"]
    assert [out["encrypted"][k] for k in ("producer", "creator", "author", "title")] == [None] * 4

    for key in ("title", "modDate", "warnings"):
        assert out["other"][key] == out["clean"][key], key

    assert linear_path.read_bytes().count(b"%%EOF") == 2
    assert out["linear"]["revisions"] == 1
    assert out["linear"]["title"] == "Facture 2026"
    assert out["linear"]["warnings"] == []

    assert out["noMeta"]["warnings"] == ["unread"]


def _inspect_pdf(tmp_path: Path, data: bytes) -> dict:
    """What inspectPdfBytes (tools/checksums.js, under Node) returns for `data`."""
    pdf_path = tmp_path / "inspected.pdf"
    pdf_path.write_bytes(data)
    harness = """
        const c = require(process.argv[1]);
        const bytes = require('fs').readFileSync(process.argv[2]);
        process.stdout.write(JSON.stringify(c.inspectPdfBytes(bytes)));
    """
    return json.loads(subprocess.run(
        ["node", "-e", harness, str(_checksums_as_commonjs(tmp_path)), str(pdf_path)],
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=True,
    ).stdout)


def _stream(number: int, entries: bytes, data: bytes) -> bytes:
    """One stream object: `number 0 obj <<entries /Length n>> stream ... endstream`."""
    return b"%d 0 obj <<%s /Length %d>>\nstream\n%s\nendstream endobj\n" % (number, entries, len(data), data)


def _save(before: bytes, objects: bytes, compressed: dict[int, bytes] | None = None) -> bytes:
    """`before` plus one save: catalog 1, Info 2. `compressed` goes in an object stream."""
    out = before + objects
    if compressed:
        header, body = b"", b""
        for number, value in compressed.items():
            header += b"%d %d " % (number, len(body))
            body += value + b" "
        entries = b"/Type /ObjStm /N %d /First %d /Filter /FlateDecode" % (len(compressed), len(header))
        out += _stream(8, entries, zlib.compress(header + body))
        start = len(out)
        # The inspector reads the dictionary of the cross-reference stream, not its table.
        out += _stream(9, b"/Type /XRef /Root 1 0 R /Info 2 0 R", b"")
    else:
        start = len(out)
        out += b"xref\n0 0\ntrailer <</Root 1 0 R /Info 2 0 R>>\n"
    return out + b"startxref\n%d\n%%%%EOF\n" % start


CATALOG = b"1 0 obj <</Type /Catalog /Metadata 3 0 R>> endobj\n"
OLD_INFO = b"2 0 obj <</Producer (Old Writer) /ModDate (D:20260601100000Z)>> endobj\n"
NEW_INFO = b"<</Producer (New Editor) /ModDate (D:20260901100000Z)>>"


def _xmp(producer: str) -> bytes:
    return _stream(3, b"/Type /Metadata /Subtype /XML", f"<pdf:Producer>{producer}</pdf:Producer>".encode())


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
class TestPdfInspectorRevisions:
    """The values shown are those of the last save, or none."""

    def test_info_replaced_in_an_object_stream_is_not_shown_as_current(self, tmp_path):
        first = _save(b"%PDF-1.7\n", CATALOG + OLD_INFO + _xmp("Old Writer"))
        assert _inspect_pdf(tmp_path, first)["producer"] == "Old Writer"

        out = _inspect_pdf(tmp_path, _save(first, b"", {2: NEW_INFO}))
        assert out["revisions"] == 2
        assert out["producer"] is None and out["modDate"] is None
        assert out["warnings"] == ["revisions", "unread"]

    def test_xmp_of_the_last_save_is_shown(self, tmp_path):
        first = _save(b"%PDF-1.7\n", CATALOG + OLD_INFO + _xmp("Old Writer"))
        out = _inspect_pdf(tmp_path, _save(first, _xmp("New Editor"), {2: NEW_INFO}))
        assert out["producer"] == "New Editor" and out["modDate"] is None

    def test_info_written_after_the_object_stream_is_shown(self, tmp_path):
        first = _save(b"%PDF-1.7\n", CATALOG, {2: NEW_INFO})
        out = _inspect_pdf(tmp_path, _save(first, OLD_INFO))
        assert out["producer"] == "Old Writer" and out["modDate"] == "2026-06-01 10:00"

    def test_object_stream_of_the_same_save_hides_nothing(self, tmp_path):
        out = _inspect_pdf(tmp_path, _save(b"%PDF-1.7\n", CATALOG + OLD_INFO, {5: b"<<>>"}))
        assert out["revisions"] == 1
        assert out["producer"] == "Old Writer" and out["warnings"] == []

    def test_second_end_written_by_word_is_not_a_revision(self, tmp_path):
        exported = _save(_save(b"%PDF-1.7\n", CATALOG + OLD_INFO), b"")
        assert exported.count(b"%%EOF") == 2
        out = _inspect_pdf(tmp_path, exported)
        assert out["revisions"] == 1 and out["warnings"] == []

        edited = _inspect_pdf(tmp_path, _save(exported, OLD_INFO))
        assert edited["revisions"] == 2 and edited["warnings"] == ["revisions"]

    def test_end_of_an_attached_pdf_is_not_a_revision(self, tmp_path):
        attached = _stream(5, b"/Type /EmbeddedFile", _save(b"%PDF-1.7\n", CATALOG + OLD_INFO))
        out = _inspect_pdf(tmp_path, _save(b"%PDF-1.7\n", CATALOG + OLD_INFO + attached))
        assert out["revisions"] == 1 and out["warnings"] == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_pdf_inspector_reads_xmp_as_utf8(tmp_path):
    data = _save(b"%PDF-1.7\n", CATALOG + b"2 0 obj <<>> endobj\n" + _xmp("Éditeur Zażółć 文書"))
    assert _inspect_pdf(tmp_path, data)["producer"] == "Éditeur Zażółć 文書"
