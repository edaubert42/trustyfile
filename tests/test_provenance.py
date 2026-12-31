"""Tests for the producer structural-fingerprint detector (spec 2026-07-17)."""
import glob
import os
import time

import pytest

from scripts.corpus_names import sample_key
from src.modules.provenance.fingerprint import ObservedSignature, extract_signature


def test_header_magic_extracted_as_hex():
    raw = b"%PDF-1.7\n%\xb5\xb5\xb5\xb5\n1 0 obj\n<< >>\nendobj\n"
    sig = extract_signature(raw)
    assert sig.header_magic == "b5b5b5b5"


def test_classic_trailer_keys_in_order():
    raw = (b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
           b"trailer\n<< /Size 5 /Root 1 0 R /Info 4 0 R /ID [<aa><bb>] >>\n"
           b"startxref\n9\n%%EOF\n")
    sig = extract_signature(raw)
    assert sig.trailer_keys == ("Size", "Root", "Info", "ID")
    assert sig.has_prev is False


def test_prev_key_detected():
    raw = (b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
           b"trailer\n<< /Size 5 /Root 1 0 R /Prev 116 >>\nstartxref\n9\n%%EOF\n")
    sig = extract_signature(raw)
    assert sig.has_prev is True
    assert "Prev" in sig.trailer_keys


def test_xref_stream_trailer_keys():
    # PDF 1.5+ cross-reference stream: dict carried on an /Type /XRef object.
    raw = (b"%PDF-1.5\n%\xff\xff\n"
           b"5 0 obj\n<< /Type /XRef /Size 6 /Root 1 0 R /W [1 2 1] "
           b"/Index [0 6] /Length 20 >>\nstream\n....\nendstream\nendobj\n"
           b"startxref\n9\n%%EOF\n")
    sig = extract_signature(raw)
    assert sig.trailer_keys == ("Type", "Size", "Root", "W", "Index", "Length")


def test_no_second_comment_line_header_magic_none():
    raw = b"%PDF-1.7\n1 0 obj\n<< >>\nendobj\ntrailer\n<< /Size 1 /Root 1 0 R >>\n"
    sig = extract_signature(raw)
    assert sig.header_magic is None
    assert sig.trailer_keys == ("Size", "Root")


def test_garbage_never_raises():
    assert isinstance(extract_signature(b"not a pdf at all"), ObservedSignature)
    assert isinstance(extract_signature(b""), ObservedSignature)


def test_skip_value_number_parsing_is_linear_not_quadratic():
    """Regression guard for a demonstrated adversarial-input DoS (final
    whole-branch review measured 11.8s on a 3.6MB crafted trailer): a dict
    body packed with many short numeric key/value pairs, each requiring
    _skip_value's number branch. Pre-fix, that branch re-sliced the ENTIRE
    remaining buffer per value (`re.match(pattern, b[i:])`), making total
    parse cost O(n^2) in the pair count. The fix anchors matches at a
    position on a compiled pattern instead of slicing.

    This tool's threat model is adversarial PDFs (CLAUDE.md) -- a crafted
    upload must never hang the analysis pipeline.
    """
    def trailer(n_pairs: int) -> bytes:
        body = b"".join(b"/K%d %d " % (i, i) for i in range(n_pairs))
        return b"%PDF-1.7\ntrailer\n<< " + body + b"/Size 1 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n"

    def best_time(raw: bytes) -> float:
        # Best of 3: a busy machine (parallel test workers) only adds time.
        runs = []
        for _ in range(3):
            start = time.perf_counter()
            extract_signature(raw)
            runs.append(time.perf_counter() - start)
        return min(runs)

    # A growth ratio, not a time budget, so a loaded CI machine cannot fail
    # it: 4x the input costs ~5x when linear (2026-12-14), ~16x when quadratic.
    small, large = trailer(20_000), trailer(80_000)
    ratio = best_time(large) / best_time(small)
    assert ratio < 10, (
        f"4x the input took {ratio:.1f}x the time -- likely a quadratic "
        f"regression in _skip_value's number-matching"
    )
    sig = extract_signature(large)
    assert "Size" in sig.trailer_keys and "Root" in sig.trailer_keys


from src.modules.provenance.converters import CONVERTER_CLASSES
from src.modules.provenance.fingerprint import Classification, classify, load_signatures

_DB = {
    "microsoft_word": {
        "header_magic": "b5b5b5b5",
        "trailer_keys": ["Size", "Root", "Info", "ID", "Prev", "XRefStm"],
        "ordered": True,
        "required_features": ["header_magic", "trailer_keys"],
        "category": "office",
    },
    "ghostscript": {
        "header_magic": None,
        "trailer_keys": ["Size", "Root", "Info", "ID"],
        "ordered": True,
        "required_features": ["trailer_keys"],
        "category": "optimizer",
    },
    "acme_convert": {   # synthetic online converter with a distinctive magic
        "header_magic": "deadbeef",
        "trailer_keys": ["Size", "Root", "Info"],
        "ordered": True,
        "required_features": ["header_magic", "trailer_keys"],
        "category": "online_converter",
    },
}


def _sig(magic, keys):
    from src.modules.provenance.fingerprint import ObservedSignature
    return ObservedSignature(header_magic=magic, trailer_keys=tuple(keys),
                             has_prev="Prev" in keys)


def test_confident_match_both_features():
    c = classify(_sig("b5b5b5b5", ["Size", "Root", "Info", "ID", "Prev", "XRefStm"]), _DB)
    assert c.tool == "microsoft_word" and c.confidence == 1.0
    assert c.category == "office"


def test_unknown_fingerprint_is_inconclusive():
    c = classify(_sig("0000", ["Foo", "Bar"]), _DB)
    assert c.tool is None and c.confidence == 0.0


def test_wrong_order_does_not_match_ordered_entry():
    c = classify(_sig("b5b5b5b5", ["Root", "Size", "Info", "ID", "Prev", "XRefStm"]), _DB)
    assert c.tool is None


def test_ambiguous_multi_match_fails_open():
    # An entry requiring only trailer_keys can collide; a second identical one
    # makes the match ambiguous → inconclusive (zero-FP).
    db = dict(_DB)
    db["other_optimizer"] = dict(_DB["ghostscript"])
    c = classify(_sig(None, ["Size", "Root", "Info", "ID"]), db)
    assert c.tool is None and c.confidence == 0.0


def test_real_signature_table_loads_and_is_valid():
    db = load_signatures()
    assert "microsoft_word" in db
    for tool, entry in db.items():
        assert entry["category"] in {
            "office", "native_generator", "optimizer",
            "online_converter", "consumer_editor",
        }, tool
        assert set(entry["required_features"]) <= {"header_magic", "trailer_keys", "pdftk_trailer"}


import fitz
from src.modules.provenance import analyze_provenance
from src.modules.provenance.converters import build_flags
from src.summary import SENTENCE_TEMPLATES, get_flag_sentence


class _PdfData:
    """Minimal duck-typed stand-in for the extractor's pdf_data."""
    def __init__(self, path, producer=None, creator=None, extraction_ok=True):
        self.file_path = str(path)
        self.extraction_ok = extraction_ok
        self.metadata = type("M", (), {"producer": producer, "creator": creator})()


def _conv_cls(category="online_converter"):
    """A realistic confident classification: both features matched, exactly
    as classify() populates matched_features for a real (both-required)
    converter-class table entry."""
    return Classification(tool="acme_convert", category=category,
                          confidence=1.0,
                          matched_features=("header_magic", "trailer_keys"))


def test_laundered_when_producer_absent():
    flags = build_flags(_conv_cls(), producer=None, creator=None, db=_DB)
    assert [f.code for f in flags] == ["PROVENANCE_LAUNDERED"]
    assert flags[0].severity == "high"


def test_mismatch_when_producer_names_other_tool():
    flags = build_flags(_conv_cls(), producer="Adobe PDF Library 15.0",
                        creator="SAP", db=_DB)
    assert [f.code for f in flags] == ["PROVENANCE_PRODUCER_MISMATCH"]
    assert flags[0].severity == "medium"


def test_no_flag_when_producer_names_the_converter():
    flags = build_flags(_conv_cls(), producer="Acme Convert online",
                        creator=None, db=_DB)
    assert flags == []


def test_no_flag_for_benign_optimizer():
    flags = build_flags(_conv_cls(category="optimizer"),
                        producer="Adobe", creator=None, db=_DB)
    assert flags == []


def test_no_flag_when_inconclusive():
    flags = build_flags(Classification(None, None, 0.0, ()),
                        producer="Adobe", creator=None, db=_DB)
    assert flags == []


def test_no_flag_on_single_feature_match_even_if_confident():
    """Spec requires BOTH header_magic and trailer_keys to have matched
    before either converter flag may fire -- a single-feature match is
    weaker evidence and must never flag, no matter how the table entry is
    configured. Enforced in code (build_flags), not left to depend on every
    future table entry happening to require both features itself."""
    single_feature_cls = Classification(tool="acme_convert", category="online_converter",
                                        confidence=1.0, matched_features=("header_magic",))
    flags = build_flags(single_feature_cls, producer=None, creator=None, db=_DB)
    assert flags == []
    flags = build_flags(single_feature_cls, producer="Adobe", creator=None, db=_DB)
    assert flags == []


def test_analyze_provenance_skips_when_extraction_failed(tmp_path):
    p = tmp_path / "x.pdf"
    p.write_bytes(b"%PDF-1.7\n")
    res = analyze_provenance(_PdfData(p, extraction_ok=False))
    assert res.module == "provenance" and res.flags == []
    assert res.confidence == 0.5


@pytest.mark.parametrize("second_line, producer, codes", [
    (b"%MPE4.3", "Skia/PDF m90", ["META_PDF_EDITOR"]), (b"%MPE-5.43", None, ["META_PDF_EDITOR"]),
    (b"%%MPE3.52", "Skia/PDF m90", ["META_PDF_EDITOR"]),
    (b"%MPE-5.43", "Master PDF Editor 5", []),          # the metadata module says it
    (b"%MPEG", "Skia/PDF m90", []), (b"%\xe2\xe3\xcf\xd3", "Skia/PDF m90", []),
])
def test_an_editor_that_writes_its_name_at_the_top_of_the_file(tmp_path, second_line, producer, codes):
    path = tmp_path / "saved.pdf"
    path.write_bytes(b"%PDF-1.7\r\n" + second_line + b"\r\n1 0 obj\r\n<<>>\r\nendobj\r\n")
    flags = analyze_provenance(_PdfData(path, producer=producer)).flags
    assert [f.code for f in flags] == codes
    assert all("Master PDF Editor" in SENTENCE_TEMPLATES[f.code](f) for f in flags)


def test_analyze_provenance_fitz_pdf_under_unknown_name_is_unverified(tmp_path):
    """A PyMuPDF-written file signed "Acme Billing": an app built on PyMuPDF
    or a rewritten copy, the bytes cannot tell. Reported as unverifiable
    origin (low), never as a rewrite. Until 2026-11-13 this raised nothing."""
    doc = fitz.open()
    doc.new_page()
    path = str(tmp_path / "clean.pdf")
    doc.save(path)
    doc.close()
    res = analyze_provenance(_PdfData(path, producer="Acme Billing"))
    assert res.module == "provenance"
    assert [(f.code, f.severity) for f in res.flags] == [("PROVENANCE_WRITER_UNVERIFIED", "low")]
    assert res.flags[0].details["reason"] == "unknown_name"


def test_analyze_provenance_flags_laundered_from_bytes(tmp_path, monkeypatch):
    """End-to-end: a crafted PDF whose structural fingerprint matches a known
    online-converter entry, with no Producer, must raise PROVENANCE_LAUNDERED."""
    raw = (b"%PDF-1.7\n%\xde\xad\xbe\xef\n"
           b"trailer\n<< /Size 3 /Root 1 0 R /Info 2 0 R >>\nstartxref\n9\n%%EOF\n")
    p = tmp_path / "crafted.pdf"
    p.write_bytes(raw)

    fake_db = {
        "acme_convert": {
            "header_magic": "deadbeef",
            "trailer_keys": ["Size", "Root", "Info"],
            "ordered": True,
            "required_features": ["header_magic", "trailer_keys"],
            "category": "online_converter",
        }
    }
    monkeypatch.setattr("src.modules.provenance.load_signatures", lambda: fake_db)

    res = analyze_provenance(_PdfData(p, producer=None))
    assert res.module == "provenance"
    assert [f.code for f in res.flags] == ["PROVENANCE_LAUNDERED"]
    assert res.flags[0].severity == "high"


# ============================================================================
# Real online-tool fixtures (collected 2026-07-25 via Playwright against the
# live iLovePDF and Smallpdf free tiers, from a synthetic invoice — see
# scripts/collect_provenance_samples.py). Both tools' "compress" output
# carries an IDENTICAL structural signature (header magic e2e3cfd3, the same
# 9-key ordered xref-stream trailer). Confirmed for iLovePDF only: its raw
# bytes contain a literal "/Producer (MuPDF 1.29.0)" intermediate object.
# Smallpdf's own reported Producer is "Pdftools SDK", with no MuPDF string
# anywhere in its bytes — the identical STRUCTURE is real and verified, but
# "both share a MuPDF backend" is confirmed for iLovePDF and inferred (not
# proven) for Smallpdf. Because the two are indistinguishable at this
# signature regardless of the underlying reason, they are represented by ONE
# table entry, "mupdf_online_converter"
# (src/modules/provenance/data/provenance_signatures.json) rather than two entries that
# would only collide and fail open forever.
#
# This finding also exposed a real collision: the seeded "acrobat_distiller"
# entry (Task 2, transcribed from arXiv:2103.02702's header-magic table) used
# the SAME e2e3cfd3 magic with only header_magic required. Left as-is, every
# genuine iLovePDF/Smallpdf output would have matched BOTH acrobat_distiller
# and mupdf_online_converter — an ambiguous 2-hit result that fails open
# (safe, but a total loss of detection for this signature). Fixed by
# tightening acrobat_distiller to also require its (already-recorded, paper-
# sourced) classic 4-key trailer, which the 9-key xref-stream trailer never
# matches. Verified below.
#
# Not collected: Sejda, PDF24, PDFCandy, PDF2Go. The Playwright browser
# profile was repeatedly and rapidly killed and auto-relaunched by what
# appears to be corporate endpoint management (Chrome processes carried an
# enterprise enrollment-domain annotation), consistent with active MDM
# enforcement rather than incidental flakiness. Collection stopped after four consecutive
# kills within one browser session. This is a disclosed gap, not a silent
# one: the signature table currently recognizes exactly one online-converter
# signature class (the shared-signature one), covering two of the six
# original target tools.
#
# Task-6 review (2026-07) caught a real zero-FP violation in the consolidated
# entry: neither tool's own self-reported Producer string ("iLovePDF",
# "Pdftools SDK") contains "mupdf online converter", so a completely honest,
# unmodified download from either tool was misjudged as PROVENANCE_
# PRODUCER_MISMATCH by the pre-fix honesty check (which only recognized a
# table KEY's display name, never an out-of-band alias). Fixed with a
# `producer_aliases` field on the entry (provenance_signatures.json) plus
# `_known_aliases()` in provenance/converters.py; the true-negative tests below verify
# it against both real fixtures' own real metadata.
# ============================================================================

_FIX = os.path.join(os.path.dirname(__file__), "fixtures", "provenance")
_FIX_PDFS = sorted(glob.glob(os.path.join(_FIX, "*.pdf")))


@pytest.mark.skipif(not _FIX_PDFS, reason="provenance fixtures not present")
@pytest.mark.parametrize("pdf_path", _FIX_PDFS, ids=[os.path.basename(p) for p in _FIX_PDFS])
def test_online_tool_fixture_is_detected(pdf_path):
    """A real online-tool output, with the caller reporting no Producer/
    Creator (simulating scrubbed or unextracted metadata), must flag.

    Does NOT re-save the fixture through fitz to "scrub" it: PyMuPDF's own
    writer would re-serialize the file with ITS OWN structural signature
    (verified empirically -- see the module docstring above), destroying the
    very iLovePDF/Smallpdf fingerprint under test. analyze_provenance reads
    the structural signature from the file's raw bytes and the claimed
    producer/creator from the passed-in metadata object independently, so
    passing producer=None against the UNMODIFIED fixture exercises the same
    LAUNDERED decision path without that side effect.
    """
    res = analyze_provenance(_PdfData(pdf_path, producer=None, creator=None))
    codes = [f.code for f in res.flags]
    assert "PROVENANCE_LAUNDERED" in codes or "PROVENANCE_PRODUCER_MISMATCH" in codes


@pytest.mark.skipif(not _FIX_PDFS, reason="provenance fixtures not present")
@pytest.mark.parametrize("pdf_path", _FIX_PDFS, ids=[os.path.basename(p) for p in _FIX_PDFS])
def test_online_tool_fixture_with_own_real_metadata_no_flag(pdf_path):
    """True-negative counterpart to test_online_tool_fixture_is_detected: a
    real online-tool output, read with its OWN real (honest, unmodified)
    Producer metadata, must NOT flag. Regression test for the zero-FP
    violation found in review — the pre-fix honesty check only recognized a
    table key's display name, never a real tool's actual self-reported
    Producer string, so an honest download from either fixture's tool was
    misjudged as a lie."""
    doc = fitz.open(pdf_path)
    meta = doc.metadata or {}
    doc.close()
    res = analyze_provenance(_PdfData(pdf_path, producer=meta.get("producer"),
                                      creator=meta.get("creator")))
    assert res.flags == [], (
        f"unexpected flags on {os.path.basename(pdf_path)} with its own real "
        f"producer {meta.get('producer')!r}: {[f.code for f in res.flags]}"
    )


@pytest.mark.parametrize("honest_producer", ["MuPDF 1.29.0", "mutool"])
def test_honest_mupdf_backend_producer_no_flag(honest_producer):
    """Regression test for a real zero-FP violation found in the final
    whole-branch review: mupdf_online_converter's structural signature
    identifies the underlying MuPDF LIBRARY, which is used far beyond the
    two SaaS front-ends (iLovePDF, Smallpdf) this task collected. A document
    honestly self-reporting "MuPDF" or "mutool" as its Producer -- agreeing
    with the structural fingerprint, not contradicting it -- must not flag.
    (ilovepdf.pdf's own raw bytes literally contain "/Producer (MuPDF
    1.29.0)" as an intermediate object, which is what surfaced this gap.)"""
    db = load_signatures()
    ilovepdf_raw = open(os.path.join(_FIX, "ilovepdf.pdf"), "rb").read()
    sig = extract_signature(ilovepdf_raw)
    cls = classify(sig, db)
    flags = build_flags(cls, producer=honest_producer, creator=None, db=db)
    assert flags == [], f"unexpected flags for honest producer {honest_producer!r}: {flags}"


def test_ilovepdf_and_smallpdf_fixtures_share_one_signature():
    """Documents the empirical finding driving the consolidated table entry:
    both real fixtures produce the identical structural signature."""
    ilovepdf_raw = open(os.path.join(_FIX, "ilovepdf.pdf"), "rb").read()
    smallpdf_raw = open(os.path.join(_FIX, "smallpdf.pdf"), "rb").read()
    sig_a = extract_signature(ilovepdf_raw)
    sig_b = extract_signature(smallpdf_raw)
    assert sig_a == sig_b
    assert sig_a.header_magic == "e2e3cfd3"


def test_distiller_and_mupdf_converter_no_longer_collide():
    """Regression guard for the collision fix: a genuine online-converter
    signature (9-key xref-stream trailer) must NOT ambiguously match
    acrobat_distiller (4-key classic trailer) even though both share the
    same header magic."""
    db = load_signatures()
    ilovepdf_raw = open(os.path.join(_FIX, "ilovepdf.pdf"), "rb").read()
    sig = extract_signature(ilovepdf_raw)
    cls = classify(sig, db)
    assert cls.tool == "mupdf_online_converter"
    assert cls.category == "online_converter"
    assert cls.confidence == 1.0


# ============================================================================
# Zero-FP corpus gate: no legitimate real invoice may raise a provenance
# flag. Corpus is gitignored (real documents never leave the machine), so
# this skips when absent instead of failing CI.
# ============================================================================

# The legit corpus as test_corpus_bands reads it: local documents at the top
# of samples/legitimate/ plus the public reference e-invoices under web/.
# (It pointed at legitimate/real/, which no longer exists, so it never ran.)
_CORPUS = sorted(
    glob.glob(os.path.join("samples", "legitimate", "*.pdf"))
    + glob.glob(os.path.join("samples", "legitimate", "web", "**", "*.pdf"), recursive=True)
)

# Legit files whose provenance flag is TRUE, sample_key -> (allowed codes, why).
# Never the file name: this repository is public (scripts/corpus_names.py).
# Each entry must say why the flag costs nothing on that file.
PROVENANCE_EXCEPTIONS: dict[str, tuple[set[str], str]] = {
    "c3eed70ac909": (
        {"PROVENANCE_WRITER_UNVERIFIED"},
        "really written by qpdf under a Skia Producer (the only qpdf file of the "
        "legit corpus). A notice, not an issued document: the low flag is a hint "
        "and the band stays as it was.",
    ),
}


@pytest.mark.skipif(not _CORPUS, reason="legit corpus not present (gitignored)")
@pytest.mark.parametrize("pdf_path", _CORPUS, ids=[os.path.basename(p) for p in _CORPUS])
def test_provenance_no_false_positive_on_corpus(pdf_path):
    """Zero-FP gate: no legit corpus doc may raise a provenance flag."""
    doc = fitz.open(pdf_path)
    meta = doc.metadata or {}
    doc.close()
    res = analyze_provenance(_PdfData(pdf_path,
                                      producer=meta.get("producer"),
                                      creator=meta.get("creator")))
    allowed, _why = PROVENANCE_EXCEPTIONS.get(sample_key(pdf_path), (set(), ""))
    unexpected = [f.code for f in res.flags if f.code not in allowed]
    assert unexpected == [], (
        f"unexpected provenance flags on {os.path.basename(pdf_path)}: {unexpected}"
    )


@pytest.mark.skipif(not _CORPUS, reason="legit corpus not present (gitignored)")
def test_provenance_exceptions_name_existing_files():
    """A stale exception (file changed or removed) must not linger."""
    stale = sorted(set(PROVENANCE_EXCEPTIONS) - {sample_key(p) for p in _CORPUS})
    assert not stale, f"PROVENANCE_EXCEPTIONS names files absent from the corpus: {stale}"


# ============================================================================
# Local-engine signatures (collected 2026-07-27, "Route A").
#
# Online PDF tools are thin wrappers over a small set of rewrite engines, so
# the cheaper and more general way to grow the table is to fingerprint the
# ENGINE locally instead of driving each website — no browser, no upload, and
# it sidesteps the MDM problem that stopped the Sejda/PDF24/PDFCandy/PDF2Go
# collection above.
#
# Method and empirical result (18 inputs each: the 16 real corpus documents
# plus two deliberately dissimilar synthetics — one PyMuPDF-written, one
# hand-rolled with a classic xref, a /Info dict and a different header magic):
#
#   engine    header_magic              trailer_keys
#   qpdf      bff7a2fe  18/18 stable    4 distinct sets — INHERITED from source
#   pdfium    a1b3c5d7  18/18 stable    3 distinct sets — INHERITED from source
#   pymupdf   c2b5c2b6  18/18 stable    2 distinct sets
#
# The decisive finding is the second column: a full-rewrite engine COPIES the
# source document's trailer keys (a LibreOffice original round-tripped through
# qpdf still carries /DocChecksum), so trailer_keys identifies the INPUT, not
# the tool. Only header_magic is genuine tool handwriting. These three entries
# therefore declare required_features = ["header_magic"] only, and record no
# trailer_keys at all rather than freeze one input's accidental set.
#
# Consequence, recorded deliberately: because build_flags() requires a
# confident match on BOTH features before any converter flag may fire, an
# engine identified by magic alone can never raise a flag. That is correct
# here — all three are general-purpose engines with honest legitimate users
# (trustyfile's own fixtures are PyMuPDF-written), and flagging them would be
# a straight zero-FP violation. Their value is attribution and collision
# safety, not detection. It does, however, mean the both-features invariant
# and the input-inheritance of trailer_keys are in tension for any FUTURE
# online-converter entry: see the design note in the collector script.
#
# The tests below re-derive each signature from a freshly generated PDF
# rather than reading a committed fixture, so a library upgrade that changes
# an engine's magic fails loudly instead of silently staling the table.
# ============================================================================


def _synthetic_source(tmp_path):
    """A small PyMuPDF-written PDF to feed the engines under test."""
    p = tmp_path / "src.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "SYNTHETIC TEST INVOICE", fontsize=12)
    doc.save(str(p))
    doc.close()
    return p


def _classify_file(path):
    return classify(extract_signature(open(path, "rb").read()), load_signatures())


def test_qpdf_roundtrip_is_classified(tmp_path):
    pikepdf = pytest.importorskip("pikepdf")
    out = tmp_path / "qpdf.pdf"
    with pikepdf.open(_synthetic_source(tmp_path)) as pdf:
        pdf.save(out)
    cls = _classify_file(out)
    assert cls.tool == "qpdf"
    assert cls.category == "optimizer"


def test_pdfium_roundtrip_is_classified(tmp_path):
    pdfium = pytest.importorskip("pypdfium2")
    out = tmp_path / "pdfium.pdf"
    doc = pdfium.PdfDocument(str(_synthetic_source(tmp_path)))
    doc.save(str(out))
    doc.close()
    cls = _classify_file(out)
    assert cls.tool == "pdfium"
    assert cls.category == "native_generator"


def test_pymupdf_roundtrip_is_classified(tmp_path):
    out = tmp_path / "pymupdf.pdf"
    doc = fitz.open(str(_synthetic_source(tmp_path)))
    doc.save(str(out), garbage=3)
    doc.close()
    cls = _classify_file(out)
    assert cls.tool == "pymupdf"
    assert cls.category == "native_generator"


def test_local_engines_never_raise_a_converter_flag(tmp_path):
    """Engine-class entries have honest legitimate users: against a
    contradicting Producer they never raise the converter flags, and qpdf
    never more than the low "origin unverified" flag. Guards against a future
    edit re-categorizing one of them into a converter class."""
    out = tmp_path / "qpdf.pdf"
    pikepdf = pytest.importorskip("pikepdf")
    with pikepdf.open(_synthetic_source(tmp_path)) as pdf:
        pdf.save(out)
    for producer in ("Acme Invoicing Suite 3.0", "Adobe PDF Library 19.8", None):
        res = analyze_provenance(_PdfData(out, producer=producer))
        assert [(f.code, f.severity) for f in res.flags] == [
            ("PROVENANCE_WRITER_UNVERIFIED", "low")], producer


# ============================================================================
# Rewrite engines (2026-11-13): PyMuPDF or qpdf bytes under another name.
# See REWRITE_ENGINES in src/modules/provenance/.
# ============================================================================

from src.modules.provenance.rewrites import build_rewrite_flags

_PYMUPDF = Classification("pymupdf", "native_generator", 1.0, ("header_magic",))
_QPDF = Classification("qpdf", "optimizer", 1.0, ("header_magic",))


def test_pymupdf_bytes_under_a_known_tool_name_is_a_rewrite():
    flags = build_rewrite_flags(_PYMUPDF, "Adobe PDF Library 19.8.103",
                                "Acrobat PDFMaker 19 pour Word")
    assert [(f.code, f.severity) for f in flags] == [("PROVENANCE_FILE_REWRITTEN", "high")]
    assert flags[0].details["known_writer"] == "adobe"
    assert flags[0].details["engine"] == "PyMuPDF"


def test_known_tool_named_only_in_the_creator_counts():
    flags = build_rewrite_flags(_PYMUPDF, None, "wkhtmltopdf 0.12.6")
    assert [f.code for f in flags] == ["PROVENANCE_FILE_REWRITTEN"]


@pytest.mark.parametrize("producer,creator,reason", [
    ("TestBillingEngine 1.0", "TestBillingApp 1.0", "unknown_name"),
    ("PyMuPDF 1.26.7", None, "unknown_name"),   # naming itself buys no exemption
    (None, None, "no_name"),
    ("", "  ", "no_name"),
])
def test_pymupdf_bytes_under_an_uncheckable_name_is_unverified(producer, creator, reason):
    flags = build_rewrite_flags(_PYMUPDF, producer, creator)
    assert [(f.code, f.severity) for f in flags] == [("PROVENANCE_WRITER_UNVERIFIED", "low")]
    assert flags[0].details["reason"] == reason


def test_qpdf_under_a_known_tool_name_is_unverified_never_a_break():
    flags = build_rewrite_flags(_QPDF, "Skia/PDF m65", None)
    assert [(f.code, f.severity) for f in flags] == [("PROVENANCE_WRITER_UNVERIFIED", "low")]
    assert flags[0].details["reason"] == "rewritten"


# Ghostscript: a PDF printer built on it is honest, the name of a program that exports its own PDF is not

@pytest.mark.parametrize("producer, creator, first", [
    ("GPL Ghostscript 9.50", "Writer", "Writer"),
    ("GPL Ghostscript 9.50", "Microsoft® Excel® 2016", "Microsoft® Excel® 2016"),
    ("GPL Ghostscript 9.50", "Adobe Illustrator 24.0 (Macintosh)", "Adobe Illustrator 24.0 (Macintosh)"),
    ("Skia/PDF m90", "Mozilla/5.0 (X11; Linux x86_64)", "Mozilla/5.0 (X11; Linux x86_64)"),
    ("LibreOffice 7.3", None, "LibreOffice 7.3"),               # the names put back after Ghostscript
    ("GPL Ghostscript 9.05", "PDFCreator Version 1.7.1", None),
    ("GPL Ghostscript 9.05", "PScript5.dll Version 5.2.2", None),
    ("GPL Ghostscript 9.05", "Microsoft Word", None),           # what a print job may say
    ("GPL Ghostscript 9.05", "WriterPlus", None),
    ("GPL Ghostscript 9.05", None, None),
])
def test_ghostscript_bytes_under_the_name_of_another_export(tmp_path, producer, creator, first):
    out = tmp_path / "gs.pdf"
    out.write_bytes(b"%PDF-1.7\n%\xc7\xec\x8f\xa2\n%%EOF\n")
    flags = analyze_provenance(_PdfData(out, producer, creator)).flags
    assert [(f.code, f.details["reason"], f.details["first_writer"]) for f in flags] == (
        [("PROVENANCE_WRITER_UNVERIFIED", "rewritten", first)] if first else [])
    if first:
        assert f"by Ghostscript after {first} produced it" in get_flag_sentence(flags[0], "en")


def test_other_tools_are_not_rewrite_engines():
    word = Classification("microsoft_word", "office", 1.0, ("header_magic", "trailer_keys"))
    assert build_rewrite_flags(word, "Adobe PDF Library", None) == []
    assert build_rewrite_flags(Classification(None, None, 0.0, ()), "Adobe", None) == []


def test_known_writer_matches_whole_words_only():
    from src.modules.provenance.rewrites import _named_known_writer
    assert _named_known_writer("qt 4.8.7") == "qt"
    assert _named_known_writer("itext 7.1.16") == "itext"
    assert _named_known_writer("message router 2") is None      # "sage" inside a word
    assert _named_known_writer("sqtool exporter") is None       # "qt" inside a word
    assert _named_known_writer("pymupdf 1.26") is None          # the engine is not "another tool"


@pytest.mark.parametrize("producer, rewritten", [
    ("Powered By Crystal", True), ("DynaPDF 3.0.25.68", True), ("Corel PDF Engine Version 21.0", True),
    ("PDF Printer / www.bullzip.com / FPG", True), ("PrimoPDF", True),
    ("EO.Pdf 20.1", False),                  # it ships PDFium
    ("Crystal Clear Invoicing 2.0", False),  # a name that proves nothing
])
def test_a_report_generator_or_a_pdf_printer_does_not_write_with_pdfium(producer, rewritten):
    pdfium = Classification("pdfium", "native_generator", 1.0, ("header_magic",))
    codes = [f.code for f in build_rewrite_flags(pdfium, producer, None)]
    assert codes == (["PROVENANCE_FILE_REWRITTEN"] if rewritten else [])


def test_real_pymupdf_rewrite_of_a_word_file_is_flagged(tmp_path):
    """End to end on real bytes: a file that says Microsoft Word, saved again
    by PyMuPDF the way a forger wipes its history."""
    src = tmp_path / "word.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "Facture FA-2026-0042", fontsize=12)
    doc.set_metadata({"producer": "Microsoft® Word pour Microsoft 365"})
    doc.save(str(src), garbage=4, deflate=True)
    doc.close()
    res = analyze_provenance(_PdfData(src, producer="Microsoft® Word pour Microsoft 365"))
    assert [f.code for f in res.flags] == ["PROVENANCE_FILE_REWRITTEN"]


def test_stamped_fixture_is_no_longer_a_pymupdf_file(tmp_path):
    """stamp_issuer_header is what keeps the PyMuPDF-built fixtures of the
    other test files out of this rule: the file must still open, keep its
    text, and raise nothing."""
    from scripts.build_corpus import stamp_issuer_header
    path = _synthetic_source(tmp_path)
    stamp_issuer_header(str(path))
    with fitz.open(str(path)) as doc:
        assert "SYNTHETIC TEST INVOICE" in doc[0].get_text()
    assert analyze_provenance(_PdfData(path, producer="ReportLab PDF Library")).flags == []


def test_magic_only_entries_have_unique_magic():
    """Table invariant. An entry matched on header_magic ALONE will match
    every document that any other entry sharing that magic matches, giving
    two hits — and classify() fails open on >1, silently destroying BOTH
    detections. (This is exactly the acrobat_distiller collision documented
    above, which was only survivable because that entry requires trailer_keys
    too.) So a magic-only entry's magic must be unique across the whole table.
    """
    db = load_signatures()
    magic_only = {t: e["header_magic"] for t, e in db.items()
                  if e["required_features"] == ["header_magic"]}
    for tool, magic in magic_only.items():
        others = [t for t, e in db.items()
                  if t != tool and (e.get("header_magic") or "").lower() == magic.lower()]
        assert not others, (
            f"magic-only entry '{tool}' shares header_magic {magic} with "
            f"{others}: every match would be ambiguous and fail open"
        )


# ---------------------------------------------------------------------------
# pdf-lib is collected as a COMMITTED fixture rather than regenerated live:
# it is a node library, and this is a Python project that should not grow a
# Node dependency just to run its test suite. The fixture lives in a
# subdirectory so the non-recursive _FIX glob above — whose tests assert an
# online-tool FLAG — never picks it up. Fixture is the synthetic invoice
# round-tripped through pdf-lib, so it contains no real document data.
# ---------------------------------------------------------------------------

_ENGINE_FIX = os.path.join(_FIX, "engines")


@pytest.mark.skipif(not os.path.exists(os.path.join(_ENGINE_FIX, "pdflib.pdf")),
                    reason="pdf-lib fixture not present")
def test_pdflib_fixture_is_classified():
    cls = _classify_file(os.path.join(_ENGINE_FIX, "pdflib.pdf"))
    assert cls.tool == "pdf_lib"
    assert cls.category == "native_generator"


@pytest.mark.skipif(not os.path.exists(os.path.join(_ENGINE_FIX, "pdfcpu.pdf")),
                    reason="pdfcpu fixture not present")
def test_pdfcpu_fixture_is_classified():
    cls = _classify_file(os.path.join(_ENGINE_FIX, "pdfcpu.pdf"))
    assert cls.tool == "pdfcpu"
    assert cls.category == "optimizer"


def _engine_outputs(tmp_path):
    """(label, path) for every locally obtainable engine output.

    Python-callable engines are regenerated live so a library upgrade that
    changes a magic fails loudly; node/Go engines come from committed
    fixtures so the suite needs neither runtime.
    """
    src = _synthetic_source(tmp_path)
    outs = []

    pikepdf = pytest.importorskip("pikepdf")
    p = tmp_path / "e_qpdf.pdf"
    with pikepdf.open(src) as pdf:
        pdf.save(p)
    outs.append(("qpdf", p))

    pdfium = pytest.importorskip("pypdfium2")
    p = tmp_path / "e_pdfium.pdf"
    d = pdfium.PdfDocument(str(src)); d.save(str(p)); d.close()
    outs.append(("pdfium", p))

    p = tmp_path / "e_pymupdf.pdf"
    d = fitz.open(str(src)); d.save(str(p), garbage=3); d.close()
    outs.append(("pymupdf", p))

    for name in ("pdflib", "pdfcpu"):
        fx = os.path.join(_ENGINE_FIX, f"{name}.pdf")
        if os.path.exists(fx):
            outs.append((name, fx))
    return outs


def test_no_engine_output_classifies_as_a_converter(tmp_path):
    """The evidence that mupdf_online_converter earns its converter category.

    Route A (fingerprinting engines locally) can only ever yield ATTRIBUTION
    entries: every general-purpose engine has honest legitimate users, so
    giving one a converter category would false-positive on them. A converter
    flag is only defensible when the SERVICE's signature differs from that of
    the raw library it is built on — i.e. the service does something to the
    file that the library alone does not.

    This asserts that at the level that actually matters — full
    classification of real engine OUTPUT — rather than at the level of the
    header magic. An earlier version of this test compared magics, and
    collecting pdfcpu proved that premise wrong: pdfcpu emits e2e3cfd3, the
    very magic mupdf_online_converter carries, yet does not match it, because
    the two are separated by the ORDER of an otherwise identical 9-key
    trailer set. Magic alone identifies nothing (three known tools emit
    e2e3cfd3); only the whole signature does.

    If a future engine's output ever classifies as a converter, that entry is
    matching a library-generic signature and must be re-examined before it
    keeps flagging — honest users of that library would be getting flagged.
    """
    for label, path in _engine_outputs(tmp_path):
        cls = _classify_file(path)
        assert cls.category not in CONVERTER_CLASSES, (
            f"engine '{label}' output classified as {cls.tool} "
            f"({cls.category}): that converter signature is library-generic, "
            f"not service-specific, and would false-positive on honest users"
        )


def test_ordered_flag_is_load_bearing_for_pdfcpu_vs_converter():
    """pdfcpu and mupdf_online_converter share BOTH the e2e3cfd3 magic and an
    identical 9-key trailer SET, differing only in ORDER (pdfcpu writes its
    xref-stream keys alphabetically). `ordered: true` on both entries is
    therefore the only thing keeping them apart — drop it from either and
    _entry_matches falls back to set equality, both entries match every
    document of both tools, and classify() fails open forever: the online
    converter detection would be silently and permanently lost.
    """
    db = load_signatures()
    conv, cpu = db["mupdf_online_converter"], db["pdfcpu"]
    assert conv["header_magic"] == cpu["header_magic"]
    assert set(conv["trailer_keys"]) == set(cpu["trailer_keys"])
    assert conv["trailer_keys"] != cpu["trailer_keys"], "order is the discriminator"
    assert conv.get("ordered") is True and cpu.get("ordered") is True

    # Prove the loss concretely: unordered, real pdfcpu output matches both.
    sig = _sig(cpu["header_magic"], cpu["trailer_keys"])
    unordered = {k: {**v, "ordered": False} for k, v in db.items()}
    assert classify(sig, unordered).tool is None
    assert classify(sig, db).tool == "pdfcpu"


# ============================================================================
# pdf-lib and PDFium: flagged only when the Producer names another writer.
# ============================================================================

_PDF_LIB = Classification("pdf_lib", "native_generator", 1.0, ("header_magic",))
_PDFIUM = Classification("pdfium", "native_generator", 1.0, ("header_magic",))


@pytest.mark.parametrize("cls,engine,producer", [
    (_PDF_LIB, "pdf-lib", "ReportLab PDF Library - www.reportlab.com"),
    (_PDF_LIB, "pdf-lib", "Microsoft® Word pour Microsoft 365"),
    (_PDF_LIB, "pdf-lib", "Skia/PDF m120"),
    (_PDFIUM, "PDFium", "Microsoft® Word 2019"),
    (_PDFIUM, "PDFium", "Adobe PDF Library 19.8"),
    (_PDFIUM, "PDFium", "ReportLab PDF Library"),
])
def test_contradicting_producer_is_a_rewrite(cls, engine, producer):
    flags = build_rewrite_flags(cls, producer, None)
    assert [(f.code, f.severity) for f in flags] == [("PROVENANCE_FILE_REWRITTEN", "high")]
    assert flags[0].details["engine"] == engine


@pytest.mark.parametrize("cls,producer,creator", [
    (_PDF_LIB, "pdf-lib (https://github.com/Hopding/pdf-lib)", "Microsoft Word"),
    (_PDFIUM, "PDFium", None),
    (_PDFIUM, "Chromium", None),
    (_PDFIUM, "Foxit Reader PDF Printer", None),     # same header bytes as PDFium
    (_PDFIUM, "Skia/PDF m120", "Chromium"),
    (_PDF_LIB, "Acme Till 4.2", "Microsoft Word"),   # unknown application
    (_PDFIUM, "Acme Scan Export", None),
    (_PDF_LIB, None, "Microsoft Word"),              # only the Producer is read
    (_PDFIUM, "  ", None),
    (_PDF_LIB, None, None),
])
def test_honest_unknown_or_empty_producer_is_silent(cls, producer, creator):
    assert build_rewrite_flags(cls, producer, creator) == []


def test_real_pdfium_rewrite_of_a_word_file_is_suspicious(tmp_path):
    pdfium = pytest.importorskip("pypdfium2")
    from src.scoring.modification import proven_modification_codes

    src, out = _synthetic_source(tmp_path), tmp_path / "rewritten.pdf"
    with fitz.open(str(src)) as doc:
        doc.set_metadata({"producer": "Microsoft Word"})
        doc.saveIncr()
    pdf = pdfium.PdfDocument(str(src))
    pdf.save(str(out))
    pdf.close()

    flags = analyze_provenance(_PdfData(out, producer="Microsoft Word")).flags
    assert [f.code for f in flags] == ["PROVENANCE_FILE_REWRITTEN"]
    assert proven_modification_codes(flags, "invoice") == ["PROVENANCE_FILE_REWRITTEN"]


@pytest.mark.parametrize("producer,expected", [
    ("ReportLab PDF Library", ["PROVENANCE_FILE_REWRITTEN"]),
    ("pdf-lib (https://github.com/Hopding/pdf-lib)", []),
])
def test_real_pdflib_bytes(producer, expected):
    path = os.path.join(_ENGINE_FIX, "pdflib.pdf")
    flags = analyze_provenance(_PdfData(path, producer=producer)).flags
    assert [f.code for f in flags] == expected


# pdftk: Adobe's header bytes, an empty line after "trailer"

def _written_by_pdftk(tmp_path, trailer=b"trailer\n\n<<\n/Root 1 0 R\n/Size 4\n>>\n"):
    """A small PDF laid out as pdftk 2.02 and pdftk-java 3.3 do; it cannot be installed with pip."""
    out = tmp_path / "pdftk.pdf"
    out.write_bytes(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj \n<<\n/Type /Catalog\n>>\nendobj \n"
                    + trailer + b"startxref\n0\n%%EOF\n")
    return out


@pytest.mark.parametrize("producer, creator, reason", [
    ("LibreOffice 7.3", "Writer", "rewritten"),
    (None, "wkhtmltopdf 0.12.6", "rewritten"),
    ("Acme Billing 2.1", None, "unknown_name"),
    (None, None, "no_name"),
])
def test_a_file_written_by_pdftk_is_unverified(tmp_path, producer, creator, reason):
    flags = analyze_provenance(_PdfData(_written_by_pdftk(tmp_path), producer, creator)).flags
    assert [(f.code, f.details["engine"], f.details["reason"]) for f in flags] == [
        ("PROVENANCE_WRITER_UNVERIFIED", "pdftk", reason)]


@pytest.mark.parametrize("producer, creator", [
    ("itext-paulo-155", None), ("iText 4.2", "pdftk 2.02")])
def test_a_file_that_says_pdftk_wrote_it_hides_nothing(tmp_path, producer, creator):
    assert analyze_provenance(_PdfData(_written_by_pdftk(tmp_path), producer, creator)).flags == []


@pytest.mark.parametrize("trailer", [b"trailer\n<</Info 3 0 R/ID [<00><00>]/Root 1 0 R/Size 4>>\n",    # iText
                                     b"trailer\n<<\n/Size 4\n/Root 1 0 R\n>>\n"])                     # Distiller
def test_the_same_header_with_another_trailer_is_not_pdftk(tmp_path, trailer):
    path = _written_by_pdftk(tmp_path, trailer)
    assert analyze_provenance(_PdfData(path, "LibreOffice 7.3", "Writer")).flags == []
