"""
Producer structural-fingerprint detector (Module: provenance) — phase 8.

Identifies the tool that actually produced/rewrote a PDF from its structural
"handwriting" — the header magic bytes and the trailer key signature — which
survive metadata scrubbing (fingerprint.py). See docs/superpowers/specs/2026-07-17-producer-
fingerprint-design.md.

Two families of flags:
  - converters (converters.py): an online converter's structure under another
    tool's name, or with the Producer removed;
  - rewrite engines (rewrites.py, 2026-11-13): PyMuPDF's, qpdf's or
    pdftk's structure, the one pass that wipes an edit's file traces; pdf-lib's or
    PDFium's when the Producer names another writer.

The pages themselves are read by src/modules/provenance/page_dialect.py, and by
converted_pdf.py for a PDF turned into a document and exported again.

Deferred (do NOT wire here): a "verifiability damper" that caps the GENUINE
ceiling for converter-rewritten documents belongs in the coverage-gate build;
this module only emits flags on the default (soft) evidence path.
"""
import logging

from src.models import Flag, ModuleResult
from src.modules.provenance.converted_pdf import check_converted_pdf
from src.modules.provenance.converters import build_flags
from src.modules.provenance.fingerprint import classify, extract_signature, load_signatures
from src.modules.provenance.page_dialect import check_page_dialect
from src.modules.provenance.rewrites import build_rewrite_flags, check_editor_header

logger = logging.getLogger(__name__)

SEVERITY_POINTS = {"low": 5, "medium": 15, "high": 30, "critical": 50}


def analyze_provenance(pdf_data) -> ModuleResult:
    """Flag converter laundering and silent rewrites from the structural fingerprint.

    Never raises: unreadable input yields a partial result (CLAUDE.md).
    """
    if not getattr(pdf_data, "extraction_ok", True):
        return ModuleResult(module="provenance", flags=[], score=100, confidence=0.5)

    flags: list[Flag] = []
    confidence = 1.0
    try:
        with open(pdf_data.file_path, "rb") as fh:
            raw = fh.read()
        sig = extract_signature(raw)
        db = load_signatures()
        cls = classify(sig, db)
        meta = getattr(pdf_data, "metadata", None)
        producer = getattr(meta, "producer", None)
        creator = getattr(meta, "creator", None)
        flags = build_flags(cls, producer, creator, db)
        # A different family of tools (categories never overlap), so at
        # most one of the two calls returns a flag.
        flags += build_rewrite_flags(cls, producer, creator)
        flags += check_editor_header(raw, producer, creator)
        flags += check_converted_pdf(pdf_data.file_path, producer)
        if not any(f.severity == "high" for f in flags):    # one finding is enough
            flags += check_page_dialect(pdf_data.file_path, producer)
    except Exception as exc:
        logger.warning("provenance: analysis failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        confidence = 0.5

    score = 100
    for f in flags:
        score -= SEVERITY_POINTS.get(f.severity, 0)
    return ModuleResult(module="provenance", flags=flags,
                        score=max(0, score), confidence=confidence)
