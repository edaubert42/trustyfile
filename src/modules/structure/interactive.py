"""
What a PDF holds besides its pages, for a reader to run, fill in or add: JavaScript, form fields, annotations.
"""

import logging

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.shared.hand_signature import ink_strokes, without_signatures

logger = logging.getLogger(__name__)


def check_javascript(pdf_path: str) -> list[Flag]:
    """
    Check if the PDF contains JavaScript.

    JavaScript in a PDF is very suspicious for invoices/certificates.
    It could be used for:
    - Malware delivery
    - Dynamic content modification
    - Phishing attacks

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of flags if JavaScript detected
    """
    flags = []

    try:
        doc = fitz.open(pdf_path)
        try:
            # Check for JavaScript in the document
            # PyMuPDF can extract JS from various locations

            # Method 1: Check document-level JavaScript
            js_found = False
            js_locations = []

            # Check PDF catalog for JavaScript
            try:
                # Get the PDF trailer/catalog
                xref_len = doc.xref_length()

                for xref in range(1, xref_len):
                    try:
                        obj_str = doc.xref_object(xref)
                        if obj_str:
                            # Look for JavaScript indicators
                            if '/JavaScript' in obj_str or '/JS' in obj_str:
                                js_found = True
                                js_locations.append(f"xref {xref}")
                    except Exception:
                        continue
            except Exception as e:
                logger.debug(f"Error checking xref for JS: {e}")

            # Method 2: Check for JavaScript in annotations
            for page_num in range(len(doc)):
                page = doc[page_num]

                # Check annotations
                for annot in page.annots() or []:
                    annot_info = annot.info
                    if annot_info:
                        # Check for JavaScript actions
                        if 'javascript' in str(annot_info).lower():
                            js_found = True
                            js_locations.append(f"annotation on page {page_num + 1}")
        finally:
            doc.close()

        if js_found:
            # HIGH, not critical (2026-07 judge panel): a raw '/JS' substring
            # scan — Acrobat/LiveCycle fillable invoices and government/tax
            # forms routinely embed field-calculation JavaScript legitimately.
            flags.append(Flag(
                severity="high",
                code="STRUCT_JAVASCRIPT_DETECTED",
                message="PDF contains JavaScript code (suspicious for static documents)",
                details={
                    "locations": js_locations,
                    "warning": "JavaScript in PDFs can be used for malware or phishing, "
                              "though fillable forms embed calculation scripts legitimately."
                }
            ))

    except Exception as e:
        logger.error(f"Error checking for JavaScript: {e}")

    return flags


# Annotations a READER adds on top of a finished page: pen strokes, text
# boxes, shapes, highlights, stamps, sticky notes. page.annots() already
# leaves out links and form widgets, which issuers do produce. Measured
# 2026-11-12: none in the 171 non-suspicious local samples; the four test
# invoices edited online with ink or highlight carry them.
MARKUP_ANNOTATION_TYPES: frozenset[str] = frozenset({
    "Ink", "FreeText", "Square", "Circle", "Line", "Polygon", "PolyLine",
    "Highlight", "Underline", "StrikeOut", "Squiggly", "Stamp", "Caret",
    "Text", "Redact",
})


def check_hidden_annotations(pdf_path: str) -> list[Flag]:
    """
    Check for hidden or suspicious annotations in the PDF.

    Annotations can contain:
    - Hidden comments (review history)
    - Invisible links
    - Form fields
    - Redactions (covered content)

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of flags if suspicious annotations found
    """
    flags = []

    try:
        doc = fitz.open(pdf_path)
        try:
            hidden_annots = []
            suspicious_annots = []
            markup_annots = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                inks = []

                for annot in page.annots() or []:
                    annot_type = annot.type[1]  # Get annotation type name

                    # Check for hidden annotations (opacity = 0 or invisible flag)
                    if annot.opacity == 0:
                        hidden_annots.append({
                            "page": page_num + 1,
                            "type": annot_type,
                            "reason": "opacity is 0 (invisible)"
                        })

                    # Check for suspicious annotation types
                    suspicious_types = ['FileAttachment', 'Sound', 'Movie', 'Screen', 'RichMedia']
                    if annot_type in suspicious_types:
                        suspicious_annots.append({
                            "page": page_num + 1,
                            "type": annot_type,
                            "reason": f"suspicious type: {annot_type}"
                        })

                    if annot_type == "Ink":
                        inks += ink_strokes(annot)
                    elif annot_type in MARKUP_ANNOTATION_TYPES:
                        markup_annots.append({"page": page_num + 1, "type": annot_type})

                markup_annots += [{"page": page_num + 1, "type": "Ink"}] if without_signatures(page, inks) else []
        finally:
            doc.close()

        if markup_annots:
            types = sorted({a["type"] for a in markup_annots})
            flags.append(Flag(
                severity="high",
                code="STRUCT_MARKUP_ANNOTATIONS",
                message=(f"Someone drew or wrote on the document after it was "
                         f"issued ({', '.join(types)})"),
                details={
                    "annotations": markup_annots[:10],
                    "explanation": "Drawings, highlights and text boxes are added "
                                   "by a reader, never by the issuer's software. "
                                   "They can also hide or overwrite printed values.",
                }
            ))

        if hidden_annots:
            flags.append(Flag(
                severity="high",
                code="STRUCT_HIDDEN_ANNOTATIONS",
                message=f"PDF contains {len(hidden_annots)} hidden annotation(s)",
                details={
                    "annotations": hidden_annots,
                    "explanation": "Hidden annotations may contain concealed information."
                }
            ))

        if suspicious_annots:
            flags.append(Flag(
                severity="high",
                code="STRUCT_SUSPICIOUS_ANNOTATIONS",
                message=f"PDF contains suspicious annotation types",
                details={
                    "annotations": suspicious_annots,
                    "explanation": "These annotation types are unusual for invoices."
                }
            ))

    except Exception as e:
        logger.error(f"Error checking annotations: {e}")

    return flags


def check_acroform(pdf_path: str) -> list[Flag]:
    """
    Check for AcroForm (interactive forms) in the PDF.

    While forms are legitimate in some contexts, they're suspicious
    in invoices because they can be used to:
    - Collect data (phishing)
    - Execute JavaScript
    - Modify displayed content

    Note: Signature fields are excluded - they are legitimate for signed documents.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of flags if forms detected
    """
    flags = []

    try:
        doc = fitz.open(pdf_path)
        try:
            # Check for form fields
            form_fields = []
            signature_fields = []

            for page_num in range(len(doc)):
                page = doc[page_num]

                # Get widgets (form fields)
                widgets = page.widgets()
                if widgets:
                    for widget in widgets:
                        field_info = {
                            "page": page_num + 1,
                            "type": widget.field_type_string,
                            "name": widget.field_name or "unnamed",
                        }

                        # Separate signature fields from other form fields
                        if widget.field_type_string == "Signature":
                            signature_fields.append(field_info)
                        else:
                            form_fields.append(field_info)
        finally:
            doc.close()

        # Only flag non-signature form fields
        # Signature fields are legitimate for digitally signed documents
        if form_fields:
            flags.append(Flag(
                severity="medium",
                code="STRUCT_ACROFORM_DETECTED",
                message=f"PDF contains {len(form_fields)} interactive form field(s)",
                details={
                    "fields": form_fields[:10],  # Limit to first 10
                    "total_count": len(form_fields),
                    "note": "Interactive forms are unusual in invoices."
                }
            ))

    except Exception as e:
        logger.error(f"Error checking AcroForm: {e}")

    return flags
