"""
Module J: 2D-DOC Verification

This module reads and verifies French 2D-DOC barcodes found on official documents
(invoices, tax notices, pay slips, etc.).

2D-DOC is a French government standard for DataMatrix barcodes that contain
cryptographically signed data. The data inside the barcode can be compared
against the visible text on the document to detect tampering.

What we check:
1. Presence of 2D-DOC barcode on the document
2. Valid header structure (version, document type, dates)
3. Data fields match the visible text (name, address, amounts)
4. Signature validity (optional - requires certificate chain)

Reference: Spécifications Techniques 2D-DOC v3.3.4 (ANTS/France Titres)

Dependencies:
- pylibdmtx: Python wrapper for libdmtx (DataMatrix decoder)
- libdmtx: System library (install with: sudo apt-get install libdmtx0b)
"""


from src.models import ModuleResult
from src.modules.twod_doc.analyze import analyze_twod_doc, verify_pdf_with_2d_doc
from src.modules.twod_doc.compare import verify_2d_doc_against_pdf
from src.modules.twod_doc.datamatrix import (
    PIL_AVAILABLE, PYLIBDMTX_AVAILABLE, DataMatrixResult, decode_datamatrix, scan_datamatrix_from_image)
from src.modules.twod_doc.flags import _flags_from_verification, _signature_flags
from src.modules.twod_doc.income import estimate_income_from_tax
from src.modules.twod_doc.model import (
    DATE_REFERENCE, GS, HEADER_MARKER, HEADER_SIZES, RS, SPLIT_NAME_DIS, US, ComparisonMatch,
    TwoDocData, TwoDocField, TwoDocHeader, TwoDocVerificationResult)
from src.modules.twod_doc.parsing import hex_date_to_date, parse_header, parse_message, parse_twod_doc
from src.modules.twod_doc.persons import HOLDER_IDENTITY_DIS, find_name_in_pdf
from src.modules.twod_doc.scan import (
    FITZ_AVAILABLE, MAX_2D_DOC_PAGES, MAX_DECODE_CANDIDATES, _SCAN_CACHE, _decode_2d_docs,
    _decode_crop, _scan_pdf_for_2d_doc_uncached, scan_image_for_2d_doc, scan_pdf_for_2d_doc)
from src.modules.twod_doc.spec import DOCUMENT_TYPES, FIELDS, document_type_name
