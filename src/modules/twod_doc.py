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

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal
from collections import OrderedDict
import hashlib
import json
import logging
import re
import threading

from src.models import Flag, ModuleResult
from src.modules.twod_doc_other_document import check_other_document
from src.render_safety import safe_zoom

# Try to import pylibdmtx — it may not be available if libdmtx system library is missing
# On Python 3.13+, distutils was removed. setuptools provides it as a shim,
# but must be imported first so that 'import distutils' works for pylibdmtx.
try:
    import setuptools  # noqa: F401 — activates distutils shim for Python 3.13+
except ImportError:
    pass
try:
    from pylibdmtx.pylibdmtx import decode as decode_datamatrix
    PYLIBDMTX_AVAILABLE = True
except ImportError:
    PYLIBDMTX_AVAILABLE = False
    decode_datamatrix = None  # type: ignore

# PyMuPDF for PDF page rendering
try:
    import fitz
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False
    fitz = None  # type: ignore

# PIL for image handling
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    Image = None  # type: ignore

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class TwoDocHeader:
    """
    Parsed 2D-DOC header.

    The header is the first 22-26 characters of the barcode data,
    depending on the version:
    - Version 01/02: 22 chars
    - Version 03: 24 chars (adds perimeter)
    - Version 04: 26 chars (adds country)

    All 2D-DOCs start with "DC" (Document Code marker).
    """
    # Raw data
    raw: str

    # Parsed fields (present in all versions)
    version: str              # "01", "02", "03", or "04"
    ca_id: str                # Certificate Authority ID (4 chars)
    cert_id: str              # Certificate ID (4 chars)
    emission_date: date | None  # When the document was created (None if FFFF)
    signature_date: date | None # When it was signed (None if FFFF)
    document_type: str        # 2-char code: "01" = facture, "02" = taxe habitation, etc.

    # Version 03+ only
    perimeter: str | None = None    # "01" = justificatif domicile

    # Version 04+ only
    country: str | None = None      # ISO 3166 Alpha-2 (e.g., "FR")


@dataclass
class TwoDocField:
    """
    A single data field extracted from the 2D-DOC message.

    Each field has:
    - di: Data Identifier (2 chars) — tells us what kind of data this is
    - value: The actual data
    - name: Human-readable field name (looked up in FIELDS)
    - truncated: the issuer had to cut the value short
    """
    di: str           # e.g., "24" (postal code), "18" (invoice number)
    value: str        # e.g., "75001", "FAC-2024-001"
    name: str = ""    # e.g., "Code postal", "Numéro de facture"
    truncated: bool = False


@dataclass
class TwoDocData:
    """
    Complete parsed 2D-DOC barcode data.
    """
    header: TwoDocHeader
    fields: list[TwoDocField] = field(default_factory=list)
    signature: bytes | None = None  # Raw signature bytes
    raw_message: str = ""           # Raw message zone (for debugging)
    page: int = 0                   # Page it was read on, from 0

    # Convenience accessors for common fields
    def get_field(self, di: str) -> str | None:
        """Get field value by DI code, or None if not present."""
        for f in self.fields:
            if f.di == di:
                return f.value
        return None

    def person_name(self, di: str) -> str | None:
        """Get a person's name: field `di`, or its first name + surname fields (SPLIT_NAME_DIS)."""
        parts = [self.get_field(part) for part in SPLIT_NAME_DIS.get(di, ())]
        return self.get_field(di) or " ".join(filter(None, parts)) or None

    @property
    def beneficiary_name(self) -> str | None:
        """Get the beneficiary name (DI 10 or 12+13)."""
        return self.person_name("10")

    @property
    def postal_code(self) -> str | None:
        """Get postal code (DI 24)."""
        return self.get_field("24")

    @property
    def city(self) -> str | None:
        """Get city/locality (DI 25)."""
        return self.get_field("25")

    @property
    def street_address(self) -> str | None:
        """Get street address (DI 22)."""
        return self.get_field("22")

    @property
    def invoice_number(self) -> str | None:
        """Get invoice number (DI 18)."""
        return self.get_field("18")

    @property
    def invoice_amount(self) -> str | None:
        """Get invoice amount (DI 1D)."""
        return self.get_field("1D")


# =============================================================================
# CONSTANTS
# =============================================================================

# The 2D-DOC always starts with this marker
HEADER_MARKER = "DC"

# Header sizes by version
HEADER_SIZES = {
    "01": 22,
    "02": 22,
    "03": 24,
    "04": 26,
}

# Reference date for date calculations: January 1, 2000
DATE_REFERENCE = date(2000, 1, 1)

# Control characters used in the message zone
GS = chr(29)  # Group Separator — separates variable-length fields
RS = chr(30)  # Record Separator — indicates truncated field
US = chr(31)  # Unit Separator — marks end of message, start of signature

# A name in one field, or the (first name, surname) fields an issuer may write instead.
SPLIT_NAME_DIS = {"10": ("12", "13"), "14": ("16", "17"), "1I": ("1K", "1L"), "1M": ("1O", "1P")}

# What the ANTS specification says of each document type and each field: names in
# French (the official ones) and English, longest length, format and theme of a field.
_SPECIFICATION = json.loads(
    (Path(__file__).resolve().parent.parent / "data" / "twod_doc_fields.json").read_text(encoding="utf-8"))
DOCUMENT_TYPES: dict[str, dict[str, str]] = _SPECIFICATION["types"]
FIELDS: dict[str, dict] = _SPECIFICATION["fields"]


# =============================================================================
# HEADER PARSING
# =============================================================================

def hex_date_to_date(hex_str: str) -> date | None:
    """
    Convert a 4-character hex date to a Python date.

    The 2D-DOC encodes dates as the number of days since January 1, 2000,
    stored as a 4-character hexadecimal string.

    Args:
        hex_str: 4-character hex string (e.g., "2A5F")

    Returns:
        date object, or None if hex_str is "FFFF" (meaning "no date")

    Examples:
        >>> hex_date_to_date("0000")  # Jan 1, 2000
        datetime.date(2000, 1, 1)
        >>> hex_date_to_date("FFFF")  # No date
        None
        >>> hex_date_to_date("2A5F")  # 10847 days after Jan 1, 2000
        datetime.date(2029, 9, 28)
    """
    # FFFF means "no date" (not specified)
    if hex_str.upper() == "FFFF":
        return None

    try:
        # Convert hex to number of days
        days = int(hex_str, 16)
        # Add to reference date
        return DATE_REFERENCE + timedelta(days=days)
    except ValueError:
        # Invalid hex string
        return None


def parse_header(raw_data: str) -> TwoDocHeader | None:
    """
    Parse the header from raw 2D-DOC barcode data.

    The header structure varies by version:

    Version 01/02 (22 chars):
        DC VV CCCC IIII DDDD SSSS TT
        │  │  │    │    │    │    └── Document type (2)
        │  │  │    │    │    └─────── Signature date (4 hex)
        │  │  │    │    └──────────── Emission date (4 hex)
        │  │  │    └───────────────── Certificate ID (4)
        │  │  └────────────────────── CA ID (4)
        │  └───────────────────────── Version (2)
        └──────────────────────────── Marker "DC" (2)

    Version 03 (24 chars): adds Perimeter (2) after document type
    Version 04 (26 chars): adds Country (2) after perimeter

    Args:
        raw_data: Raw barcode data string

    Returns:
        TwoDocHeader object, or None if parsing fails

    Example:
        >>> header = parse_header("DC03FR000001234512340101")
        >>> header.version
        '03'
        >>> header.document_type
        '01'
    """
    # Minimum check: must start with "DC"
    if not raw_data or len(raw_data) < 4:
        return None

    if not raw_data.startswith(HEADER_MARKER):
        return None

    # Extract version (characters 2-4, i.e., positions 2 and 3)
    version = raw_data[2:4]

    # Validate version
    if version not in HEADER_SIZES:
        return None

    # Check we have enough data for this version's header
    header_size = HEADER_SIZES[version]
    if len(raw_data) < header_size:
        return None

    # Extract common fields (same position in all versions)
    ca_id = raw_data[4:8]           # Certificate Authority ID
    cert_id = raw_data[8:12]        # Certificate ID
    emission_hex = raw_data[12:16]  # Emission date (hex)
    signature_hex = raw_data[16:20] # Signature date (hex)
    document_type = raw_data[20:22] # Document type

    # Convert dates
    emission_date = hex_date_to_date(emission_hex)
    signature_date = hex_date_to_date(signature_hex)

    # Version-specific fields
    perimeter = None
    country = None

    if version in ("03", "04"):
        perimeter = raw_data[22:24]

    if version == "04":
        country = raw_data[24:26]

    return TwoDocHeader(
        raw=raw_data[:header_size],
        version=version,
        ca_id=ca_id,
        cert_id=cert_id,
        emission_date=emission_date,
        signature_date=signature_date,
        document_type=document_type,
        perimeter=perimeter,
        country=country,
    )


def document_type_name(header: TwoDocHeader, lang: str = "fr") -> str:
    """
    The name of the type of document a 2D-Doc belongs to.

    Types are numbered per perimeter. Only perimeter "01" is described in our
    table; versions 01 and 02 of the format have no other.

    Example:
        >>> document_type_name(parse_header("DC04FR0000011E471E470601FR"), "en")
        'Payslip'
        >>> document_type_name(parse_header("DC04FR0000011E471E47ZZ01FR"))
        'Document de type ZZ'
    """
    code = header.document_type
    known = DOCUMENT_TYPES.get(code) if header.perimeter in (None, "01") else None
    return known[lang] if known else {"fr": "Document de type {}", "en": "Document of type {}"}[lang].format(code)


# =============================================================================
# MESSAGE PARSING
# =============================================================================

def parse_message(message_data: str) -> list[TwoDocField]:
    """
    Parse the message zone into a list of DI+DATA fields.

    Each field is a 2-character identifier (DI) followed by its value. The value
    ends at the first of:
    - GS (ASCII 29): end of a value shorter than its maximum;
    - RS (ASCII 30): the same, and the issuer had to cut the value short;
    - the maximum length of the field: nothing separates it from the next one.

    Args:
        message_data: The message zone string (everything after the header).
            Stops at US (ASCII 31), where the signature starts.

    Returns:
        List of TwoDocField objects

    Example:
        >>> [(f.di, f.value) for f in parse_message("10JEAN DUPONT\x1d247500125PARIS")]
        [('10', 'JEAN DUPONT'), ('24', '75001'), ('25', 'PARIS')]
    """
    message = message_data.split(US, 1)[0]
    fields = []
    pos = 0
    while pos + 2 <= len(message):
        if message[pos] in (GS, RS):
            pos += 1
            continue
        di = message[pos:pos + 2]
        known = FIELDS.get(di, {})
        start = end = pos + 2
        limit = min(len(message), start + known.get("max", len(message)))
        while end < limit and message[end] not in (GS, RS):
            end += 1
        fields.append(TwoDocField(
            di=di,
            value=message[start:end],
            name=known.get("fr", f"Champ {di}"),
            truncated=message[end:end + 1] == RS,
        ))
        pos = end
    return fields


def parse_twod_doc(raw_data: str) -> TwoDocData | None:
    """
    Parse a complete 2D-DOC barcode into structured data.

    This is the main entry point for parsing. It:
    1. Parses the header
    2. Extracts and parses the message zone
    3. Extracts the signature (if present)

    Args:
        raw_data: Complete raw barcode data string

    Returns:
        TwoDocData object with header, fields, and signature,
        or None if parsing fails

    Example:
        >>> data = parse_twod_doc("DC03FR0000012345123401011024750012275001␟signature")
        >>> data.header.document_type
        '01'
        >>> data.postal_code
        '75001'
    """
    # Parse header first
    header = parse_header(raw_data)
    if header is None:
        return None

    # Get header size to find where message starts
    header_size = HEADER_SIZES[header.version]

    # Find message zone (from end of header to US or end of data)
    message_start = header_size
    message_end = raw_data.find(US, message_start)

    if message_end == -1:
        # No US found — message goes to end (no signature)
        message_data = raw_data[message_start:]
        signature_data = None
    else:
        message_data = raw_data[message_start:message_end]
        # The signature follows US and ends at GS: an optional annex (ANTS
        # spec) may come after it, and is not part of the signature.
        signature_data = raw_data[message_end + 1:].split(GS, 1)[0]

    # Parse message fields
    fields = parse_message(message_data)

    # Convert signature to bytes if present (Base32 text in C40 barcodes).
    # latin-1, NOT the default utf-8: the scanner decoded the barcode bytes
    # with latin-1 (a lossless byte<->str mapping), so latin-1 is the only
    # encoding that reproduces the original bytes for any content >= 0x80.
    signature = signature_data.encode("latin-1") if signature_data else None

    return TwoDocData(
        header=header,
        fields=fields,
        signature=signature,
        raw_message=message_data,
    )


# =============================================================================
# DATAMATRIX SCANNING
# =============================================================================

@dataclass
class DataMatrixResult:
    """
    Result of scanning a single DataMatrix barcode.

    Attributes:
        data: Raw decoded string from the barcode
        page: Page number where the barcode was found (0-indexed)
        rect: Bounding box as (left, top, width, height) in pixels
    """
    data: str
    page: int
    rect: tuple[int, int, int, int] | None = None


def scan_datamatrix_from_image(
    image: "Image.Image", max_count: int | None = None,
) -> list[DataMatrixResult]:
    """
    Scan a PIL Image for DataMatrix barcodes.

    Args:
        image: PIL Image object (should be grayscale or RGB)
        max_count: stop after this many symbols (None = search the whole
            image until the timeout). On a tight crop holding ONE symbol,
            max_count=1 returns as soon as it is read instead of searching
            the rest of the crop. Not used on whole quadrants: a quadrant can
            hold a shipping-label DataMatrix next to the 2D-Doc, and stopping
            at the first symbol could miss the 2D-Doc.

    Returns:
        List of DataMatrixResult objects for each barcode found

    Note:
        Requires pylibdmtx and the libdmtx system library.
        Returns empty list if dependencies are not available.
    """
    if not PYLIBDMTX_AVAILABLE:
        logger.warning("pylibdmtx not available — cannot scan DataMatrix barcodes")
        return []

    if not PIL_AVAILABLE:
        logger.warning("PIL not available — cannot scan DataMatrix barcodes")
        return []

    results = []

    try:
        # pylibdmtx.decode returns a list of Decoded namedtuples
        # Each has: data, rect (left, top, width, height)
        decoded = decode_datamatrix(image, timeout=1500, max_count=max_count)

        for barcode in decoded:
            # Decode bytes to string (2D-DOC uses ASCII/Latin-1)
            try:
                data = barcode.data.decode('latin-1')
            except UnicodeDecodeError:
                data = barcode.data.decode('utf-8', errors='replace')

            results.append(DataMatrixResult(
                data=data,
                page=0,  # Will be set by caller
                rect=barcode.rect if hasattr(barcode, 'rect') else None,
            ))

    except Exception as e:
        logger.error(f"Error scanning DataMatrix: {e}")

    return results


def _datamatrix_candidate_boxes(
    pil_image: "Image.Image",
    min_size: int = 60,
    max_size: int = 300,
) -> list[tuple[int, int, int, int]]:
    """
    Fast visual pre-filter that says WHERE DataMatrix-like squares are.

    Same test as `_has_datamatrix_candidate` (size, squareness, ink density),
    but it returns every matching box instead of stopping at the first one.
    Knowing the position is what makes decoding cheap: libdmtx on a ~300 px
    crop answers in ~20 ms, while on a whole quadrant it runs into its 1.5 s
    timeout even when it does find the barcode (measured 2026-11-04).

    Args:
        pil_image: image to search (a whole page rendered at 100 DPI).
        min_size: minimum width/height of a candidate, in pixels.
        max_size: maximum width/height of a candidate, in pixels.

    Returns:
        A list of (x, y, width, height) boxes in `pil_image` pixels, largest
        first (a real 2D-Doc is usually the biggest dense square on the page).

    Example:
        >>> _datamatrix_candidate_boxes(page_at_100dpi)
        [(50, 50, 167, 167)]          # one barcode near the top-left corner
        >>> _datamatrix_candidate_boxes(text_only_page)
        []
    """
    gray = np.array(pil_image.convert("L"))

    # Threshold: pixels darker than 80 are considered "black"
    _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

    # Outer contours only: one contour per blob of ink
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < min_size or h < min_size or w > max_size or h > max_size:
            continue
        # DataMatrix is roughly square (aspect ratio 0.6 to 1.7)
        aspect = w / h if h > 0 else 0
        if not (0.6 < aspect < 1.7):
            continue
        # DataMatrix is ~30-60% filled with dark pixels
        roi = binary[y:y + h, x:x + w]
        density = np.sum(roi > 0) / (w * h)
        if 0.25 < density < 0.70:
            boxes.append((x, y, w, h))

    # Biggest area first: try the most barcode-like blob before small logos.
    boxes.sort(key=lambda box: box[2] * box[3], reverse=True)
    return boxes


def _drop_qr_code_boxes(
    pil_image: "Image.Image",
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """
    Remove the candidate boxes that are pieces of a QR code.

    Why: the pre-filter (size, squareness, ink density) cannot tell a QR code
    from a DataMatrix, and QR codes are common on invoices (payment links).
    libdmtx then searches each QR candidate until its 1.5 s timeout, crop and
    quadrant fallback alike: an invoice with a QR code paid ~3 s for nothing
    (measured 2026-11-05). The candidates are not tested one by one: a QR is
    not one blob of ink, so a candidate box only holds a piece of it, too
    little for the detector. Instead, OpenCV looks for QR codes on the whole
    page once (~40 ms at 100 DPI, only when there is at least one candidate),
    and every candidate whose centre falls inside a QR code is dropped.

    OpenCV's QRCodeDetector looks for the three square finder patterns in
    the corners of a QR code. A DataMatrix has none (its finder is an L-shaped
    solid border), so a real 2D-Doc is not removed: checked on the real 2023
    tax notice and on synthetic codes, never detected as a QR.

    Args:
        pil_image: the page the boxes were found on (pre-filter render).
        boxes: (x, y, width, height) candidates in `pil_image` pixels.

    Returns:
        The boxes that are not inside a QR code, in the same order.

    Example:
        >>> _drop_qr_code_boxes(page_with_qr_and_2d_doc, [qr_piece, datamatrix])
        [datamatrix]
    """
    if not boxes:
        return boxes
    try:
        gray = np.array(pil_image.convert("L"))
        found, quads = cv2.QRCodeDetector().detectMulti(gray)
    except Exception as exc:  # detector failure = keep every candidate
        logger.debug("QR pre-check failed: %s", exc)
        return boxes
    if not found or quads is None:
        return boxes

    # Each detected QR is a quadrilateral (4 corner points); its axis-aligned
    # bounding rectangle is enough to test "is this centre inside a QR".
    qr_rects = []
    for quad in quads:
        xs = [point[0] for point in quad]
        ys = [point[1] for point in quad]
        qr_rects.append((min(xs), min(ys), max(xs), max(ys)))

    kept = []
    for (x, y, w, h) in boxes:
        cx = x + w / 2
        cy = y + h / 2
        inside_qr = any(x0 <= cx <= x1 and y0 <= cy <= y1 for (x0, y0, x1, y1) in qr_rects)
        if not inside_qr:
            kept.append((x, y, w, h))
    return kept


def _has_datamatrix_candidate(pil_image: "Image.Image", min_size: int = 60, max_size: int = 300) -> bool:
    """
    Fast visual pre-filter: check if an image region might contain a DataMatrix barcode.

    DataMatrix barcodes are dense squares of black/white modules. We detect them
    by looking for dark rectangular regions with the right size, aspect ratio,
    and pixel density. This runs in ~5-10ms and avoids the expensive pylibdmtx
    decode (~1.5s timeout) when there's clearly no barcode.

    The min_size of 60px (at 100 DPI pre-filter resolution) filters out small
    logos that would otherwise trigger false positives. Real 2D-DOC barcodes
    are typically 80-120px at this resolution.

    Args:
        pil_image: PIL Image to check (typically a quadrant of a page)
        min_size: Minimum width/height in pixels for a candidate region
        max_size: Maximum width/height in pixels

    Returns:
        True if a DataMatrix candidate was found, False otherwise
    """
    # Same test, yes/no answer. Kept for callers that only need to know
    # whether to bother; the box list is what the scanner itself uses.
    return bool(_datamatrix_candidate_boxes(pil_image, min_size, max_size))


# --- Scan tuning --------------------------------------------------------------
# At most this many candidate squares are decoded per page. Each costs ~20 ms;
# the cap bounds the worst case on a page full of square logos or photos.
MAX_DECODE_CANDIDATES = 6
# Margin added around a candidate box before decoding, in pre-filter (100 DPI)
# pixels. libdmtx needs the white "quiet zone" around the symbol, and the
# contour box can clip the outermost row of modules.
_CROP_MARGIN_PX = 20

# --- Scan cache -------------------------------------------------------------
# The same PDF is scanned more than once per upload: by analyze_twod_doc during
# the analysis, then again by the pages (pipeline.py) to display the decoded
# fields. Keyed by the file's SHA-256 — the CONTENT, not the path, so a new
# upload that reuses a temp-file name can never get another file's result.
# Small LRU (least recently used entries evicted first); the lock makes it safe
# under the web app, which runs each analysis in a threadpool thread.
_SCAN_CACHE: "OrderedDict[tuple[str, int], list[TwoDocData]]" = OrderedDict()
_SCAN_CACHE_SIZE = 16
_SCAN_CACHE_LOCK = threading.Lock()


def _file_sha256(path: str) -> str | None:
    """SHA-256 of a file's bytes, or None if it cannot be read.

    Example:
        >>> _file_sha256("facture.pdf")
        '9f86d081884c7d65...'
    """
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            # 1 MiB chunks: never loads a large upload into memory at once.
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _decode_2d_docs(
    image: "Image.Image", where: str, max_count: int | None = None,
) -> list[TwoDocData]:
    """Decode DataMatrix codes in `image` and keep only valid 2D-Docs.

    A DataMatrix is not necessarily a 2D-Doc (shipping labels use them too),
    so anything that does not start with the "DC" header or fails to parse
    is dropped silently.

    Args:
        image: the region to decode (ideally a tight crop around one symbol).
        where: human-readable location, for the log line only.
        max_count: passed to scan_datamatrix_from_image (1 on a tight crop).

    Returns:
        The parsed 2D-Docs found in the region (usually zero or one).
    """
    found = []
    for barcode in scan_datamatrix_from_image(image, max_count=max_count):
        if not barcode.data.startswith(HEADER_MARKER):
            continue
        parsed = parse_twod_doc(barcode.data)
        if parsed:
            found.append(parsed)
            logger.info(
                f"Found 2D-DOC ({where}): "
                f"type={parsed.header.document_type}"
            )
    return found


def _decode_crop(crop: "Image.Image", where: str) -> list[TwoDocData]:
    """Decode a tight crop as it is, then once more in pure black and white.

    On a scanned ID card the barcode sits on printed security patterns and
    JPEG noise; libdmtx misses it until an Otsu threshold (which picks the
    black/white cut from the crop's own histogram) removes the grey. The
    retry costs one more ~0.1 s decode, only when the first one failed.

    Example:
        >>> _decode_crop(clean_crop, "candidate 1")      # first try decodes
        [TwoDocData(...)]
        >>> _decode_crop(scanned_card_crop, "candidate 1")  # second try decodes
        [TwoDocData(...)]
    """
    found = _decode_2d_docs(crop, where, max_count=1)
    if found:
        return found
    gray = np.array(crop.convert("L"))
    _, black_white = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Doubled with sharp edges: on 27 crops of the real ID card, Otsu alone
    # decoded 12, Otsu then x2 decoded 25 (2026-12-14).
    bigger = cv2.resize(black_white, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    return _decode_2d_docs(Image.fromarray(bigger), f"{where}, thresholded", max_count=1)


def scan_pdf_for_2d_doc(pdf_path: str, dpi: int = 200, identity: bool = False) -> list[TwoDocData]:
    """
    Scan a PDF file for 2D-DOC barcodes and parse them.

    Cached by file content: a second call on the same bytes returns at once
    (see _SCAN_CACHE). The scan itself is `_scan_pdf_for_2d_doc_uncached`.

    Args:
        pdf_path: Path to the PDF file
        dpi: Resolution for the decode phase (higher = better detection but slower).
             Default 200 is usually sufficient.
        identity: The uploader said it is an identity document: also read
             the back of a card-sized scan (page 2), at the scan's own
             resolution, with a black-and-white retry. Slower on scans, so
             only when asked; off, the scan is page 1 as it always was.

    Returns:
        List of TwoDocData objects for each valid 2D-DOC found.
        Empty list if no 2D-DOCs found or if dependencies are missing.

    Example:
        >>> docs = scan_pdf_for_2d_doc("facture.pdf")
        >>> if docs:
        ...     print(f"Found {len(docs)} 2D-DOC(s)")
        ...     print(f"Name: {docs[0].beneficiary_name}")
    """
    if not FITZ_AVAILABLE:
        logger.error("PyMuPDF (fitz) not available — cannot scan PDF")
        return []

    if not PYLIBDMTX_AVAILABLE:
        logger.warning("pylibdmtx not available — cannot scan DataMatrix barcodes")
        return []

    if not PIL_AVAILABLE:
        logger.warning("PIL not available — cannot scan DataMatrix barcodes")
        return []

    digest = _file_sha256(pdf_path)
    key = (digest, dpi, identity) if digest else None

    if key is not None:
        with _SCAN_CACHE_LOCK:
            if key in _SCAN_CACHE:
                _SCAN_CACHE.move_to_end(key)  # mark as recently used
                # A new list each time, so a caller appending to its result
                # cannot change what the next caller gets.
                return list(_SCAN_CACHE[key])

    results = _scan_pdf_for_2d_doc_uncached(pdf_path, dpi, identity)

    if key is not None:
        with _SCAN_CACHE_LOCK:
            _SCAN_CACHE[key] = results
            _SCAN_CACHE.move_to_end(key)
            while len(_SCAN_CACHE) > _SCAN_CACHE_SIZE:
                _SCAN_CACHE.popitem(last=False)  # evict the oldest entry
    return list(results)


# A scanned ID card is front then back, and the 2D-Doc is on the back.
MAX_2D_DOC_PAGES = 2

# The pre-filter's pixel sizes are tuned for an A4-wide page at 100 DPI. A
# card-sized page (a scanned ID at real size, ~254 pt) is scaled up to that
# width first, or its ~32 pt barcode is a 45 px blob the filter drops.
_A4_WIDTH_PT = 595


def _scan_pdf_for_2d_doc_uncached(pdf_path: str, dpi: int, identity: bool = False) -> list[TwoDocData]:
    """
    Scan page 1; with `identity`, also page 2 and the scanned-card settings.

    Args:
        pdf_path: Path to the PDF file.
        dpi: Resolution for the decode phase, for an A4-wide page.
        identity: See scan_pdf_for_2d_doc.

    Returns:
        The parsed 2D-Docs found (empty list if none).
    """
    try:
        doc = fitz.open(pdf_path)
        try:
            if not identity:
                return _scan_page_for_2d_doc(doc[0], 100, dpi, fallback=True, retry=False)
            for index in range(min(len(doc), MAX_2D_DOC_PAGES)):
                page = doc[index]
                scale = max(1.0, _A4_WIDTH_PT / max(page.rect.width, page.rect.height))
                # The old whole-quadrant fallback (~1.5 s) stays where the old
                # scanner ran it: page 1 at its own size, never a small page.
                results = _scan_page_for_2d_doc(page, round(100 * scale), _decode_dpi(page, dpi, scale),
                                                fallback=index == 0 and scale == 1.0, retry=True)
                if results:
                    for code in results:
                        code.page = index
                    return results
        finally:
            # Always release the document handle, even on exceptions/early returns
            doc.close()
    except Exception as e:
        logger.error(f"Error scanning PDF for 2D-DOC: {e}")
    return []


def _scan_image(page) -> dict | None:
    """The raster image covering most of `page` (a scan), or None."""
    area = page.rect.width * page.rect.height
    for info in page.get_image_info():
        box = fitz.Rect(info["bbox"])
        if box.width > 0 and box.width * box.height >= 0.8 * area:
            return info
    return None


def _decode_dpi(page, dpi: int, scale: float) -> int:
    """Resolution of the decode render.

    A scanned page is decoded at the scan's own resolution: resampling a
    ~3-pixel module makes libdmtx's result depend on the exact DPI (the real
    ID card decoded at 300 and 469 DPI, failed at 280 and 450). Anything
    else: `dpi`, times the small-page scale.

    Example:
        >>> _decode_dpi(card_scanned_at_300dpi, 200, 2.34)
        300
        >>> _decode_dpi(vector_a4_invoice, 200, 1.0)
        200
    """
    scan = _scan_image(page)
    if scan is None:
        return round(dpi * scale)
    native = round(scan["width"] / (fitz.Rect(scan["bbox"]).width / 72))
    return max(dpi, min(native, 600))


def _scan_page_for_2d_doc(page, prefilter_dpi: int, dpi: int, fallback: bool,
                          retry: bool) -> list[TwoDocData]:
    """
    Scan one page. Three steps, cheapest first:

    1. Pre-filter (~15 ms): render the WHOLE page at `prefilter_dpi` and let
       OpenCV list the squares that look like a DataMatrix (size, shape, ink
       density). No candidate -> stop here; that is the case for most pages.
    2. Tight decode (~20 ms per candidate): render at `dpi`, crop a small
       window around each candidate and hand only that to libdmtx.
    3. Fallback (~1.5 s per quadrant, rare, only when `fallback`): if no crop
       decoded, decode the top quadrants that hold a candidate, exactly as the
       scanner did before 2026-11-04. It guarantees nothing found by the old
       scanner is lost, e.g. if a contour box ever clips a symbol too much.

    Before 2026-11-04 the scanner only looked at the two TOP quadrants and
    always decoded a whole quadrant: ~1.5 s whenever a candidate existed, and
    a 2D-Doc in the bottom half of the page was never found.

    Args:
        page: A PyMuPDF page.
        prefilter_dpi: Resolution of the pre-filter render.
        dpi: Resolution of the decode render.
        fallback: Whether step 3 may run.
        retry: Whether a scanned page's biggest candidate gets the
            black-and-white retry (see _decode_crop).

    Returns:
        The parsed 2D-Docs found on the page (empty list if none).
    """
    results: list[TwoDocData] = []

    # ---- Step 1: pre-filter the whole page at low DPI ----
    # safe_zoom caps the pixel count so a spec-maximum page cannot
    # exhaust memory.
    pf_zoom = safe_zoom(page, dpi=prefilter_dpi)
    pf_pixmap = page.get_pixmap(matrix=fitz.Matrix(pf_zoom, pf_zoom))
    pf_img = Image.frombytes("RGB", [pf_pixmap.width, pf_pixmap.height], pf_pixmap.samples)
    pf_w, pf_h = pf_img.size

    boxes = _datamatrix_candidate_boxes(pf_img)
    # A QR code passes the pre-filter too; drop its pieces before
    # paying libdmtx's timeout on them (see _drop_qr_code_boxes).
    boxes = _drop_qr_code_boxes(pf_img, boxes)[:MAX_DECODE_CANDIDATES]
    if not boxes:
        logger.debug("No DataMatrix candidates on page %d — skipping decode", page.number + 1)
        return []
    logger.debug("DataMatrix candidates on page %d: %s", page.number + 1, boxes)

    # ---- Step 2: decode a tight crop around each candidate ----
    scanned = retry and _scan_image(page) is not None
    zoom = safe_zoom(page, dpi=dpi)
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    full_img = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
    img_w, img_h = full_img.size

    # Pre-filter pixels -> decode pixels. Computed from the real image
    # sizes, not from `dpi / prefilter_dpi`, because safe_zoom may have
    # clamped either render differently on a huge page.
    sx = img_w / pf_w
    sy = img_h / pf_h

    for index, (x, y, w, h) in enumerate(boxes):
        m = _CROP_MARGIN_PX
        # Clamp to the image so a candidate near an edge stays valid.
        left = max(0, int((x - m) * sx))
        top = max(0, int((y - m) * sy))
        right = min(img_w, int((x + w + m) * sx))
        bottom = min(img_h, int((y + h + m) * sy))
        crop = full_img.crop((left, top, right, bottom))
        where = f"candidate {index + 1}"
        # The thresholded retry only on a scan, and only on the biggest
        # candidate (the likely barcode): a vector barcode decodes as it is,
        # and on every logo the retry would cost one more failed decode.
        results.extend(_decode_crop(crop, where) if index == 0 and scanned
                       else _decode_2d_docs(crop, where, max_count=1))
        if results:
            return results  # one 2D-Doc per page is the norm: stop early

    if not fallback:
        return results

    # ---- Step 3: fallback to the old whole-quadrant decode ----
    # Only for top quadrants that actually contain a candidate (a box
    # overlapping the quadrant), which is what the old scanner decoded.
    quadrants = {
        "top-left": ((0, 0, pf_w // 2, pf_h // 2),
                     (0, 0, img_w // 2, img_h // 2)),
        "top-right": ((pf_w // 2, 0, pf_w, pf_h // 2),
                      (img_w // 2, 0, img_w, img_h // 2)),
    }
    for quad_name, (pf_box, full_box) in quadrants.items():
        qx0, qy0, qx1, qy1 = pf_box
        overlaps = any(
            x < qx1 and x + w > qx0 and y < qy1 and y + h > qy0
            for (x, y, w, h) in boxes
        )
        if not overlaps:
            continue
        results.extend(_decode_2d_docs(full_img.crop(full_box), quad_name))
        if results:
            break
    return results


def scan_image_for_2d_doc(image_path: str) -> list[TwoDocData]:
    """
    Scan an image file for 2D-DOC barcodes.

    Useful for scanned documents or screenshots.

    Args:
        image_path: Path to an image file (PNG, JPEG, etc.)

    Returns:
        List of TwoDocData objects for each valid 2D-DOC found.
    """
    if not PIL_AVAILABLE:
        logger.warning("PIL not available — cannot scan image")
        return []

    if not PYLIBDMTX_AVAILABLE:
        logger.warning("pylibdmtx not available — cannot scan DataMatrix barcodes")
        return []

    results = []

    try:
        img = Image.open(image_path)

        # Convert to RGB if necessary (some formats may be RGBA, L, etc.)
        if img.mode not in ('RGB', 'L'):
            img = img.convert('RGB')

        barcodes = scan_datamatrix_from_image(img)

        for barcode in barcodes:
            if not barcode.data.startswith(HEADER_MARKER):
                continue

            parsed = parse_twod_doc(barcode.data)
            if parsed:
                results.append(parsed)

    except Exception as e:
        logger.error(f"Error scanning image for 2D-DOC: {e}")

    return results


# =============================================================================
# LEGACY COMPARISON LOGIC (kept for compatibility)
# =============================================================================

@dataclass
class ComparisonMatch:
    """
    Result of comparing a 2D-DOC field against visible PDF text.

    Attributes:
        di: Data Identifier code
        field_name: Human-readable field name
        twod_doc_value: Value from the 2D-DOC (signed, trusted)
        pdf_value: Value found in the visible PDF text
        match: True if values match, False if mismatch (potential fraud)
        confidence: How confident we are in the comparison (0.0-1.0)
        notes: Additional context (e.g., "partial match", "normalized")
    """
    di: str
    field_name: str
    twod_doc_value: str
    pdf_value: str | None
    match: bool
    confidence: float = 1.0
    notes: str = ""


@dataclass
class TwoDocVerificationResult:
    """
    Complete verification result comparing 2D-DOC against PDF content.

    Attributes:
        twod_doc: The parsed 2D-DOC data
        comparisons: List of field comparisons
        overall_match: True if all fields match, False if any mismatch
        fraud_indicators: List of specific fraud indicators found
    """
    twod_doc: TwoDocData
    comparisons: list[ComparisonMatch]
    overall_match: bool
    fraud_indicators: list[str]

    @property
    def match_count(self) -> int:
        """Number of fields that matched."""
        return sum(1 for c in self.comparisons if c.match)

    @property
    def mismatch_count(self) -> int:
        """Number of fields that didn't match (potential fraud)."""
        return sum(1 for c in self.comparisons if not c.match)


def estimate_income_from_tax(tax_amount: float, parts: float = 1.0) -> tuple[float, float]:
    """
    Estimate a plausible income range given a tax amount.

    Uses the French progressive tax brackets (2024 rates for 2023 income).
    Returns a (min, max) range of plausible "revenu fiscal de référence".

    This is an approximation — the real calculation is more complex
    (décote, réductions, crédits d'impôt, etc.), but it gives us a
    sanity check to detect obvious fraud.

    Args:
        tax_amount: The signed tax amount from 2D-DOC (field 4V)
        parts: Number of household shares (field 43), default 1.0

    Returns:
        Tuple of (minimum_income, maximum_income) that could produce this tax

    Example:
        >>> estimate_income_from_tax(6215, parts=1)
        (32624, 54373)  # Rounded
    """
    # French 2024 tax brackets (revenus 2024) — per part
    # These are the marginal rates applied to income slices
    BRACKETS = [
        (11497, 0.00),   # 0% up to 11,497€
        (29315, 0.11),   # 11% from 11,498€ to 29,315€
        (83823, 0.30),   # 30% from 29,316€ to 83,823€
        (180294, 0.41),  # 41% from 83,824€ to 180,294€
        (float('inf'), 0.45),  # 45% above 180,294€
    ]

    # Tax per part
    tax_per_part = tax_amount / parts

    # If tax is 0 or negative, income could be anything up to first bracket
    if tax_per_part <= 0:
        return (0, BRACKETS[0][0] * parts)

    # Calculate cumulative tax at each bracket boundary
    cumulative_tax = 0
    prev_limit = 0

    for limit, rate in BRACKETS:
        if rate == 0:
            prev_limit = limit
            continue

        # Tax for this bracket (if fully used)
        bracket_tax = (limit - prev_limit) * rate

        if cumulative_tax + bracket_tax >= tax_per_part:
            # Tax falls within this bracket
            # Solve: cumulative + (income - prev_limit) * rate = tax_per_part
            income_in_bracket = (tax_per_part - cumulative_tax) / rate
            estimated_income = (prev_limit + income_in_bracket) * parts

            # Return a range (±20% to account for deductions, décote, etc.)
            margin = 0.25
            return (estimated_income * (1 - margin), estimated_income * (1 + margin))

        cumulative_tax += bracket_tax
        prev_limit = limit

    # Very high income (top bracket)
    return (177106 * parts, float('inf'))


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison.

    This handles common variations that shouldn't be considered fraud:
    - Case differences (DUPONT vs Dupont)
    - Extra whitespace
    - Accents (for simpler comparison)

    Args:
        text: Raw text string

    Returns:
        Normalized string for comparison
    """
    import unicodedata

    # Convert to uppercase
    result = text.upper()

    # Normalize unicode (decompose accents)
    result = unicodedata.normalize('NFD', result)

    # Remove combining characters (accents)
    result = ''.join(c for c in result if unicodedata.category(c) != 'Mn')

    # Collapse whitespace
    result = ' '.join(result.split())

    return result


def normalize_amount(amount_str: str) -> float | None:
    """
    Parse an amount string into a float.

    Handles various formats:
    - "1234" -> 1234.0
    - "1 234,56" -> 1234.56
    - "1234.56€" -> 1234.56
    - "-2 864,00" -> -2864.0

    Args:
        amount_str: String containing an amount

    Returns:
        Float value, or None if parsing fails
    """
    import re

    # Remove currency symbols and spaces
    cleaned = re.sub(r'[€$£\s]', '', amount_str)

    # Handle French format: 1 234,56 -> 1234.56
    # First remove spaces used as thousand separators
    cleaned = cleaned.replace(' ', '')

    # Then handle comma as decimal separator
    # If there's both . and ,, the last one is the decimal separator
    if ',' in cleaned and '.' in cleaned:
        # Determine which is decimal (the one closer to the end)
        comma_pos = cleaned.rfind(',')
        dot_pos = cleaned.rfind('.')
        if comma_pos > dot_pos:
            # Comma is decimal: 1.234,56
            cleaned = cleaned.replace('.', '').replace(',', '.')
        else:
            # Dot is decimal: 1,234.56
            cleaned = cleaned.replace(',', '')
    elif ',' in cleaned:
        # Only comma: assume it's decimal separator
        cleaned = cleaned.replace(',', '.')

    try:
        return float(cleaned)
    except ValueError:
        return None


def find_text_in_pdf(pdf_text: str, search_value: str, normalize: bool = True) -> str | None:
    """
    Search for a value in PDF text.

    Args:
        pdf_text: Full text extracted from PDF
        search_value: Value to search for
        normalize: Whether to normalize both texts before comparison

    Returns:
        The matching text found, or None if not found
    """
    if normalize:
        pdf_normalized = normalize_text(pdf_text)
        search_normalized = normalize_text(search_value)
        if search_normalized in pdf_normalized:
            return search_value  # Return original value
    else:
        if search_value in pdf_text:
            return search_value

    return None


# The title that opens a signed name ("MME/", "M OU MME/"). The page may print
# another form of it, or none.
_TITLE = "(?:MONSIEUR|MADAME|MADEMOISELLE|MME|MLLE|MR|M)"
_SIGNED_TITLE_RE = re.compile(rf"^{_TITLE}(?: (?:ET|OU) {_TITLE})?/")

# What a form prints next to the parts of a name: "Nom : X", "Prénom : Y".
_NAME_LABELS = frozenset({"NOM", "PRENOM", "PRENOMS"})


def find_name_in_pdf(pdf_text: str, name: str, cut: bool = False) -> str | None:
    """
    Search for a signed person's name on the page.

    The 2D-Doc specification writes title/surname/first name. The page prints
    the same words side by side, in the order it likes, on one line or on whole
    lines of their own. Words cut out of two lines are those of two people
    ("Paul EXEMPLE", then "Claire MARTIN").

    Args:
        pdf_text: Full text extracted from the PDF.
        name: Name as the barcode carries it.
        cut: The issuer had to cut the name short (see `_cut_fields`): its last
            word may go on on the page ("MARI" signed, "Marie" printed).

    Returns:
        The signed name when the page prints it, else None.

    Example:
        >>> find_name_in_pdf("Mme Claire Exemple", "MME/EXEMPLE/CLAIRE")
        'MME/EXEMPLE/CLAIRE'
        >>> find_name_in_pdf("Mme Claire Martin", "MME/EXEMPLE/CLAIRE") is None
        True
        >>> find_name_in_pdf("Mme Claire Exemple", "MME/EXEMPLE/CLAI", cut=True)
        'MME/EXEMPLE/CLAI'
    """
    signed = normalize_text(name)
    # Whole words only: "MARIE" is not in "MARIELLE", unless the issuer cut the name there.
    end = "" if cut else r"(?!\w)"
    if signed and re.search(rf"(?<!\w){re.escape(signed)}{end}", normalize_text(pdf_text)):
        return name

    words = re.findall(r"\w+", _SIGNED_TITLE_RE.sub("", signed))
    if len(words) < 2:
        # A lone surname says too little: its title must stand next to it.
        words = re.findall(r"\w+", signed)
    if not words:
        return None
    wanted = sorted(words)

    page: list[tuple[str, int]] = []  # (word, line it is printed on)
    for number, line in enumerate(pdf_text.splitlines()):
        for chunk in normalize_text(line).split():
            # An e-mail address often keeps the name a forger changed above it.
            if "@" not in chunk:
                page += [(word, number) for word in re.findall(r"\w+", chunk)
                         if word not in _NAME_LABELS]
    if cut:
        # Read "MARIE" as the signed "MARI", but not a word the name also holds in full.
        page = [(words[-1] if word.startswith(words[-1]) and word not in words else word, number)
                for word, number in page]

    for start in range(len(page) - len(words) + 1):
        end = start + len(words)
        if sorted(word for word, _ in page[start:end]) != wanted:
            continue
        first_line, last_line = page[start][1], page[end - 1][1]
        starts_a_line = start == 0 or page[start - 1][1] != first_line
        ends_a_line = end == len(page) or page[end][1] != last_line
        if first_line == last_line or (starts_a_line and ends_a_line):
            return name
    # The barcode holds no apostrophe: "D'EXEMPLE" is signed "D EXEMPLE" or "DEXEMPLE".
    joined = re.sub("['’]", "", pdf_text)
    if joined != pdf_text:
        return find_name_in_pdf(joined, name, cut)
    return None


def _cut_fields(twod_doc: TwoDocData) -> set[str]:
    """
    The fields the issuer had to cut short: marked so, or of the longest length allowed.

    Example:
        >>> _cut_fields(TwoDocData(header=None, fields=[TwoDocField("46", "EXEMPLE MARI", truncated=True)]))
        {'46'}
    """
    return {f.di for f in twod_doc.fields
            if f.truncated or len(f.value) >= FIELDS.get(f.di, {}).get("max", 1000)}


# The persons a 2D-Doc names besides the beneficiary: recipient, co-beneficiary,
# co-recipient, account holder, taxpayers 1 and 2. Next to each, the person whose
# name alone may stand for the couple on the page ("M OU MME EXEMPLE JEAN").
_PERSON_DIS = {"14": "14", "1I": "10", "1M": "14", "30": "30", "46": "46", "48": "46"}

_COUPLE_RE = re.compile(rf"\b{_TITLE}\.? (?:ET|OU) {_TITLE}\b")
_TITLE_OR_LINK_RE = re.compile(rf"\b(?:{_TITLE}|ET|OU)\b")


def _find_persons_in_pdf(pdf_text: str, name: str) -> str | None:
    """
    Search for a signed name that may hold two persons, titles left aside.

    The specification lets DI 30 write title, surname and first name in any
    order, for one holder or two. The page prints them together, or each one
    on their own.

    Example:
        >>> _find_persons_in_pdf("M. Paul et Mme Zoé Exemple", "M EXEMPLE PAUL ET MME EXEMPLE ZOE")
        'M EXEMPLE PAUL ET MME EXEMPLE ZOE'
        >>> _find_persons_in_pdf("M. Paul Exemple", "M EXEMPLE PAUL ET MME MARTIN ZOE") is None
        True
    """
    persons = [re.findall(r"\w+", _TITLE_OR_LINK_RE.sub("", part))
               for part in re.split(r"\b(?:ET|OU)\b", normalize_text(name))]
    persons = [" ".join(words) for words in persons if words]
    everyone = " ".join(dict.fromkeys(" ".join(persons).split()))  # a shared surname counts once
    if len(everyone.split()) < 2:
        return find_name_in_pdf(pdf_text, name)  # a lone surname needs its title next to it
    # "|" keeps the end of a line from being read with the next one: "Paul EXEMPLE", "Henry MARTIN".
    page = " |\n".join(map(normalize_text, pdf_text.splitlines()))
    if all(find_name_in_pdf(page, person) for person in persons):
        return name
    if len(persons) > 1 and find_name_in_pdf(_TITLE_OR_LINK_RE.sub("", page), everyone):
        return name  # "M. et Mme Paul et Zoé Exemple"
    return None


def _couple_line_names(pdf_text: str, name: str, alone: bool = False) -> bool:
    """
    Whether a line of the page names a couple after this person.

    With `alone`, no one else: a link left once the couple's titles are taken out
    joins two names ("M. et Mme Paul et Julie Exemple").

    Example:
        >>> _couple_line_names("M OU MME EXEMPLE JEAN", "EXEMPLE JEAN", alone=True)
        True
        >>> _couple_line_names("M ET MME JEAN ET JULIE EXEMPLE", "EXEMPLE JEAN", alone=True)
        False
    """
    words = set(re.findall(r"\w+", _TITLE_OR_LINK_RE.sub("", normalize_text(name))))
    # As in find_name_in_pdf, "N'DIAYE" on the page may be signed "NDIAYE".
    return bool(words) and any(
        _COUPLE_RE.search(line)
        and words <= set(re.findall(r"\w+", line + " " + re.sub("['’]", "", line)))
        and not (alone and re.search(r"\b(?:ET|OU)\b|&", _COUPLE_RE.sub("", line)))
        for line in map(normalize_text, pdf_text.splitlines()))


def _person_comparisons(twod_doc: TwoDocData, pdf_text: str) -> list[ComparisonMatch]:
    """
    Compare the persons of `_PERSON_DIS` against the visible text.

    Nothing is said of a name the issuer had to cut, of a page without text (a
    scan), nor of the second of a couple when the page prints one name for both.

    Example:
        >>> td = TwoDocData(header=None, fields=[TwoDocField("30", "M/EXEMPLE/HENRY")])
        >>> [(c.di, c.match) for c in _person_comparisons(td, "Titulaire : M. Paul Martin")]
        [('30', False)]
    """
    if not pdf_text.strip():
        return []
    cut = _cut_fields(twod_doc)
    comparisons = []
    for di, couple_di in _PERSON_DIS.items():
        name = twod_doc.person_name(di)
        if not name or cut & {di, *SPLIT_NAME_DIS.get(di, ())}:
            continue
        # The barcode holds no apostrophe: "D'EXEMPLE" is signed "D EXEMPLE" or "DEXEMPLE".
        found = (_find_persons_in_pdf(pdf_text, name)
                 or _find_persons_in_pdf(re.sub("['’]", "", pdf_text), name))
        second = di != couple_di
        first = twod_doc.person_name(couple_di) or ""
        if found is None and _couple_line_names(pdf_text, first, alone=second):
            if second:
                continue
            found = name
        # "M. et Mme Exemple Paul et Claire": both of them on the couple's line.
        elif found is None and second and _couple_line_names(pdf_text, f"{first} {name}"):
            found = name
        comparisons.append(ComparisonMatch(
            di=di, field_name=FIELDS[di]["fr"], twod_doc_value=name, pdf_value=found,
            match=found is not None, confidence=0.9))
    return comparisons


# One amount as it is printed, never two amounts glued together.
#
#   -?[ ]*            optional minus, possibly followed by spaces ("-     11947")
#   \d{1,3}(?:[ ]\d{3})+   digits grouped by thousands with ONE space ("52 418")
#   | \d+                  or a plain run of digits ("52418")
#   (?:[.,]\d+)?      optional decimals ("2 864,00")
#
# "Space" here is a horizontal space only: regular, non-breaking (U+00A0) or
# narrow non-breaking (U+202F). The previous pattern used \s, which also
# matches a NEWLINE: on a tax notice the calculation column
#     "-      2864\n       2864\n      52418\n      12860"
# was read as ONE number, 286428645241812860, so the revenu fiscal de
# référence of a genuine notice was "not found" (three false
# TWOD_DOC_FIELD_MISMATCH flags on a real Avis d'impôt 2023).
_H_SPACE = "[ \u00a0\u202f]"  # space, no-break space, narrow no-break space
_AMOUNT_RE = re.compile(
    rf"-?{_H_SPACE}*(?:\d{{1,3}}(?:{_H_SPACE}\d{{3}})+|\d+)(?:[.,]\d+)?"
)


def find_amount_in_pdf(pdf_text: str, amount: float, tolerance: float = 0.01) -> str | None:
    """
    Search for an amount in PDF text.

    This function looks for numbers that match the target amount,
    handling various formats:
    - 1234, 1 234, 1234.00, 1 234,00€
    - -1234, - 1234, -      1234 (negative with spaces)
    - 52 418 (thousands separator with space or non-breaking space)

    Args:
        pdf_text: Full text extracted from PDF
        amount: Target amount as float
        tolerance: Allowed difference (default 0.01 for rounding errors)

    Returns:
        The matching text found, or None if not found
    """
    for match in _AMOUNT_RE.finditer(pdf_text):
        found_str = match.group().strip()
        found_amount = normalize_amount(found_str)
        if found_amount is None:
            continue
        # Compare MAGNITUDES. On a tax notice the sign is carried by the
        # layout, not by the number: the withholding is printed
        # "-     11947" (the minus is the subtraction in the calculation
        # column), and a negative balance of -2864 appears as
        # "Somme qui vous est remboursée : 2 864,00 €". Every digit must
        # still match.
        if abs(abs(found_amount) - abs(amount)) <= tolerance:
            return found_str

    return None


# Who a personal record is about (DI 6G/60/69/6A, e.g. on a driving-licence
# record, type AB). They bind the barcode to the page's holder but say nothing
# about the record itself (points, offences): see _signature_flags.
HOLDER_IDENTITY_DIS: dict[str, str] = {
    "6G": "Nom",
    "60": "Prénoms",
    "69": "Date de naissance",
    "6A": "Lieu de naissance",
}


def _holder_identity_comparisons(twod_doc: TwoDocData, pdf_text: str) -> list[ComparisonMatch]:
    """
    Compare the holder's identity fields of a 2D-Doc against the visible text.

    When the page shows none of them, nothing is compared: a scan without a
    text layer, or an extract of pages that do not carry the identity, cannot
    show them, and their absence says nothing about an edit. One field found
    is enough to know the page shows the holder; then each missing one counts.

    Example:
        >>> td = TwoDocData(header=None, fields=[TwoDocField("6G", "DUPONT"),
        ...                                      TwoDocField("69", "01021990")])
        >>> [(c.di, c.match) for c in _holder_identity_comparisons(td, "Dupont né le 01/02/1990")]
        [('6G', True), ('69', True)]
        >>> [(c.di, c.match) for c in _holder_identity_comparisons(td, "Martin né le 01/02/1990")]
        [('6G', False), ('69', True)]
        >>> _holder_identity_comparisons(td, "Page 1/5")
        []
    """
    wanted = []
    for di, label in HOLDER_IDENTITY_DIS.items():
        value = twod_doc.get_field(di)
        if not value:
            continue
        haystack = pdf_text
        if di == "69" and len(value) == 8 and value.isdigit():
            value = f"{value[:2]}/{value[2:4]}/{value[4:]}"  # DDMMYYYY, as printed
        elif di in ("60", "6A"):
            # "/" (several first names) and "-" (Saint-Denis vs Saint Denis)
            # are separators, not content: read them as spaces on both sides.
            separators = str.maketrans({"/": " ", "-": " "})
            value = value.translate(separators)
            haystack = pdf_text.translate(separators)
        if di in ("6G", "60"):
            found = find_name_in_pdf(haystack, value, cut=di in _cut_fields(twod_doc))
        else:
            found = find_text_in_pdf(haystack, value)
        wanted.append((di, label, value, found))
    if all(found is None for *_, found in wanted):
        return []
    return [
        ComparisonMatch(di=di, field_name=label, twod_doc_value=value, pdf_value=found,
                        match=found is not None, confidence=0.9)
        for di, label, value, found in wanted
    ]


def verify_2d_doc_against_pdf(
    twod_doc: TwoDocData,
    pdf_text: str,
) -> TwoDocVerificationResult:
    """
    Compare 2D-DOC data against visible PDF text to detect tampering.

    This is the main fraud detection function. It compares each field
    in the 2D-DOC against the visible text in the PDF. If there's a
    mismatch, it could indicate fraud (someone edited the visible text
    but couldn't modify the signed 2D-DOC data).

    Args:
        twod_doc: Parsed 2D-DOC data
        pdf_text: Full text extracted from the PDF

    Returns:
        TwoDocVerificationResult with all comparisons and fraud indicators

    Example:
        >>> result = verify_2d_doc_against_pdf(twod_doc, pdf_text)
        >>> if not result.overall_match:
        ...     print("WARNING: Potential fraud detected!")
        ...     for indicator in result.fraud_indicators:
        ...         print(f"  - {indicator}")
    """
    comparisons = []
    fraud_indicators = []

    # =========================================================================
    # Compare text fields (names, addresses)
    # =========================================================================

    # Name field (DI 10 or 12+13)
    name = twod_doc.beneficiary_name
    if name:
        # The name ends with field 10, or with the surname (13) written after the first name (12).
        found = find_name_in_pdf(pdf_text, name, cut=bool(_cut_fields(twod_doc) & {"10", "13"}))
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="10",
            field_name="Nom du bénéficiaire",
            twod_doc_value=name,
            pdf_value=found,
            match=match,
            confidence=0.9 if match else 0.8,  # Names can have variations
        ))
        if not match:
            fraud_indicators.append(
                f"Nom non trouvé dans le PDF: 2D-DOC contient '{name}'"
            )

    # Postal code (DI 24) - exact match required
    postal = twod_doc.postal_code
    if postal:
        found = find_text_in_pdf(pdf_text, postal, normalize=False)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="24",
            field_name="Code postal",
            twod_doc_value=postal,
            pdf_value=found,
            match=match,
            confidence=1.0,  # Postal codes should match exactly
        ))
        if not match:
            fraud_indicators.append(
                f"Code postal non trouvé: 2D-DOC contient '{postal}'"
            )

    # City (DI 25)
    city = twod_doc.city
    if city:
        found = find_text_in_pdf(pdf_text, city)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="25",
            field_name="Ville",
            twod_doc_value=city,
            pdf_value=found,
            match=match,
            confidence=0.9,
        ))
        if not match:
            fraud_indicators.append(
                f"Ville non trouvée: 2D-DOC contient '{city}'"
            )

    # Street address (DI 22)
    street = twod_doc.street_address
    if street:
        found = find_text_in_pdf(pdf_text, street)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="22",
            field_name="Adresse",
            twod_doc_value=street,
            pdf_value=found,
            match=match,
            confidence=0.8,  # Addresses can have variations
        ))

    # =========================================================================
    # Compare amounts (tax documents)
    # =========================================================================

    # Tax amount (DI 4V - Impôt sur le revenu net)
    tax_amount_str = twod_doc.get_field("4V")
    if tax_amount_str:
        tax_amount = normalize_amount(tax_amount_str)
        if tax_amount is not None:
            found = find_amount_in_pdf(pdf_text, tax_amount)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="4V",
                field_name="Impôt sur le revenu",
                twod_doc_value=tax_amount_str,
                pdf_value=found,
                match=match,
                confidence=1.0,  # Amounts should match exactly
            ))
            if not match:
                fraud_indicators.append(
                    f"Montant impôt non trouvé: 2D-DOC contient {tax_amount}€"
                )

    # Withheld amount (DI 4X - Retenue à la source)
    withheld_str = twod_doc.get_field("4X")
    if withheld_str:
        withheld = normalize_amount(withheld_str)
        if withheld is not None:
            found = find_amount_in_pdf(pdf_text, withheld)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="4X",
                field_name="Retenue à la source",
                twod_doc_value=withheld_str,
                pdf_value=found,
                match=match,
                confidence=1.0,
            ))
            if not match:
                fraud_indicators.append(
                    f"Montant retenue non trouvé: 2D-DOC contient {withheld}€"
                )

    # =========================================================================
    # Verify calculated amounts (solde = impôt - retenue)
    # =========================================================================

    if tax_amount_str and withheld_str:
        tax_amount = normalize_amount(tax_amount_str)
        withheld = normalize_amount(withheld_str)
        if tax_amount is not None and withheld is not None:
            # Calculate expected balance
            expected_balance = tax_amount - withheld

            # Search for this balance in the PDF
            found = find_amount_in_pdf(pdf_text, expected_balance)
            match = found is not None

            comparisons.append(ComparisonMatch(
                di="CALC",
                field_name="Solde calculé (4V - 4X)",
                twod_doc_value=f"{expected_balance:.0f}",
                pdf_value=found,
                match=match,
                confidence=0.95,  # Calculated value
                notes=f"Attendu: {tax_amount} - {withheld} = {expected_balance}",
            ))
            if not match:
                fraud_indicators.append(
                    f"Solde calculé ({expected_balance:.0f}€) non trouvé dans le PDF"
                )

    # =========================================================================
    # Critical tax fields (high fraud risk)
    # =========================================================================

    # Revenu fiscal de référence (DI 41) - CRITICAL for social benefits fraud
    # This amount determines eligibility for: CAF, housing aid, scholarships, etc.
    # Lowering it = qualify for more benefits
    rfr_str = twod_doc.get_field("41")
    if rfr_str:
        rfr = normalize_amount(rfr_str)
        if rfr is not None:
            found = find_amount_in_pdf(pdf_text, rfr)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="41",
                field_name="Revenu fiscal de référence",
                twod_doc_value=rfr_str,
                pdf_value=found,
                match=match,
                confidence=1.0,  # Critical field - must match exactly
                notes="Champ critique pour les aides sociales",
            ))
            if not match:
                fraud_indicators.append(
                    f"CRITIQUE: Revenu fiscal de référence ({rfr}€) non trouvé - "
                    f"possible fraude aux aides sociales"
                )

    # Nombre de parts (DI 43) - Affects tax calculation
    # Increasing parts = lower tax rate
    parts_str = twod_doc.get_field("43")
    if parts_str:
        parts = normalize_amount(parts_str)
        if parts is not None:
            # Parts can be decimal (1.5, 2.5, etc.)
            found = find_amount_in_pdf(pdf_text, parts, tolerance=0.001)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="43",
                field_name="Nombre de parts",
                twod_doc_value=parts_str,
                pdf_value=found,
                match=match,
                confidence=1.0,
            ))
            if not match:
                fraud_indicators.append(
                    f"Nombre de parts ({parts}) non trouvé dans le PDF"
                )

    # Numéro fiscal déclarant 1 (DI 47) - Tax ID number
    # Changing this would associate the document with another person
    fiscal_num = twod_doc.get_field("47")
    if fiscal_num:
        # Tax ID is a long number, search for it exactly
        found = find_text_in_pdf(pdf_text, fiscal_num, normalize=False)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="47",
            field_name="Numéro fiscal déclarant 1",
            twod_doc_value=fiscal_num,
            pdf_value=found,
            match=match,
            confidence=1.0,
        ))
        if not match:
            fraud_indicators.append(
                f"Numéro fiscal '{fiscal_num}' non trouvé - "
                f"possible usurpation d'identité fiscale"
            )

    # =========================================================================
    # Income consistency check (detect falsified "revenu brut global")
    # =========================================================================
    # The "revenu brut global" is NOT in the 2D-DOC, but we can verify it's
    # plausible by checking against the signed tax amount (4V).
    #
    # Example fraud: Someone shows "revenu = 10,000€" to qualify for social aid,
    # but the signed tax (6,215€) proves their real income is ~43,500€.

    tax_amount_str = twod_doc.get_field("4V")
    parts_str = twod_doc.get_field("43")

    if tax_amount_str:
        tax_amount = normalize_amount(tax_amount_str)
        parts = normalize_amount(parts_str) if parts_str else 1.0

        if tax_amount is not None and parts is not None and parts > 0:
            # Estimate plausible income range from the signed tax amount
            min_income, max_income = estimate_income_from_tax(tax_amount, parts)

            # Search for income-related amounts in the PDF
            # Common labels: "revenu brut global", "revenu imposable", "revenu net"
            import re

            # Find all amounts in the PDF that could be income figures
            # (typically 4-6 digit numbers, could be the falsified income)
            income_pattern = r'\d{1,3}(?:[\s\u00a0]\d{3})*(?:[.,]\d{2})?'
            potential_incomes = []

            for match in re.finditer(income_pattern, pdf_text):
                amount_str = match.group()
                amount = normalize_amount(amount_str)
                if amount is not None and 1000 <= amount <= 500000:
                    # Check context — is this near income-related keywords?
                    start = max(0, match.start() - 50)
                    end = min(len(pdf_text), match.end() + 20)
                    context = pdf_text[start:end].lower()

                    income_keywords = [
                        'revenu brut', 'revenu imposable', 'revenu net',
                        'revenu fiscal', 'revenu global', 'revenus',
                        'net imposable', 'brut global'
                    ]

                    if any(kw in context for kw in income_keywords):
                        potential_incomes.append((amount, amount_str, context.strip()))

            # Check if any found income is suspiciously outside the plausible range
            for income, income_str, context in potential_incomes:
                if income < min_income * 0.5:  # Way too low
                    comparisons.append(ComparisonMatch(
                        di="INCOME_CHECK",
                        field_name="Cohérence revenu/impôt",
                        twod_doc_value=f"Impôt {tax_amount}€ → revenu estimé {min_income:.0f}-{max_income:.0f}€",
                        pdf_value=income_str,
                        match=False,
                        confidence=0.85,
                        notes=f"Revenu affiché ({income:.0f}€) incohérent avec impôt signé ({tax_amount}€)",
                    ))
                    fraud_indicators.append(
                        f"CRITIQUE: Revenu affiché ({income:.0f}€) incohérent avec impôt signé ({tax_amount}€). "
                        f"L'impôt de {tax_amount}€ correspond à un revenu d'environ {min_income:.0f}-{max_income:.0f}€"
                    )
                    break  # Only flag once
                elif income > max_income * 2:  # Way too high (less common fraud)
                    comparisons.append(ComparisonMatch(
                        di="INCOME_CHECK",
                        field_name="Cohérence revenu/impôt",
                        twod_doc_value=f"Impôt {tax_amount}€ → revenu estimé {min_income:.0f}-{max_income:.0f}€",
                        pdf_value=income_str,
                        match=False,
                        confidence=0.75,
                        notes=f"Revenu affiché ({income:.0f}€) semble trop élevé pour l'impôt signé ({tax_amount}€)",
                    ))
            else:
                # No suspicious income found — add a positive note
                if potential_incomes:
                    # Check if found incomes are in plausible range
                    plausible = [inc for inc, _, _ in potential_incomes
                                 if min_income * 0.5 <= inc <= max_income * 2]
                    if plausible:
                        comparisons.append(ComparisonMatch(
                            di="INCOME_CHECK",
                            field_name="Cohérence revenu/impôt",
                            twod_doc_value=f"Impôt {tax_amount}€ → revenu estimé {min_income:.0f}-{max_income:.0f}€",
                            pdf_value=f"{plausible[0]:.0f}€",
                            match=True,
                            confidence=0.85,
                            notes=f"Revenu affiché cohérent avec l'impôt signé",
                        ))

    # Numéro fiscal déclarant 2 (DI 49) - For couples
    fiscal_num_2 = twod_doc.get_field("49")
    if fiscal_num_2:
        found = find_text_in_pdf(pdf_text, fiscal_num_2, normalize=False)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="49",
            field_name="Numéro fiscal déclarant 2",
            twod_doc_value=fiscal_num_2,
            pdf_value=found,
            match=match,
            confidence=1.0,
        ))
        if not match:
            fraud_indicators.append(
                f"Numéro fiscal déclarant 2 '{fiscal_num_2}' non trouvé"
            )

    # =========================================================================
    # Invoice fields (for factures)
    # =========================================================================

    # Invoice number (DI 18)
    invoice_num = twod_doc.invoice_number
    if invoice_num:
        found = find_text_in_pdf(pdf_text, invoice_num, normalize=False)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="18",
            field_name="Numéro de facture",
            twod_doc_value=invoice_num,
            pdf_value=found,
            match=match,
            confidence=1.0,
        ))
        if not match:
            fraud_indicators.append(
                f"Numéro de facture non trouvé: 2D-DOC contient '{invoice_num}'"
            )

    # Invoice amount (DI 1D)
    invoice_amount_str = twod_doc.invoice_amount
    if invoice_amount_str:
        invoice_amount = normalize_amount(invoice_amount_str)
        if invoice_amount is not None:
            found = find_amount_in_pdf(pdf_text, invoice_amount)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="1D",
                field_name="Montant facture",
                twod_doc_value=invoice_amount_str,
                pdf_value=found,
                match=match,
                confidence=1.0,
            ))
            if not match:
                fraud_indicators.append(
                    f"Montant facture non trouvé: 2D-DOC contient {invoice_amount}€"
                )

    # =========================================================================
    # Bank details (DI 31 IBAN, DI 32 BIC) — the payment-redirection fields
    # =========================================================================
    # These were in the DI registry from day one but never compared — the
    # exact gap a "fraude au faux RIB" walks through: edit the visible IBAN
    # on a genuine invoice, keep every other barcode-covered field intact.
    # IBAN/BIC print with arbitrary spacing, so both sides are compared
    # de-spaced and upper-cased.
    # NOTE: `re` must be imported HERE: an `import re` higher in this
    # function sits inside a conditional branch, which makes the name
    # function-local and unbound whenever that branch is skipped.
    import re
    iban = twod_doc.get_field("31")
    if iban:
        iban_norm = re.sub(r"\s+", "", iban).upper()
        text_norm = re.sub(r"\s+", "", pdf_text).upper()
        match = bool(iban_norm) and iban_norm in text_norm
        comparisons.append(ComparisonMatch(
            di="31",
            field_name="IBAN",
            twod_doc_value=iban,
            pdf_value=iban if match else None,
            match=match,
            confidence=1.0,
            notes="compared space-insensitively",
        ))
        if not match:
            fraud_indicators.append(
                f"IBAN non trouvé: le 2D-DOC contient '{iban}' mais le texte "
                "visible affiche d'autres coordonnées bancaires"
            )

    bic = twod_doc.get_field("32")
    if bic:
        bic_norm = re.sub(r"\s+", "", bic).upper()
        text_norm = re.sub(r"\s+", "", pdf_text).upper()
        match = bool(bic_norm) and bic_norm in text_norm
        comparisons.append(ComparisonMatch(
            di="32",
            field_name="BIC",
            twod_doc_value=bic,
            pdf_value=bic if match else None,
            match=match,
            confidence=1.0,
            notes="compared space-insensitively",
        ))
        if not match:
            fraud_indicators.append(
                f"BIC non trouvé: 2D-DOC contient '{bic}'"
            )

    # =========================================================================
    # Determine overall result
    # =========================================================================

    # =========================================================================
    # Other persons named (account holder, taxpayers, recipients), then the
    # holder's identity (driving-licence record and other personal records)
    # =========================================================================
    for c in _person_comparisons(twod_doc, pdf_text) + _holder_identity_comparisons(twod_doc, pdf_text):
        comparisons.append(c)
        if not c.match:
            fraud_indicators.append(
                f"{c.field_name} non trouvé: 2D-DOC contient '{c.twod_doc_value}'"
            )

    overall_match = all(c.match for c in comparisons) if comparisons else True

    return TwoDocVerificationResult(
        twod_doc=twod_doc,
        comparisons=comparisons,
        overall_match=overall_match,
        fraud_indicators=fraud_indicators,
    )


def verify_pdf_with_2d_doc(pdf_path: str) -> list[TwoDocVerificationResult]:
    """
    Complete verification: scan PDF for 2D-DOC and verify against visible text.

    This is the main entry point for document verification. It:
    1. Scans the PDF for 2D-DOC barcodes
    2. Extracts visible text from the PDF
    3. Compares each 2D-DOC against the visible text

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of TwoDocVerificationResult objects (one per 2D-DOC found)

    Example:
        >>> results = verify_pdf_with_2d_doc("avis_impot.pdf")
        >>> for result in results:
        ...     if not result.overall_match:
        ...         print("FRAUD DETECTED!")
    """
    if not FITZ_AVAILABLE:
        logger.error("PyMuPDF not available")
        return []

    # Step 1: Scan for 2D-DOC barcodes
    twod_docs = scan_pdf_for_2d_doc(pdf_path)
    if not twod_docs:
        logger.info("No 2D-DOC found in PDF")
        return []

    # Step 2: Extract visible text from PDF
    try:
        doc = fitz.open(pdf_path)
        try:
            full_text = ""
            for page in doc:
                full_text += page.get_text() + "\n"
        finally:
            doc.close()
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        return []

    # Step 3: Verify each 2D-DOC
    results = []
    for twod_doc in twod_docs:
        result = verify_2d_doc_against_pdf(twod_doc, full_text)
        results.append(result)

    return results


# =============================================================================
# SCORED MODULE WRAPPER (audit item 14)
# =============================================================================
# Severity policy (spec D1, 2026-07-12): a field mismatch is SOFT evidence —
# text matching misses on layout/accents/hyphenation, so it is never a hard
# veto. Tiered off the comparison confidence already encoded per field:
# >= 0.95 (amounts, RFR, fiscal/invoice numbers, postal code, calculated
# balance) -> high; below (name, address, city, income estimate) -> medium.
# Severities are PROVISIONAL until a real 2D-Doc sample joins the corpus.
_EXACT_CONFIDENCE = 0.95

# Positive signal (spec D2): a fully-matching 2D-Doc with >= 2 compared fields
# is soft GENUINE evidence (TWOD_DOC_CONSISTENT in evidence.GENUINE_CODES) —
# same policy as ARITH_XML_CONSISTENT; the anti-laundering guard strips it
# whenever meaningful tamper evidence exists.
_MIN_COMPARISONS_FOR_CONSISTENT = 2


def _flags_from_verification(result: TwoDocVerificationResult) -> list[Flag]:
    """Convert one 2D-Doc verification into scoring flags.

    Pure function (no I/O): the unit-testable core of analyze_twod_doc.

    Example:
        >>> res = verify_2d_doc_against_pdf(td, pdf_text)   # doctest: +SKIP
        >>> [f.code for f in _flags_from_verification(res)]  # doctest: +SKIP
        ['TWOD_DOC_CONSISTENT']
    """
    flags: list[Flag] = []
    for c in result.comparisons:
        if c.match:
            continue
        severity = "high" if c.confidence >= _EXACT_CONFIDENCE else "medium"
        if c.pdf_value is not None:
            # Found-but-inconsistent, not absent: every OTHER comparison sets
            # match = (found is not None), so pdf_value is None whenever
            # match=False -- EXCEPT the income/plausibility check
            # (di="INCOME_CHECK"), whose pdf_value IS the income figure that
            # WAS found in the visible text; it's flagged because it's
            # implausible against the tax bracket implied by the signed
            # 2D-Doc amount, not because it's missing. "was not found" would
            # be factually wrong here.
            message = (f"The visible {c.field_name} (\"{c.pdf_value}\") is "
                       f"inconsistent with the value implied by the signed "
                       f"2D-Doc barcode (\"{c.twod_doc_value}\").")
        else:
            message = (f"The document's signed 2D-Doc barcode contains "
                       f"{c.field_name} = \"{c.twod_doc_value}\", but that value "
                       f"was not found in the visible text. The visible layer "
                       f"may have been edited (the barcode data cannot be).")
        flags.append(Flag(
            severity=severity,
            code="TWOD_DOC_FIELD_MISMATCH",
            message=message,
            details={"di": c.di, "field": c.field_name,
                     "expected": c.twod_doc_value,
                     "comparison_confidence": c.confidence},
        ))

    if (not flags and len(result.comparisons) >= _MIN_COMPARISONS_FOR_CONSISTENT
            and result.overall_match):
        flags.append(Flag(
            severity="medium",  # weight comes from GENUINE_CODES direction
            code="TWOD_DOC_CONSISTENT",
            message=(f"All {len(result.comparisons)} fields of the document's "
                     "signed 2D-Doc barcode match the visible text — "
                     "machine-verified consistency evidence."),
            details={
                "fields_compared": len(result.comparisons),
                "content_fields": sum(c.di not in HOLDER_IDENTITY_DIS for c in result.comparisons),
            },
        ))
    return flags


def _signature_flags(check, verification_flags: list[Flag]) -> list[Flag]:
    """Convert one signature-verification outcome into scoring flags.

    Pure function. The security-critical gate lives here:

    - HARD POSITIVE (`TWOD_DOC_SIGNATURE_VALID`) requires BOTH a valid
      ECDSA signature AND the field-vs-visible-text consistency check
      having passed (TWOD_DOC_CONSISTENT present). A valid signature alone
      proves the BARCODE is authentic, not the document — a fraudster can
      paste a genuine barcode into a forged PDF, and only the field
      cross-check binds the barcode to the page it sits on. A valid
      signature whose fields do NOT all match stays flagless here: the
      TWOD_DOC_FIELD_MISMATCH flags already carry the tamper evidence, and
      they are exactly the "authentic barcode, edited page" signature.

    - `TWOD_DOC_SIGNATURE_INVALID` (cert resolved, math failed) is CRITICAL
      but SOFT tamper evidence, not a hard veto: certificate resolution from
      the ANTS snapshot is candidate-ID matching, and a resolver mismatch
      must never brand a genuine document as forged. SOFT keeps that
      promise — a lone critical lands in REVIEW ("verify this"), not in the
      fraud bands. It was raised from HIGH because a lone high scored
      92/GENUINE under the -4.0-nat prior: the tool reported "no issues
      detected" on a document whose government barcode had been fabricated.
      PROVISIONAL until a real signed corpus exists (same posture as the
      field severities).

    - "malformed" gives the same finding. The barcode corrects its own reading
      errors: when its text is read, its signature zone is read too, and a
      zone that cannot be a signature was never signed by anybody.

    - Everything else (cert_not_found / no_signature / unavailable /
      error) is neutral: recorded in the module details,
      never scored. An issuer missing from our committed snapshot is a
      snapshot-freshness problem, not evidence about the document.

    Args:
        check: SignatureCheck from verify_twod_doc_signature.
        verification_flags: flags already produced by
            _flags_from_verification for the SAME barcode.
    """
    # Identity fields alone prove who the record is about, not what it says:
    # a record whose points were edited in Acrobat would otherwise have its
    # editor traces excused (scoring.VERIFIED_DOCUMENT_CODES) and read GENUINE.
    consistent = any(f.code == "TWOD_DOC_CONSISTENT"
                     and (f.details or {}).get("content_fields", 1) > 0
                     for f in verification_flags)

    if check.status == "valid" and consistent:
        return [Flag(
            severity="medium",  # kind=hard comes from HARD_POSITIVE_CODES
            code="TWOD_DOC_SIGNATURE_VALID",
            message=("The 2D-Doc barcode's ECDSA signature verifies against "
                     f"the issuer's ANTS-published certificate ({check.ca_id} "
                     f"{check.cert_id}), and every barcode field matches the "
                     "visible text: the document's key data is "
                     "cryptographically authentic."),
            details={"ca_id": check.ca_id, "cert_id": check.cert_id,
                     "cert_subject": check.cert_subject,
                     "fields_cross_checked": True},
        )]

    if check.status in ("invalid", "malformed"):
        message = (f"The 2D-Doc barcode's ECDSA signature does NOT verify against the issuer's "
                   f"certificate ({check.ca_id} {check.cert_id}): the barcode data was altered "
                   "or the barcode was fabricated.")
        if check.status == "malformed":
            message = "The signature zone of the 2D-Doc barcode holds no signature: the barcode was fabricated."
        return [Flag(
            severity="critical",
            code="TWOD_DOC_SIGNATURE_INVALID",
            message=message,
            details={"ca_id": check.ca_id, "cert_id": check.cert_id,
                     "cert_subject": check.cert_subject,
                     "detail": check.detail},
        )]

    return []


# Good for the document: never lower the module score, never kept next to the
# code of another document.
_POSITIVE_CODES = frozenset({"TWOD_DOC_CONSISTENT", "TWOD_DOC_SIGNATURE_VALID"})


def analyze_twod_doc(pdf_data, identity: bool = False) -> ModuleResult:
    """Scored module: cross-check 2D-Doc barcodes against the visible text.

    Neutral ("silence, not suspicion") whenever there is nothing to check:
    extraction failed, pylibdmtx missing, or no 2D-Doc present — most
    documents carry none, and absence is never evidence. A DataMatrix that
    fails 2D-Doc parsing is also NOT flagged (shipping labels are DataMatrix
    too; scan_pdf_for_2d_doc already drops non-2D-Doc payloads).

    Never raises: any scan failure degrades to a neutral low-confidence
    result (the analyzer's crash isolation is the backstop, not the plan).
    """
    if not getattr(pdf_data, "extraction_ok", True):
        return ModuleResult(module="twod_doc", flags=[], score=100, confidence=0.5)
    if not PYLIBDMTX_AVAILABLE:
        return ModuleResult(module="twod_doc", flags=[], score=100, confidence=0.5)

    try:
        twod_docs = scan_pdf_for_2d_doc(pdf_data.file_path, identity=identity)
    except Exception as exc:
        logger.warning("twod_doc: scan failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        return ModuleResult(module="twod_doc", flags=[], score=100, confidence=0.5)

    if not twod_docs:
        # Scanned and found nothing checkable — same convention as arithmetic.
        return ModuleResult(module="twod_doc", flags=[], score=100, confidence=0.3)

    pages = getattr(pdf_data, "text_by_page", []) or []
    text = "\n".join(pages)
    flags: list[Flag] = []
    signature_checks: list[dict] = []
    for td in twod_docs:
        try:
            td_flags = _flags_from_verification(verify_2d_doc_against_pdf(td, text))
        except Exception as exc:
            logger.warning("twod_doc: verification failed: %s", exc)
            continue

        # Cryptographic layer: verify the barcode's ECDSA signature against
        # the committed ANTS certificate store (offline). Never raises.
        try:
            from src.modules.twod_doc_crypto import verify_twod_doc_signature
            check = verify_twod_doc_signature(td)
            signature_checks.append({
                "ca_id": check.ca_id, "cert_id": check.cert_id,
                "status": check.status, "detail": check.detail,
            })
            td_flags.extend(_signature_flags(check, td_flags))
        except Exception as exc:
            logger.warning("twod_doc: signature check failed: %s", exc)

        flags.extend(td_flags)

    # All the codes come from one page (the scan stops at the first that has some).
    # Types are numbered per perimeter, and only perimeter "01" is in our table.
    page = twod_docs[0].page
    other_document = check_other_document(
        [td.header.document_type for td in twod_docs if td.header.perimeter in (None, "01")],
        "".join(pages[page:page + 1]))
    if other_document:
        # A forger's own bill has a valid signature, their name and their address.
        flags = [f for f in flags if f.code not in _POSITIVE_CODES] + other_document

    score = 100
    for f in flags:
        if f.code in _POSITIVE_CODES:
            continue
        score -= {"low": 5, "medium": 15, "high": 30, "critical": 50}.get(f.severity, 0)
    return ModuleResult(module="twod_doc", flags=flags, score=max(0, score),
                        confidence=1.0,
                        details={"signature_checks": signature_checks})


# =============================================================================
# FOR TESTING
# =============================================================================

if __name__ == "__main__":
    # Build a fake 2D-DOC for testing (version 03, type 01 = facture)
    #
    # Structure:
    # - Header (24 chars for v03)
    # - Message: DI+DATA pairs separated by GS
    # - US + Signature

    # Header: DC + 03 + FR00 + 0001 + 2345 + 2345 + 01 + 01
    header = "DC03FR0000012345234501" + "01"  # 24 chars

    # Message zone with sample fields:
    # - 10: Name (variable) -> "JEAN DUPONT" + GS
    # - 22: Street (variable) -> "123 RUE DE PARIS" + GS
    # - 24: Postal code (fixed 5) -> "75001" (no GS needed)
    # - 25: City (variable) -> "PARIS" + GS
    # - 18: Invoice number (variable) -> "FAC-2024-001"
    message = (
        "10" + "JEAN DUPONT" + GS +
        "22" + "123 RUE DE PARIS" + GS +
        "24" + "75001" +  # Fixed length, no GS
        "25" + "PARIS" + GS +
        "18" + "FAC-2024-001"
    )

    # Fake signature (in real 2D-DOC this would be Base32-encoded ECDSA)
    signature = "FAKESIGNATURE123"

    # Complete 2D-DOC
    test_data = header + message + US + signature

    print("=" * 60)
    print("TEST: Parsing fake 2D-DOC")
    print("=" * 60)
    print(f"Raw data ({len(test_data)} chars):")
    print(f"  Header: {test_data[:24]}")
    print(f"  Message: {repr(test_data[24:test_data.find(US)])}")
    print()

    # Parse it
    result = parse_twod_doc(test_data)

    if result:
        print("HEADER:")
        print(f"  Version: {result.header.version}")
        print(f"  Document type: {result.header.document_type} ({document_type_name(result.header)})")
        print(f"  Emission date: {result.header.emission_date}")
        print(f"  Perimeter: {result.header.perimeter}")
        print()

        print("FIELDS:")
        for f in result.fields:
            print(f"  [{f.di}] {f.name}: {f.value}")
        print()

        print("CONVENIENCE ACCESSORS:")
        print(f"  Name: {result.beneficiary_name}")
        print(f"  Street: {result.street_address}")
        print(f"  Postal code: {result.postal_code}")
        print(f"  City: {result.city}")
        print(f"  Invoice #: {result.invoice_number}")
        print()

        print(f"SIGNATURE: {result.signature}")
    else:
        print("Failed to parse 2D-DOC")
