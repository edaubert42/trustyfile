"""
Module C: Visual Analysis

This module analyzes visual elements of the PDF:
1. QR codes - decode and verify URLs match expected domain; payment codes
   must agree with the page (payment_qr.py), also those the file keeps in an
   image and no page shows (kept_payment_qr.py)
2. Watermarks - detect "SPECIMEN", "COPY", "DRAFT", etc.
3. Converter watermarks - visible "Created with iLovePDF" text
4. Leftovers of a generator - "null", "######", "«Adresse_2»" (leftovers.py)

How it works:
- Convert PDF pages to images using PyMuPDF
- Scan images for QR codes using OpenCV's QRCodeDetector
- Search text for watermark patterns
- Check if QR URLs match the document's claimed sender
"""

import re
import logging
from urllib.parse import urlparse
from dataclasses import dataclass
from typing import Optional

import cv2
import fitz  # PyMuPDF
import numpy as np

from src.models import Flag, ModuleResult
from src.extractors.pdf_extractor import PDFData
from src.modules.visual.kept_payment_qr import check_kept_payment_qr
from src.modules.visual.leftovers import check_leftovers
from src.modules.visual.payment_qr import check_payment_qr
from src.render_safety import MAX_SCAN_PAGES, safe_zoom

logger = logging.getLogger(__name__)


# =============================================================================
# QR CODE DETECTION
# =============================================================================

@dataclass
class QRCodeInfo:
    """
    Information about a QR code found in the document.

    Attributes:
        data: The decoded content (usually a URL)
        page: Page number where it was found (0-indexed)
        rect: Bounding rectangle (x, y, width, height)
        qr_type: Type of barcode (QR, DataMatrix, etc.)
    """
    data: str
    page: int
    rect: tuple[int, int, int, int] | None = None
    qr_type: str = "QR"


def extract_qr_codes_from_pdf(pdf_path: str) -> list[QRCodeInfo]:
    """
    Extract all QR codes from a PDF file.

    Process:
    1. Open PDF with PyMuPDF
    2. Convert each page to an image (high resolution for better detection)
    3. Use OpenCV's QRCodeDetector to detect and decode QR codes
    4. Return list of decoded QR codes with their positions

    OpenCV is used instead of pyzbar on purpose: cv2 is already a runtime
    dependency (Modules F/H), while pyzbar needs the libzbar0 system library,
    which is one more thing to install on every deploy target. The trade-off
    is scope: cv2 only reads QR codes, not EAN/Code128 barcodes — which is all
    this module checks anyway (DataMatrix / 2D-Doc has its own module).

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of QRCodeInfo objects. Positions are in rendered-image pixels
        (2x the PDF point coordinates, see zoom below).
    """
    qr_codes: list[QRCodeInfo] = []

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"Could not open PDF: {e}")
        return []

    detector = cv2.QRCodeDetector()

    try:
        # Raster scanning every page of an arbitrarily long document is a
        # denial-of-service vector; real invoices fit in a few pages.
        page_limit = min(len(doc), MAX_SCAN_PAGES)
        if len(doc) > MAX_SCAN_PAGES:
            logger.info(
                "QR scan limited to first %d of %d pages", MAX_SCAN_PAGES, len(doc)
            )

        for page_num in range(page_limit):
            page = doc[page_num]

            # Render at 144 DPI (zoom 2) — good QR detection without being
            # slow. safe_zoom clamps the zoom on absurd page geometries so a
            # hostile page cannot force a multi-gigabyte pixel buffer.
            zoom = safe_zoom(page, dpi=144)
            matrix = fitz.Matrix(zoom, zoom)

            # Get pixmap (image) of the page
            pixmap = page.get_pixmap(matrix=matrix)

            # Pixmap samples are a flat RGB(A) byte buffer; reshape into the
            # (height, width, channels) array OpenCV expects.
            img = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, pixmap.n
            )
            if pixmap.n >= 3:
                gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)
            else:
                gray = img[:, :, 0]

            try:
                found, texts, points, _ = detector.detectAndDecodeMulti(gray)
            except cv2.error as e:
                # A degenerate page image can crash the detector; skip the
                # page rather than losing the whole document.
                logger.warning(f"QR detection failed on page {page_num}: {e}")
                continue

            if not found:
                continue

            for text, quad in zip(texts, points):
                # detectAndDecodeMulti reports located-but-undecodable codes
                # as empty strings; nothing to check on those.
                if not text:
                    continue

                # quad is the 4 corner points; collapse to a bounding box.
                xs, ys = quad[:, 0], quad[:, 1]
                rect = (
                    int(xs.min()),
                    int(ys.min()),
                    int(xs.max() - xs.min()),
                    int(ys.max() - ys.min()),
                )

                qr_codes.append(QRCodeInfo(
                    data=text,
                    page=page_num,
                    rect=rect,
                    qr_type="QRCODE",
                ))
    finally:
        # Always close, even if a mid-loop exception (malformed page/image) occurs
        doc.close()

    return qr_codes


def extract_domain_from_url(url: str) -> str | None:
    """
    Extract the domain from a URL.

    Args:
        url: Full URL string

    Returns:
        Domain name (e.g., "edf.fr") or None if invalid

    Example:
        >>> extract_domain_from_url("https://www.edf.fr/payment?id=123")
        "edf.fr"
    """
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()

        # Remove www. prefix
        if domain.startswith("www."):
            domain = domain[4:]

        return domain if domain else None
    except Exception:
        return None


# Thousands may be grouped with a space, a dot, a comma or an apostrophe (Swiss).
_QR_AMOUNT = re.compile(r"(?<![\d.,'’])\d{1,3}(?:[ .,'’]?\d{3})*[.,]\d{2}(?![\d.,])")
# The amount must follow its label on the same line: in a table read by columns,
# the next line holds the first value of the column (the net), not the total.
_PRINTED_TOTAL = re.compile(
    r"\b(?:total ttc|net [àa] payer|total due)[ \t]*:?[ \t]*(" + _QR_AMOUNT.pattern + ")", re.I)
# The number of a paper: "FA-2026-7", "20261042". Not a date, a SIRET or a VAT number,
# which other codes of the same company repeat too.
_QR_REFERENCE = re.compile(r"(?<![\w/.-])(?!(?:[A-Z]{2})?\d{9,})(?=[\w/.-]*\d)"
                           r"(?:\d{5,8}|(?=[\d/.-]*[A-Z])[A-Z0-9][A-Z0-9/._-]{3,}[A-Z0-9])(?![\w/-])", re.I)


def check_qr_amounts(qr_codes: list[QRCodeInfo], text: str) -> list[Flag]:
    """VISUAL_QR_AMOUNT_MISMATCH: the invoice's own QR code gives another amount.

    Billing programs print a code that repeats the invoice ("Facture FA-12 du
    15/10, total 120.00"). Only a code that names a number printed on the page
    counts, and only when none of its amounts is printed.

    Example:
        "Facture FA-2026-7 total 120.00 EUR" on a page that totals 420,00 -> one flag
    """
    def cents(amount: str) -> str:
        return re.sub(r"\D", "", amount)

    text = re.sub(r"[\u00a0\u202f]", " ", text)
    for qr in qr_codes:
        # A payment code (EPC069-12, "BCD") has its own check
        if qr.data.startswith(("http", "BCD")):
            continue
        # Take the invoice's number out of both texts before reading the amounts:
        # in "FA-2026-7 120.00", its last digit would read as thousands (7 120.00)
        data, page, named = qr.data, text, False
        for number in _QR_REFERENCE.findall(qr.data):
            whole = rf"(?<![\w/-]){re.escape(number)}(?![\w/-]|[.,]\d{{2}}(?!\d))"
            if re.search(whole, text):
                data, page, named = re.sub(whole, ";", data), re.sub(whole, ";", page), True
        if not named:
            continue
        # The total to pay when the page names it, else any amount of the page
        printed = {cents(amount) for amount in _PRINTED_TOTAL.findall(page) or _QR_AMOUNT.findall(page)}
        amounts = _QR_AMOUNT.findall(data)
        if amounts and printed and not printed & {cents(amount) for amount in amounts}:
            return [Flag(severity="critical", code="VISUAL_QR_AMOUNT_MISMATCH",
                         message=f"The QR code of the document says {amounts[-1]!r}, "
                                 "an amount the page does not show",
                         details={"qr_data": qr.data[:200], "amount": amounts[-1], "page": qr.page})]
    return []


def check_qr_codes(
    qr_codes: list[QRCodeInfo],
    expected_domains: list[str] | None = None,
    document_text: str = "",
) -> list[Flag]:
    """
    Check QR codes for suspicious patterns.

    What we check:
    1. QR code URLs don't match expected domains
    2. QR codes pointing to URL shorteners (bit.ly, etc.)
    3. QR codes pointing to suspicious TLDs

    Args:
        qr_codes: List of QR codes found in document
        expected_domains: List of domains that should match (e.g., ["edf.fr"])
        document_text: Full text to try auto-detecting sender domain

    Returns:
        List of Flag objects for suspicious QR codes
    """
    flags = []

    # Known URL shorteners (used to hide real destination)
    url_shorteners = [
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
        "is.gd", "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at",
    ]

    # Suspicious TLDs often used for phishing
    suspicious_tlds = [
        ".xyz", ".top", ".club", ".work", ".click", ".link",
        ".tk", ".ml", ".ga", ".cf", ".gq",  # Free TLDs
    ]

    for qr in qr_codes:
        # Only check URLs
        if not qr.data.startswith(("http://", "https://")):
            continue

        domain = extract_domain_from_url(qr.data)
        if not domain:
            continue

        # Check 1: URL shortener
        if any(shortener in domain for shortener in url_shorteners):
            flags.append(Flag(
                severity="high",
                code="VISUAL_QR_URL_SHORTENER",
                message=f"QR code uses URL shortener: {domain}",
                details={
                    "qr_data": qr.data,
                    "domain": domain,
                    "page": qr.page,
                }
            ))
            continue

        # Check 2: Suspicious TLD
        for tld in suspicious_tlds:
            if domain.endswith(tld):
                flags.append(Flag(
                    severity="medium",
                    code="VISUAL_QR_SUSPICIOUS_TLD",
                    message=f"QR code points to suspicious domain: {domain}",
                    details={
                        "qr_data": qr.data,
                        "domain": domain,
                        "suspicious_tld": tld,
                        "page": qr.page,
                    }
                ))
                break

        # Check 3: Domain mismatch (if expected domains provided)
        if expected_domains:
            domain_matches = any(
                domain == exp or domain.endswith(f".{exp}")
                for exp in expected_domains
            )
            if not domain_matches:
                # HIGH, not critical (2026-07 judge panel): legit invoices
                # carry QR codes pointing at payment gateways / e-invoicing
                # portals whose domain is deliberately NOT printed as text.
                flags.append(Flag(
                    severity="high",
                    code="VISUAL_QR_DOMAIN_MISMATCH",
                    message=f"QR code domain ({domain}) doesn't match expected domains",
                    details={
                        "qr_data": qr.data,
                        "qr_domain": domain,
                        "expected_domains": expected_domains,
                        "page": qr.page,
                    }
                ))

    return flags


# =============================================================================
# WATERMARK DETECTION
# =============================================================================

# Watermark patterns to detect in text
WATERMARK_PATTERNS = [
    # Document status watermarks
    (r"\b(?:SPECIMEN|SPÉCIMEN)\b", "SPECIMEN", "high"),
    (r"\b(?:COPY|COPIE)\b", "COPY", "medium"),
    (r"\b(?:DRAFT|BROUILLON)\b", "DRAFT", "medium"),
    (r"\b(?:DUPLICATE|DUPLICATA)\b", "DUPLICATE", "medium"),
    (r"\b(?:VOID|ANNULÉ|ANNULE)\b", "VOID", "high"),
    (r"\b(?:CANCELLED|CANCELED)\b", "CANCELLED", "high"),
    (r"\b(?:NOT VALID|NON VALIDE|INVALIDE)\b", "NOT VALID", "high"),
    (r"\b(?:SAMPLE|ÉCHANTILLON|EXAMPLE|EXEMPLE)\b", "SAMPLE", "medium"),
    (r"\b(?:TEST|ESSAI)\b", "TEST", "low"),
    (r"\b(?:CONFIDENTIAL|CONFIDENTIEL)\b", "CONFIDENTIAL", "low"),
]

# Converter watermarks (visible text left by editing tools)
CONVERTER_WATERMARKS = [
    (r"(?:created|converted|generated)\s+(?:with|by)\s+(\w+)", "converter"),
    (r"(?:ilovepdf|smallpdf|sejda|pdf24|sodapdf)", "online_converter"),
    (r"(?:trial\s+version|version\s+d'essai)", "trial_version"),
    (r"(?:unregistered|non\s+enregistré)", "unregistered"),
    (r"(?:evaluation\s+copy|copie\s+d'évaluation)", "evaluation"),
    (r"(?:watermark\s+by|filigrane\s+par)", "watermark_tool"),
]


def check_watermarks(text: str) -> list[Flag]:
    """
    Check for watermarks in the document text.

    This detects text watermarks like "SPECIMEN", "COPY", "DRAFT", etc.
    These indicate the document is not meant for official use.

    Args:
        text: Full text content of the document

    Returns:
        List of Flag objects for watermarks found
    """
    flags = []
    text_upper = text.upper()

    for pattern, watermark_type, severity in WATERMARK_PATTERNS:
        if re.search(pattern, text_upper, re.IGNORECASE):
            flags.append(Flag(
                severity=severity,
                code=f"VISUAL_WATERMARK_{watermark_type.replace(' ', '_')}",
                message=f"Document contains '{watermark_type}' watermark",
                details={
                    "watermark_type": watermark_type,
                }
            ))

    return flags


def check_converter_watermarks(text: str) -> list[Flag]:
    """
    Check for visible converter/editor watermarks.

    Some free PDF tools leave visible watermarks like:
    - "Created with iLovePDF"
    - "Trial version"
    - "Unregistered copy"

    Args:
        text: Full text content of the document

    Returns:
        List of Flag objects for converter watermarks found
    """
    flags = []
    text_lower = text.lower()

    for pattern, watermark_type in CONVERTER_WATERMARKS:
        match = re.search(pattern, text_lower, re.IGNORECASE)
        if match:
            matched_text = match.group(0)

            if watermark_type == "online_converter":
                severity = "high"
                message = f"Visible online converter watermark: '{matched_text}'"
            elif watermark_type == "trial_version":
                severity = "medium"
                message = f"Document created with trial software: '{matched_text}'"
            else:
                severity = "medium"
                message = f"Converter watermark detected: '{matched_text}'"

            flags.append(Flag(
                severity=severity,
                code="VISUAL_CONVERTER_WATERMARK",
                message=message,
                details={
                    "matched_text": matched_text,
                    "watermark_type": watermark_type,
                }
            ))

    return flags


# =============================================================================
# DOMAIN EXTRACTION FROM DOCUMENT
# =============================================================================

def extract_sender_domains(text: str) -> list[str]:
    """
    Try to extract the sender's domain from the document text.

    Looks for:
    - Email addresses (xxx@domain.com)
    - Website URLs
    - Known company patterns

    Args:
        text: Full document text

    Returns:
        List of potential sender domains
    """
    domains = set()

    # Extract from email addresses
    email_pattern = r"[\w.+-]+@([\w-]+\.[\w.-]+)"
    for match in re.finditer(email_pattern, text, re.IGNORECASE):
        domain = match.group(1).lower()
        if domain.startswith("www."):
            domain = domain[4:]
        domains.add(domain)

    # Extract from URLs
    url_pattern = r"https?://(?:www\.)?([\w-]+\.[\w.-]+)"
    for match in re.finditer(url_pattern, text, re.IGNORECASE):
        domain = match.group(1).lower()
        # Filter out common non-sender domains
        if not any(skip in domain for skip in ["google", "facebook", "twitter", "linkedin"]):
            domains.add(domain)

    return list(domains)


# =============================================================================
# SEVERITY POINTS
# =============================================================================

SEVERITY_POINTS = {
    "low": 5,
    "medium": 15,
    "high": 30,
    "critical": 50,
}


# =============================================================================
# MAIN ANALYSIS FUNCTION
# =============================================================================

def analyze_visual(
    pdf_data: PDFData,
    expected_domains: list[str] | None = None,
    check_qr: bool = True,
) -> ModuleResult:
    """
    Analyze visual elements of the PDF.

    Args:
        pdf_data: Extracted PDF data
        expected_domains: Expected sender domains for QR code validation
        check_qr: Whether to check QR codes (slower, requires image processing)

    Returns:
        ModuleResult with score, flags, and confidence
    """
    all_flags = []
    full_text = "\n".join(pdf_data.text_by_page)

    # Check converter watermarks only (iLovePDF, trial version, etc.)
    # Status watermarks (COPY, SPECIMEN, DRAFT) are disabled because
    # these words appear too often in normal document text (e.g. "Duplicata"
    # on a driving license) causing false positives.
    all_flags.extend(check_converter_watermarks(full_text))
    all_flags.extend(check_leftovers(pdf_data))

    # Check QR codes
    if check_qr:
        try:
            qr_codes = extract_qr_codes_from_pdf(pdf_data.file_path)

            if qr_codes:
                # Try to auto-detect expected domains if not provided
                if not expected_domains:
                    expected_domains = extract_sender_domains(full_text)

                all_flags.extend(check_qr_codes(
                    qr_codes,
                    expected_domains=expected_domains,
                    document_text=full_text,
                ))
                all_flags.extend(check_qr_amounts(qr_codes, full_text))
                all_flags.extend(check_payment_qr(
                    [(qr.page, qr.data) for qr in qr_codes], full_text))
            all_flags.extend(check_kept_payment_qr(
                pdf_data.file_path, [qr.data for qr in qr_codes], full_text))

        except Exception as e:
            logger.warning(f"QR code detection failed: {e}")
            # Don't fail the whole module, just skip QR checking

    # Calculate score
    score = 100
    for flag in all_flags:
        score -= SEVERITY_POINTS[flag.severity]
    score = max(0, score)

    # Calculate confidence
    # Higher confidence if we could check QR codes
    if check_qr:
        confidence = 0.9
    else:
        confidence = 0.7

    return ModuleResult(
        module="visual",
        flags=all_flags,
        score=score,
        confidence=confidence,
    )
