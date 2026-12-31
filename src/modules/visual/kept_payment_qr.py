"""
A payment QR code that stays in the file as an image, and that no page shows readably.

payment_qr.py reads the codes a reader sees. Whoever replaces the code of an invoice
often leaves the first one in the file: an image nothing draws any more, or the
alternate image a printer uses in place of the one on screen. It still holds the
account and the amount of the first version.

Not proof: a template can carry an old code too. And invoices made in one go, then
split, can each keep the codes of all the others: another amount only counts when the
code names the invoice of the page, or is the only payment code of the file.

Not read: a code drawn with lines instead of an image, or in JPEG 2000 (its real size
can be far above the one the PDF declares).
"""

import logging
import re
from collections.abc import Iterator

import cv2
import fitz
import numpy as np

from src.models import Flag
from src.modules.visual.payment_qr import Transfer, check_payment_qr, parse_payment_qr
from src.modules.shared.pdf_objects import read_objects
from src.render_safety import MAX_SCAN_PAGES

logger = logging.getLogger(__name__)

# Decoding takes up to 100 ms per image: enough for an invoice, not for a photo album.
MAX_IMAGES = 20
MAX_SIDE = 2_000
# The smallest QR code has 21 modules a side. OpenCV needs a few pixels for each.
_MIN_SIDE, _GOOD_SIDE = 21, 400
_SIDE_RE = re.compile(r"/(?:Width|Height) (\d{1,6})\b(?! \d+ R)")
# A year, a date, a month, a quarter or a span of years: "2026", "15/12/26", "T4-2026".
_YEAR = r"(?:19|20)\d\d"
_DATE_RE = re.compile(rf"(?:[TQ]\d[/.-]?|(?:\d{{1,2}}[/.-]){{0,2}}){_YEAR}(?:[/.-]\d{{1,2}}){{0,2}}"
                      rf"|\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d\d|{_YEAR}[/.-]{_YEAR}", re.I)


def _square_images(doc: fitz.Document) -> Iterator[int]:
    """The images that may be a QR code alone: about square, of a reasonable size."""
    for xref, body in enumerate(read_objects(doc)):
        if "/Subtype/Image" not in body or "/JPXDecode" in body:
            continue
        sides = sorted(map(int, _SIDE_RE.findall(body)))
        if len(sides) == 2 and _MIN_SIDE <= sides[0] and sides[1] <= min(MAX_SIDE, sides[0] * 1.35):
            yield xref


def _read_code(doc: fitz.Document, xref: int) -> str:
    """The content of the QR code an image holds, "" when it holds none."""
    pixels = fitz.Pixmap(doc, xref)
    stencil = pixels.colorspace is None
    if not stencil and pixels.n - pixels.alpha != 1:
        pixels = fitz.Pixmap(fitz.csGRAY, pixels)
    if not stencil and pixels.alpha:
        pixels = fitz.Pixmap(pixels, 0)
    image = np.frombuffer(pixels.samples, np.uint8).reshape(pixels.height, pixels.stride)[:, :pixels.width]
    if stencil:                                     # 255 where it paints
        image = 255 - image
    scale = _GOOD_SIDE / max(image.shape)
    image = cv2.resize(image, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA)
    # The white margin a reader needs is often left to the page.
    image = cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    detector = cv2.QRCodeDetector()
    # White on black: the mask of a code with a transparent background.
    return detector.detectAndDecode(image)[0] or detector.detectAndDecode(255 - image)[0]


def _names_the_invoice(payload: str, text: str) -> bool:
    """A reference of the transfer (lines 10 and 11) is on the page.

    A reference is a word with three digits or more that is not a year or a date:
    "Facture", the payee name or the year are on every invoice of a batch.

    Example:
        >>> code = "BCD\\n002\\n1\\nSCT\\n\\nNOVALIS\\nFR76...\\nEUR12\\n\\n\\nFacture FA-2026-1042"
        >>> _names_the_invoice(code, "Facture n° FA-2026-1042")
        True
        >>> _names_the_invoice(code.replace("FA-2026-1042", "2026"), "Facture 2026")
        False
    """
    for word in " ".join(payload.strip().splitlines()[9:11]).split():
        chars = [c for c in word.lower() if c.isalnum()]
        if sum(c.isdigit() for c in chars) < 3 or len(chars) < 4 or _DATE_RE.fullmatch(word.strip(".,;:()")):
            continue
        # Whole, whatever the spacing: "FA-2026-104" is not in "FA-2026-1042".
        spaced = r"[\W_]*".join(chars)
        if re.search(rf"(?<![^\W_]){spaced}(?![^\W_])", text, re.I):
            return True
    return False


def _kept_codes(doc: fitz.Document, shown: set[Transfer | None]) -> dict[Transfer, str]:
    """Payment codes found in the images of the file and on no page."""
    found: dict[Transfer, str] = {}
    for _, xref in zip(range(MAX_IMAGES), _square_images(doc)):
        try:
            payload = _read_code(doc, xref)
        except Exception:       # a broken image is not a code
            logger.debug("image %d could not be read", xref, exc_info=True)
            continue
        transfer = parse_payment_qr(payload)
        if transfer and transfer not in shown:
            found[transfer] = payload
    return found


def check_kept_payment_qr(pdf_path: str, shown: list[str], text: str) -> list[Flag]:
    """VISUAL_QR_EPC_KEPT_MISMATCH: one flag, the account before the amount.

    Args:
        shown: The content of every QR code a reader sees.
        text: The text of the whole document.

    Example:
        A page with one account, and in the file the unused image of a code that pays
        another one -> critical, details {"qr_iban": "FR76...", "iban": "FR03..."}.
    """
    with fitz.open(pdf_path) as doc:
        if doc.needs_pass or len(doc) > MAX_SCAN_PAGES:     # `shown` stops there
            return []
        codes = _kept_codes(doc, {parse_payment_qr(payload) for payload in shown})
    flags = []
    for payload in codes.values():
        alone = len(codes) == 1 and not any(map(parse_payment_qr, shown))
        flags += [flag for flag in check_payment_qr([(0, payload)], text)
                  if "qr_iban" in flag.details or alone or _names_the_invoice(payload, text)]
    flags.sort(key=lambda flag: "qr_iban" not in flag.details)
    return [Flag(
        severity="critical",    # soft: takes the document out of GENUINE, no further
        code="VISUAL_QR_EPC_KEPT_MISMATCH",
        message=f"In an image kept in the file: {flag.message}",
        details={key: value for key, value in flag.details.items() if key != "page"},
    ) for flag in flags[:1]]
