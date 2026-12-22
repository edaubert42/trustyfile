"""
A payment QR code that stays in the file as an image, and that no page shows.

payment_qr.py reads the codes a reader sees. Whoever replaces the code of an invoice
often leaves the first one in the file: an image nothing draws any more, or the
alternate image a printer uses in place of the one on screen. It still holds the
account and the amount of the first version.

Not proof: a template can carry an old code too.

Not read: a code drawn with lines instead of an image.
"""

import logging
import re
from collections.abc import Iterator

import cv2
import fitz
import numpy as np

from src.models import Flag
from src.modules.payment_qr import Transfer, check_payment_qr, parse_payment_qr
from src.modules.pdf_objects import read_objects
from src.render_safety import MAX_SCAN_PAGES

logger = logging.getLogger(__name__)

# Decoding takes about 30 ms per image: enough for an invoice, not for a photo album.
MAX_IMAGES = 40
MAX_SIDE = 2_000
# The smallest QR code has 21 modules a side. OpenCV needs a few pixels for each.
_MIN_SIDE, _GOOD_SIDE = 21, 400
_SIDE_RE = re.compile(r"/(?:Width|Height) (\d{1,6})\b(?! \d+ R)")


def _square_images(doc: fitz.Document) -> Iterator[int]:
    """The images that may be a QR code alone: about square, of a reasonable size."""
    for xref, body in enumerate(read_objects(doc)):
        sides = sorted(map(int, _SIDE_RE.findall(body))) if "/Subtype/Image" in body else []
        if len(sides) == 2 and _MIN_SIDE <= sides[0] and sides[1] <= min(MAX_SIDE, sides[0] * 1.25):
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
    return cv2.QRCodeDetector().detectAndDecode(image)[0]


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
    flags = check_payment_qr([(0, payload) for payload in codes.values()], text)
    # Invoices made in one go then split can each keep the codes of all the others:
    # same account, other amounts.
    if len(codes) > 1:
        flags = [flag for flag in flags if "qr_iban" in flag.details]
    return [Flag(
        severity="critical",    # soft: takes the document out of GENUINE, no further
        code="VISUAL_QR_EPC_KEPT_MISMATCH",
        message=f"In an image of the file that no page shows: {flag.message}",
        details={key: value for key, value in flag.details.items() if key != "page"},
    ) for flag in flags[:1]]
