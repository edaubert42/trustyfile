"""Finding DataMatrix codes in an image, and reading them (libdmtx)."""


from dataclasses import dataclass
import logging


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


# PIL for image handling
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    Image = None  # type: ignore

import cv2
import numpy as np


logger = logging.getLogger(__package__)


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
