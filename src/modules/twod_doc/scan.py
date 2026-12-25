"""The 2D-Docs of a PDF or an image file."""


from collections import OrderedDict
import hashlib
import logging
import threading

import cv2
import numpy as np

from src.modules.twod_doc.datamatrix import (
    PIL_AVAILABLE, PYLIBDMTX_AVAILABLE, Image, _datamatrix_candidate_boxes, _drop_qr_code_boxes,
    scan_datamatrix_from_image)
from src.modules.twod_doc.model import HEADER_MARKER, TwoDocData
from src.modules.twod_doc.parsing import parse_twod_doc
from src.render_safety import safe_zoom


# PyMuPDF for PDF page rendering
try:
    import fitz
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False
    fitz = None  # type: ignore


logger = logging.getLogger(__package__)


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
