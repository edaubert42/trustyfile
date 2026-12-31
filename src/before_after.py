"""
Before/after: the earlier version of a PDF still inside the file, as images.

An editor that saves "incrementally" appends its changes after the original
bytes and ends them with a new ``%%EOF``. Cutting the file at an earlier
``%%EOF`` therefore gives back the document as it was before the edit
(`src/modules/structure/` already does this to diff the text). Here we
render that earlier version, compare it page by page with the submitted one,
and keep the pages that look different, with the regions that changed. The
results page shows them side by side under a draggable bar.

Only a visible difference counts. Many legitimate files carry several
versions that render identically (a linearization stub, an attached XML
invoice, a signature): those get no slider.

Example:
    >>> found = find_recovered_version(data)
    >>> found.version, found.version_count, found.pages
    (1, 2, [0])
    >>> png = render_version_page(data, found.end, 0)   # the original page 1
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

import cv2
import fitz
import numpy as np

from src.modules.shared.pdf_objects import find_eof_positions
from src.render_safety import MAX_SCAN_PAGES, safe_zoom

logger = logging.getLogger(__name__)

# Resolution of the comparison (1.0 = 72 dpi): enough to see a changed digit,
# cheap enough to render every page twice at upload time.
DIFF_ZOOM = 1.0
# A pixel "changed" when its grey level moved by more than this (0-255).
# Renders of the same page are identical, so this only absorbs antialiasing.
PIXEL_THRESHOLD = 40
# Fewer changed pixels than this on a page: treat it as unchanged.
MIN_CHANGED_PIXELS = 6
# Changed pixels closer than this (in diff pixels) merge into one region,
# so a retyped amount is one box, not one box per glyph.
MERGE_DISTANCE = 6
# Regions kept per page, largest first: the slider is for reading, not a heatmap.
MAX_REGIONS = 12
# Versions tried before giving up: a hostile file can hold thousands of %%EOF.
MAX_VERSIONS_TRIED = 8

_WARNINGS_LOCK = threading.Lock()

# A changed region as fractions of the page image: (left, top, width, height),
# each in 0..1. Fractions, not points, so the page can draw them over an
# image of any size, rotated page or not.
Region = tuple[float, float, float, float]


@dataclass(frozen=True)
class RecoveredVersion:
    """
    An earlier version of the document that renders differently.

    Attributes:
        version: Its number, 1 for the oldest (counted on every ``%%EOF``).
        version_count: Number of versions in the file.
        end: Byte offset: ``data[:end]`` is that version.
        pages: 0-based indexes of the pages that look different.
        regions: For each page in `pages`, the regions that changed.
    """

    version: int
    version_count: int
    end: int
    pages: list[int]
    regions: dict[int, list[Region]] = field(default_factory=dict)


def _gray_render(doc: fitz.Document, page_index: int) -> np.ndarray:
    """One page as a 2-D uint8 array (grey levels), at DIFF_ZOOM."""
    page = doc[page_index]
    zoom = safe_zoom(page, DIFF_ZOOM * 72)
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, alpha=False)
    # samples is width*height bytes, row after row (stride may pad a row).
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)
    return image[:, : pix.width]


def changed_regions(before: np.ndarray, after: np.ndarray) -> list[Region] | None:
    """
    Where two renders of a page differ.

    Args:
        before, after: Grey-level renders of the same page in two versions.

    Returns:
        None when the page looks the same. Otherwise the changed regions,
        largest first, at most MAX_REGIONS. A page whose size changed is one
        region covering it all.

    Example:
        Two white 100x100 pages, the second with a black 10x10 square at
        (20, 30): -> [(0.2, 0.3, 0.1, 0.1)]
    """
    if before.shape != after.shape:
        return [(0.0, 0.0, 1.0, 1.0)]

    # absdiff on uint8 does not wrap around, unlike plain subtraction.
    mask = cv2.absdiff(before, after) > PIXEL_THRESHOLD
    if int(mask.sum()) < MIN_CHANGED_PIXELS:
        return None

    # Grow each changed pixel so neighbours touch, then one box per blob.
    kernel = np.ones((MERGE_DISTANCE, MERGE_DISTANCE), np.uint8)
    grown = cv2.dilate(mask.astype(np.uint8), kernel)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(grown)

    height, width = mask.shape
    boxes = []
    for label in range(1, count):  # label 0 is the background
        x, y, w, h, area = (int(v) for v in stats[label])
        boxes.append((area, (x / width, y / height, w / width, h / height)))
    boxes.sort(key=lambda item: item[0], reverse=True)
    return [box for _area, box in boxes[:MAX_REGIONS]]


def _render_old_version(data: bytes, end: int, page_limit: int) -> list[np.ndarray] | None:
    """
    Grey renders of the version ending at `end`, or None when it is not faithful.

    A cut that lands in the middle of the file's own structures (an attached
    e-invoice XML is the usual case) makes MuPDF "repair" the file and read
    text as drawing commands: the page renders blank or garbled, which would
    show as "everything was added". MuPDF reports this through its warning
    buffer, so any warning while opening or rendering rejects the version.
    The buffer is process-wide: the lock keeps two uploads from resetting
    each other's; a warning from an unrelated thread can only reject a
    version (no slider), never accept a broken one.
    """
    with _WARNINGS_LOCK:
        # Reads, then empties: reset_mupdf_warnings() leaves a repeated warning of
        # an earlier file pending, and it would come out as one of this version.
        fitz.TOOLS.mupdf_warnings()
        try:
            doc = fitz.open(stream=data[:end], filetype="pdf")
        except Exception:
            return None
        try:
            if len(doc) == 0:  # a linearization stub, not a version anyone saw
                return None
            renders = [_gray_render(doc, index) for index in range(min(len(doc), page_limit))]
        except Exception:
            return None
        finally:
            doc.close()
        if fitz.TOOLS.mupdf_warnings():
            return None
    return renders


def _compare(old_renders: list[np.ndarray], new: fitz.Document) -> dict[int, list[Region]]:
    """Changed regions of every page present in both versions."""
    found: dict[int, list[Region]] = {}
    for index, before in enumerate(old_renders[: len(new)]):
        try:
            regions = changed_regions(before, _gray_render(new, index))
        except Exception:
            logger.debug("before/after: page %d could not be compared", index, exc_info=True)
            continue
        if regions:
            found[index] = regions
    return found


def find_recovered_version(data: bytes) -> RecoveredVersion | None:
    """
    The oldest earlier version of the PDF that renders differently.

    Never raises: anything unexpected means "no slider".

    Args:
        data: The submitted PDF.

    Returns:
        A RecoveredVersion, or None when the file holds a single version, when
        no earlier version opens cleanly, or when it looks the same.
    """
    try:
        eofs = find_eof_positions(data)
        if len(eofs) <= 1:
            return None
        new = fitz.open(stream=data, filetype="pdf")
    except Exception:
        return None

    try:
        # The oldest faithful version is the original. Later ones (between
        # two edits) are skipped: the slider shows the whole change, from the
        # first saved state to the submitted file.
        for number, end in enumerate(eofs[:-1][:MAX_VERSIONS_TRIED], start=1):
            old_renders = _render_old_version(data, end, min(len(new), MAX_SCAN_PAGES))
            if old_renders is None:
                continue
            regions = _compare(old_renders, new)
            if not regions:
                return None
            return RecoveredVersion(
                version=number,
                version_count=len(eofs),
                end=end,
                pages=sorted(regions),
                regions=regions,
            )
        return None
    except Exception:
        logger.debug("before/after: comparison failed", exc_info=True)
        return None
    finally:
        new.close()


def render_version_page(data: bytes, end: int | None, page_index: int, zoom: float = 2.0) -> bytes:
    """
    One page of one version as PNG, without any highlight.

    Args:
        data: The submitted PDF.
        end: Byte offset of the version (RecoveredVersion.end); None for the
            submitted file itself.
        page_index: 0-based.
        zoom: 2.0 matches the results page's preview.

    Returns:
        PNG bytes. Raises when the page cannot be rendered (the route answers 500).
    """
    doc = fitz.open(stream=data if end is None else data[:end], filetype="pdf")
    try:
        page = doc[page_index]
        scale = safe_zoom(page, zoom * 72)
        return page.get_pixmap(matrix=fitz.Matrix(scale, scale)).tobytes("png")
    finally:
        doc.close()
