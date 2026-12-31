"""
The images of a PDF, and the pages that a print driver cut into bands.
"""

import logging
from dataclasses import dataclass

import fitz

logger = logging.getLogger(__name__)


@dataclass
class ImageInfo:
    """
    Information about an image embedded in the PDF.

    Attributes:
        xref: PDF object reference
        page: Page number where image appears
        width: Image width in pixels
        height: Image height in pixels
        colorspace: Color space (RGB, CMYK, Gray, etc.)
        bpc: Bits per component (8, 16, etc.)
        filter: Compression filter (DCTDecode=JPEG, FlateDecode=PNG/ZIP, etc.)
        strip_group: Set when the image is one band of a page cut into strips
            (see _strip_groups); every band of one page shares the same value
    """
    xref: int
    page: int
    width: int
    height: int
    colorspace: str = "Unknown"
    bpc: int = 8
    filter: str = "Unknown"
    strip_group: str | None = None


# A print driver can cut one scanned page into many horizontal bands
# (investigation doc 2: 138 bands). Each band then looked like an image of its
# own: "too many images".
STRIP_MIN_COUNT = 5            # bands needed to call it a cut-up page
STRIP_MIN_HEIGHT_FRAC = 0.3    # share of the page height the bands must cover
STRIP_MAX_GAP = 2.0            # points allowed between two consecutive bands


def _strip_groups(page) -> set[int]:
    """Xrefs of the images that tile one column of the page as stacked bands.

    Bands share the same left and right edges (to the point), follow each
    other with no gap, and together cover a good part of the page height.

    Example:
        138 images, each 595 pt wide and 6.1 pt tall, from y=0 to y=842
        -> all 138 xrefs; a logo and a signature image -> empty set
    """
    columns: dict[tuple[int, int], list] = {}
    for info in page.get_image_info(xrefs=True):
        if not info.get("xref"):
            continue
        rect = fitz.Rect(info["bbox"])
        columns.setdefault((round(rect.x0), round(rect.x1)), []).append((rect, info["xref"]))
    banded: set[int] = set()
    for bands in columns.values():
        bands.sort(key=lambda band: band[0].y0)
        run = [bands[0]]
        for band in bands[1:] + [None]:
            if band is not None and band[0].y0 - run[-1][0].y1 <= STRIP_MAX_GAP:
                run.append(band)
                continue
            height = run[-1][0].y1 - run[0][0].y0
            if len(run) >= STRIP_MIN_COUNT and height >= STRIP_MIN_HEIGHT_FRAC * page.rect.height:
                banded.update(xref for _, xref in run)
            run = [band] if band is not None else []
    return banded


def extract_images_from_pdf(pdf_path: str) -> list[ImageInfo]:
    """
    Extract information about all images in a PDF.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of ImageInfo objects
    """
    images = []

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"Could not open PDF: {e}")
        return []

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]

            # Get images on this page
            # Returns list of tuples: (xref, smask, width, height, bpc, colorspace, alt, name, filter, referencer)
            image_list = page.get_images(full=True)
            banded = _strip_groups(page) if len(image_list) >= STRIP_MIN_COUNT else set()

            for img_data in image_list:
                xref = img_data[0]
                width = img_data[2]
                height = img_data[3]
                bpc = img_data[4]
                colorspace = img_data[5]
                img_filter = img_data[8] if len(img_data) > 8 else "Unknown"

                images.append(ImageInfo(
                    xref=xref,
                    page=page_num,
                    width=width,
                    height=height,
                    colorspace=colorspace,
                    bpc=bpc,
                    filter=img_filter,
                    strip_group=f"page {page_num}" if xref in banded else None,
                ))
    finally:
        # Ensure doc is closed even if an exception occurs mid-loop
        doc.close()

    return images


def _merge_strips(images: list[ImageInfo]) -> list[ImageInfo]:
    """Replace the bands of each cut-up page by one image (their heights summed).

    Example:
        138 bands of 1654x40 px on page 0 -> one 1654x5520 px image on page 0
    """
    merged: list[ImageInfo] = []
    groups: dict[str, list[ImageInfo]] = {}
    for img in images:
        if img.strip_group is None:
            merged.append(img)
        else:
            groups.setdefault(img.strip_group, []).append(img)
    for bands in groups.values():
        first = bands[0]
        merged.append(ImageInfo(
            xref=first.xref, page=first.page, width=first.width,
            height=sum(b.height for b in bands), colorspace=first.colorspace,
            bpc=first.bpc, filter=first.filter,
            strip_group=first.strip_group,
        ))
    return merged
