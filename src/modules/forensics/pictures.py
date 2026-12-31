"""
The pictures of a PDF that may hold the document, ready to be read pixel by pixel.
"""

import logging
from collections import Counter

import cv2
import fitz
import numpy as np

logger = logging.getLogger(__name__)

# Minimum image size (in pixels) to bother analyzing
# Small icons/logos don't have enough data for meaningful ELA
MIN_IMAGE_WIDTH = 200
MIN_IMAGE_HEIGHT = 200

# A picture on a page of text: from this part of the page on, it may hold the document
DOCUMENT_SHARE = 0.25
TEXT_PAGE = 100  # letters outside a hidden OCR layer: the page has a text of its own

ELA_MAX_IMAGE_PIXELS = 25_000_000   # Never imdecode anything bigger (memory safety)


def _document_widths(page: fitz.Page) -> set[int] | None:
    """Pixel widths of the pictures that may hold the document; None: all of them.

    On a page that has its own text, ELA takes the flat colours of a logo, a banner or
    a stamp for a retouch, so only the large pictures are read. Pictures of one width
    count together: a scan is often cut into bands.

    Example:
        an invoice with a logo -> set()
        a scan with its hidden OCR text -> None
    """
    letters = sum(len(span["chars"]) for span in page.get_texttrace() if span["type"] != 3)
    if letters < TEXT_PAGE:
        return None
    shares: Counter[int] = Counter()
    for picture in page.get_image_info():       # its boxes ignore the rotation of the page
        box = fitz.Rect(picture["bbox"]) * page.rotation_matrix
        shares[picture["width"]] += abs(box & page.rect) / abs(page.rect)
    return {width for width, share in shares.items() if share >= DOCUMENT_SHARE}


def extract_images_as_arrays(pdf_path: str) -> list[dict]:
    """
    Extract raster images from a PDF as numpy arrays for forensic analysis.

    Only extracts images large enough for meaningful analysis.
    Skips vector graphics, tiny icons and the logos of a page of text.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of dicts with keys: image (np.ndarray), page (int), xref (int)
    """
    images = []

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"Could not open PDF for forensics: {e}")
        return []

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)
            document_widths = _document_widths(page) if image_list else None

            for img_data in image_list:
                xref = img_data[0]
                try:
                    # Extract raw image bytes from PDF
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    width = base_image["width"]
                    height = base_image["height"]

                    # Skip images too small for ELA
                    if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                        continue
                    if document_widths is not None and img_data[2] not in document_widths:
                        continue

                    # Skip images too large to decode safely: dimensions come
                    # from the (attacker-controlled) PDF, and imdecode would
                    # allocate width*height*3 bytes before we could react.
                    if width * height > ELA_MAX_IMAGE_PIXELS:
                        logger.info(
                            "Skipping oversized image xref=%d (%dx%d) for ELA",
                            xref, width, height,
                        )
                        continue

                    # Decode bytes into numpy array (OpenCV format)
                    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

                    if image is not None:
                        images.append({
                            "image": image,
                            "page": page_num + 1,
                            "xref": xref,
                        })
                except Exception as e:
                    logger.warning(f"Could not extract image xref={xref}: {e}")
                    continue
    finally:
        # Always close the doc, even if an exception escapes the loop above
        doc.close()

    return images
