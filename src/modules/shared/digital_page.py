"""
Is a page written by a program, or is it the photo of a paper?
"""

import fitz  # PyMuPDF

FULL_PAGE_IMAGE_AREA_RATIO = 0.6  # image bbox / page area at/above which a page reads as a scan


def _is_digital_native_page(file_path: str, page_index: int) -> bool:
    """True if the page has NO full-page raster image — i.e. it was digitally
    typeset, not scanned or photographed.

    Used to decide whether an embedded MRZ text layer is trustworthy for
    deterministic ICAO checksums: a scan's OCR text layer is not (OCR confuses
    0/O, 5/S…), but a digitally-typed MRZ is exact. Fails closed (returns False
    → caller uses the OCR path) on any error or out-of-range page.
    """
    try:
        with fitz.open(file_path) as doc:
            if page_index < 0 or page_index >= doc.page_count:
                return False
            page = doc[page_index]
            page_area = abs(page.rect.width * page.rect.height)
            if page_area <= 0:
                return False
            # Keys on the largest SINGLE image bbox, not the union of all
            # images. A tiled scan or a sub-threshold photo carrying an OCR
            # text-layer MRZ could slip through as "digital-native" and get
            # deterministic checksums run on OCR text — bounded to SOFT
            # (SUSPICIOUS, never a hard veto) by design; revisit with union
            # coverage if a real FP surfaces.
            for info in page.get_image_info():
                bbox = fitz.Rect(info["bbox"])
                if abs(bbox.width * bbox.height) >= FULL_PAGE_IMAGE_AREA_RATIO * page_area:
                    return False
        return True
    except Exception:
        return False
