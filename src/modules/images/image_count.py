"""
Too many images for the number of pages, or none at all.
"""

from src.models import Flag
from src.modules.images.embedded_images import ImageInfo, _merge_strips


def check_image_count(images: list[ImageInfo], page_count: int) -> list[Flag]:
    """
    Check if the document has too many or suspicious image patterns.

    A single-page invoice with 20 images is suspicious.
    A document that's mostly one big image might be a scanned/screenshot document.

    Args:
        images: List of images found in document
        page_count: Number of pages in the document

    Returns:
        List of flags for suspicious image counts
    """
    flags = []

    # A page cut into bands is one image, not 138.
    images = _merge_strips(images)

    # Check for excessive images
    images_per_page = len(images) / page_count if page_count > 0 else len(images)

    if images_per_page > 15:
        flags.append(Flag(
            severity="medium",
            code="IMAGES_EXCESSIVE_COUNT",
            message=f"Document has many images ({len(images)} images for {page_count} pages)",
            details={
                "image_count": len(images),
                "page_count": page_count,
                "images_per_page": round(images_per_page, 1),
            }
        ))

    # Check for single large image (possible screenshot/scan of entire page)
    for img in images:
        # If image is close to page size (>90% of page dimensions), might be a full-page scan
        if img.width > 500 and img.height > 700:  # Rough A4 minimum at 72dpi
            # This could be a scanned document - flag as low concern
            pass  # TODO: Implement full-page image detection

    return flags


def check_no_images(images: list[ImageInfo], text_length: int) -> list[Flag]:
    """
    Check if a document that should have images (like an invoice with logo) has none.

    Most legitimate invoices have at least a company logo.

    Args:
        images: List of images found in document
        text_length: Length of text in document

    Returns:
        List of flags for missing images
    """
    flags = []

    # If document has substantial text but no images, it might be suspicious
    # However, many legitimate invoices are text-only, so this is low severity
    if len(images) == 0 and text_length > 500:
        flags.append(Flag(
            severity="low",
            code="IMAGES_NO_IMAGES",
            message="Document has no images (unusual for branded invoices)",
            details={
                "text_length": text_length,
            }
        ))

    return flags
