"""
The fonts of a PDF, one entry for each.
"""

import logging
from dataclasses import dataclass

import fitz

from src.modules.shared.font_names import extract_base_font_name

logger = logging.getLogger(__name__)


@dataclass
class FontInfo:
    """
    Information about a font used in the document.

    Attributes:
        name: Font name (e.g., "Arial", "BCDFGH+Helvetica")
        base_name: Font name without subset prefix (e.g., "Helvetica")
        is_subset: Whether font is embedded as subset (has prefix like ABCDEF+)
        is_embedded: Whether font is embedded in the PDF
        pages_used: List of page numbers where this font appears
        usage_count: How many times this font is used
    """
    name: str
    base_name: str
    is_subset: bool = False
    is_embedded: bool = False
    pages_used: list[int] = None
    usage_count: int = 0

    def __post_init__(self):
        if self.pages_used is None:
            self.pages_used = []


def extract_fonts_from_pdf(pdf_path: str) -> list[FontInfo]:
    """
    Extract all fonts used in a PDF file.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of FontInfo objects for each unique font
    """
    fonts_dict = {}  # font_name -> FontInfo

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"Could not open PDF: {e}")
        return []

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]

            # Get fonts used on this page
            # Returns list of tuples: (xref, ext, type, basefont, name, encoding, referencer)
            font_list = page.get_fonts(full=True)

            for font_data in font_list:
                xref, ext, font_type, basefont, name, encoding, referencer = font_data

                # Use basefont or name as the font identifier
                font_name = basefont or name or "Unknown"

                # Extract base name and check if subset
                base_name, is_subset = extract_base_font_name(font_name)

                # Check if font is embedded
                # Embedded fonts usually have ext != "" or are subsets
                is_embedded = bool(ext) or is_subset

                # Add or update font info
                if font_name not in fonts_dict:
                    fonts_dict[font_name] = FontInfo(
                        name=font_name,
                        base_name=base_name,
                        is_subset=is_subset,
                        is_embedded=is_embedded,
                        pages_used=[page_num],
                        usage_count=1,
                    )
                else:
                    if page_num not in fonts_dict[font_name].pages_used:
                        fonts_dict[font_name].pages_used.append(page_num)
                    fonts_dict[font_name].usage_count += 1
    finally:
        # Ensure the doc is closed even if an exception occurs mid-loop
        doc.close()
    return list(fonts_dict.values())
