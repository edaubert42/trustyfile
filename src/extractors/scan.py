"""Is each page of a PDF a picture and nothing else, as a scanner writes it?"""

import logging
from pathlib import Path

import fitz

logger = logging.getLogger(__name__)

# A page cut into more pieces than this is not looked at (hostile files)
MAX_PIECES = 200


def _is_only_a_picture(page: fitz.Page) -> bool:
    """Whether the page draws one picture, whole or in bands, and nothing else.

    A white box, a line, a letter or a second picture laid on the scan is something a
    scanner does not write: the page may have been changed there.

    Examples:
        a picture of the whole page, or 40 bands side by side -> True
        the same picture under a small one, or under a white box -> False
    """
    # The boxes below ignore the /Rotate of the page, page.rect does not: compare both
    # unturned (in memory only, the file is not saved)
    page.set_rotation(0)
    drawn = page.get_bboxlog()# one (what, box) per drawing, hidden text and notes included
    if not 0 < len(drawn) <= MAX_PIECES:
        return False
    if any(what not in ("fill-image", "fill-imgmask") for what, _ in drawn):
        return False
    if page.get_text():    # letters used as a clip are not in the list of drawings
        return False
    # What shows on the page: a picture may run far off it
    pieces = [fitz.Rect(box) & page.rect for _, box in drawn]
    if not _is_shown_whole(page, pieces):
        return False
    whole = fitz.Rect(pieces[0])
    for number, piece in enumerate(pieces):
        whole |= piece
        # Bands may share a row of pixels. A picture pasted on them is all in common.
        shared = sum(abs((piece & other).get_area())
                     for other in pieces[:number] + pieces[number + 1:] if piece.intersects(other))
        if shared > 0.2 * abs(piece.get_area()):
            return False
    covered = sum(abs(piece.get_area()) for piece in pieces)
    # Side by side, the bands fill one rectangle: a picture added in the margin does not
    return (covered >= 0.95 * abs(whole.get_area())
            and abs((whole & page.rect).get_area()) >= abs(page.rect.get_area()) / 2)


def _is_shown_whole(page: fitz.Page, pieces: list[fitz.Rect]) -> bool:
    """Whether no clip cuts a hole in the pictures: it would show as a white box.

    A scanner may clip a picture to its own rectangle, or to the page; nothing else.
    """
    clips = [path for path in page.get_drawings(extended=True) if path["type"] == "clip"]
    if len(clips) > 2 * MAX_PIECES:
        return False
    for clip in clips:
        items = clip["items"]
        if len(items) != 1 or items[0][0] != "re":
            return False
        box = fitz.Rect(items[0][1]) + (-1, -1, 1, 1)    # a point of rounding
        if not any(box.contains(piece) for piece in pieces):
            return False
    return True


def is_only_pictures(file_path: str | Path) -> bool:
    """Whether every page of the file is a picture and nothing else.

    Args:
        file_path: The PDF on disk.

    Returns:
        False for a page with text (even hidden), a drawing or an annotation, for an
        empty page, and for a file that cannot be read.
    """
    try:
        with fitz.open(file_path) as doc:
            return len(doc) > 0 and all(_is_only_a_picture(page) for page in doc)
    except Exception as exc:
        logger.warning("Scan check failed: %s", exc)
        return False
