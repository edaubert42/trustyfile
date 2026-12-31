"""PDF preview rendering + evidence-region collection (spec 2026-07-21).

Pure PyMuPDF + dataclass code, no web framework involved, so every function
here is directly unit-testable. The website draws its preview through
src/web/documents.py, which calls this module.
"""
import dataclasses
from typing import Iterator

from src.models import AnalysisResult, Flag
from src.render_safety import safe_zoom


BBox = tuple[float, float, float, float]


def _flag_geometry(flag: Flag) -> Iterator[tuple[int, BBox]]:
    """Yield (page_index, bbox) for every usable region ONE flag reports.

    Flags carry geometry in one of three shapes (all display-only, never
    consulted by scoring):
      - flat: details == {..., "page": int, "bbox": (x0,y0,x1,y1), ...}
        (the overlay package's 5 geometry-bearing flags)
      - instances: details == {..., "instances": [{"page": int,
        "bbox": (x0,y0,x1,y1), ...}, ...], ...} (invisible.py, one flag can
        cover several regions)
      - regions: details == {..., "regions": [(page, (x0,y0,x1,y1)), ...]},
        set by with_regions_of() on a reason that stands for several findings;
        it then replaces the two other shapes

    A flag with none of these shapes, or a malformed bbox, yields nothing — never
    raises. This is decoration over an untrusted-input tool's output; it
    must degrade silently, the same posture as every other display path.
    The shape-normalization logic exists exactly once, here.
    """
    details = flag.details or {}
    if "regions" in details:
        yield from details["regions"]
        return
    candidates = details.get("instances")
    if candidates is None:
        candidates = [details] if "bbox" in details else []
    for c in candidates:
        page = c.get("page")
        bbox = c.get("bbox")
        if page is None or bbox is None:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        yield page, (x0, y0, x1, y1)


def with_regions_of(flags: list[Flag]) -> Flag:
    """One flag for several findings that say the same thing: the first, with the regions of all.

    The regions go under their own key: the sentence of a finding may read
    "instances", and must stay the same.

    Args:
        flags: At least one flag.

    Returns:
        The first flag itself when it stands alone or none has a region, else
        a copy with details["regions"] (each region once, in order).

    Example:
        two flags, boxes A and B -> the first flag, regions [A, B]
    """
    regions = list(dict.fromkeys(region for flag in flags for region in _flag_geometry(flag)))
    if len(flags) == 1 or not regions:
        return flags[0]
    return dataclasses.replace(flags[0], details={**(flags[0].details or {}), "regions": regions})


def _iter_geometry(result: AnalysisResult) -> Iterator[tuple[int, BBox]]:
    """Yield (page_index, bbox) for every flag of the result with usable geometry."""
    for module_result in result.modules:
        for flag in module_result.flags:
            yield from _flag_geometry(flag)


# Detail keys that hold an identifier printed on the document. A finding about
# one of them can be pointed at on the page, once the text has been found.
IDENTIFIER_KEYS = ("vat", "iban", "siret", "siren")
MAX_LOCATE_PAGES = 20  # same cap as the upload limit: never scan a huge file


def _normalize(text: str) -> str:
    """Keep letters and digits only, upper-cased.

    Example: "FR40 732 829 320" -> "FR40732829320"
    """
    return "".join(ch for ch in text if ch.isalnum()).upper()


def _find_words_matching(words: list[tuple], target: str) -> BBox | None:
    """Find consecutive words that, glued together, spell `target`.

    A document prints "FR40 732 829 320" as FOUR words, while the finding
    stores "FR40732829320". So from every word, we glue the following words
    one by one and compare; the first exact match wins and its region is the
    union of the words' rectangles.

    Args:
        words: PyMuPDF `page.get_text("words")` rows:
            (x0, y0, x1, y1, text, block_no, line_no, word_no).
        target: The value to find, already normalized (see _normalize).

    Returns:
        (x0, y0, x1, y1) around the matching words, or None.

    Example:
        words "TVA", ":", "FR40", "732", "829", "320" and target
        "FR40732829320" -> the box around the last four words.
    """
    for start in range(len(words)):
        glued = ""
        found = None
        x0 = y0 = float("inf")
        x1 = y1 = float("-inf")
        for word in words[start:]:
            piece = _normalize(word[4])
            if not piece and not (found and word[4] == "€"):
                break  # punctuation only (":"): cannot be inside an identifier
            glued += piece
            x0, y0 = min(x0, word[0]), min(y0, word[1])
            x1, y1 = max(x1, word[2]), max(y1, word[3])
            if glued == target:
                found = (x0, y0, x1, y1)  # and the "€" that may follow an amount
            elif not target.startswith(glued):
                break  # this start cannot lead to the target any more
        if found:
            return found
    return None


def with_located_regions(flags: list[Flag], pdf_path: str) -> list[Flag]:
    """Give text findings (VAT, IBAN, SIRET, wrong total) a region on the page.

    Only the geometry modules (overlay, invisible) know WHERE their finding
    is. A content finding such as "the VAT number is invalid" knows the value
    but not its position, so the results page could not point at it. This
    looks the value up in the page text and returns a COPY of the flag whose
    details carry the region, in the same "instances" shape the geometry
    modules use — so numbering and drawing need no special case.

    Display only: the input flags (and therefore the score and the JSON
    report) are left untouched. Never raises: an unreadable PDF or a value
    that is not found simply leaves the flag as it was.

    Args:
        flags: Flags to display.
        pdf_path: The analysed PDF.

    Returns:
        Same flags, same order; those that could be located are copies with
        details["instances"] = [{"page": int, "bbox": (x0, y0, x1, y1)}].

    Example:
        Flag(code="CONTENT_INVALID_VAT", details={"vat": "FR40732829320"})
        -> same flag + details["instances"] = [{"page": 0, "bbox": (190.9,
           141.2, 273.8, 154.9)}]
    """
    import fitz

    # Which flags need a lookup: no region yet, and an identifier to find.
    targets: dict[int, str] = {}  # position in `flags` -> normalized value
    for index, flag in enumerate(flags):
        if any(True for _ in _flag_geometry(flag)):
            continue
        details = flag.details or {}
        for key in IDENTIFIER_KEYS:
            value = details.get(key)
            if isinstance(value, str) and _normalize(value):
                targets[index] = _normalize(value)
                break
        # A total is a number in the finding: 2205.0, printed "2 205,00 €".
        if flag.code == "ARITH_VISIBLE_TOTALS_MISMATCH" and "gross" in details:
            targets[index] = _normalize(f'{details["gross"]:.2f}')
    if not targets:
        return list(flags)

    found: dict[int, list[dict]] = {}
    try:
        doc = fitz.open(pdf_path)
        try:
            for page_index in range(min(len(doc), MAX_LOCATE_PAGES)):
                words = doc[page_index].get_text("words")
                for index, target in targets.items():
                    bbox = _find_words_matching(words, target)
                    if bbox is not None:
                        found.setdefault(index, []).append({"page": page_index, "bbox": bbox})
        finally:
            doc.close()
    except Exception:
        return list(flags)  # decoration only: keep the page working

    located: list[Flag] = []
    for index, flag in enumerate(flags):
        if index in found:
            details = dict(flag.details or {})
            details["instances"] = found[index]
            flag = dataclasses.replace(flag, details=details)
        located.append(flag)
    return located


def order_reasons(reasons: list[Flag]) -> list[Flag]:
    """Put the reasons that point at a region of the document first.

    The results page numbers its reasons 1, 2, 3... and draws each region's
    number on the preview. With the located reasons first, the boxes on the
    page read 1, 2... with no gap, and the reasons with nothing to point at
    (a metadata or structure finding) come last. Within each group the order
    of `reasons` (most severe first) is kept.

    Example:
        [revisions (no region), overlay (bbox), editor (no region), date (bbox)]
        -> [overlay, date, revisions, editor]
    """
    return sorted(reasons, key=lambda flag: not any(True for _ in _flag_geometry(flag)))


def collect_numbered_boxes(reasons: list[Flag], page_index: int) -> list[tuple[BBox, int]]:
    """Regions of the numbered reasons that sit on the given 0-based page.

    A reason's number is its position in the list (see order_reasons), so
    the "1" drawn on the page is the "1" of the list. A reason covering
    several regions yields one entry per region, all with the same number.

    Example:
        reasons [overlay, VAT (no region)], page 0 holds the overlay's region
        -> [((x0, y0, x1, y1), 1)]
    """
    numbered: list[tuple[BBox, int]] = []
    for number, flag in enumerate(reasons, start=1):
        for page, bbox in _flag_geometry(flag):
            if page == page_index:
                numbered.append((bbox, number))
    return numbered


def collect_evidence_boxes(result: AnalysisResult, page_index: int) -> list[BBox]:
    """Every tamper-region bbox any flag reports for the given 0-based page."""
    return [bbox for page, bbox in _iter_geometry(result) if page == page_index]


def first_flagged_page(result: AnalysisResult) -> int:
    """Lowest 0-based page index any flag has usable geometry for; 0 if none."""
    pages = {page for page, _bbox in _iter_geometry(result)}
    return min(pages) if pages else 0


# Tamper-region box, as drawn on the results-page mockup: a rounded
# frame with a light tint, its number in a disc to its left. Sizes are the
# mockup's pixels at the preview's width (595 pt page -> 521 px, 0.876 px/pt).
# (frame, disc), by colour. The disc is darker: its number is white.
HIGHLIGHT_COLORS = {
    "red": ((0.894, 0.341, 0.180), (0.761, 0.255, 0.047)),    # #e4572e, #c2410c
    "amber": ((0.718, 0.498, 0.0), (0.541, 0.373, 0.0)),      # #b77f00, #8a5f00
}
HIGHLIGHT_PAD = 2.5          # pt, outward: frames the region rather than clipping it
HIGHLIGHT_BORDER = 2.3       # pt (2 px)
HIGHLIGHT_RADIUS = 4.6       # pt (4 px)
HIGHLIGHT_FILL_OPACITY = 0.13


def _draw_box(page, rect, color: str) -> None:
    """Frame a region with a rounded, lightly tinted rectangle."""
    frame, _disc = HIGHLIGHT_COLORS[color]
    page.draw_rect(rect, color=frame, fill=frame, width=HIGHLIGHT_BORDER,
                   fill_opacity=HIGHLIGHT_FILL_OPACITY,
                   radius=min(HIGHLIGHT_RADIUS / max(min(rect.width, rect.height), 1), 0.5))


# Number badge linking a highlighted region to its reason in the list.
BADGE_RADIUS = 11.4    # pt (a 20 px disc)
BADGE_FONT_SIZE = 14.0  # pt (12 px)
BADGE_GAP = 8.0        # pt (7 px) between the disc and the box
BADGE_TEXT_COLOR = (1.0, 1.0, 1.0)


def _draw_number_badge(page, rect, number: int, color: str) -> None:
    """Draw a filled disc carrying `number` beside a highlighted region.

    The disc sits just outside the (already padded) box, vertically centred
    on it, and is pushed back inside the page if the region touches an
    edge: a badge half outside the page would be cut off by the render.

    PyMuPDF notes: `draw_circle` paints a vector disc on the page, and
    `insert_text` writes at a BASELINE point (bottom-left of the text), which
    is why the text is shifted left by half its width and down by about a
    third of the font size to look centred in the disc.
    """
    import fitz
    r = BADGE_RADIUS
    cy = (rect.y0 + rect.y1) / 2
    cy = min(max(cy, page.rect.y0 + r), page.rect.y1 - r)
    # Beside the region, on its own line: sitting on a corner covered the
    # text of the line above. Left side first, as on the mockup; the right
    # side when the left would cover a label ("Date : ") or leave the page.
    # Pushed back inside the page, a disc may then touch its box.
    words = [fitz.Rect(w[:4]) for w in page.get_text("words")]
    sides = (rect.x0 - r - BADGE_GAP, rect.x1 + r + BADGE_GAP)
    cx = min(max(sides[0], page.rect.x0 + r), page.rect.x1 - r)
    for side in sides:
        centre = min(max(side, page.rect.x0 + r), page.rect.x1 - r)
        disc = fitz.Rect(centre - r, cy - r, centre + r, cy + r)
        if not any(disc.intersects(word) for word in words):
            cx = centre
            break
    _frame, fill = HIGHLIGHT_COLORS[color]
    page.draw_circle(fitz.Point(cx, cy), r, color=fill, fill=fill)

    label = str(number)
    text_width = fitz.get_text_length(label, fontname="hebo", fontsize=BADGE_FONT_SIZE)
    baseline = fitz.Point(cx - text_width / 2, cy + BADGE_FONT_SIZE * 0.35)
    page.insert_text(baseline, label, fontname="hebo", fontsize=BADGE_FONT_SIZE,
                     color=BADGE_TEXT_COLOR)


# The small image an account keeps of a document (src/history.py): recognisable, not readable.
# At this zoom an A4 page is 160 px wide and its body text 3 px high. A small page (a ticket)
# is not enlarged to 160 px: its text would become readable.
THUMBNAIL_ZOOM = 160 / 595
THUMBNAIL_BOX = (160, 240)
# A page covered this much by pictures is a scan or a photo, whatever text comes with it.
THUMBNAIL_SCAN_SHARE = 0.5
THUMBNAIL_PICTURE_GREY = (221, 221, 221)


def render_thumbnail(pdf_path: str) -> bytes | None:
    """The first page as a small WebP, 1 to 5 KB, without the highlights of `render_pdf_page`.

    No picture of the page is shown: any may hold a face (an identity card the identity checks
    did not recognise). Each is covered by a grey box, and annotations are not drawn.

    None for a scan (pictures over half of the page, even with a hidden text copy or the footer
    of a scanner app) and for a page without text.
    """
    import fitz
    with fitz.open(pdf_path) as doc:
        page = doc[0]
        if not page.get_text().strip():
            return None
        # get_image_info: where each picture is drawn, inline images and forms included.
        # Its boxes ignore the page rotation, hence rotation_matrix.
        pictures = [fitz.Rect(info["bbox"]) * page.rotation_matrix & page.rect
                    for info in page.get_image_info()]
        pictures = [box for box in pictures if not box.is_empty]
        if sum(box.get_area() for box in pictures) > THUMBNAIL_SCAN_SHARE * page.rect.get_area():
            return None
        zoom = min(THUMBNAIL_ZOOM, THUMBNAIL_BOX[0] / page.rect.width, THUMBNAIL_BOX[1] / page.rect.height)
        matrix = fitz.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=matrix, annots=False)
        # Painted on the pixels, so nothing the file draws can come on top of the box.
        for box in pictures:
            pixmap.set_rect((box * matrix).irect, THUMBNAIL_PICTURE_GREY)
        return pixmap.pil_tobytes(format="WEBP", quality=60)


def render_pdf_page(pdf_path: str, page_num: int = 0, zoom: float = 1.5,
                    boxes: list[BBox] | None = None,
                    numbered: list[tuple[BBox, int]] | None = None,
                    color: str = "red") -> bytes:
    """Render a PDF page as a PNG image, optionally with tamper-region boxes.

    Args:
        pdf_path: Path to the PDF file
        page_num: Page number to render (0-indexed)
        zoom: Zoom factor for resolution (1.5 = 150% size)
        boxes: Optional (x0,y0,x1,y1) PDF-point regions to frame (see
            HIGHLIGHT_* and `_draw_box`, the mockup's style). Drawn on
            the page BEFORE rasterizing, so the zoom matrix scales them
            automatically — no manual coordinate math needed. A malformed
            box is skipped, never raises (display-only decoration over an
            untrusted-input tool's output).
        numbered: Optional (bbox, number) pairs (see collect_numbered_boxes).
            Each gets a numbered disc beside it, drawn AFTER the
            highlights so a neighbouring highlight never covers it. These
            regions are normally also in `boxes`; a pair whose bbox is not
            still gets its badge, just without a highlight under it.
        color: "red" or "amber" (HIGHLIGHT_COLORS), the one of the verdict.

    Returns:
        PNG image bytes
    """
    import fitz
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_num]

        for box in (boxes or []):
            try:
                x0, y0, x1, y1 = (float(v) for v in box)
                rect = fitz.Rect(x0 - HIGHLIGHT_PAD, y0 - HIGHLIGHT_PAD,
                                 x1 + HIGHLIGHT_PAD, y1 + HIGHLIGHT_PAD) & page.rect
                _draw_box(page, rect, color)
            except Exception:
                continue  # one bad box must not blank the whole preview

        for box, number in (numbered or []):
            try:
                x0, y0, x1, y1 = (float(v) for v in box)
                rect = fitz.Rect(x0 - HIGHLIGHT_PAD, y0 - HIGHLIGHT_PAD,
                                 x1 + HIGHLIGHT_PAD, y1 + HIGHLIGHT_PAD) & page.rect
                _draw_number_badge(page, rect, int(number), color)
            except Exception:
                continue  # a badge is decoration: never blank the preview for it

        # Create a matrix for zoom — clamped so a hostile page geometry
        # cannot make the preview allocate a multi-gigabyte buffer.
        z = safe_zoom(page, zoom * 72)
        mat = fitz.Matrix(z, z)

        # Render page to pixmap (image)
        pix = page.get_pixmap(matrix=mat)

        # Convert to PNG bytes
        img_bytes = pix.tobytes("png")
    finally:
        doc.close()
    return img_bytes
