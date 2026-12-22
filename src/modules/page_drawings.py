"""
What a second program draws on the lines of a page (called by page_writers).

A value can be changed without typing anything: a stroke that turns a 3 into an 8, a white
patch over a word, an account number pasted as a picture. All of them have the height of a
line. Two kinds:
- a cover, over a text, in the colour of what is under it: it hides without being seen;
- ink, over a text, or after a digit or a label ("IBAN :").

Not proof, and silent for what software honestly draws on a finished page:
- a logo, a signature, a stamp, a barcode: higher than a line. Shapes that touch each other
  count as one, so a logo made of a hundred small shapes is a logo;
- an icon, a bullet, a tick, before a text;
- a rule, a frame, a highlight, a black box: they show, and hide nothing in secret.
"""

import re
from collections import Counter
from collections.abc import Iterable
from typing import NamedTuple

import fitz

# More shapes than that is an artwork, not a value: the caller does not go further.
MAX_SHAPES = 200
# Compared to the height of the text.
_LINE_HEIGHT = 1.7
# In points: two shapes that touch, and a picture that follows its label.
_TOUCH, _CLOSE = 2.0, 30.0
_WHITE = (1.0, 1.0, 1.0)
_SIGNED_RE = re.compile(r"\b(?:signature|sign[ée]|visa|paraphe|cachet|tampon|bon pour|stamp)", re.IGNORECASE)

Box = tuple[float, float, float, float]


class Drawing(NamedTuple):
    """A path or an image, which has no colour. `plain`: a rectangle or a straight line."""
    bbox: Box
    colour: tuple[float, ...] = ()
    opacity: float = 1.0
    plain: bool = False


def drawings(page: fitz.Page) -> Counter[Drawing]:
    """Everything the page draws, texts and empty frames aside, in the order of the page."""
    found: Counter[Drawing] = Counter()
    for path in page.get_drawings():
        shapes, stroke = {item[0] for item in path["items"]}, path["type"] == "s"
        if stroke and shapes <= {"re", "qu"}:
            continue
        kind, half = ("stroke_opacity", (path.get("width") or 0) / 2) if stroke else ("fill_opacity", 0)
        opacity = path.get(kind)
        x0, y0, x1, y1 = path["rect"]
        found[Drawing(
            (round(x0 - half, 1), round(y0 - half, 1), round(x1 + half, 1), round(y1 + half, 1)),
            tuple(round(part, 2) for part in path.get("color" if stroke else "fill") or (0, 0, 0)),
            round(1.0 if opacity is None else opacity, 2),
            shapes <= {"re", "qu"} or stroke and shapes == {"l"} and len(path["items"]) == 1)] += 1
    found.update(Drawing(tuple(round(side, 1) for side in image["bbox"])) for image in page.get_image_info())
    return found


def _turned(bbox: Box, direction: tuple[int, int]) -> Box:
    """The box seen in the direction the text is read: start, top, end, bottom.

    Example:
        >>> _turned((10, 700, 22, 760), (0, -1))
        (-760, 10, -700, 22)
    """
    (dx, dy), (x0, y0, x1, y1) = direction, bbox
    start, end = sorted((dx * x0 + dy * y0, dx * x1 + dy * y1))
    top, bottom = sorted((dx * y0 - dy * x0, dx * y1 - dy * x1))
    return start, top, end, bottom


def _gaps(one: Box, other: Box) -> tuple[float, float]:
    """The space between two boxes, along the line and across. Negative: they overlap."""
    return max(one[0] - other[2], other[0] - one[2]), max(one[1] - other[3], other[1] - one[3])


def _is_rule(shape: Drawing) -> bool:
    """A rule, an underline, the side of a table cell."""
    width, height = shape.bbox[2] - shape.bbox[0], shape.bbox[3] - shape.bbox[1]
    return min(width, height) <= _TOUCH and max(width, height) >= 5 * _TOUCH


def _groups(shapes: Iterable[Drawing]) -> list[list[Drawing]]:
    """The shapes that touch each other, together."""
    groups: list[list[Drawing]] = []
    for shape in shapes:
        near = [group for group in groups if any(max(_gaps(shape.bbox, other.bbox)) <= _TOUCH for other in group)]
        groups = [group for group in groups if group not in near] + [[shape, *(one for group in near for one in group)]]
    return groups


def union_box(boxes: Iterable[Box]) -> Box:
    """The smallest box around all of them."""
    x0, y0, x1, y1 = zip(*boxes)
    return min(x0), min(y0), max(x1), max(y1)


def _under(box: Box, ground: list[Drawing]) -> tuple[float, ...]:
    """The colour the page has there: the one of a table row, or white."""
    return next((shape.colour for shape in reversed(ground) if shape.plain and shape.opacity > 0.95
                 and shape.bbox[0] - 1 <= box[0] and shape.bbox[1] - 1 <= box[1]
                 and box[2] <= shape.bbox[2] + 1 and box[3] <= shape.bbox[3] + 1), _WHITE)


def _is_cover(shape: Drawing, ground: list[Drawing]) -> bool:
    """It hides what is under it, and does not show."""
    if not shape.colour or shape.opacity < 0.7:
        return False
    return any(len(shape.colour) == len(colour) and max(abs(a - b) for a, b in zip(shape.colour, colour)) < 0.05
               for colour in (_WHITE, _under(shape.bbox, ground)))


def _changes(covers: bool, inks: bool, box: Box, text: str, place: Box) -> bool:
    """A group of shapes can change what this text says."""
    along, across = _gaps(box, place)
    width, height, line = box[2] - box[0], box[3] - box[1], place[3] - place[1]
    if -across < min(height, line) / 2 or height > _LINE_HEIGHT * line:
        return False
    if along < -1:
        return covers or inks
    reach = _CLOSE if width > 2 * line else max(_TOUCH, line / 2)
    return inks and box[0] > place[0] and along <= reach and text.rstrip()[-1:] in tuple("0123456789.,:")


def drawn_on_lines(added: Iterable[Drawing], ground: list[Drawing],
                   lines: list[tuple[str, list[tuple[str, Box]]]], direction: tuple[int, int]) -> list[tuple[str, Box]]:
    """The lines of the page changed by a drawing, and the box of this drawing.

    Args:
        added: What the second program draws.
        ground: What the first one had drawn.
        lines: The lines of the page: their text, then each part of it and its place, as `_turned` gives it.
        direction: Of the text, (1, 0) on most pages.

    Example:
        A white patch on "69003 Lyon" -> [("69003 Lyon", (166.6, 207.2, 168.6, 213.7))].
    """
    found = []
    for group in _groups(shape for shape in added if not _is_rule(shape)):
        bbox = union_box(shape.bbox for shape in group)
        box = _turned(bbox, direction)
        others = [shape for shape in group if not _is_cover(shape, ground)]
        covers = len(others) < len(group)
        for text, parts in lines:
            # A box in another colour, wider than a letter, shows: a highlight, a value hidden openly.
            wide = box[2] - box[0] > parts[0][1][3] - parts[0][1][1]
            inks = any(shape.opacity >= 0.7 and not (shape.plain and wide) for shape in others) \
                and not _SIGNED_RE.search(text)
            if any(_changes(covers, inks, box, part, place) for part, place in parts):
                found.append((text, bbox))
                break
    return found
