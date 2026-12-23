"""A value drawn almost like the others: a difference no eye can see, so nobody chose it.

A designer prints the total in red, in bold, in white on a dark band: it shows.
A black that is 2 % grey, an opacity of 95 %, a letter spacing of 0.05 point,
a black of another colour system: this is what a program does that types the
value again with its own settings.
"""

import re
from collections import Counter

import fitz  # PyMuPDF

from src.models import Flag
from src.modules.acrobat_edit import tokenize
from src.modules.layout.chunks import MAX_CHUNKS, VALUE, from_a_web_page, upright_pages
from src.modules.text_operators import string_bytes
from src.modules.run_checks import finding

CODE = "LAYOUT_VALUE_APART"

_VALUE = re.compile(rf"{VALUE.pattern}|\b\d{{1,2}}[/.]\d{{1,2}}[/.]\d{{4}}\b")
# Added after the document was made, and it says so
_SAID = re.compile(r"\b(?:signe|signé|signature|recu|reçu|pay[eé]e?s?\b|acquitt[eé]e?s?\b|tampon|signed|received|paid)", re.I)
MIN_TEXTS = 12                  # with the usual ink, before another one means anything
MAX_INKS = 20                   # a page with more is a colourful one
ALMOST = 0.17                   # on a scale from 0 (black) to 1
NOBODY_CHOSE = 0.03             # a designer does set a total in #111 or #222 on a page in black: 0.07, 0.13
MIN_OPACITY = 0.85
MAX_BYTES = 500_000             # of page code
MAX_WORDS = 20                  # characters beside the value: "Date d'échéance :"
MAX_LENGTH = 80                 # characters, value included
NEAR = 60                       # points between two texts that follow each other
_SHOW = (b"Tj", b"TJ", b"'", b'"')
_SETTINGS = {b"Tc": "Tc", b"Tw": "Tw", b"Tz": "Tz", b"Ts": "Ts", b"ri": "ri",
             b"g": "ink", b"rg": "ink", b"k": "ink", b"scn": "ink", b"sc": "ink", b"cs": "space"}
# Not a setting, but how the program writes: inside how many saved states, "(text)" or "<74657874>"
_WRITING = ("block", "string")
_LARGEST_UNSEEN = {"Tc": 0.4, "Tw": 1.5, "Ts": 0.5}     # points; more, and it shows


def _is_a_value(text: str) -> bool:
    """True for an amount, an IBAN or a date with its label at most, and nothing that says it was added.

    Examples:
        >>> _is_a_value("Date d'échéance : 28/12/2026")
        True
        >>> _is_a_value("Atelier Vasseur, SARL au capital de 8 000,00 EUR, RCS Lyon")
        False
    """
    return len(text) <= MAX_LENGTH and bool(_VALUE.search(text)) and len(_VALUE.sub("", text)) <= MAX_WORDS and not _SAID.search(text)


def _spans(page: fitz.Page) -> list[dict]:
    if len(page.read_contents() or b"") > MAX_BYTES:
        return []
    return [span | {"text": "".join(chr(char[0]) for char in span["chars"]).strip()} for span in page.get_texttrace()[:MAX_CHUNKS]]


def _ink(span: dict) -> tuple[tuple[float, ...], float]:
    """Colour (red, green, blue) and opacity of a text."""
    return tuple(round(part, 3) for part in span["color"] or ()), round(span["opacity"], 2)


def _looks_like(ink: tuple, usual: tuple) -> bool:
    """True when the eye cannot tell one ink from the other."""
    (color, opacity), (usual_color, _) = ink, usual
    return len(color) == len(usual_color) and opacity >= MIN_OPACITY and all(abs(a - b) <= ALMOST for a, b in zip(color, usual_color))


def _same_row(spans: list[dict], value: dict) -> list[dict]:
    """The other texts on the line of a value."""
    base = value["chars"][0][2][1]
    return [span for span in spans if span is not value and abs(span["chars"][0][2][1] - base) < 2]


def check_almost_same_ink(doc: fitz.Document) -> Flag | None:
    """One value in a black that is not the black of its line.

    Example:
        "Net à payer" in 0 0 0, "1 080,00 €" in 0.01 0.02 0.02 -> Flag(kind="ink")
    """
    for page in upright_pages(doc):
        spans = [span for span in _spans(page) if span["text"] and span["type"] == 0]
        inks = Counter(map(_ink, spans))
        usual, times = inks.most_common(1)[0] if inks else (None, 0)
        if times < MIN_TEXTS or len(inks) > MAX_INKS:
            continue
        heights = [span["chars"][0][2][1] for span in spans]
        for at, span in enumerate(spans):
            ink = _ink(span)
            if ink != usual and inks[ink] <= 2 and _is_a_value(span["text"]) and _looks_like(ink, usual):
                row = _same_row(spans, span)
                gap = max((abs(a - b) for a, b in zip(ink[0], usual[0])), default=0)
                if (gap <= NOBODY_CHOSE or all(_written_last(at, heights))) and row and all(_ink(other) == usual for other in row):
                    return finding(CODE, "ink", span["text"], page.number)
    return None


def _settings(page: fitz.Page) -> list[tuple[dict[str, bytes], int]]:
    """Each text operator of a page: the settings in force, and how many characters it writes."""
    content = page.read_contents() or b""
    if len(content) > MAX_BYTES:
        return []
    # Two bytes a character in a Type0 font, one in the others
    width = {font[4].encode(): 2 if font[2] == "Type0" else 1 for font in page.get_fonts()}
    state, saved, shown, operands = {}, [], [], []
    for token in tokenize(content):
        word = content[token.start:token.end]
        if token.kind != "operator" or re.fullmatch(rb"[-+.\d]+", word):
            operands.append((token.kind, word))
            continue
        if word == b"q":
            saved.append(state)
        elif word == b"Q" and saved:
            state = saved.pop()
        elif word == b"Tf" and len(operands) > 1:
            state = {**state, "font": operands[-2][1][1:]}
        elif word in _SETTINGS:
            name = _SETTINGS[word]
            state = {**state, name: word if name == "ink" else b" ".join(text for _, text in operands)}
        elif word in _SHOW:
            strings = [text for kind, text in operands if kind == "string"]
            size = sum(len(string_bytes(text)) for text in strings)
            written = {"block": b"%d" % len(saved), "string": b"<" if any(text[:1] == b"<" for text in strings) else b"("}
            shown.append((state | written, size // width.get(state.get("font", b""), 1)))
        operands = []
    return shown


def _common_value(at: int, texts: list[tuple[str, dict]]) -> bool:
    """True for a value alone in the style of other texts.

    A program may well open a block of its own for a total in large letters, or
    for a sentence. For one amount like all the others, it has no reason to.
    """
    styles = [(round(span["size"], 1), _ink(span)) for _, span in texts]
    return styles.count(styles[at]) > 3


def _written_last(at: int, heights: list[float]) -> tuple[bool, bool]:
    """Whether the value ends the code of the page, and whether its place is far from the texts written around it.

    A program writes a page from top to bottom. What an editor adds goes at the
    end of the code, wherever it is on the page.

    Example:
        >>> _written_last(3, [100.0, 120.0, 700.0, 300.0])
        (True, True)
    """
    around = heights[max(0, at - 1):at] + heights[at + 1:at + 2]
    return at == len(heights) - 1, any(abs(height - heights[at]) > NEAR for height in around)


def _unseen(name: str, value: bytes) -> bool:
    """True when the setting changes nothing the eye can see; an operand that is no number changes nothing."""
    if name not in _LARGEST_UNSEEN and name != "Tz":
        return True
    try:
        number = float(value or (100 if name == "Tz" else 0))
    except ValueError:
        return False
    return 97 <= number <= 103 if name == "Tz" else abs(number) <= _LARGEST_UNSEEN[name]


def check_settings(doc: fitz.Document) -> Flag | None:
    """One value, among all the texts of a page, is written with a setting of its own.

    Example:
        thirty texts in "0 g", the total in "/ICC cs 0 0 0 scn" -> Flag(kind="setting")
    """
    for page in upright_pages(doc):
        shown, spans = _settings(page), _spans(page)
        letters = [(chr(char[0]), span, char[2][1]) for span in spans for char in span["chars"]]
        shown = [(state, size) for state, size in shown if size]
        if len(shown) < MIN_TEXTS or sum(size for _, size in shown) != len(letters):
            continue                                    # texts drawn by a form, or not drawn
        texts, heights, start = [], [], 0               # what each operator writes, how it looks and where
        for _, size in shown:
            texts.append(("".join(letter for letter, *_ in letters[start:start + size]).strip(), letters[start][1]))
            heights.append(letters[start][2])
            start += size
        usual = Counter(map(_ink, spans)).most_common(1)[0][0]
        web = from_a_web_page(doc)
        for name in ("Tc", "Tw", "Tz", "Ts", "ri", "ink", "space", *_WRITING):
            values = [state.get(name, b"") for state, _ in shown]
            rare = [value for value, times in Counter(values).items() if times == 1]
            if len(set(values)) != 2 or len(rare) != 1:
                continue
            at = values.index(rare[0])
            text, span = texts[at]
            last, elsewhere = _written_last(at, heights)
            if name == "block" and (web or not (last and elsewhere)) or name in ("ink", "string") and not (last or elsewhere):
                continue        # a table cell with a paragraph of its own, a total between two saved states
            if _is_a_value(text) and _unseen(name, rare[0]) and _looks_like(_ink(span), usual) \
                    and (name not in _WRITING or _common_value(at, texts)):
                return finding(CODE, "setting", text, page.number)
    return None


CHECKS = (check_almost_same_ink, check_settings)
