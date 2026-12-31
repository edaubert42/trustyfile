"""
Signals 1 and 3: a box painted over a text, and a new value typed on the box or nothing.
"""

import re

import fitz

from src.models import Flag
from src.modules.overlay.annotation_values import _same_value
from src.modules.overlay.geometry import CONTAINMENT_MIN, _box_on_span_row, containment
from src.modules.shared.span_conflict import (
    SIZE_MATCH_FRAC, pair_is_conflict as _pair_is_conflict, amount_token, boxes_disjoint, is_placeholder,
    money_value, same_writing, span_text,
)
from src.modules.shared.values import value_spans

# Font-size tolerance for Signal 3 (cover-and-retype) only. Two texts that
# merely overlap must match within SIZE_MATCH_FRAC (10 %) to count as the same
# field. Signal 3 has stronger evidence binding them — a box painted AFTER the
# original and BEFORE the new text, on the same row — and a forger typing with
# an editor's "add text" tool gets its default size (10 or 12 pt over an 11 pt
# original: 9-17 % off). Measured on the real-tool corpus: retypes over
# LibreOffice / Chromium bases were 13-14 % smaller and slipped through.
COVER_SIZE_MATCH_FRAC = 0.20


def _signal_cover_and_retype(fills: list[dict], spans: list[dict], page_angle: float):
    """Signal 3 — the headline attack: a value covered by a box, retyped on top.

    For each candidate fill F, look for two spans A (painted BEFORE F) and B
    (painted AFTER F) that both sit inside F and hold conflicting values. The
    paint order A.seqno < F.seqno < B.seqno is the smoking gun: the original was
    hidden, then a new value stamped over the box.

    PLACEHOLDER GUARD: if the COVERED span A is a placeholder ("0,00", "XXX"),
    this is a legit template stamping a real value onto scaffolding, not fraud —
    skip it. Returns (hits, consumed_span_ids, consumed_fill_ids); consumed items
    are withheld from Signals 1 and 2 so one event yields one flag.
    """
    hits = []
    consumed_spans: set[int] = set()
    consumed_fills: set[int] = set()

    for f in fills:
        frect = f["rect"]
        fbox = tuple(frect)                # plain tuple for the cheap pre-reject
        inside = [s for s in spans
                  if not boxes_disjoint(s["bbox"], fbox)
                  and containment(fitz.Rect(s["bbox"]), frect) >= CONTAINMENT_MIN]
        under = [s for s in inside if s.get("seqno", 0) < f.get("seqno", 0)]
        over = [s for s in inside if s.get("seqno", 0) > f.get("seqno", 0)]
        found = _find_cover_pair(under, over, page_angle)
        # Embedded-span fallback: the box covers only PART of a wider span (label
        # + amount + currency as one text object, e.g. "Gesamtbetrag: 571,04 €"),
        # so the original never sits fully inside the box. Match a span the box
        # sits WITHIN, comparing the amount portions rather than the whole text.
        if found is None:
            found = _find_embedded_cover_pair(f, frect, over, spans, page_angle)
        if found:
            a, b = found
            hits.append({"fill": f, "under": a, "over": b})
            consumed_fills.add(id(f))
            consumed_spans.add(id(a.get("whole", a)))
            consumed_spans.add(id(b))
    return hits, consumed_spans, consumed_fills


def _find_cover_pair(under: list, over: list, page_angle: float):
    """Standard path: original A and retype B are each fully inside the box."""
    for a in under:
        if is_placeholder(span_text(a)):
            continue                       # covered a placeholder -> benign template fill
        for b in over:
            if _pair_is_conflict(a, b, page_angle, size_frac=COVER_SIZE_MATCH_FRAC):
                return (a, b)
    return None


def _find_embedded_cover_pair(f, frect, over: list, spans: list, page_angle: float):
    """Embedded path: the box sits WITHIN a wider original span. A qualifying
    original A is painted before the box, has the box contained in its bbox, and
    carries an amount that differs from a retyped amount B inside the box, or
    has under the box a value (IBAN, date, name) that B replaces.

    Example:
        "Payable sous 30 jours. IBAN FR76 3000 ..." with a box and another IBAN
        on its second half -> (the letters under the box, the other IBAN)
    """
    if not over:
        return None
    over_amt = [b for b in over if amount_token(span_text(b))]
    fbox = tuple(frect)
    for a in spans:
        if a.get("seqno", 0) >= f.get("seqno", 0) or boxes_disjoint(a["bbox"], fbox):
            continue                       # A must be painted before the box, and be under it
        if not _box_on_span_row(frect, fitz.Rect(a["bbox"])):
            continue                       # the box must sit on A's row, within its width
        for b in over_amt:
            if _amounts_conflict(a, b, page_angle, size_frac=COVER_SIZE_MATCH_FRAC):
                return (a, b)
        hidden = _value_under(a, frect)
        for b in over if hidden else ():
            if _replaces(hidden, b) and same_writing(hidden, b, page_angle, COVER_SIZE_MATCH_FRAC):
                return (hidden, b)
    return None


def _value_under(span: dict, frect: fitz.Rect) -> dict | None:
    """The IBAN, the date or the name that a box hides in a longer line, as a span.

    The value must be hidden whole. A name is only known by its label: the words
    between a colon and the end of the box. A long table cell that runs under the
    white box of the next one is cut anywhere, and has no label there.

    Examples (between brackets: what the box hides):
        "Payable now. IBAN [FR76 3000 4000 0312 3456 7890 143]" -> the IBAN
        "Tenant : [Paul Martin], flat 12"                       -> "Paul Martin"
        "Maintenance of the heating sy[stem and boiler room]"   -> None
    """
    chars = span.get("chars", ())
    text = "".join(chr(char[0]) for char in chars)
    under = [frect.x0 <= (char[3][0] + char[3][2]) / 2 <= frect.x1
             and frect.y0 <= (char[3][1] + char[3][3]) / 2 <= frect.y1 for char in chars]
    found = next(((start, end, kind) for start, end, kind in value_spans(text)
                  if kind != "<amount>" and all(under[start:end])), None)
    if found is None and any(under):
        first, last = under.index(True), len(under) - under[::-1].index(True)
        name = _LABELLED_WORDS.search(text[:last], max(0, text.rfind(":", 0, last)))
        if (name and name.start(1) >= first and not text[last:last + 1].isalnum()
                and not is_placeholder(name[1])
                and len({c for c in name[1].casefold() if c.isalpha()}) > 1):  # "XXXXXX" is a mask
            found = (*name.span(1), "<words>")
    if found is None:
        return None
    start, end, kind = found
    x0, y0, x1, y1 = zip(*(char[3] for char in chars[start:end]))
    return {**span, "chars": chars[start:end], "bbox": (min(x0), min(y0), max(x1), max(y1)),
            "kind": kind, "whole": span}


# ": Paul Martin," -> "Paul Martin". Not "(write your name here)", a guide to be covered.
_LABELLED_WORDS = re.compile(r":\s*([^\W\d_][^\d:()]*[^\W\d_])[^\w()]*$")


def _replaces(hidden: dict, typed: dict) -> bool:
    """True when `typed` is another value of the kind that the box hides.

    Examples:
        "04.03.2026" hidden, "14/12/2026" typed    -> True
        "04/03/2026" hidden, "le 2026-03-04" typed -> False, the same date
        "Paul Martin" hidden, "Paul" typed         -> False, printed again in two pieces
    """
    old, text = span_text(hidden), span_text(typed)
    if hidden["kind"] == "<words>":
        a, b = ("".join(char for char in words.casefold() if char.isalpha()) for words in (old, text))
        return len(b) >= 3 and not any(char.isdigit() for char in text) and a not in b and b not in a
    values = [(start, text[start:end]) for start, end, kind in value_spans(text) if kind == hidden["kind"]]
    if len(values) != 1:
        return False
    start, new = values[0]
    if abs(typed["chars"][start][3][0] - hidden["bbox"][0]) > hidden.get("size", 0.0):
        return False                       # not typed in its place: the next column of a table
    return not _same_value(hidden["kind"], old, new)  # "04/03/26" is "4 mars 2026"


def _amounts_conflict(a: dict, b: dict, page_angle: float,
                      size_frac: float = SIZE_MATCH_FRAC) -> bool:
    """Conflict test on the AMOUNT portion of two spans (for the embedded path).

    True when both spans carry a horizontal, same-size monetary amount, the
    covered (A) amount is a real value (not a placeholder), and the two amounts
    differ NUMERICALLY. Comparing parsed numeric values (via money_value) — not
    whole-span text — is what lets a label-wrapped original ("Gesamtbetrag:
    571,04 €") conflict with a bare retype ("690,25"), while REJECTING dates /
    phone numbers / ids (which money_value returns None for) and treating two
    equal amounts written in different styles ("1.200,00" vs "1 200,00") as the
    SAME value, not a spurious change."""
    at, bt = span_text(a), span_text(b)
    av, bv = money_value(at), money_value(bt)
    if av is None or bv is None:
        return False                       # a non-amount (date/phone/id) never conflicts
    a_tok = amount_token(at)
    if a_tok and is_placeholder(a_tok):
        return False                       # covered a placeholder -> benign scaffolding
    if av == bv:
        return False                       # same value (any styling) = re-stamp, not a change
    return same_writing(a, b, page_angle, size_frac)


def _signal_opaque_fill_over_text(fills: list[dict], spans: list[dict],
                                  consumed_spans: set, consumed_fills: set) -> list[dict]:
    """Signal 1 — an opaque box painted OVER still-present live text.

    A candidate fill F covers a painted span T that was drawn BEFORE it
    (T.seqno < F.seqno) and is still extractable underneath: recoverable hidden
    content. PLACEHOLDER GUARD: a covered placeholder is benign scaffolding, not
    hidden content, so skip it. Fills/spans already claimed by Signal 3 are
    skipped to avoid double-reporting the same event.
    """
    hits = []
    for f in fills:
        if id(f) in consumed_fills:
            continue
        frect = f["rect"]
        fbox = tuple(frect)                # plain tuple for the cheap pre-reject
        for t in spans:
            if id(t) in consumed_spans:
                continue
            if t.get("seqno", 0) >= f.get("seqno", 0):
                continue                   # painted after the box = on top, not hidden
            if boxes_disjoint(t["bbox"], fbox):
                continue                   # nowhere near the box: containment is 0
            if containment(fitz.Rect(t["bbox"]), frect) < CONTAINMENT_MIN:
                continue
            if is_placeholder(span_text(t)):
                continue                   # covered placeholder = benign template scaffolding
            hits.append({"fill": f, "hidden": t})
            break                          # one report per fill is enough
    return hits


def _cover_and_retype_flag(hit: dict, page_num: int, confirmed: bool) -> Flag:
    """Build the cover-and-retype flag, with a value delta when possible.

    `confirmed` picks the code: `OVERLAY_COVER_AND_RETYPE_CONFIRMED` (HARD) iff
    an interactive-editor Producer corroborates the geometry (C2), else the
    plain `OVERLAY_COVER_AND_RETYPE` (SOFT). Exactly one of the two is ever
    emitted for a given hit — never both.
    """
    under_txt = span_text(hit["under"]).strip()
    over_txt = span_text(hit["over"]).strip()
    details = {"page": page_num, "covered": under_txt, "replacement": over_txt,
              "bbox": tuple(hit["fill"]["rect"])}
    old_v, new_v = money_value(under_txt), money_value(over_txt)
    # money_value reads "04/03/2026" as 4 and an IBAN as a huge number
    if any(kind != "<amount>" for text in (under_txt, over_txt) for *_, kind in value_spans(text)):
        old_v = None
    if old_v is not None and new_v is not None:
        delta = new_v - old_v
        details["delta"] = delta
        change_clause = f" (a change of {delta:+,.2f})"
    else:
        change_clause = ""

    base_msg = (f"A value appears to have been covered and retyped on page "
                f"{page_num + 1}: \"{under_txt}\" was hidden and \"{over_txt}\" "
                f"placed over it{change_clause}.")

    if confirmed:
        code = "OVERLAY_COVER_AND_RETYPE_CONFIRMED"
        msg = (base_msg + " The document's Producer/Creator metadata shows it "
               "was saved by an interactive editing tool, corroborating that "
               "this was a manual edit rather than template generation.")
    else:
        code = "OVERLAY_COVER_AND_RETYPE"
        msg = base_msg

    return Flag(severity="critical", code=code, message=msg, details=details)
