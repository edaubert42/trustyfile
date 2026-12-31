"""
Which software wrote the bytes of a PDF: its header and the keys of its trailer, against the table of known ones.
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_KEY_RE = re.compile(rb"/([A-Za-z][A-Za-z0-9]*)")
_NUM_RE = re.compile(rb"[+\-0-9.]+")
_DIGITS_RE = re.compile(rb"[0-9]+")
_ALPHA_RE = re.compile(rb"[A-Za-z]+")

_SIGNATURES_PATH = Path(__file__).resolve().parent / "data" / "provenance_signatures.json"

# pdftk writes an empty line after "trailer", old version (2.02) and new one (pdftk-java
# 3.3). Its header bytes are Adobe's and prove nothing alone. iText, which it comes from,
# writes the dictionary on one line.
_PDFTK_TRAILER = b"trailer\n\n<<\n/"


@dataclass
class ObservedSignature:
    """Structural fingerprint read from a PDF's raw bytes."""
    header_magic: str | None            # hex of 2nd-comment bytes, or None
    trailer_keys: tuple[str, ...]       # top-level trailer/xref-dict keys, in order
    has_prev: bool                      # any /Prev present (incremental save)
    pdftk_trailer: bool = False         # a trailer laid out the way pdftk does


def _header_magic(raw: bytes) -> str | None:
    """Hex of the binary bytes on the 2nd comment line after %PDF-x.y, else None."""
    nl = raw.find(b"\n")
    if nl == -1:
        return None
    start = nl + 1
    nl2 = raw.find(b"\n", start)
    if nl2 == -1:
        return None
    line = raw[start:nl2]
    if not line.startswith(b"%"):
        return None
    magic = line[1:].rstrip(b"\r")
    return magic.hex() if magic else None


def _skip_ws(b: bytes, i: int) -> int:
    while i < len(b) and b[i:i + 1].isspace():
        i += 1
    return i


def _skip_value(b: bytes, i: int) -> int:
    """Return the index just past one PDF value starting at/after i."""
    i = _skip_ws(b, i)
    n = len(b)
    if i >= n:
        return i
    c = b[i:i + 1]
    if c == b"/":                                   # name value
        m = _KEY_RE.match(b, i)
        return m.end() if m else i + 1
    if b[i:i + 2] == b"<<":                          # nested dictionary
        depth = 0
        while i < n - 1:
            two = b[i:i + 2]
            if two == b"<<":
                depth += 1; i += 2; continue
            if two == b">>":
                depth -= 1; i += 2
                if depth == 0:
                    return i
                continue
            i += 1
        return i
    if c == b"(":                                   # literal string
        depth = 0
        while i < n:
            ch = b[i:i + 1]
            if ch == b"\\":
                i += 2; continue
            if ch == b"(":
                depth += 1
            elif ch == b")":
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        return i
    if c == b"<":                                   # hex string
        j = b.find(b">", i)
        return j + 1 if j != -1 else n
    if c == b"[":                                   # array
        depth = 0
        while i < n:
            ch = b[i:i + 1]
            if ch == b"[":
                depth += 1
            elif ch == b"]":
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        return i
    m = _NUM_RE.match(b, i)                          # number or indirect ref
    if m:
        # match(string, pos) on a compiled pattern searches in place from pos
        # -- unlike re.match(pattern, b[i:]), it never copies the remaining
        # buffer, so repeated numeric values can't turn parsing quadratic on
        # a crafted large trailer (adversarial-input hardening).
        i = m.end()
        save = i
        i = _skip_ws(b, i)
        m2 = _DIGITS_RE.match(b, i)
        if m2:
            k = _skip_ws(b, m2.end())
            if b[k:k + 1] == b"R":
                return k + 1
        return save
    m = _ALPHA_RE.match(b, i)                        # true / false / null
    return m.end() if m else i + 1


def _dict_body(raw: bytes, start: int) -> bytes | None:
    """Body bytes between the outermost << >> at/after `start`."""
    open_at = raw.find(b"<<", start)
    if open_at == -1:
        return None
    depth = 0
    i = open_at
    while i < len(raw) - 1:
        two = raw[i:i + 2]
        if two == b"<<":
            depth += 1; i += 2; continue
        if two == b">>":
            depth -= 1; i += 2
            if depth == 0:
                return raw[open_at + 2:i - 2]
            continue
        i += 1
    return None


def _parse_dict_keys(body: bytes) -> tuple[str, ...]:
    """Top-level /Name keys of a dict body, in order (values skipped)."""
    keys: list[str] = []
    i, n = 0, len(body)
    while i < n:
        i = _skip_ws(body, i)
        if i >= n:
            break
        if body[i:i + 1] != b"/":
            i += 1
            continue
        m = _KEY_RE.match(body, i)
        if not m:
            i += 1
            continue
        keys.append(m.group(1).decode("latin-1"))
        i = _skip_value(body, m.end())
    return tuple(keys)


def _trailer_body(raw: bytes) -> bytes | None:
    """Dict body of the last classic `trailer`, else the first /Type /XRef object."""
    idx = raw.rfind(b"trailer")
    if idx != -1:
        body = _dict_body(raw, idx)
        if body is not None:
            return body
    xref = raw.find(b"/XRef")
    if xref != -1:
        # step back to the enclosing << that opens this object's dict
        open_at = raw.rfind(b"<<", 0, xref)
        if open_at != -1:
            return _dict_body(raw, open_at)
    return None


def extract_signature(raw: bytes) -> ObservedSignature:
    """Read the structural fingerprint from raw PDF bytes. Never raises."""
    try:
        magic = _header_magic(raw)
        body = _trailer_body(raw)
        keys = _parse_dict_keys(body) if body is not None else ()
        return ObservedSignature(
            header_magic=magic,
            trailer_keys=keys,
            has_prev="Prev" in keys,
            pdftk_trailer=_PDFTK_TRAILER in raw,
        )
    except Exception as exc:  # defensive: extraction must never raise
        logger.warning("provenance: signature extraction failed: %s", exc)
        return ObservedSignature(header_magic=None, trailer_keys=(), has_prev=False)


@dataclass
class Classification:
    """Result of matching an ObservedSignature against the signature table."""
    tool: str | None
    category: str | None
    confidence: float
    matched_features: tuple[str, ...]


def load_signatures() -> dict[str, dict]:
    """Load the curated signature table. Returns {} on any error (fail-open)."""
    try:
        with open(_SIGNATURES_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        logger.warning("provenance: could not load signature table: %s", exc)
        return {}


def _entry_matches(sig: ObservedSignature, entry: dict) -> bool:
    """True iff every required feature of `entry` matches `sig` exactly."""
    for feat in entry.get("required_features", ["header_magic", "trailer_keys"]):
        if feat == "header_magic":
            em = entry.get("header_magic")
            if not em or not sig.header_magic or sig.header_magic != em.lower():
                return False
        elif feat == "trailer_keys":
            ek = tuple(entry.get("trailer_keys", ()))
            if not ek:
                return False
            if entry.get("ordered"):
                if sig.trailer_keys != ek:
                    return False
            elif set(ek) != set(sig.trailer_keys):
                return False
        elif feat == "pdftk_trailer" and not sig.pdftk_trailer:
            return False
    return True


def classify(sig: ObservedSignature, db: dict[str, dict]) -> Classification:
    """Identify the producing tool. Inconclusive on 0 or >1 confident matches."""
    try:
        hits = [(tool, entry) for tool, entry in db.items() if _entry_matches(sig, entry)]
        if len(hits) != 1:                     # 0 = unknown, >1 = ambiguous → fail-open
            return Classification(None, None, 0.0, ())
        tool, entry = hits[0]
        return Classification(tool, entry.get("category"), 1.0,
                              tuple(entry.get("required_features", ())))
    except Exception as exc:  # defensive: classification must never raise
        logger.warning("provenance: classification failed: %s", exc)
        return Classification(None, None, 0.0, ())
