"""
An online converter that wrote the file under the name of another software, or under none.
"""

from src.models import Flag
from src.modules.provenance.fingerprint import Classification

CONVERTER_CLASSES = frozenset({"online_converter", "consumer_editor"})


def _converter_names(db: dict[str, dict]) -> set[str]:
    """Display names of every converter/editor-class tool in the DB."""
    return {tool.replace("_", " ") for tool, e in db.items()
            if e.get("category") in CONVERTER_CLASSES}


def _known_aliases(cls: Classification, db: dict[str, dict]) -> set[str]:
    """Casefolded producer_aliases declared on the matched entry, if any.

    Some table entries represent a shared structural signature covering
    several real-world tools (e.g. a common backend library) rather than one
    tool with one self-reported name — the entry's key alone (e.g.
    "mupdf_online_converter") never appears in ANY of those tools' own
    Producer strings, so without this a genuinely honest document from one
    of them would be misjudged as a lie. Declared per-entry, not globally,
    so an alias never vouches for a DIFFERENT entry's match.
    """
    entry = db.get(cls.tool, {})
    return {a.casefold() for a in entry.get("producer_aliases", [])}


def build_flags(cls: Classification, producer: str | None,
                creator: str | None, db: dict[str, dict]) -> list[Flag]:
    """Apply the flag decision table. Returns [] unless a converter lied."""
    if cls.tool is None or cls.confidence < 1.0 or cls.category not in CONVERTER_CLASSES:
        return []
    # Spec requires a confident match on BOTH header_magic and trailer_keys
    # before either converter flag may fire — enforced here in code, not
    # left to depend on every future signature-table entry happening to
    # require both features itself. A single-feature match (weaker
    # evidence) must never emit a flag, no matter what the table says.
    if not ({"header_magic", "trailer_keys"} <= set(cls.matched_features)):
        return []
    claimed = f"{producer or ''} {creator or ''}".casefold()
    claimed_squished = claimed.replace(" ", "")
    tool_display = cls.tool.replace("_", " ")

    if not claimed.strip():
        return [Flag(
            severity="high",
            code="PROVENANCE_LAUNDERED",
            message=(f"Structural fingerprint indicates this PDF was rewritten by "
                     f"{tool_display}, but the Producer metadata was removed"),
            details={"structural_tool": cls.tool, "category": cls.category,
                     "matched_features": list(cls.matched_features)},
        )]

    honest = (cls.tool.replace("_", "") in claimed_squished
              or any(name in claimed for name in _converter_names(db))
              or any(alias in claimed for alias in _known_aliases(cls, db)))
    if honest:
        return []

    return [Flag(
        severity="medium",
        code="PROVENANCE_PRODUCER_MISMATCH",
        message=(f"Structural fingerprint indicates this PDF was produced by "
                 f"{tool_display}, which contradicts the stated Producer "
                 f"'{(producer or creator or '').strip()}'"),
        details={"structural_tool": cls.tool, "category": cls.category,
                 "claimed_producer": producer, "claimed_creator": creator,
                 "matched_features": list(cls.matched_features)},
    )]
