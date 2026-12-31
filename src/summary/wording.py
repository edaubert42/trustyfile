"""
The parts of sentences that English and French share.
"""

from src.models import Flag


def _get_converter_name(flag: Flag) -> str:
    """Extract the converter/tool name from flag details, spelled as the file spells it.

    The metadata module matches tools by a lowercase keyword ("ilovepdf");
    the reader should see the name the producer string carries ("iLovePDF").

    Example:
        details {"detected_tool": "ilovepdf", "producer": "iLovePDF"} -> "iLovePDF"
    """
    if not flag.details:
        return "an unknown tool"
    tool = flag.details.get("detected_tool")
    if not tool:
        return flag.details.get("producer", "an unknown tool")
    for field in ("producer", "creator"):
        written = flag.details.get(field) or ""
        start = written.lower().find(tool.lower())
        if start >= 0:
            return written[start:start + len(tool)]
    return tool


def _rewrite_names(flag: Flag) -> tuple[str, str]:
    """Return (engine, stated software) for the two rewrite-engine codes.

    Example:
        details {"engine": "PyMuPDF", "claimed_producer": "Adobe PDF Library 19.8"}
        -> ("PyMuPDF", "Adobe PDF Library 19.8")
    """
    details = flag.details or {}
    engine = details.get("engine") or "a PDF library"
    stated = (details.get("first_writer") or details.get("claimed_producer")
              or details.get("claimed_creator") or "").strip()
    return engine, stated


def _revisions_sentence(edit_count: object, lang: str) -> str:
    """STRUCT_INCREMENTAL_UPDATES as "title : description", plural-aware.

    Example:
        (3, "fr") -> "3 révisions enregistrées dans le fichier : le PDF a été
                      modifié et réenregistré après sa création."
    """
    if lang == "fr":
        if not isinstance(edit_count, int):
            count = "Plusieurs révisions enregistrées"
        elif edit_count == 1:
            count = "1 révision enregistrée"
        else:
            count = f"{edit_count} révisions enregistrées"
        return f"{count} dans le fichier : le PDF a été modifié et réenregistré après sa création."
    if not isinstance(edit_count, int):
        count = "Several revisions"
    elif edit_count == 1:
        count = "1 revision"
    else:
        count = f"{edit_count} revisions"
    return f"{count} saved in the file: the PDF was edited and saved again after its creation."


def _references_sentence(references: list[str] | None, lang: str) -> str:
    """CONTENT_INCONSISTENT_REFERENCES: how many numbers, then the first five by name.

    Sorted because the numbers come from a set: same document, same sentence.

    Example:
        (["INV-2", "INV-1"], "en") -> "The document contains 2 different reference
                                       numbers (INV-1, INV-2), which is suspicious."
    """
    numbers = sorted(references or [])
    names = ", ".join(numbers[:5]) + (", …" if len(numbers) > 5 else "")
    named = f" ({names})" if numbers else ""
    if lang == "fr":
        return (f"Le document contient {len(numbers) or 'plusieurs'} numéros de référence "
                f"différents{named}, ce qui est suspect.")
    return (f"The document contains {len(numbers) or 'multiple'} different reference "
            f"numbers{named}, which is suspicious.")


def _first(flag: Flag) -> dict:
    """The first place a flag points at: the sentence quotes one example.

    Example:
        details {"instances": [{"name": "total", ...}, ...]} -> {"name": "total", ...}
    """
    return flag.details["instances"][0]


def _named(flag: Flag, before: str, after: str) -> str:
    """The name of what the flag points at between its quotes, nothing when it has no name."""
    return f"{before}{flag.details['name']}{after}" if flag.details["name"] else ""


def _count(number, singular: str, plural: str = "") -> str:
    """
    A number with its word, in the singular or the plural.

    Args:
        number: An int, or "?" when the finding does not give it.
        singular: The word for one.
        plural: The word for several; by default the singular plus "s".

    Example:
        _count(1, "jour") -> "1 jour"; _count(3, "day") -> "3 days"
    """
    return f"{number} {singular if number == 1 else plural or singular + 's'}"
