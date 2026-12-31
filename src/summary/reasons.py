"""
Which findings are shown with the verdict, and in what order.
"""

from collections.abc import Collection

from src.models import Flag, ModuleResult
from src.preview import with_regions_of
from src.summary.sentences import _flag_to_sentence, get_flag_sentence


def _names_change(flag: Flag) -> bool:
    """
    True when the finding gives the value before and after the edit.

    Example:
        "04/11/2026" became "14/11/2026" -> True; "3 revisions saved" -> False
    """
    details = flag.details or {}
    return "new_value" in details or "replacement" in details


def _is_minor(flag: Flag, holding: Collection[str]) -> bool:
    """True for a low finding, unless it holds the verdict: the reader must see why it is not green."""
    return flag.severity == "low" and flag.code not in holding


def _build_bullets(
    grouped: dict[str, list[Flag]],
    module_results: list[ModuleResult],
    lang: str = "en",
    holding: Collection[str] = (),
) -> list[str]:
    """
    Build a concise list of issues found.

    Only shows problems — no positive signals. Keeps it short: the 2 most
    severe findings per theme, one per code. At equal severity, a finding that
    names the changed value comes first; a critical one is always shown.

    Args:
        grouped: Flags grouped by theme.
        module_results: All module results (unused, kept for API compat).
        holding: Codes that hold the verdict (AnalysisResult.holding_codes).

    Returns:
        List of sentences, each one becoming a bullet point in the UI.
        Empty list if no issues (the verdict already says "appears legitimate").
    """
    bullets: list[str] = []

    # Order themes by importance. "signature" IS included: a broken/invalid
    # signature is a real finding the user must see — only the low-severity
    # informational codes (TRUSTED*, UNVERIFIED) are filtered below. (An
    # earlier version silently hid ALL signature findings — audit bug.)
    theme_order = [
        "tampering", "dates", "identity", "origin",
        "security", "signature", "visual", "images", "fonts", "other",
    ]

    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    mentioned_codes: set[str] = set()
    # What a proof of authenticity outweighs is not scored: no bullet either.
    from src.scoring.authenticity import outweighed_codes
    from src.scoring.proofs import MODIFICATION_PROOF_CODES, PROVENANCE_BREAK_CODES
    proof_codes = MODIFICATION_PROOF_CODES | PROVENANCE_BREAK_CODES
    outweighed = outweighed_codes([f for flags in grouped.values() for f in flags])

    for theme in theme_order:
        if theme not in grouped:
            continue

        flags = grouped[theme]

        sorted_flags = sorted(flags, key=lambda f: (
            severity_order.get(f.severity, 4), not _names_change(f)))

        shown = 0
        for flag in sorted_flags:
            # Two changed values are two flags of one code: both are shown.
            if not (flag.severity == "critical" and _names_change(flag)):
                # Max 2 bullets per theme, plus what holds the verdict. Proofs
                # of modification say the same thing: one of them is enough.
                needed = flag.code in holding and not (
                    flag.code in proof_codes and mentioned_codes & set(holding))
                if shown >= 2 and not needed:
                    continue
                if flag.code in mentioned_codes:
                    continue
            # Skip low-severity flags — not worth a bullet
            if _is_minor(flag, holding):
                continue
            # Skip GENUINE-direction flags — positive evidence is presented in
            # the positive-signals section, never as a finding bullet.
            from src.evidence import GENUINE_CODES
            if flag.code in GENUINE_CODES or flag.code in outweighed:
                continue

            sentence = _flag_to_sentence(flag, lang)
            if sentence and sentence not in bullets:
                bullets.append(sentence)
                mentioned_codes.add(flag.code)
                shown += 1

    return bullets


# How many findings the results page shows next to the verdict. Everything
# else stays one click away, in the "see all details" block.
MAX_TOP_REASONS = 4


def _merge_same_sentence(flags: list[Flag]) -> list[Flag]:
    """
    One flag per sentence: a value found at several places is one reason.

    Two findings are the same reason when they read the same in French or in
    English (the page is computed once for both). The first one is kept, with
    the regions of all of them, so every place stays framed on the preview.

    Args:
        flags: Flags sorted most severe first; the order is kept.

    Example:
        [hidden "1 200" (box A), revisions, hidden "1 200" (box B)]
        -> [hidden "1 200" (boxes A and B), revisions]
    """
    groups: list[list[Flag]] = []
    group_of: dict[tuple[str, str], list[Flag]] = {}  # (language, sentence) -> its group
    for flag in flags:
        keys = [(lang, get_flag_sentence(flag, lang)) for lang in ("fr", "en")]
        group = next((group_of[key] for key in keys if key in group_of), None)
        if group is None:
            group = []
            groups.append(group)
        group.append(flag)
        group_of.update((key, group) for key in keys)
    return [with_regions_of(group) for group in groups]


# On an UNVERIFIABLE result the headline already says "scan or photo": these
# findings would only repeat it.
SCAN_RESTATING_CODES = frozenset({
    "COVERAGE_NO_TEXT_LAYER", "IMAGES_IMAGE_ONLY_PDF", "IMAGES_MOSTLY_IMAGE_PDF",
})


def top_reasons(flags: list[Flag], limit: int = MAX_TOP_REASONS,
                band: str | None = None, holding: Collection[str] = ()) -> list[Flag]:
    """
    Pick the few findings worth showing next to the verdict.

    A reader cannot weigh eight findings at once, so the results page shows
    at most `limit` of them and folds the rest away. Returns the Flag objects
    rather than sentences, so the caller can still link each reason to its
    highlighted region on the preview.

    Two kinds of flag are never a "reason":
      - low severity: informational, not worth the reader's first look,
        unless the finding holds the verdict (`holding`);
      - genuine-direction codes (e.g. a valid 2D-Doc signature): they argue
        FOR the document, so listing them as a problem would mislead.

    Args:
        flags: Flags sorted most severe first (what collect_all_flags returns).
            The order is kept, so the result is the most severe findings.
        limit: Maximum number of reasons to return.
        band: The verdict, when it is known.
        holding: Codes that hold the verdict (AnalysisResult.holding_codes).

    Findings with the same sentence count as one (see _merge_same_sentence),
    before the limit, so that the other reasons get a place.

    Returns:
        Up to `limit` flags, most severe first. Empty when nothing qualifies.
        When the limit would leave out every finding that holds the verdict,
        the most severe of them takes the last place.

    Example:
        [critical OVERLAY, high VAT, high SIRET, high IBAN, medium REVISION, low IBAN]
        -> [critical OVERLAY, high VAT, high SIRET, high IBAN]
    """
    # Imported here, like the other users in this file, to avoid an import
    # cycle between summary and evidence at module load time.
    from src.evidence import GENUINE_CODES
    from src.scoring.authenticity import outweighed_codes

    outweighed = outweighed_codes(flags)
    reasons: list[Flag] = []
    for flag in flags:
        if _is_minor(flag, holding):
            continue
        if flag.code in GENUINE_CODES or flag.code in outweighed:
            continue
        if band == "UNVERIFIABLE" and flag.code in SCAN_RESTATING_CODES:
            continue
        reasons.append(flag)

    reasons = _merge_same_sentence(reasons)
    shown = reasons[:limit]
    if any(flag.code in holding for flag in shown):
        return shown
    # None of them explains the verdict: the last place goes to the most severe
    # finding that does. One place only, so the worst findings stay on the page.
    first_holding = [flag for flag in reasons[limit:] if flag.code in holding][:1]
    return shown[:limit - len(first_holding)] + first_holding
