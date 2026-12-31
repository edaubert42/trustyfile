"""
Rich Template-Based Summary Generator for trustyfile.

Groups flags by user-facing themes (not modules) and produces a natural-feeling
two-part summary: a short verdict + a multi-sentence explanation.

All template-based — no LLM, free, instant, works offline.

The rest of the code imports what it needs from here (__all__). A new finding
gets its theme in themes.py, and its sentence in the same file of en/ and fr/.
"""

from src.models import AnalysisResult, AnalysisSummary
from src.scoring import collect_all_flags
from src.summary.en import SENTENCE_TEMPLATES
from src.summary.fr import SENTENCE_TEMPLATES_FR
from src.summary.reasons import MAX_TOP_REASONS, SCAN_RESTATING_CODES, _build_bullets, top_reasons
from src.summary.sentences import get_flag_sentence
from src.summary.themes import FLAG_THEME_MAP, _get_dominant_theme, _group_flags_by_theme
from src.summary.verdicts import (
    COVERAGE_VERDICT, COVERAGE_VERDICT_FR, MODIFICATION_VERDICTS, MODIFICATION_VERDICTS_FR,
    NEXT_STEP_FAMILY, NO_TEXT_VERDICT, NO_TEXT_VERDICT_FR, PASSWORD_VERDICT, PASSWORD_VERDICT_FR,
    _build_verdict, _modification_verdict, is_password_protected, next_step_key,
)

__all__ = [
    "AnalysisSummary", "COVERAGE_VERDICT", "COVERAGE_VERDICT_FR", "FLAG_THEME_MAP", "MAX_TOP_REASONS",
    "MODIFICATION_VERDICTS", "MODIFICATION_VERDICTS_FR", "NEXT_STEP_FAMILY", "SCAN_RESTATING_CODES",
    "SENTENCE_TEMPLATES", "SENTENCE_TEMPLATES_FR", "generate_rich_summary", "get_flag_sentence",
    "is_password_protected", "next_step_key", "top_reasons",
]


def generate_rich_summary(result: AnalysisResult, lang: str = "en") -> AnalysisSummary:
    """
    Generate a rich, template-based summary of the analysis.

    This is the main entry point. It produces a verdict (short bold statement)
    and a list of bullet-point findings.

    Args:
        result: The complete analysis result from TrustyFileAnalyzer.
        lang: Language code ("en" or "fr"). Defaults to "en".

    Returns:
        AnalysisSummary with verdict and bullets.

    Example:
        >>> summary = generate_rich_summary(result, lang="fr")
        >>> print(summary.verdict)
        "Ce document semble authentique."
    """
    all_flags = collect_all_flags(result.modules)

    # Group flags by user-facing theme
    grouped = _group_flags_by_theme(all_flags)

    # Find the dominant theme for verdict selection
    dominant_theme = _get_dominant_theme(grouped)

    # Build verdict. Blind documents (coverage gate) get a scan-specific
    # UNVERIFIABLE verdict via explicit code check — see COVERAGE_VERDICT.
    # A doc that ALSO failed extraction (pipeline crash) is a read failure,
    # not a scan, so EXTRACTION_FAILED takes precedence over the scan wording.
    bullets = _build_bullets(grouped, result.modules, lang, result.holding_codes)

    coverage = next((f for f in all_flags if f.code == "COVERAGE_NO_TEXT_LAYER"), None)
    if is_password_protected(all_flags):
        verdict = PASSWORD_VERDICT_FR if lang == "fr" else PASSWORD_VERDICT
    elif (result.risk_level == "UNVERIFIABLE" and coverage
            and not any(f.code == "EXTRACTION_FAILED" for f in all_flags)):
        if (coverage.details or {}).get("scan", True):
            verdict = COVERAGE_VERDICT_FR if lang == "fr" else COVERAGE_VERDICT
        else:
            verdict = NO_TEXT_VERDICT_FR if lang == "fr" else NO_TEXT_VERDICT
    else:
        verdict = (_modification_verdict(result, lang)
                   or _build_verdict(result.risk_level, dominant_theme, lang))

    return AnalysisSummary(verdict=verdict, bullets=bullets)
