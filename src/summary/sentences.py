"""
The sentence of a finding, in English or in French.
"""

from src.models import Flag
from src.summary.en import SENTENCE_TEMPLATES
from src.summary.fr import SENTENCE_TEMPLATES_FR


def _flag_to_sentence(flag: Flag, lang: str = "en") -> str:
    """
    Convert a single flag into a human-readable sentence.

    Uses the template if available, otherwise falls back to flag.message.

    Args:
        flag: A Flag object.
        lang: Language code ("en" or "fr").

    Returns:
        A sentence describing the finding.
    """
    templates = SENTENCE_TEMPLATES_FR if lang == "fr" else SENTENCE_TEMPLATES
    template_fn = templates.get(flag.code)
    if template_fn:
        try:
            return template_fn(flag)
        except (KeyError, TypeError, AttributeError):
            # If the template fails (missing details key, etc.), fall back
            pass
    # Fallback: use the flag's own message
    return flag.message


def get_flag_sentence(flag: Flag, lang: str = "en") -> str:
    """
    Return a translated human-readable sentence for a single flag.

    Public wrapper around _flag_to_sentence(), intended for use by the UI.

    Args:
        flag: A Flag object from any analysis module.
        lang: Language code ("en" or "fr"). Defaults to "en".

    Returns:
        A translated sentence, or flag.message as fallback.
    """
    return _flag_to_sentence(flag, lang)
