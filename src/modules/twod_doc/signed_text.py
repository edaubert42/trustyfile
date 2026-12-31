"""
A text written apart from its page, whose words are the ones a valid 2D-Doc signs.

A valid code does not excuse a retyped text (scoring._asks_for_a_check): it signs a few
fields, not the page. But when all the texts written this way are such fields, they are
authentic: many issuers print the name of the customer on a template, last and in another font.

Limit: a signed value written in the place of another one is excused.
"""

import re
from dataclasses import replace

from src.models import Flag, ModuleResult
from src.modules.shared.page_rows import normalize

_CODE = "LAYOUT_VALUE_APART"
_MIN_LENGTH = 5             # a shorter text ("FR", "12") is found in any code
_CIVILITIES = {"m", "mr", "mme", "mlle", "monsieur", "madame", "mademoiselle"}      # "M." on the page, "MR" in the code


def _words(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", normalize(text).replace("œ", "oe"))
    return [word for word in words if word not in _CIVILITIES]


def _is_signed(words: list[str], signed: set[str]) -> bool:
    """Every word of the text is signed, or the whole of it: "01/02/1990" is "01021990" in a code."""
    joined = "".join(words)
    return len(joined) >= _MIN_LENGTH and (joined in signed or set(words) <= signed)


def _all_signed(flag: Flag, signed: set[str]) -> bool:
    """The texts of the finding (layout/typeface.py) are all signed. A check that does not list them is not excused."""
    texts = [words for text in (flag.details or {}).get("written", []) if (words := _words(text))]
    return bool(texts) and all(_is_signed(words, signed) for words in texts)


def explain_signed_text(results: list[ModuleResult]) -> list[ModuleResult]:
    """Lower to "low" the finding about a text that a valid 2D-Doc of the document signs.

    Example:
        "Mme Exemple" written last, the code signs "MME/EXEMPLE/ALICE" -> low
        "14/11/2026" written last, no date in the code -> as before
    """
    values = [value for result in results if result.module == "twod_doc"
              for code in (result.details or {}).get("signed", []) for value in code["values"]]
    signed = {word for value in values for word in (*_words(value), "".join(_words(value)))}
    return [replace(result, flags=[
        replace(flag, severity="low", details={**flag.details, "signed": True},
                message=flag.message + " (a value its 2D-Doc signs)")
        if flag.code == _CODE and _all_signed(flag, signed) else flag for flag in result.flags]) for result in results]
