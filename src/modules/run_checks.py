"""Shared helper: run a list of small checks on one file, each apart from the others."""

import logging
from collections.abc import Callable, Iterable

import fitz  # PyMuPDF

from src.models import Flag, ModuleResult

logger = logging.getLogger(__name__)


def finding(code: str, kind: str, found: str, page: int | None = None) -> Flag:
    """One finding. `kind` selects its sentence (src/kind_sentences.py), `found` is quoted in it.

    Without `page`, the value is in the file and on no page.

    Example:
        >>> finding("LAYOUT_VALUE_APART", "order", "4 800,00", 0).details
        {'kind': 'order', 'found': '4 800,00', 'page': 0}
    """
    where = {} if page is None else {"page": page}
    return Flag(severity="high", code=code, message=f"{code} ({kind}): {found[:120]!r}",
                details={"kind": kind, "found": found[:120], **where})


def run_checks(module: str, checks: Iterable[Callable[..., Flag | None]], pdf_data,
               read: Callable[[fitz.Document], object] = lambda doc: doc) -> ModuleResult:
    """Run checks that take a document, or what `read` makes of it, and return a flag or None.

    Never raises: a check that fails is skipped and lowers the confidence.
    """
    flags, confidence = [], 1.0
    try:
        with fitz.open(pdf_data.file_path) as doc:
            content = read(doc)
            for check in checks:
                try:
                    if flag := check(content):
                        flags.append(flag)
                except Exception as exc:  # one check must not silence the others
                    logger.warning("%s: %s failed: %s", module, check.__name__, exc)
                    confidence = 0.5
    except Exception as exc:
        logger.warning("%s: could not read the file: %s", module, exc)
        return ModuleResult(module=module, flags=[], score=100, confidence=0.0)
    return ModuleResult(module=module, flags=flags, score=max(0, 100 - 30 * len(flags)), confidence=confidence)
