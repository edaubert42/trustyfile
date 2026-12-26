"""Every kind of finding a check can return has a sentence in both languages."""

import re
from pathlib import Path

import pytest

from src.kind_sentences import SENTENCES, THEMES
from src.models import Flag
from src.summary import get_flag_sentence

MODULES = Path(__file__).resolve().parent.parent / "src" / "modules"
_CALL = re.compile(r'\bfinding\(\s*CODE,\s*"([a-z_]+)"')


@pytest.mark.parametrize("package", ["coherence", "layout", "readings"])
def test_every_kind_has_a_sentence(package):
    found = {kind for path in (MODULES / package).glob("*.py") for kind in _CALL.findall(path.read_text("utf-8"))}
    known = {kind for kinds in SENTENCES.values() for kind in kinds}
    assert found and found <= known


def test_sentences_quote_the_document_in_both_languages():
    values = {"found": "CCC", "declared": "DDD"}
    assert SENTENCES.keys() == THEMES.keys()
    for code, kinds in SENTENCES.items():
        for kind, texts in kinds.items():
            shown = [get_flag_sentence(Flag("high", code, "the raw message", {"kind": kind, **values}), lang)
                     for lang in ("en", "fr")]
            assert shown[0] != shown[1] and "the raw message" not in shown, (code, kind)
            assert [{v for v in values.values() if v in text} for text in shown][0] == \
                   {v for v in values.values() if v in shown[1]}, (code, kind, texts)
