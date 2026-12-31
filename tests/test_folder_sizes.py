"""No folder and no file of src/ grows without a word (issues #334, #559): past its limit, it is split by subject."""
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_MODULES = 18
# src/modules/ holds the packages, and only the modules without helpers.
LIMITS = {"src/modules": 8}
MAX_LINES = 500
# Texts and CSS/JS of the site, and one file barely over: a little room, then they are split too.
LONG_FILES = {
    "src/site/assets.py": 900,
    "src/site/content.py": 700,
    "src/site/guides/pdf_signature.py": 550,
    "src/site/guides/tax_notice.py": 550,
    "src/extractors/ocr.py": 550,
}


def test_no_folder_holds_too_many_modules():
    counts = Counter(path.parent.relative_to(ROOT).as_posix()
                     for path in (ROOT / "src").rglob("*.py") if path.name != "__init__.py")
    assert counts["src/modules"], "no module found: the test looks in the wrong place"
    too_many = {folder: n for folder, n in counts.items() if n > LIMITS.get(folder, MAX_MODULES)}
    assert not too_many


def test_no_file_is_too_long():
    lines = {path.relative_to(ROOT).as_posix(): len(path.read_text(encoding="utf-8").splitlines())
             for path in (ROOT / "src").rglob("*.py")}
    assert LONG_FILES.keys() <= lines.keys(), "a file moved: update LONG_FILES"
    too_long = {name: n for name, n in lines.items() if n > LONG_FILES.get(name, MAX_LINES)}
    assert not too_long
