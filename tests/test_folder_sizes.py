"""No folder of src/ grows without a word (issue #334): past its limit, it is split by subject."""
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_MODULES = 18
# src/ itself has more. src/modules/ holds the packages, and only the modules without helpers.
LIMITS = {"src": 19, "src/modules": 8}


def test_no_folder_holds_too_many_modules():
    counts = Counter(path.parent.relative_to(ROOT).as_posix()
                     for path in (ROOT / "src").rglob("*.py") if path.name != "__init__.py")
    assert counts["src/modules"], "no module found: the test looks in the wrong place"
    too_many = {folder: n for folder, n in counts.items() if n > LIMITS.get(folder, MAX_MODULES)}
    assert not too_many
