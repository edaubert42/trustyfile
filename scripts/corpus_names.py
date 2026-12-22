"""Keep the names of the private corpus documents out of this public repository.

samples/ holds real documents and never leaves the machine, but their file
names carry personal names, and a test or a commit message can quote one. So:

- the tests identify a document by `sample_key`, the start of its SHA-256;
- this script fails when a tracked file, a commit message or the text of a
  pull request contains one of those names. It says where, never which name:
  the CI logs are public too.

Private: the files directly inside samples/<folder>/. Deeper folders hold
public downloads and files made by our own scripts.

    python scripts/corpus_names.py [samples folder] [base commit]

With a base commit, the messages of the commits since then are read too, and
the pull request text given in the PR_TEXT environment variable. Standard
library only: the CI job runs it without installing anything.
"""

import hashlib
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

KEY_LENGTH = 12
# Below this a name without its extension is an ordinary word or number.
MIN_STEM_LENGTH = 10
# Names that say nothing about anyone: used as they are in the code, or files
# the operating system adds to a folder.
GENERIC_NAMES = frozenset({
    "code.pdf", "demo_suspicious.pdf", "id.pdf", "notice.pdf",
    "technical_spec.pdf", "test.pdf", "test_taxes.pdf",
    ".DS_Store", "Thumbs.db", "desktop.ini",
})


def sample_key(path: str) -> str:
    """The name the tests give a corpus document: the start of its SHA-256.

    Example:
        sample_key("samples/legitimate/some invoice.pdf") -> "2e999652a2a3"
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:KEY_LENGTH]


def _fold(text: str) -> str:
    """Same text whatever its case and the way its accents are stored."""
    return unicodedata.normalize("NFC", text).casefold()


def private_names(samples: Path) -> set[str]:
    """Names to look for: each private file, with and without its extension.

    Example:
        samples/legitimate/Bail Dupont 2024.pdf ->
        {"bail dupont 2024.pdf", "bail dupont 2024"}
    """
    names = set()
    for path in samples.glob("*/*"):
        if not path.is_file() or path.name in GENERIC_NAMES or ":" in path.name:
            continue   # ":" = the Zone.Identifier files Windows adds
        names.add(_fold(path.name))
        if len(path.stem.strip()) >= MIN_STEM_LENGTH:
            names.add(_fold(path.stem.strip()))
    return names


def lines_naming(names: set[str], text: str) -> list[int]:
    """Numbers of the lines that contain one of the names, from 1."""
    text = _fold(text)
    found = [name for name in names if name in text]
    if not found:
        return []
    return [n for n, line in enumerate(text.splitlines(), 1)
            if any(name in line for name in found)]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True,
                          encoding="utf-8", errors="replace").stdout


def find_leaks(names: set[str], base: str | None = None) -> list[str]:
    """Every place that names a private document, as "file:line"."""
    leaks = []
    for file in filter(None, _git("ls-files", "-z").split("\0")):
        if lines_naming(names, file):
            leaks.append("the path of a tracked file")
        if os.path.isfile(file):   # not a link to a folder, not a deleted file
            text = Path(file).read_text(encoding="utf-8", errors="ignore")
            leaks += [f"{file}:{line}" for line in lines_naming(names, text)]
    if base:
        for commit in _git("rev-list", f"{base}..HEAD").split():
            if lines_naming(names, _git("show", "-s", "--format=%B", commit)):
                leaks.append(f"message of commit {commit[:9]}")
        if lines_naming(names, os.environ.get("PR_TEXT", "")):
            leaks.append("title or description of the pull request")
    return leaks


def main(argv: list[str]) -> int:
    samples = Path(argv[0] if argv else "samples")
    names = private_names(samples)
    if not names:   # nothing to compare with must never read as "no leak"
        print("No private document found: the check cannot run.")
        return 2
    leaks = find_leaks(names, argv[1] if len(argv) > 1 else None)
    for leak in leaks:
        print(f"Names a private corpus document: {leak}")
    print(f"{len(leaks)} place(s) name a private corpus document.")
    return 1 if leaks else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
