"""Stylesheets do not restyle each other's pages.

chrome.css and app.css are linked from every page; landing.css, scan.css,
pricing.css, results.css and batch.css each from their own pages only (tests/test_web_pages.py
checks the links).
A class styled in two stylesheets is how the results page once made the
landing's "how it works" cards taller: this test forbids it.
"""
import re
from collections import defaultdict
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "src" / "web" / "static"


def styled_classes(css: str) -> set[str]:
    """The tf-* classes that appear in the selectors of a stylesheet.

    >>> sorted(styled_classes(".tf-a, .tf-b:hover { color: red } @media print { .tf-c { x: 0.5rem } }"))
    ['tf-a', 'tf-b', 'tf-c']
    """
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    selectors = (s for s in re.findall(r"([^{}]+)\{", css) if not s.strip().startswith("@"))
    return {name for selector in selectors for name in re.findall(r"\.(tf-[\w-]+)", selector)}


def test_styled_classes_reads_selectors_only():
    css = "/* .tf-comment */ .tf-a > .tf-b { margin: 0.5rem } @media (max-width: 900px) { .tf-c { x: 1 } }"
    assert styled_classes(css) == {"tf-a", "tf-b", "tf-c"}


def test_each_class_is_styled_in_one_stylesheet():
    owners = defaultdict(list)
    for sheet in sorted(STATIC.glob("*.css")):
        for name in styled_classes(sheet.read_text()):
            owners[name].append(sheet.name)
    shared = {name: sheets for name, sheets in owners.items() if len(sheets) > 1}
    assert shared == {}, f"classes styled in two stylesheets (rename one side): {shared}"
