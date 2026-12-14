"""Guards for the legal notice and privacy pages (src/site/legal.py).

Each legal path must have its generated file, a Caddy route and a footer link;
titles and descriptions must fit the SERP budget; the notice must name the host.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.site import chrome, legal, render

ROOT = Path(__file__).resolve().parent.parent

ALL_PAGES = [(lang, page) for lang, pages in legal.LEGAL_PAGES.items() for page in pages]


def _all_paths() -> list[tuple[str, str]]:
    return [(lang, path) for lang, paths in chrome.LEGAL_PATHS.items() for path in paths.values()]


def test_every_language_has_both_legal_pages():
    for lang in ("fr", "en"):
        assert {p.key for p in legal.LEGAL_PAGES[lang]} == set(chrome.LEGAL_PATHS[lang])


@pytest.mark.parametrize(("lang", "path"), _all_paths())
def test_legal_path_has_its_generated_file(lang, path):
    generated = ROOT / "public" / "legal" / f"{path.lstrip('/')}.html"
    assert generated.is_file(), generated
    assert generated in render.build()


@pytest.mark.parametrize(("lang", "path"), _all_paths())
def test_legal_path_is_routed_by_caddy(lang, path):
    caddyfile = (ROOT / "Caddyfile").read_text(encoding="utf-8")
    route = next(line for line in caddyfile.splitlines() if line.startswith("@legal path"))
    assert path in route.split()


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_footer_links_both_legal_pages(lang):
    footer = chrome.footer_html(lang)
    for path in chrome.LEGAL_PATHS[lang].values():
        assert f'href="{path}"' in footer


@pytest.mark.parametrize(("lang", "page"), ALL_PAGES)
def test_legal_title_and_description_fit_serp_budget(lang, page):
    assert len(page.title) <= 65, f"title too long ({len(page.title)}): {page.title}"
    assert 80 <= len(page.description) <= 160, (
        f"description length {len(page.description)} outside 80-160: {page.key}/{lang}"
    )


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_legal_notice_names_the_host(lang):
    page = next(p for p in legal.LEGAL_PAGES[lang] if p.key == "legal")
    text = " ".join(" ".join(s.paragraphs) for s in page.sections)
    assert "Railway" in text
