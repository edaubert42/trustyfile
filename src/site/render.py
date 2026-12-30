"""
Render the static pages from the site's content.

Guides (/guides, /en/guides), the checker tools (/outils, /en/tools), the
legal pages, sitemap.xml and llms.txt. `build()` returns every generated file
as {path: content} without writing anything; `scripts/build_guides.py` is the
command that writes them.

The reasons this is generated at all (anti-cloaking, one copy of the head
boilerplate) are explained in `scripts/build_guides.py`.
"""

from __future__ import annotations

from pathlib import Path

from src.site.assets import CHECKSUM_JS
from src.site.chrome import LEGAL_PATHS
from src.site.content import OUTPUT_DIR, ROOT
from src.site.guide_page import render_guide
from src.site.guides import GUIDES
from src.site.hub import render_index, render_llms_full_txt, render_llms_txt, render_sitemap
from src.site.legal import LEGAL_PAGES
from src.site.legal_page import render_legal
from src.site.tool_page import render_tool
from src.site.tools import TOOLS


def build() -> dict[Path, str]:
    """Every generated file. Returns {absolute path: content}, without writing."""
    pages: dict[Path, str] = {}
    for lang in ("fr", "en"):
        pages[OUTPUT_DIR / lang / "index.html"] = render_index(lang)
        for guide in GUIDES[lang]:
            pages[OUTPUT_DIR / lang / f"{guide.slug}.html"] = render_guide(lang, guide)
        for tool in TOOLS[lang]:
            pages[ROOT / "public" / "tools" / lang / f"{tool.slug}.html"] = render_tool(lang, tool)
        # Caddy serves public/legal/<path>.html at <path> (/en/privacy -> en/privacy.html).
        for page in LEGAL_PAGES[lang]:
            path = LEGAL_PATHS[lang][page.key].lstrip("/")
            pages[ROOT / "public" / "legal" / f"{path}.html"] = render_legal(lang, page)
    # The same validators the pages inline, as a Node module for the parity
    # test (tests/test_checksum_vectors.py). Not served by Caddy.
    pages[ROOT / "public" / "tools" / "checksums.js"] = CHECKSUM_JS
    pages[ROOT / "public" / "sitemap.xml"] = render_sitemap()
    pages[ROOT / "public" / "llms.txt"] = render_llms_txt()
    pages[ROOT / "public" / "llms-full.txt"] = render_llms_full_txt()
    return pages
