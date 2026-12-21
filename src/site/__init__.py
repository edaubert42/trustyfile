"""
The static site: guides, checker tools, crawler landing pages, sitemap.

- `content.py` — constants, data classes and per-language CHROME.
- `guides/`, `tools/` — the pages' content as plain data (GUIDES, TOOLS).
- `assets.py`  — the CSS and JavaScript the pages inline.
- `page.py`, `guide_page.py`, `tool_page.py`, `legal_page.py`, `hub.py` —
  content -> HTML, one module per page kind.
- `render.py`  — `build()` returns every generated file.

`python scripts/build_guides.py` writes the result to disk. The HTML is
committed: Caddy serves static files and never runs Python.
"""
