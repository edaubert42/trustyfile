"""
The sample document: analysed once, then kept in the store under a fixed token.
"""

from __future__ import annotations

from pathlib import Path

from src.web.documents import StoredDocument, analyse_item, to_document
from src.web.store import store

DEMO_NAME = "facture-exemple.pdf"
DEMO_PDF = Path(__file__).resolve().parents[3] / "public" / "static" / "demo" / DEMO_NAME
# The sample document lives in the store under this fixed token, pinned.
DEMO_TOKEN = "demo"


def _demo_document(lang: str) -> StoredDocument | None:
    """The sample document, analysed once per process and pinned in the store."""
    document = store.get(DEMO_TOKEN)
    if document is None and DEMO_PDF.exists():
        data = DEMO_PDF.read_bytes()
        item = analyse_item(DEMO_NAME, data, lang)
        if not item.ok:
            return None
        document = to_document(DEMO_NAME, data, item, lang, demo=True)
        store.put(document, token=DEMO_TOKEN, pinned=True)
    return document
