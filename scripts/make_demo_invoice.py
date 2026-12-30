"""Generate the sample document behind the landing page's "try with a sample" button.

WHY A GENERATED, FICTITIOUS INVOICE

The real corpus under samples/ is gitignored because it holds genuine
documents. The demo needs something a first-time visitor can analyse without
uploading anything, that ships with the repo, and that shows as many of the
detector's features as one page can: boxes on the preview, the recovered
original behind the before/after bar, an edit history, a doubtful producer.
So this script builds an invoice for a company that does not exist, written
by "Microsoft Word", then edits it three times in "iLovePDF", the way a
fraudster would. Each edit is a PDF incremental update, so every earlier
version stays in the file:

1. The total is covered with a white box and retyped: 1 025,00 € -> 2 025,00 €,
   that is no longer the sum of the net and the VAT
   (overlay module; the structure module diffs the revisions).
2. The date is covered and retyped in another font: 04/11/2026 -> 14/11/2026
   (font module: a font change in the middle of a line).
3. A change with no text (a white box over an empty corner), 18 days later.

The layout and the figures are the ones of the results-page mockup (RV12), so
the demo, the landing's preview card and the mockup tell the same story.

Usage:
    venv/bin/python scripts/make_demo_invoice.py   # writes public/static/demo/facture-exemple.pdf

The file is committed; rerun only when the content changes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pymupdf

from build_corpus import stamp_issuer_header

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "static" / "demo" / "facture-exemple.pdf"

# Fixed dates (PDF syntax D:YYYYMMDDHHmmSS+HH'mm'), so the file is reproducible;
# UTC, the zone the results page shows times in.
CREATED_AT = "D:20261114091200+00'00'"
# The three iLovePDF saves: the same day, then 18 days later.
EDITED_AT = ("D:20261114093400+00'00'", "D:20261114094100+00'00'", "D:20261202214700+00'00'")
EDITOR = "iLovePDF"

ORIGINAL_TOTAL, TAMPERED_TOTAL = "1 025,00 €", "2 025,00 €"
ORIGINAL_DATE, TAMPERED_DATE = "04/11/2026", "14/11/2026"

# Page and positions are the mockup's paper (1:1.3, 11 px text) scaled to an
# A4 width: the results page shows it at 521 px, 0.876 px per pt.
WIDTH, HEIGHT = 595, 773
LEFT, RIGHT = 39.0, 568.0
BODY = 12.5   # pt, the mockup's 11 px
DATE_Y, TOTAL_Y = 94.0, 373.5   # baselines of the two retyped fields
# A label the content module reads as the invoice date ("Date indiquée" row).
DATE_LABEL = "Date de facture : "
INK, GREY, LINE = (0.11, 0.15, 0.2), (0.42, 0.46, 0.53), (0.84, 0.87, 0.9)


FONTS = {"regular": "helv", "bold": "hebo", "serif": "tiro"}   # PDF standard fonts
# PyMuPDF writes the standard fonts in WinAnsiEncoding, where "€" is byte 0x80,
# but its text conversion has no euro sign. So "€" goes in as "¤" (0xA4, unused
# on the invoice) and _fix_euro swaps the byte in the page's content streams.
EURO_STANDIN = "¤"


def _text(page: pymupdf.Page, x: float | None, y: float, text: str, size: float = BODY,
          font: str = "regular", color=INK) -> None:
    """Write one text object; x=None puts its right edge on the right margin."""
    if x is None:
        x = RIGHT - pymupdf.get_text_length(text, fontname=FONTS[font], fontsize=size)
    page.insert_text((x, y), text.replace("€", EURO_STANDIN), fontsize=size,
                     fontname=FONTS[font], color=color)


def _fix_euro(doc: pymupdf.Document, page: pymupdf.Page) -> None:
    """Turn every stand-in 0xA4 byte of the page's hex text strings into 0x80 ("€")."""
    def swap(match: re.Match) -> bytes:
        pairs = [match[1][i:i + 2] for i in range(0, len(match[1]), 2)]
        return b"<" + b"".join(b"80" if pair == b"a4" else pair for pair in pairs) + b">"

    for xref in page.get_contents():
        stream = doc.xref_stream(xref)
        fixed = re.sub(rb"<([0-9a-f]+)>", swap, stream)
        if fixed != stream:   # untouched streams stay out of the incremental update
            doc.update_stream(xref, fixed)


def _retype(page: pymupdf.Page, old: str, new: str, y: float, size: float, font: str) -> None:
    """Cover `old` with a white box and write `new` on top, right-aligned like it.

    Args:
        y, size: Baseline and size of the old text, as written by build().
    """
    rect = page.search_for(old)[0] + (-1.5, -1.5, 1.5, 1.5)
    page.draw_rect(rect, color=None, fill=(1, 1, 1))
    _text(page, None, y, new, size, font)


def _retype_date_line(page: pymupdf.Page) -> None:
    """Delete the date line (no cover box) and retype it, the new date in another font.

    The whole line is written again, as an editor rewrites the line it edits:
    the label keeps its font, the typed date falls back to Times.
    """
    page.add_redact_annot(page.search_for(DATE_LABEL + ORIGINAL_DATE)[0], fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                          graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    date_x = RIGHT - pymupdf.get_text_length(TAMPERED_DATE, fontname=FONTS["serif"], fontsize=BODY)
    label_x = date_x - pymupdf.get_text_length(DATE_LABEL, fontname=FONTS["regular"], fontsize=BODY)
    _text(page, label_x, DATE_Y, DATE_LABEL)
    _text(page, date_x, DATE_Y, TAMPERED_DATE, font="serif")


def build(out: Path = OUT) -> Path:
    """Write the demo invoice (the original and its three edits) and return its path."""
    doc = pymupdf.open()
    page = doc.new_page(width=WIDTH, height=HEIGHT)

    # Header: logo tile and issuer on the left, title, number and date on the right.
    page.draw_rect(pymupdf.Rect(LEFT, 30, LEFT + 39, 69), color=None, fill=(0.79, 0.84, 0.91),
                   radius=0.24)
    _text(page, LEFT, 90, "Atelier Dupont", 13.7, "bold")
    _text(page, LEFT, 110, "12 rue des Lilas, 69003 Lyon", color=GREY)
    _text(page, None, 52.5, "FACTURE", 20.5, "bold")
    _text(page, None, 74, "N° F-2026-1142", color=GREY)
    # "Date :" and the date are two text objects, as invoicing software writes
    # a label and a field: the retyped date then changes font mid-line.
    date_x = RIGHT - pymupdf.get_text_length(ORIGINAL_DATE, fontname="helv", fontsize=BODY)
    _text(page, date_x - pymupdf.get_text_length(DATE_LABEL, fontname="helv", fontsize=BODY),
          DATE_Y, DATE_LABEL)
    _text(page, date_x, DATE_Y, ORIGINAL_DATE)

    _text(page, LEFT, 154, "Client : Société Martin · 8 avenue Foch, 75116 Paris", color=GREY)

    # Lines table: a rule above each row, text 22 pt below it.
    rows = (("Désignation", "Montant HT", "bold"),
            ("Rénovation salle de bain", "650,00 €", "regular"),
            ("Fournitures", "204,17 €", "regular"))
    rule = 177.0
    for label, amount, font in rows:
        page.draw_line((LEFT, rule), (RIGHT, rule), color=LINE, width=0.9)
        _text(page, LEFT, rule + 21.5, label, font=font)
        _text(page, None, rule + 21.5, amount, font=font)
        rule += 36
    page.draw_line((LEFT, rule), (RIGHT, rule), color=LINE, width=0.9)

    # Totals, right-hand block.
    for label, amount, font, size, y in (("Total HT", "854,17 €", "regular", BODY, 317.5),
                                         ("TVA 20 %", "170,83 €", "regular", BODY, 343.0),
                                         ("Total TTC", ORIGINAL_TOTAL, "bold", 14.8, TOTAL_Y)):
        _text(page, 261.5, y, label, size, font)
        _text(page, None, y, amount, size, font)

    # Above the bottom strip, where the results page labels the two layers.
    _text(page, LEFT, HEIGHT - 80, "Paiement à 30 jours par virement. Merci de votre confiance.",
          10, color=GREY)

    doc.set_metadata({
        "producer": "Microsoft Word",
        "creator": "Microsoft Word",
        "title": "Facture F-2026-1142",
        "creationDate": CREATED_AT,
        "modDate": CREATED_AT,
    })
    _fix_euro(doc, page)
    doc.save(out, garbage=0, deflate=True)
    doc.close()

    edits = (
        lambda p: _retype(p, ORIGINAL_TOTAL, TAMPERED_TOTAL, TOTAL_Y, 14.8, "bold"),
        _retype_date_line,
        # No text this time: a white box over the empty bottom corner.
        lambda p: p.draw_rect(pymupdf.Rect(RIGHT - 120, HEIGHT - 26, RIGHT, HEIGHT - 12),
                              color=None, fill=(1, 1, 1)),
    )
    for edit, when in zip(edits, EDITED_AT):
        doc = pymupdf.open(out)
        edit(doc[0])
        metadata = dict(doc.metadata)   # set_metadata replaces the whole dictionary
        metadata.update(producer=EDITOR, modDate=when)
        doc.set_metadata(metadata)
        _fix_euro(doc, doc[0])
        doc.save(out, incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP)
        doc.close()

    # PyMuPDF's header bytes under another tool's name read as a rewritten file
    # (PROVENANCE_WRITER_UNVERIFIED): a finding about this script, not about the
    # forgery the demo shows. Same-length swap, every byte offset stays valid.
    stamp_issuer_header(str(out))
    return out


if __name__ == "__main__":
    path = build()
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
    sys.exit(0)
