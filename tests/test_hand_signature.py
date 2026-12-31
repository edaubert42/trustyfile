"""A hand-written signature in its place is not a drawing added to the document."""

import math

import fitz
import pytest

from src.extractors.pdf_extractor import extract_pdf_data
from src.modules.overlay import analyze_overlay
from src.modules.structure.interactive import check_hidden_annotations

BLUE, WHITE = (0.08, 0.12, 0.48), (1, 1, 1)


def _document(tmp_path, label="Bon pour accord, signature :", at=(350, 615), size=(130, 36), color=BLUE, width=1.3,
              annotation=False) -> str:
    """A quote with one pen stroke, drawn in the page or kept as an ink annotation."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 100), "Devis DV-2026-0318")
    page.insert_text((60, 200), "Total TTC   2 208,00 EUR")
    page.insert_text((60 if len(label) > 40 else 330, 600), label)
    points = [(at[0] + size[0] * k / 13, at[1] + size[1] / 2 * (1 + math.sin(k * 1.7))) for k in range(14)]
    if annotation:
        ink = page.add_ink_annot([points])
        ink.set_colors(stroke=color)
        ink.set_border(width=width)
        ink.update()
    else:
        shape = page.new_shape()
        for start, end in zip(points, points[1:]):
            shape.draw_bezier(start, (start[0] + 3, start[1]), (end[0] - 3, end[1]), end)
        shape.finish(color=color, width=width, closePath=False)
        shape.commit()
    path = str(tmp_path / "quote.pdf")
    doc.save(path)
    return path


def _codes(path: str) -> set[str]:
    flags = analyze_overlay(extract_pdf_data(path)).flags + check_hidden_annotations(path)
    return {flag.code for flag in flags} & {"OVERLAY_FREEHAND_DRAWING", "STRUCT_MARKUP_ANNOTATIONS"}


def test_the_stroke_itself_is_seen(tmp_path):
    """Guard: without a place for a signature, both forms raise their own flag."""
    drawn, ink = (_codes(_document(tmp_path, label="Merci", annotation=form)) for form in (False, True))
    assert (drawn, ink) == ({"OVERLAY_FREEHAND_DRAWING"}, {"STRUCT_MARKUP_ANNOTATIONS"})


@pytest.mark.parametrize("annotation", [False, True])
@pytest.mark.parametrize("label", ["Bon pour accord, signature :", "Lu et approuvé", "Signature du client", "Signed by:",
                                   "Signature précédée de la mention « Lu et approuvé, bon pour accord »",
                                   "Date et signature, précédées de la mention manuscrite « Bon pour accord »"])
def test_signature_in_its_place_is_not_a_drawing(tmp_path, label, annotation):
    assert _codes(_document(tmp_path, label=label, annotation=annotation)) == set()


@pytest.mark.parametrize("annotation", [False, True])
@pytest.mark.parametrize("change", [
    {"label": "La signature du présent devis vaut acceptation de toutes les conditions de vente"},
    {"at": (90, 185), "size": (100, 20)},                        # over the total
    {"at": (350, 300)},                                          # far from the place
    {"color": WHITE},                                            # an eraser, not a pen
    {"width": 14},
    {"size": (130, 2)},                                          # a line struck out
])
def test_any_other_stroke_is_still_flagged(tmp_path, change, annotation):
    assert len(_codes(_document(tmp_path, annotation=annotation, **change))) == 1


def test_stroke_over_a_figure_next_to_the_place_is_flagged(tmp_path):
    assert _codes(_document(tmp_path, label="Signature, le 04/12/2026", at=(340, 585), size=(130, 25)))


def test_signature_does_not_hide_a_line_through_a_figure(tmp_path):
    """In the same place: the signature, and the date struck out with a flat line."""
    path = _document(tmp_path, label="Signature, le 04/12/2026", annotation=True)
    doc = fitz.open(path)
    doc[0].add_ink_annot([[(340, 596), (480, 596)]]).update()
    doc.save(str(tmp_path / "struck.pdf"))
    assert _codes(str(tmp_path / "struck.pdf")) == {"STRUCT_MARKUP_ANNOTATIONS"}


@pytest.mark.parametrize("end, codes", [
    ((0, 0), set()),                                  # an icon: back to its first point
    ((0, 2), {"OVERLAY_FREEHAND_DRAWING"}),           # a value circled by hand: nearly back
])
@pytest.mark.parametrize("after", [False, True])
def test_an_outline_that_comes_back_to_its_start_is_not_a_pen_stroke(tmp_path, end, codes, after):
    """`after`: then a closed ring, in the same path. One open line is enough for a pen."""
    def ring(x, end):
        points = [fitz.Point(x + 20 * math.cos(k * math.pi / 4), 300 + 20 * math.sin(k * math.pi / 4)) for k in range(8)]
        points.append(points[0] + end)
        return "%.3f %.3f m " % tuple(points[0]) + " ".join(
            "%.3f %.3f %.3f %.3f %.3f %.3f c" % (*(a + (3, 0)), *(b - (3, 0)), *b) for a, b in zip(points, points[1:]))

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 100), "Facture FA-2026-0318")
    doc.update_stream(page.get_contents()[0], page.read_contents() + (
        f" q 1 w 0 0 0 RG {ring(400, end)} {ring(300, (0, 0)) if after else ''} S Q").encode())
    doc.save(tmp_path / "outline.pdf")
    assert _codes(str(tmp_path / "outline.pdf")) == codes
