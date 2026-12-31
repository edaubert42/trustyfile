"""The four facts under the verdict (src/web/key_facts.py): only what the analysis found, the most useful first."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.models import Flag
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR
from src.web.key_facts import Fact, _kind_key, key_facts
from src.web.viewmodel import doubtful_properties, software_rows

CREATED = datetime(2026, 11, 4, 9, 12, tzinfo=timezone.utc)


def _view(*flags, creator="Microsoft Word", producer="Microsoft Word", modified=CREATED, stated=None, versions=1):
    """What key_facts reads of a DocumentView."""
    return SimpleNamespace(
        all_flags=list(flags), reasons=list(flags), page_count=2, stated_date=stated, virustotal=None,
        history={"version_count": versions},
        metadata=SimpleNamespace(creator=creator, producer=producer, creation_date=CREATED, mod_date=modified))


def _flag(code, **details):
    return Flag(severity="high", code=code, message="m", details=details)


def _facts(view, band="REVIEW", lang="fr"):
    return key_facts(SimpleNamespace(band=band), view, lang)


def test_a_changed_document_shows_the_old_values_first():
    view = _view(
        _flag("OVERLAY_COVERED_TEXT", covered="1 025,00 €", replacement="2 025,00 €"),
        _flag("OVERLAY_REVISION_VALUE_CHANGED", old_value="04/11/2026", new_value="14/11/2026"),
        _flag("META_ONLINE_CONVERTER", detected_tool="ilovepdf"),
        producer="iLovePDF", modified=CREATED + timedelta(days=18), stated=datetime(2026, 11, 14), versions=4)
    assert _facts(view, "SUSPICIOUS") == [
        Fact("Montant", "2 025,00 €", "Avant : 1 025,00 €"),
        Fact("Date", "14/11/2026", "Avant : 04/11/2026"),
        Fact("Révisions", "3", "Après la création"),
        Fact("Enregistré avec", "iLovePDF", "Éditeur en ligne")]


def test_a_total_that_does_not_add_up_shows_both_figures():
    view = _view(_flag("ARITH_VISIBLE_TOTALS_MISMATCH", net=1687.5, vat=337.5, gross=2205.0, expected=2025.0),
                 stated=datetime(2026, 11, 4))
    assert _facts(view) == [
        Fact("Total affiché", "2\u00a0205,00", "Sur la page"),
        Fact("Total calculé", "2\u00a0025,00", "Hors taxes + TVA"),
        Fact("Date indiquée", "04/11/2026", "Même jour que la création"),
        Fact("Créé avec", "Microsoft Word")]
    assert _facts(view, lang="en")[0].value == "2,205.00"


def test_without_a_vat_printed_no_total_is_worked_out():
    flag = _flag("ARITH_VISIBLE_TOTALS_MISMATCH", net=1000.0, vat=0.0, gross=7020.0, expected=1000.0)
    assert "Total calculé" not in [fact.label for fact in _facts(_view(flag))]
    for sentences in (SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR):
        assert "7" in (text := sentences[flag.code](flag)) and "VAT" not in text and "TVA" not in text


def test_no_changes_is_only_said_under_a_good_verdict():
    def says_none(band, **view):
        return Fact("Modifications", "Aucune", "Depuis la création") in _facts(_view(**view), band)
    assert says_none("GENUINE")
    assert not says_none("REVIEW")
    assert not says_none("GENUINE", versions=2)
    assert not says_none("GENUINE", modified=CREATED + timedelta(hours=2))
    assert not says_none("GENUINE", modified=None)


def test_a_scan_says_what_it_holds():
    first = _facts(_view(_flag("COVERAGE_NO_TEXT_LAYER")), "UNVERIFIABLE")[0]
    hidden = _facts(_view(_flag("COVERAGE_NO_TEXT_LAYER", ocr_layer=True)), "UNVERIFIABLE")[0]
    assert (first.value, first.note) == ("Une image", "Aucun texte à lire")
    assert hidden.note == "Texte caché sous l'image"


def test_a_valid_code_comes_first():
    facts = _facts(_view(_flag("TWOD_DOC_SIGNATURE_VALID")), "GENUINE")
    assert facts[0] == Fact("Code 2D-Doc", "Authentique", "Signature valide")


def test_a_bare_file_shows_what_it_has():
    bare = _view(creator=None, producer=None, modified=None)
    bare.metadata.creation_date = None
    assert _facts(bare) == [Fact("Pages", "2")]


@pytest.mark.parametrize("value, kind", [
    ("2 025,00 €", "fact_amount"), ("14/11/2026", "fact_date"), ("14.11.26", "fact_date"),
    ("FR76 3000 6000 0112 3456 7890 189", "fact_iban"), ("Claire Martin", "fact_value")])
def test_a_changed_value_is_named(value, kind):
    assert _kind_key(value) == kind


@pytest.mark.parametrize("creator, producer, tool, row", [
    ("Microsoft Word", "iLovePDF", "ilovepdf", "label_producer"),
    ("Canva", "Skia/PDF m120", "canva", "label_creator"),
    ("Canva", "Canva", "canva", "label_creator"),      # one name, one row
    ("Draw", "GPL Ghostscript 9.50", "LibreOffice Draw", "label_creator"),
    (None, None, None, "label_producer")])              # nothing named: the "—" row
def test_the_doubt_is_on_the_software_it_speaks_of(creator, producer, tool, row):
    view = _view(_flag("META_ONLINE_CONVERTER", detected_tool=tool), creator=creator, producer=producer)
    assert list(doubtful_properties(view)) == [row]
    assert row in dict(software_rows(view)) or not software_rows(view)


@pytest.mark.parametrize("place", ["header", "earlier version"])
def test_an_editor_read_elsewhere_puts_no_doubt_on_the_software_the_file_names(place):
    flag = _flag("META_PDF_EDITOR", detected_tool="Master PDF Editor", read_in=place)
    assert doubtful_properties(_view(flag, producer="Skia/PDF m120")) == {}


def test_a_save_before_the_creation_is_not_called_after_it():
    view = _view(modified=CREATED - timedelta(days=3))
    assert Fact("Modifié le", "01/11/2026", "Avant la création") in _facts(view)


def test_what_an_issuer_signature_outweighs_is_not_a_fact():
    view = _view(
        _flag("STRUCT_SIGNATURE_ISSUER_VERIFIED"),
        _flag("ARITH_VISIBLE_TOTALS_MISMATCH", net=1687.5, vat=337.5, gross=2205.0, expected=2025.0),
        _flag("META_ONLINE_CONVERTER", detected_tool="ilovepdf"),
        producer="iLovePDF", modified=CREATED + timedelta(days=18), stated=datetime(2026, 11, 14), versions=2)
    assert _facts(view, "GENUINE") == [
        Fact("Date indiquée", "14/11/2026"),
        Fact("Créé le", "04/11/2026", "À 09:12"),
        Fact("Créé avec", "Microsoft Word", "iLovePDF"),
        Fact("Pages", "2")]


def test_what_a_valid_code_outweighs_is_not_a_fact():
    view = _view(_flag("TWOD_DOC_SIGNATURE_VALID"), _flag("META_DOCUMENT_MODIFIED"),
                 modified=CREATED + timedelta(days=18))
    assert "Modifié le" not in [fact.label for fact in _facts(view, "GENUINE")]
