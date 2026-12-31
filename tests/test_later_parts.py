"""Later dates: a font, a colour profile, a toolkit or a software younger than the last save of the file."""

import struct
import time
from datetime import datetime

import fitz
import pytest

from src.modules.structure.later_dates import check_later_dates
from src.modules.structure.later_dates.parts import MAX_PARTS, font_date, profile_date
from src.modules.structure.later_dates.software import _SOFTWARE, software_releases
from src.models import Flag
from src.summary import SENTENCE_TEMPLATES, SENTENCE_TEMPLATES_FR

SAVED = "D:20150312101500+01'00'"
TOOLKIT = '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 9.1-c001 79.675d0f7, {}-19:21:16"></x:xmpmeta>'


def _font(day: str) -> bytes:
    """A font with a `head` table only, built on that day."""
    seconds = int((datetime.fromisoformat(day) - datetime(1904, 1, 1)).total_seconds())
    head = bytes(20) + struct.pack(">qq", 0, seconds) + bytes(18)
    return b"\0\1\0\0" + struct.pack(">HHHH", 1, 16, 0, 0) + struct.pack(">4sIII", b"head", 0, 28, len(head)) + head


def _profile(day: str) -> bytes:
    made = datetime.fromisoformat(day)
    return bytes(24) + struct.pack(">6H", made.year, made.month, made.day, 0, 0, 0) + b"acsp" + bytes(100)


def _stream(doc, data: bytes) -> int:
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, data)
    return xref


def _with_font(font: bytes, name: str = "ABCDEF+Open#20Sans"):
    def change(doc):
        stream, xref = _stream(doc, font), doc.get_new_xref()
        doc.update_object(xref, f"<</Type/FontDescriptor/FontName/{name}/FontFile2 {stream} 0 R>>")
    return change


def _with_profile(profile: bytes):
    def change(doc):
        stream, xref = _stream(doc, profile), doc.get_new_xref()
        doc.update_object(xref, f"[/ICCBased {stream} 0 R]")
    return change


def _file(tmp_path, change=None, producer="Test", creator="") -> str:
    doc = fitz.open()
    doc.new_page().insert_text((60, 80), "Facture 2015-1042")
    doc.set_metadata({"producer": producer, "creator": creator, "creationDate": SAVED, "modDate": SAVED})
    if change:
        change(doc)
    path = tmp_path / "file.pdf"
    doc.save(path)
    return str(path)


def _found(path) -> tuple[str, str, str] | None:
    flags = check_later_dates(path)
    return (flags[0].details["place"], flags[0].details["name"], flags[0].details["date"]) if flags else None


@pytest.mark.parametrize("change, found", [
    (_with_font(_font("2023-02-28")), ("font", "Open Sans", "2023-02-28")),
    (_with_font(_font("2015-03-13")), None),                                # the next day: a time zone
    (_with_font(_font("2011-06-01")), None),
    (_with_font(_font("2090-01-01")), None),                                # the clock of its maker was wrong
    (_with_font(_font("2023-02-28"), "ABCDEF+#82l#82r#96"), ("font", "", "2023-02-28")),        # a Japanese name
    (_with_profile(_profile("2020-10-09")), ("colour profile", "", "2020-10-09")),
    (_with_profile(_profile("1998-02-09")), None),
    (lambda doc: doc.set_xml_metadata(TOOLKIT.format("2023/06/11")), ("toolkit", "Adobe XMP Core 9.1", "2023-06-11")),
    (lambda doc: doc.set_xml_metadata(TOOLKIT.format("2014/08/13")), None),
    (lambda doc: doc.set_xml_metadata(TOOLKIT.format("2023/99/99")), None),
])
def test_a_part_younger_than_the_file(tmp_path, change, found):
    assert _found(_file(tmp_path, change)) == found


@pytest.mark.parametrize("producer, creator, found", [
    ("Microsoft® Word 2021", "Microsoft® Word 2021", ("software", "Microsoft® Word 2021", "2021-10-05")),
    ("Microsoft® Word für Microsoft 365", "", ("software", "Microsoft® Word für Microsoft 365", "2020-04-22")),
    ("Skia/PDF m131", "Mozilla/5.0 (X11; Linux x86_64) HeadlessChrome/131.0.0.0", ("software", "Skia/PDF m131", "2024-10-15")),
    ("qpdf", "Mozilla/5.0 (X11; Linux x86_64) HeadlessChrome/131.0.0.0", ("software", "HeadlessChrome/131", "2024-10-15")),
    ("macOS Version 15.1 (Build 24B83) Quartz PDFContext", "Pages", ("software", "macOS Version 15.1", "2024-09-16")),
    ("iOS Version 17.2 (Build 21C62) Quartz PDFContext", "", ("software", "iOS Version 17", "2023-09-18")),
    ("LibreOffice 24.8", "Writer", ("software", "LibreOffice 24.8", "2024-07-09")),
    ("iText® 5.5.13.3 ©2000-2022 iText Group NV", "", ("software", "iText® 5.5.13.3 ©2000-2022", "2022-01-01")),
    ("Microsoft® Word 2013", "Microsoft® Word 2013", None),
    ("macOS Version 10.10.5 Quartz PDFContext", "", None),
    ("Microsoft® Word 2016", "", None),                                     # tried before it came out
    ("Logiciel Paie (c) 2000-2030", "Devis © 2025.doc", None),              # the year of anything
    ("Canon iR-ADV C2020i", "Facturation 2031", None),                      # a model, a version of its own
])
def test_a_software_younger_than_the_file(tmp_path, producer, creator, found):
    assert _found(_file(tmp_path, producer=producer, creator=creator)) == found


@pytest.mark.parametrize("saved, found", [
    ("D:20000101000000+00'00'", None), ("D:20100101000000Z", None), ("D:20100101093000Z", ("font", "Open Sans", "2023-02-28")),
])
def test_the_date_of_a_build_tool_is_no_date(tmp_path, saved, found):
    def change(doc):
        _with_font(_font("2023-02-28"))(doc)
        doc.set_metadata({"producer": "ReportLab", "creationDate": saved, "modDate": saved})
    assert _found(_file(tmp_path, change)) == found


def test_a_date_written_after_the_one_of_a_build_tool(tmp_path):
    def change(doc):
        doc.set_metadata({"producer": "ReportLab", "creationDate": "D:20000101000000Z", "modDate": "D:20000101000000Z"})
        doc.xref_set_key(doc[0].xref, "LastModified", "(D:20230501101500Z)")
    assert _found(_file(tmp_path, change)) == ("page", "", "2023-05-01")


@pytest.mark.parametrize("name, day", [("Microsoft® Office Word 2007", "20060601"), ("Microsoft® Word 2010", "20091201")])
def test_a_public_test_version_of_office(tmp_path, name, day):
    def change(doc):
        doc.set_metadata({"producer": name, "creationDate": f"D:{day}101500Z", "modDate": f"D:{day}101500Z"})
    assert _found(_file(tmp_path, change)) is None


def test_the_software_named_in_the_history(tmp_path):
    def change(doc):
        doc.set_xml_metadata('<rdf:li stEvt:action="saved" stEvt:softwareAgent="Microsoft Word 2021"/>')
    assert _found(_file(tmp_path, change)) == ("software", "Microsoft Word 2021", "2021-10-05")


@pytest.mark.parametrize("names, release", [
    ("Skia/PDF m134", datetime(2024, 10, 15)),          # not listed: the last one before it
    ("Microsoft&#xAE; Word 2021", datetime(2021, 10, 5)),
    ("Skia/PDF m999", max(_SOFTWARE[0][1].values())),
    ("Chrome/12.0", None), ("macOS Version 16.0", datetime(2024, 9, 16)), ("Mac OS X 10.2.5", None),
])
def test_a_version_that_is_not_listed(names, release):
    assert next((date for date, _ in software_releases(names)), None) == release


def test_the_versions_come_out_in_their_order():
    for _, releases in _SOFTWARE:
        days = [releases[version] for version in sorted(releases)]
        assert days == sorted(days)


@pytest.mark.parametrize("data", [b"", b"\0\1\0\0", b"OTTO\xff\xff", _font("2023-02-28")[:40], b"\0\1\0\0\0\1" + bytes(6) + b"head" + b"\xff" * 12, b"%!PS-AdobeFont"])
def test_a_broken_font_says_nothing(tmp_path, data):
    assert _found(_file(tmp_path, _with_font(data))) is None


@pytest.mark.parametrize("data", [b"", bytes(200), bytes(36) + b"acsp", b"\xff" * 36 + b"acsp"])
def test_a_broken_profile_says_nothing(tmp_path, data):
    assert _found(_file(tmp_path, _with_profile(data))) is None


def test_the_dates_of_the_parts():
    assert font_date(_font("2023-02-28")) == datetime(2023, 2, 28)
    assert profile_date(_profile("2020-10-09")) == datetime(2020, 10, 9)


def test_a_file_of_thousands_of_fonts(tmp_path):
    def change(doc):
        streams = [_stream(doc, _font("2010-01-01")) for _ in range(3000)]
        xref = doc.get_new_xref()
        doc.update_object(xref, "[" + "".join(f"<</FontFile2 {stream} 0 R>>" for stream in streams) + "]")
    path, start = _file(tmp_path, change, producer="Microsoft " * 5000), time.monotonic()
    assert _found(path) is None and MAX_PARTS < 3000
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("producer", ["Microsoft." * 20_000, "Microsoft" + "x" * 200_000 + " Word 2021", "Skia/PDF m" * 20_000, "iText" * 40_000])
def test_a_very_long_producer(tmp_path, producer):
    path, start = _file(tmp_path, producer=producer), time.monotonic()
    assert _found(path) is None
    assert time.monotonic() - start < 3


def test_fonts_that_are_huge_once_decompressed(tmp_path, monkeypatch):
    monkeypatch.setattr("src.modules.structure.later_dates.parts.MAX_BYTES", 1000)
    def change(doc):
        for font in (_font("2010-01-01") + bytes(2000), _font("2023-02-28")):
            _with_font(font)(doc)
    assert _found(_file(tmp_path, change)) is None


@pytest.mark.parametrize("name", ["", "Open Sans"])
def test_a_font_without_a_name(name):
    flag = Flag(severity="critical", code="STRUCT_DATE_AFTER_LAST_SAVE", message="",
                details={"place": "font", "name": name, "date": "2023-02-28", "last_save": "2015-03-12", "days": 2910})
    french = "une police qu'il contient, « Open Sans », a été" if name else "une police qu'il contient a été"
    assert french in SENTENCE_TEMPLATES_FR[flag.code](flag)


@pytest.mark.parametrize("place", ["font", "colour profile", "toolkit", "software", "page"])
def test_every_sentence(place):
    flag = Flag(severity="critical", code="STRUCT_DATE_AFTER_LAST_SAVE", message="",
                details={"place": place, "name": "Word {2021}", "date": "2021-10-05", "last_save": "2015-03-12", "days": 2399})
    english, french = SENTENCE_TEMPLATES[flag.code](flag), SENTENCE_TEMPLATES_FR[flag.code](flag)
    assert "2021-10-05" in english and "05/10/2021" in french
    assert ("Word {2021}" in english) == ("Word {2021}" in french) == (place in ("font", "toolkit", "software"))
