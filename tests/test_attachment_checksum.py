"""An attached file is read whatever the checksum the PDF records for it.

PyMuPDF raises on a checksum that holds a zero byte: the attachment was lost.
"""

import fitz
import pytest

from src.modules.arithmetic.einvoice_xml import _extract_einvoice_xml
from src.modules.structure.attachments import check_embedded_files

WITHOUT_ZERO, WITH_ZERO = "<" + "41" * 16 + ">", "<" + "41" * 8 + "00" + "41" * 7 + ">"


def _attached(tmp_path, name: str, data: bytes, checksum: str) -> str:
    doc = fitz.open()
    doc.new_page().insert_text((50, 100), "Facture")
    doc.embfile_add(name, data)
    path = str(tmp_path / "file.pdf")
    file = next(xref for xref in range(1, doc.xref_length()) if doc.xref_get_key(xref, "Type")[1] == "/EmbeddedFile")
    doc.xref_set_key(file, "Params/CheckSum", checksum)
    doc.save(path)
    return path


@pytest.mark.parametrize("checksum", [WITHOUT_ZERO, WITH_ZERO])
def test_attached_program_is_always_flagged(tmp_path, checksum):
    flags = check_embedded_files(_attached(tmp_path, "facture.exe", b"MZ", checksum))
    assert [(flag.code, flag.severity) for flag in flags] == [("STRUCT_EMBEDDED_FILES", "critical")]


@pytest.mark.parametrize("checksum", [WITHOUT_ZERO, WITH_ZERO])
def test_einvoice_xml_is_always_read(tmp_path, checksum):
    assert _extract_einvoice_xml(_attached(tmp_path, "factur-x.xml", b"<Invoice/>", checksum)) == b"<Invoice/>"
