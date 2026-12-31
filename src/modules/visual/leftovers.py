"""What a program prints on the page when a value is missing or unreadable.

A document made with a PDF generator, a mail merge or a template often keeps a
trace of it that anyone can read: "null" in a column, "######" for an amount,
"«Adresse_2»" in the address. The file itself is clean: one program, one save.

An honest issuer can have the same bug, so a finding asks for a check
(scoring.CONTRADICTION_CODES), it does not accuse.
"""

import re
from types import SimpleNamespace

import fitz  # PyMuPDF

from src.document_type import detect_document_type
from src.models import Flag
from src.modules.shared.page_rows import page_lines
from src.modules.shared.run_checks import finding

CODE = "VISUAL_GENERATOR_LEFTOVER"
MAX_LINE = 1000         # characters read in a line: a hostile file is slow to search
TYPE_PAGES, TYPE_CHARS = 5, 20_000      # enough to know a technical text, which is slow to classify whole

# What a template asks for
_FIELD = (r"(?:nom|pr[ée]nom|adresse|code postal|postal|ville|soci[ée]t[ée]|entreprise|raison sociale|montant"
          r"|name|address|city|company|amount)")

# One kind per leftover, read in the lines of a page: a cell of a table is a line of its own.
# The group is quoted to the user.
KINDS: dict[str, re.Pattern] = {
    # "null", "Référence : undefined", "Bonjour undefined,"
    "empty_value": re.compile(
        r"^(?:[^\n:]{1,40}: ?|(?i:bonjour|hello|dear|cher|ch[èe]re|madame|monsieur) )?[€$£]?"
        r"((?:null|undefined|NaN|\[object Object\]|Invalid Date|#REF!|#VAL(?:UE|EUR)!)(?: (?:null|undefined))*)"
        r"(?: ?(?:[€$£%]|EUR))?,?$"
        r"(?!(?<=null)\s+and\s+void\b)", re.M),     # "null / and void": a legal clause cut in two lines
    # Mail merge: "«Adresse_2»", "«Prénom» «Nom»". Code: "{{ client.name }}", "${total_ttc}".
    # In brackets two words at least: a judgment without the names prints "[Adresse]", a translator "[Company stamp]"
    "template_field": re.compile(
        rf"«((?i:{_FIELD}_\w{{1,20}}|\w{{1,20}}_{_FIELD}))»|«((?i:{_FIELD}))» ?«(?i:{_FIELD})»"
        r"|(?:\{\{|\$\{) ?(?![^}\n]*(?i:sig))([a-z]\w{0,30}[._][\w.]{1,40}) ?\}"
        rf"|\[((?i:(?:votre|your)\s(?:{_FIELD}\s)?{_FIELD}|{_FIELD}\s(?:de\s(?:votre\s|la\s|l['’])|du\s)?{_FIELD}))\]"),
    "filler": re.compile(r"(lorem\s+ipsum\s+dolor|dolor\s+sit\s+amet)", re.I),
    # The messages of MigraDoc and Dompdf
    "missing_image": re.compile(r"^(Image '[^\n']{1,200}' not found\.|Image not found or type unknown)$", re.M),
    # Dolibarr numbers a draft "(PROV14)" until the invoice is issued
    "draft_number": re.compile(r"\b(?i:facture|invoice)\b[^\n]{0,20}(?:\n[^\n]{0,20})?(\(PROV\d+\))"),
}

# Words, anywhere in the document, that make a kind honest: "null" is 0 after "eins", a result in genetics
_EXCUSES: dict[str, re.Pattern] = {
    "empty_value": re.compile(r"^(?:eins|zwei|drei|vier|fünf|sechs|sieben|acht|neun)$|g[ée]n[ée]ti|g[ée]notyp", re.I | re.M),
    "filler": re.compile(r"faux[- ]texte|blindtext|placeholder|typogra|maquette|mock-?up", re.I),
    "draft_number": re.compile(r"brouillon|draft|provisoire|pro ?forma", re.I),
}

_LOST_EURO = re.compile(r"(\d[\d\s]{0,12},\d\d ?\?)(?: (?:TTC|HT))?$")
_HASHES = re.compile(r"#{3,15}")
# "é" saved in UTF-8 and read in the old Windows code: "Ã©"
_BROKEN = re.compile("|".join(char.encode("utf-8").decode("cp1252") for char in "âäçèéêëîïôöùûüñáóúÉÈÀ°€’"))
_MIN_BROKEN_WORDS = 3   # a name and an address may come broken from another program


def _broken_accents(page: str) -> str | None:
    """The first of several ordinary words whose accents are broken. Names have a capital.

    Examples:
        >>> _broken_accents("reÃ§u nÂ° 7 du 14 dÃ©cembre")
        'reÃ§u'
        >>> _broken_accents("M. JosÃ© Lefort, 3 allÃ©e des Acacias") is None
        True
    """
    words = dict.fromkeys(word for word in page.split() if word[0].islower() and _BROKEN.search(word))
    return next(iter(words)).strip(".,;:()") if len(words) >= _MIN_BROKEN_WORDS else None


def _lost_euro(page: str) -> str | None:
    """An amount followed by "?" in place of "€": on two lines, or alone under a line that announces it.

    Examples:
        >>> _lost_euro("Loyer\\n745,00 ?\\nCharges\\n68,00 ?")
        '745,00 ?'
        >>> _lost_euro("Son salaire s'élève à :\\n3 148,00 ?")
        '3 148,00 ?'
        >>> _lost_euro("Avez-vous reçu notre virement de\\n50,00 ?") is None
        True
    """
    lines = page.split("\n")
    found = [(index, match) for index, line in enumerate(lines) if (match := _LOST_EURO.search(line))]
    if not found:
        return None
    index, match = found[0]
    announced = index > 0 and match.start() == 0 and lines[index - 1].endswith(":")
    return match[1] if len(found) > 1 or announced else None


def _narrow_column(rows: list[str]) -> str | None:
    """The "######" of a spreadsheet, in a row that holds other cells.

    Alone on its row it is a separator, around a title a frame, before four digits a card number.

    Examples:
        >>> _narrow_column(["12/11/2026   Garage   ######", "Total   ######   86,40"])
        '######'
        >>> _narrow_column(["######", "####   DUPLICATA   ####", "Carte   ########   0042 VISA"]) is None
        True
    """
    for row in rows:
        cells = row.split("   ")
        framed = _HASHES.fullmatch(cells[0]) and _HASHES.fullmatch(cells[-1]) and not re.search(r"\d", row)
        for cell, after in zip(cells, [*cells[1:], ""]):
            if len(cells) > 1 and not framed and _HASHES.fullmatch(cell) and not re.match(r"#|\d{4}\b", after):
                return cell
    return None


def check_leftovers(pdf_data) -> list[Flag]:
    """The leftovers printed on the pages of a document, one flag per kind.

    A technical text that explains "null" or "{{ client.name }}" is not read.

    Example:
        A letter with "«Adresse_2»" under the street
        -> [Flag("high", "VISUAL_GENERATOR_LEFTOVER", details={"kind": "template_field", "found": "Adresse_2", "page": 0})]
    """
    pages = ["\n".join(line[:MAX_LINE].strip() for line in text.splitlines()) for text in pdf_data.text_by_page]
    flags: dict[str, Flag] = {}

    def keep(kind: str, found: str | None, index: int) -> None:
        if found and kind not in flags:
            flags[kind] = finding(CODE, kind, " ".join(found.split()), index)

    for index, page in enumerate(pages):
        for kind, pattern in KINDS.items():
            if match := pattern.search(page):
                keep(kind, match[match.lastindex], index)
        keep("broken_accents", _broken_accents(page), index)
        keep("lost_euro", _lost_euro(page), index)
        if "narrow_column" not in flags and re.search(r"^#{3,15}$", page, re.M):
            with fitz.open(pdf_data.file_path) as doc:      # which cells are on one row
                keep("narrow_column", _narrow_column(page_lines(doc[index])), index)

    for kind, excuse in _EXCUSES.items():
        if kind in flags and any(excuse.search(page) for page in pages):
            del flags[kind]
    start = SimpleNamespace(text_by_page=[page[:TYPE_CHARS] for page in pages[:TYPE_PAGES]])
    if flags and detect_document_type(start) in ("technical", "scientific"):
        return []
    return list(flags.values())
