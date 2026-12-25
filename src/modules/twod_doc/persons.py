"""The persons a 2D-Doc names, looked for on the page."""


import re

from src.modules.twod_doc.model import SPLIT_NAME_DIS, ComparisonMatch, TwoDocData, TwoDocField
from src.modules.twod_doc.spec import FIELDS
from src.modules.twod_doc_values import find_date_in_pdf, find_text_in_pdf, normalize_text


# The title that opens a signed name ("MME/", "M OU MME/"). The page may print
# another form of it, or none.
_MAN, _WOMAN = "(?:MONSIEUR|MR|M)", "(?:MADAME|MADEMOISELLE|MME|MLLE)"
_TITLE = f"(?:{_WOMAN}|{_MAN})"
_SIGNED_TITLE_RE = re.compile(rf"^{_TITLE}(?: (?:ET|OU) {_TITLE})?/")

# What a form prints next to the parts of a name: "Nom : X", "Prénom : Y".
_NAME_LABELS = frozenset({"NOM", "PRENOM", "PRENOMS"})


def find_name_in_pdf(pdf_text: str, name: str, cut: bool = False) -> str | None:
    """
    Search for a signed person's name on the page.

    The 2D-Doc specification writes title/surname/first name. The page prints
    the same words side by side, in the order it likes, on one line or on whole
    lines of their own. Words cut out of two lines are those of two people
    ("Paul EXEMPLE", then "Claire MARTIN").

    Args:
        pdf_text: Full text extracted from the PDF.
        name: Name as the barcode carries it.
        cut: The issuer had to cut the name short (see `_cut_fields`): its last
            word may go on on the page ("MARI" signed, "Marie" printed).

    Returns:
        The signed name when the page prints it, else None.

    Example:
        >>> find_name_in_pdf("Mme Claire Exemple", "MME/EXEMPLE/CLAIRE")
        'MME/EXEMPLE/CLAIRE'
        >>> find_name_in_pdf("Mme Claire Martin", "MME/EXEMPLE/CLAIRE") is None
        True
        >>> find_name_in_pdf("Mme Claire Exemple", "MME/EXEMPLE/CLAI", cut=True)
        'MME/EXEMPLE/CLAI'
    """
    signed = normalize_text(name)
    # Whole words only: "MARIE" is not in "MARIELLE", unless the issuer cut the name there.
    end = "" if cut else r"(?!\w)"
    if signed and re.search(rf"(?<!\w){re.escape(signed)}{end}", normalize_text(pdf_text)):
        return name

    words = re.findall(r"\w+", _SIGNED_TITLE_RE.sub("", signed))
    if len(words) < 2:
        # A lone surname says too little: its title must stand next to it.
        words = re.findall(r"\w+", signed)
    if not words:
        return None
    wanted = sorted(words)

    page: list[tuple[str, int]] = []  # (word, line it is printed on)
    for number, line in enumerate(pdf_text.splitlines()):
        for chunk in normalize_text(line).split():
            # An e-mail address often keeps the name a forger changed above it.
            if "@" not in chunk:
                page += [(word, number) for word in re.findall(r"\w+", chunk)
                         if word not in _NAME_LABELS]
    if cut:
        # Read "MARIE" as the signed "MARI", but not a word the name also holds in full.
        page = [(words[-1] if word.startswith(words[-1]) and word not in words else word, number)
                for word, number in page]

    for start in range(len(page) - len(words) + 1):
        end = start + len(words)
        if sorted(word for word, _ in page[start:end]) != wanted:
            continue
        first_line, last_line = page[start][1], page[end - 1][1]
        starts_a_line = start == 0 or page[start - 1][1] != first_line
        ends_a_line = end == len(page) or page[end][1] != last_line
        if first_line == last_line or (starts_a_line and ends_a_line):
            return name
    # The barcode holds no apostrophe: "D'EXEMPLE" is signed "D EXEMPLE" or "DEXEMPLE".
    joined = re.sub("['’]", "", pdf_text)
    if joined != pdf_text:
        return find_name_in_pdf(joined, name, cut)
    return None


def _cut_fields(twod_doc: TwoDocData) -> set[str]:
    """
    The fields the issuer had to cut short: marked so, or of the longest length allowed.

    Example:
        >>> _cut_fields(TwoDocData(header=None, fields=[TwoDocField("46", "EXEMPLE MARI", truncated=True)]))
        {'46'}
    """
    return {f.di for f in twod_doc.fields
            if f.truncated or len(f.value) >= FIELDS.get(f.di, {}).get("max", 1000)}


def _find_other_first_names(twod_doc: TwoDocData, pdf_text: str) -> str | None:
    """
    Search for the beneficiary printed with an initial, or with one more first name.

    The signed title must open the name: it introduces one person, so the words up
    to the surname are theirs ("Mme H. Exemple" is not Henry). An initial says less
    than a first name: it counts only when the page never writes the surname
    another way ("M. Paul Exemple" above a "M. H. Exemple" the forger forgot).

    Returns:
        The signed name when the page prints it that way, else None. Also None
        when the barcode does not tell the surname from the first name.

    Example:
        >>> td = TwoDocData(header=None, fields=[TwoDocField("10", "M/EXEMPLE/HENRY")])
        >>> _find_other_first_names(td, "M. H. Exemple")
        'M/EXEMPLE/HENRY'
        >>> _find_other_first_names(td, "M. Henry Paul Exemple")
        'M/EXEMPLE/HENRY'
        >>> _find_other_first_names(td, "M. Hugo Exemple") is None
        True
    """
    name = twod_doc.beneficiary_name or ""
    parts = name.split("/")  # title/surname/first name
    if len(parts) == 3:
        title, surname, first_name = parts
    elif not twod_doc.get_field("10"):
        title, first_name, surname = (twod_doc.get_field(di) for di in ("11", "12", "13"))
    else:
        return None
    surname, first_name = (re.findall(r"\w+", normalize_text(part or "")) for part in (surname, first_name))
    if not surname or not first_name:
        return None

    signed_title = normalize_text(title or "").rstrip(".")
    title = next((one for one in (_MAN, _WOMAN) if re.fullmatch(one, signed_title)), _TITLE)
    # An e-mail address often keeps the name a forger changed above it.
    page = "\n".join(re.sub(r"\S*@\S*", "", normalize_text(line)) for line in pdf_text.splitlines())
    gap = r"(?:\. ?| )"
    family = r"[^\w\n]".join(surname)
    last = rf"{family}(?![\w-])"  # not the start of "Exemple-Martin"
    first = r"[^\w\n]".join(first_name)
    one_more = rf"(?!(?:{_TITLE}|ET|OU|CHEZ)\b)[^\W\d_]+"
    if re.search(rf"\b{title}{gap}{first}[ -]{one_more}{gap}{last}", page):
        return name
    initials = re.findall(rf"\b{title}{gap}{first_name[0][0]}{gap}{last}", page)
    if initials and len(initials) == len(re.findall(rf"\b{family}", page)):
        return name
    return None


# The persons a 2D-Doc names besides the beneficiary: recipient, co-beneficiary,
# co-recipient, account holder, taxpayers 1 and 2. Next to each, the person whose
# name alone may stand for the couple on the page ("M OU MME EXEMPLE JEAN").
_PERSON_DIS = {"14": "14", "1I": "10", "1M": "14", "30": "30", "46": "46", "48": "46"}

_COUPLE_RE = re.compile(rf"\b{_TITLE}\.? (?:ET|OU) {_TITLE}\b")
_TITLE_OR_LINK_RE = re.compile(rf"\b(?:{_TITLE}|ET|OU)\b")


def _find_persons_in_pdf(pdf_text: str, name: str) -> str | None:
    """
    Search for a signed name that may hold two persons, titles left aside.

    The specification lets DI 30 write title, surname and first name in any
    order, for one holder or two. The page prints them together, or each one
    on their own.

    Example:
        >>> _find_persons_in_pdf("M. Paul et Mme Zoé Exemple", "M EXEMPLE PAUL ET MME EXEMPLE ZOE")
        'M EXEMPLE PAUL ET MME EXEMPLE ZOE'
        >>> _find_persons_in_pdf("M. Paul Exemple", "M EXEMPLE PAUL ET MME MARTIN ZOE") is None
        True
    """
    persons = [re.findall(r"\w+", _TITLE_OR_LINK_RE.sub("", part))
               for part in re.split(r"\b(?:ET|OU)\b", normalize_text(name))]
    persons = [" ".join(words) for words in persons if words]
    everyone = " ".join(dict.fromkeys(" ".join(persons).split()))  # a shared surname counts once
    if len(everyone.split()) < 2:
        return find_name_in_pdf(pdf_text, name)  # a lone surname needs its title next to it
    # "|" keeps the end of a line from being read with the next one: "Paul EXEMPLE", "Henry MARTIN".
    page = " |\n".join(map(normalize_text, pdf_text.splitlines()))
    if all(find_name_in_pdf(page, person) for person in persons):
        return name
    if len(persons) > 1 and find_name_in_pdf(_TITLE_OR_LINK_RE.sub("", page), everyone):
        return name  # "M. et Mme Paul et Zoé Exemple"
    return None


def _couple_line_names(pdf_text: str, name: str, alone: bool = False) -> bool:
    """
    Whether a line of the page names a couple after this person.

    With `alone`, no one else: a link left once the couple's titles are taken out
    joins two names ("M. et Mme Paul et Julie Exemple").

    Example:
        >>> _couple_line_names("M OU MME EXEMPLE JEAN", "EXEMPLE JEAN", alone=True)
        True
        >>> _couple_line_names("M ET MME JEAN ET JULIE EXEMPLE", "EXEMPLE JEAN", alone=True)
        False
    """
    words = set(re.findall(r"\w+", _TITLE_OR_LINK_RE.sub("", normalize_text(name))))
    # As in find_name_in_pdf, "N'DIAYE" on the page may be signed "NDIAYE".
    return bool(words) and any(
        _COUPLE_RE.search(line)
        and words <= set(re.findall(r"\w+", line + " " + re.sub("['’]", "", line)))
        and not (alone and re.search(r"\b(?:ET|OU)\b|&", _COUPLE_RE.sub("", line)))
        for line in map(normalize_text, pdf_text.splitlines()))


def _person_comparisons(twod_doc: TwoDocData, pdf_text: str) -> list[ComparisonMatch]:
    """
    Compare the persons of `_PERSON_DIS` against the visible text.

    Nothing is said of a name the issuer had to cut, of a page without text (a
    scan), nor of the second of a couple when the page prints one name for both.

    Example:
        >>> td = TwoDocData(header=None, fields=[TwoDocField("30", "M/EXEMPLE/HENRY")])
        >>> [(c.di, c.match) for c in _person_comparisons(td, "Titulaire : M. Paul Martin")]
        [('30', False)]
    """
    if not pdf_text.strip():
        return []
    cut = _cut_fields(twod_doc)
    comparisons = []
    for di, couple_di in _PERSON_DIS.items():
        name = twod_doc.person_name(di)
        if not name or cut & {di, *SPLIT_NAME_DIS.get(di, ())}:
            continue
        # The barcode holds no apostrophe: "D'EXEMPLE" is signed "D EXEMPLE" or "DEXEMPLE".
        found = (_find_persons_in_pdf(pdf_text, name)
                 or _find_persons_in_pdf(re.sub("['’]", "", pdf_text), name))
        second = di != couple_di
        first = twod_doc.person_name(couple_di) or ""
        if found is None and _couple_line_names(pdf_text, first, alone=second):
            if second:
                continue
            found = name
        # "M. et Mme Exemple Paul et Claire": both of them on the couple's line.
        elif found is None and second and _couple_line_names(pdf_text, f"{first} {name}"):
            found = name
        comparisons.append(ComparisonMatch(
            di=di, field_name=FIELDS[di]["fr"], twod_doc_value=name, pdf_value=found,
            match=found is not None, confidence=0.9))
    return comparisons


# Who a personal record is about (DI 6G/60/69/6A, e.g. on a driving-licence
# record, type AB). They bind the barcode to the page's holder but say nothing
# about the record itself (points, offences): see _signature_flags.
HOLDER_IDENTITY_DIS: dict[str, str] = {
    "6G": "Nom",
    "60": "Prénoms",
    "69": "Date de naissance",
    "6A": "Lieu de naissance",
}


def _holder_identity_comparisons(twod_doc: TwoDocData, pdf_text: str) -> list[ComparisonMatch]:
    """
    Compare the holder's identity fields of a 2D-Doc against the visible text.

    When the page shows none of them, nothing is compared: a scan without a
    text layer, or an extract of pages that do not carry the identity, cannot
    show them, and their absence says nothing about an edit. One field found
    is enough to know the page shows the holder; then each missing one counts.

    Example:
        >>> td = TwoDocData(header=None, fields=[TwoDocField("6G", "DUPONT"),
        ...                                      TwoDocField("69", "01021990")])
        >>> [(c.di, c.match) for c in _holder_identity_comparisons(td, "Dupont né le 01/02/1990")]
        [('6G', True), ('69', True)]
        >>> [(c.di, c.match) for c in _holder_identity_comparisons(td, "Martin né le 01/02/1990")]
        [('6G', False), ('69', True)]
        >>> _holder_identity_comparisons(td, "Page 1/5")
        []
    """
    wanted = []
    for di, label in HOLDER_IDENTITY_DIS.items():
        value = twod_doc.get_field(di)
        if not value:
            continue
        haystack = pdf_text
        if di == "69" and re.fullmatch("[0-9]{8}", value):
            shown = f"{value[:2]}/{value[2:4]}/{value[4:]}"  # signed as DDMMYYYY
            wanted.append((di, label, shown, find_date_in_pdf(pdf_text, value)))
            continue
        if di in ("60", "6A"):
            # "/" (several first names) and "-" (Saint-Denis vs Saint Denis)
            # are separators, not content: read them as spaces on both sides.
            separators = str.maketrans({"/": " ", "-": " "})
            value = value.translate(separators)
            haystack = pdf_text.translate(separators)
        if di in ("6G", "60"):
            found = find_name_in_pdf(haystack, value, cut=di in _cut_fields(twod_doc))
        else:
            found = find_text_in_pdf(haystack, value)
        wanted.append((di, label, value, found))
    if all(found is None for *_, found in wanted):
        return []
    return [
        ComparisonMatch(di=di, field_name=label, twod_doc_value=value, pdf_value=found,
                        match=found is not None, confidence=0.9)
        for di, label, value, found in wanted
    ]
