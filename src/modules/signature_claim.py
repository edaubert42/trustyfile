"""
"Signed electronically (eIDAS, PAdES)": a sentence is not a signature (issue #131).

A signed PDF holds a signature its reader can check (pades.py). A page that only
SAYS it is certified, in a file without any signature, asks to be believed on
its word. The flag stays mild: a signed document that was printed again to PDF
honestly loses its signature and keeps the sentence.

Skipped: "signed electronically" alone (a stamp in a workflow, a name typed in a
box), and contract clauses about how a document may be signed.
"""

import re
import unicodedata

from src.models import Flag

# Same value as analyzer.MIN_TEXT_CHARS_PER_PAGE: below it the page is a scan.
_MIN_CHARS_PER_PAGE = 50

# The page says the document IS signed...
_SIGNED = re.compile(
    r"\bsign[ée]e?s?\s+(?:[ée]lectroniquement|num[ée]riquement)\b"
    r"|\b(?:rev[êe]tue?|munie?)\s+d['’]une\s+signature\s+(?:[ée]lectronique|num[ée]rique)\b"
    r"|\bsignature\s+[ée]lectronique\s+(?:qualifi[ée]e\s+)?(?:appos[ée]e|v[ée]rifi[ée]e|valide)\b"
    r"|\b(?:electronically|digitally)\s+signed\b", re.I)
# ...with a signature anybody could check. "Certificat" alone can be the document
# itself ("certificat de travail signé électroniquement").
_CHECKABLE = re.compile(
    r"\beIDAS\b|\bPAdES\b|\bsignature\s+(?:[ée]lectronique\s+)?qualifi[ée]e\b"
    r"|\bqualified\s+(?:electronic\s+)?signature\b"
    r"|\bcertificat\s+(?:[ée]lectronique|num[ée]rique|qualifi[ée]|d[ée]livr[ée]\s+par)\b"
    r"|\b(?:digital|qualified)\s+certificate\b", re.I)
# The sentence is a rule, or speaks of another document.
_NOT_THIS_DOCUMENT = re.compile(
    r"\b(?:peut|peuvent|pourra|pourront|sera|seront|[êe]tre|doit|doivent|devra|devront|si|lorsqu\w*"
    r"|selon|suite|votre|vos|convien\w*|convenu|accept\w*|reconna\w*|non|pas|d[ée]tach[ée]e"
    r"|may|can|will|shall|must|should|if|when|your|agree\w*|not|detached)\b", re.I)
# The end of a sentence, or a new line that starts one. Not the dot of an initial
# ("A. Martin", "É. Martin"), nor a sentence about the certificate, which goes on with
# the claim. [^\W\d_a-zà-ÿ] reads: a letter that is not lowercase, accented or not.
_SENTENCE_END = re.compile(
    r"(?:(?<!\b[^\W\d_a-zà-ÿ])[.;!?](?=\s|$)|\n\s*(?=[A-ZÀ-Ý]))(?!\s*(?i:certificat|(?:digital|qualified) certificate))")


def find_signature_claim(text: str) -> str | None:
    """What the page says of a checkable signature it would hold, or None.

    Example:
        >>> find_signature_claim("Document signé électroniquement (signature qualifiée eIDAS).")
        'signé électroniquement (signature qualifiée eIDAS)'
        >>> find_signature_claim("Le contrat peut être signé électroniquement (eIDAS).") is None
        True
        >>> find_signature_claim("Signé électroniquement par A. Martin") is None
        True
    """
    for sentence in _SENTENCE_END.split(unicodedata.normalize("NFC", text)):
        claim = _SIGNED.search(sentence)
        if claim and _CHECKABLE.search(sentence) and not _NOT_THIS_DOCUMENT.search(sentence):
            return " ".join(sentence[claim.start():].split())
    return None


def check_signature_claim(text_by_page: list[str]) -> list[Flag]:
    """STRUCT_CLAIMED_SIG_MISSING. The caller checks that the file holds no signature."""
    text = "\n".join(text_by_page)
    if len("".join(text.split())) < _MIN_CHARS_PER_PAGE * len(text_by_page):
        return []
    claim = find_signature_claim(text)
    if claim is None:
        return []
    return [Flag(
        severity="high",        # soft: alone it does not leave GENUINE
        code="STRUCT_CLAIMED_SIG_MISSING",
        message="The page says it holds a certified electronic signature, but the file has none",
        details={"claim": claim[:200]},
    )]
