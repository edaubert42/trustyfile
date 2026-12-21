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
# A general rule starts with any document ("un document signé...", "que les contrats
# signés..."), or says what a signature is worth ("nos contrats signés... ont la même
# valeur"). "Ce document signé... a la même valeur" still speaks of this one.
_ANY_DOCUMENT = re.compile(
    r"(?:^\W*|,\s*|\b(?:que|that)\s+)(?:une?|tou(?:te?s?|s)|chaque|les|des|an?|any|every|all)"
    r"(?:\s+(?!(?:est|sont|a|ont|[ée]t[ée]|is|are|was|were|has|have|been)\b)[\w'’-]+){1,3}\s+$", re.I)
_WORTH = re.compile(
    r"\b(?:a|ont|est|sont|vaut|valent|poss[èe]d\w+|produi\w+|has|have|is|are)\b[^.;]{0,40}"
    r"\b(?:valeur|valables?|valides?|force|effets?|value|valid|effects?|force|admissible|binding)\b", re.I)
_THIS_DOCUMENT = re.compile(r"\b(?:ce|cet|cette|ceci|pr[ée]sente?|this|here)\b", re.I)
# The end of a sentence: not the dot of an initial ("A. Martin", "É. Martin"), nor
# before a sentence about the certificate, which goes on with the claim.
# [^\W\d_a-zà-ÿ] reads: a letter that is not lowercase, accented or not.
_DOT = r"(?<!\b[^\W\d_a-zà-ÿ])[.;!?](?=\s|$)(?!\s*(?i:certificat|(?:digital|qualified) certificate))"
# Lines often end without a dot. Before the claim, a line that starts with a capital
# is a new sentence. After it, a name can start the line ("signé par Jean / Dupont"):
# only the usual first words of a sentence count.
_START = re.compile(rf"{_DOT}|\n\s*(?=[A-ZÀ-Ý])")
_END = re.compile(
    rf"{_DOT}|\n\s*(?=(?:Les?|La|L['’]|Une?|Nous|Nos|Notre|Vous|Vos|Votre|Ces?|Cette|Pour|En|Si"
    r"|The|An?|We|Our|You|Your|This|These|For|If)\b)")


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
    text = unicodedata.normalize("NFC", text)
    for claim in _SIGNED.finditer(text):
        # One letter more, then removed: a new line is judged by its first letter.
        before = _START.split(text[max(0, claim.start() - 100):claim.start() + 1])[-1][:-1]
        said = _END.split(text[claim.start():claim.end() + 200])[0]
        if _ANY_DOCUMENT.search(before) or _WORTH.search(said) and not _THIS_DOCUMENT.search(before):
            continue
        # Once the proof is named, any new line ends it: "eIDAS)\nMerci de votre confiance".
        proof = _CHECKABLE.search(said)
        end = proof.end() if proof else claim.end() - claim.start()
        said = said[:end] + _START.split(said[end:])[0]
        if _CHECKABLE.search(before + said) and not _NOT_THIS_DOCUMENT.search(before + said):
            return " ".join(said.split())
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
