"""
"Signed electronically (eIDAS, PAdES)": a sentence is not a signature (issue #131).

A signed PDF holds a signature its reader can check (pades.py). A page that only
SAYS it is certified, in a file without any signature, asks to be believed on
its word. It never goes further than "to be checked": a signed document that was
printed again to PDF honestly loses its signature and keeps the sentence.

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
    r"|(?:retourn|renvoy|return)\w*|selon|suite|votre|vos|convien\w*|convenu|accept\w*|reconna\w*|non|pas|d[ée]tach[ée]e"
    r"|nos|our|mandat\s+de\s+pr[ée]l[èe]vement|documents\s+contractuels|order\s+form"
    r"|may|can|will|shall|must|should|if|when|your|agree[ds]?|not|detached)\b", re.I)
# What must stand before the claim for it to speak of THIS document: nothing, its title
# ("Devis n° 1042 et annexes", "Le présent contrat", "Ceci est un document"), or a verb
# ("La facture est dûment", "Le client a lu et"). Anything else is a rule or another
# document: "un document signé...", "nos contrats signés...", "un exemplaire signé...".
# A title that is not in the list is missed, on purpose.
_TITLE = (r"(?:document|contrat|avenant|bail|facture|devis|bulletin|attestation|certificat|bon|quittance|re[çc]u"
          r"|proposition|offre|convention|accord|acte|mandat|ordre|relev[ée]|proc[èe]s-verbal|pv|lettre|note"
          r"|avis|rapport|dossier|annexes?|fichier|pdf|contract|agreement|invoice|quote|order|statement|receipt"
          r"|certificate|report|letter|file)")
_NAME = rf"(?:{_TITLE}|(?:d['’]|(?:de|du|des|of)\s+(?:la\s+)?)[\w'’-]+|et|and|n°|[\w/-]*\d[\w/-]*)"
_THIS_DOCUMENT = re.compile(
    rf"(?:^\W*|\s(?-i:(?=[A-ZÀ-Ý])))(?:(?:ceci est une?|this is an?|cet?|cette|this|le pr[ée]sent|la pr[ée]sente)\s+)?"
    rf"(?>{_NAME}\W+)*+$"          # never tried twice: the text can be hostile
    r"|^(?!\W*(?:une?|tou\w*|chaque|an?|any|every|all)\b).*\b"
    r"(?:est|sont|a|ont|[ée]t[ée]|is|are|was|were|has|have|been)(?:\s+(?:\w+ment|bien|duly))?"
    r"(?:\s+\w+(?:,\s+\w+)*\s+(?:et|and))?\s+$", re.I | re.S)
_REQUEST = re.compile(r"\b(?:merci|veuillez|v[ée]rifi(?:er|ez)|assurez|please|ensure)\b", re.I)
# English can put the claim before a document: "electronically signed records", "a digitally
# signed copy". It is about this one only after "this" or a verb ("is digitally signed to...").
_SIGNED_THING = re.compile(
    r"\w+\s+signed\s+(?!(?:by|with|under|on|using|via|and|in|at|through|for|to|as|pursuant|according)\b)"
    r"(?-i:[a-z]+)", re.I)
_THIS_IS = re.compile(r"\b(?:this(?:\s+is\s+an?)?|is|are|was|were|been)(?:\s+(?:\w+ly))?\s+$", re.I)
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
        thing = _SIGNED_THING.match(said)
        if thing and (thing[0].endswith("s") or before.strip()) and not _THIS_IS.search(before):
            continue
        if _REQUEST.search(before) or not (said[0].isupper() or _THIS_DOCUMENT.search(before)):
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
        severity="high",        # soft: alone it asks for a check (scoring.CONTRADICTION_CODES)
        code="STRUCT_CLAIMED_SIG_MISSING",
        message="The page says it holds a certified electronic signature, but the file has none",
        details={"claim": claim[:200]},
    )]
