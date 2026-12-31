"""
The title or the subject line by which a document names itself.
"""

import re

from src.document_type.words import _GENTLE, _plain

# A document usually names itself at the top of page 1: "FACTURE",
# "ATTESTATION D'INSCRIPTION", "Certificate N°", "Spécifications Techniques".
# That is the document's own declaration, worth more than a word met in its
# body: an ANTS spec quoting invoice fields, or a ministry notice explaining
# an attestation, piled up keywords of the wrong type.
#
# TITLE_WINDOW characters of page 1 (whitespace collapsed) are searched; each
# type whose title phrase starts a word there gets TITLE_BONUS once. A title
# word is usually a keyword too ("facture"), so a document that names itself
# reaches the 3-point minimum on its title alone: "Attestation d'assurance"
# on a blank model is an attestation. Title words are nouns used as headings;
# "reçu" and "receipt" stay out because letters open with them.
TITLE_WINDOW = 120
TITLE_BONUS = 2
TITLES: dict[str, list[str]] = {
    # Not "reçu" or "receipt": a letter opens with "Nous avons reçu..."
    "invoice": ["facture", "invoice", "rechnung", "factura"],
    "attestation": ["attestation", "atteste que"],
    "certificate": ["certificat", "certificate", "déclaration de conformité",
                    "declaration of conformity"],
    "tax_document": ["avis d'imposition", "avis d'impôt", "avis de taxe", "situation fiscale",
                     "déclaration de cotisations", "déclaration sociale"],
    "payslip": ["bulletin de paie", "bulletin de salaire", "payslip"],
    "bank_statement": ["relevé de compte", "relevé bancaire", "extrait de compte",
                       "relevé des opérations", "bank statement", "account statement",
                       "statement of account"],
    "official_record": ["relevé d'information", "relevé de points",
                        "relevé de carrière", "relevé de situation", "relevé de notes",
                        "extrait kbis", "extrait k bis", "greffe du tribunal",
                        "situation au répertoire sirene"],
    "technical": ["spécification technique", "spécifications techniques",
                  "protocole technique", "documentation technique",
                  "fiche technique", "fiche produit", "technical specification",
                  "datasheet", "data sheet"],
    "legal_notice": ["notice d'information", "conditions générales",
                     "mentions légales", "terms and conditions"],
}

# A French letter names itself on its subject line, wherever the address
# block pushes it: "Objet : Attestation" sat 250 characters down a France
# Travail letter, out of the title area. Page 1 only: an appendix that quotes
# a subject line is not the document's own declaration.
_SUBJECT_LINE = re.compile(r"(?<!\w)objet\s*:\s*")


def _title_types(first_page: str) -> set[str]:
    """Return the types named in the title area or on the subject line of page 1.

    Examples:
        >>> sorted(_title_types("FACTURE GARAGE DU PORT 34 BOULEVARD"))
        ['invoice']
        >>> sorted(_title_types("Spécifications Techniques Date : 17/06/2024"))
        ['technical']
        >>> sorted(_title_types("Ministère chargé du Logement Recours amiable"))
        []
        >>> sorted(_title_types("M. DUPONT 1 rue de la Paix ... Objet : Attestation Monsieur"))
        ['attestation']
    """
    page = " ".join(first_page.split()).lower()
    plain_page = _plain(page)

    def is_title(phrase: str, text: str) -> bool:
        # Anywhere in the top window
        if re.search(r"(?<!\w)" + re.escape(phrase), text[:TITLE_WINDOW]):
            return True
        # After "Objet :", only as its first words
        return any(text[m.end():].startswith(phrase) for m in _SUBJECT_LINE.finditer(text))

    # A gentle kind is named with its accents only, like its keywords (_GENTLE)
    return {doc_type for doc_type, phrases in TITLES.items()
            if any(is_title(ph, page) if doc_type in _GENTLE else is_title(_plain(ph), plain_page)
                   for ph in phrases)}
