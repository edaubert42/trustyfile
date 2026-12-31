"""
The words and patterns that count one point each for a type.
"""

import re
import unicodedata

# Each type has a list of keywords to search for (case-insensitive).
# A document scores +1 for each keyword found (presence, not count).
# The type with the highest score wins. Tie → unknown.
# Minimum score to classify: 3 keywords must match.
KEYWORDS: dict[str, list[str]] = {
    "invoice": [
        # French
        "facture", "montant dû", "total ttc", "total ht", "tva", "siret",
        "iban", "numéro de facture", "régler avant", "échéance", "devis",
        "bon de commande", "acompte", "solde",
        "total à payer", "total a payer", "hors taxes", "sous-total",
        "votre facture", "prix unitaire", "frais de livraison",
        # English
        "invoice", "amount due", "payment due", "vat number", "tax invoice",
        "billing address", "purchase order", "remittance", "receipt",
        "subtotal", "total due", "unit price",
        # German (ZUGFeRD / XRechnung invoices)
        "rechnung", "rechnungsnummer", "rechnungsdatum", "umsatzsteuer",
        "mwst", "ust-id", "nettobetrag", "bruttobetrag", "gesamtbetrag",
        "zahlbar",
        # Spanish
        "factura", "importe", "base imponible",
        # Transport / trade papers an issuer generates once, like an invoice
        # (investigation doc 1, a bill of lading, fell into legal_notice)
        "bill of lading", "connaissement", "shipper", "consignee",
        "port of loading", "port of discharge", "lettre de voiture",
    ],
    "identity": [
        # Termes exclusifs aux pièces d'identité officielles — ne pas ajouter ici
        # des termes génériques ("date de naissance", "nationalité", "nationality",
        # "date of birth"...) qui apparaissent aussi dans les CVs, formulaires, etc.
        # French
        "carte nationale d'identité", "passeport",
        "permis de conduire", "titre de séjour",
        # English
        "national identity card", "national id card",
        "driving licence", "driving license",
        # Marqueurs MRZ — impossibles dans tout autre contexte
        "machine readable zone", "<<<<<",
    ],
    "certificate": [
        # French
        "certificat", "certifie que", "certifions que", "homologation",
        "conformité", "attestons", "délivrons le présent",
        # English
        "certificate", "certify", "hereby certifies", "compliance",
        "certification", "this is to certify",
    ],
    "attestation": [
        # French
        "attestation", "je soussigné", "je soussignée", "certifie sur l'honneur",
        "domicilié", "l'intéressé", "atteste que", "bonne foi",
        # The Urssaf's: contributions paid ("attestation de vigilance")
        "attestation de fourniture", "attestation de vigilance", "code de sécurité",
        # English
        "attestation", "i the undersigned", "hereby attest", "good faith",
    ],
    "tax_document": [
        # French
        "avis d'imposition", "revenus", "déclaration de revenus",
        "impôt sur le revenu", "dgfip", "direction générale des finances",
        "revenu fiscal de référence", "déclaration fiscale", "cotisation",
        "avis d'impôt", "finances publiques", "impots.gouv.fr", "impôts.gouv.fr",
        "service des impôts", "numéro fiscal", "référence de l'avis",
        "cfe", "mise en recouvrement", "centre des finances",
        # Social contributions: the Urssaf's notices to a company or a self-employed person
        "cotisations et contributions", "cotisations sociales", "contributions sociales",
        "code de la sécurité sociale", "travailleur indépendant", "appel de cotisations",
        # English
        "tax return", "tax assessment", "income tax", "fiscal year",
        "tax authority", "taxable income",
    ],
    "payslip": [
        # Wording of the French model payslip (bulletin de paie). Kept to
        # terms a tax notice or an invoice does not print: "impôt sur le
        # revenu" and "prélèvement à la source" also appear on a tax notice,
        # so they are deliberately NOT listed here.
        # French
        "bulletin de paie", "bulletin de salaire", "net à payer avant impôt",
        "net payé", "salaire de base", "salaire brut", "net imposable",
        "net social", "cotisations salariales", "part salariale",
        "part patronale", "convention collective", "congés payés",
        "date d'entrée", "matricule", "urssaf", "taux personnalisé",
        # English
        "payslip", "pay slip", "gross pay", "net pay",
    ],
    "bank_statement": [
        # Words of a statement's balance and transaction table. Left out on
        # purpose: "iban", "bic", "solde", "débit", "crédit", "virement" and
        # "prélèvement", which an invoice prints in its payment details (5
        # legit invoices of the corpus carry "débit", 4 "virement").
        # French
        "relevé de compte", "relevé bancaire", "extrait de compte",
        "relevé des opérations", "solde initial", "solde final", "ancien solde",
        "nouveau solde", "solde créditeur", "solde débiteur",
        "titulaire du compte", "numéro de compte", "date de valeur",
        "date d'opération", "total des opérations", "découvert autorisé", "agios",
        "solde précédent", "date valeur", "total des mouvements", "compte courant",
        "garantie des dépôts", "vir sepa",
        # English
        "bank statement", "account statement", "statement of account",
        "statement period", "opening balance", "closing balance",
        "beginning balance", "ending balance", "account summary",
        "account number", "account holder", "deposits", "withdrawals",
        "checking", "savings account", "sort code", "routing number", "balance",
    ],
    "official_record": [
        # A record an administration prints from its register: the driving-
        # licence record (RII), a pension career record, a school transcript.
        # Not "permis de conduire" alone: it belongs to identity.
        "relevé d'information intégral", "relevé de points", "solde de points",
        "neph", "système national des permis de conduire", "titulaire du permis",
        "relevé de carrière", "relevé de situation individuelle",
        "relevé de notes",
        # The extract of the company register (Kbis)
        # Not the register nor its court alone ("greffe du tribunal"): contracts name them too.
        "extrait kbis", "extrait k bis", "extrait d'immatriculation", "immatriculation principale",
        "répertoire sirene",
    ],
    "technical": [
        # French — protocoles, specs, documentations techniques
        "protocole technique", "spécification technique", "cahier des charges",
        "référentiel technique", "documentation technique", "api", "endpoint",
        "authentification", "webservice", "swagger", "json", "xml",
        "requête http", "réponse http", "rest", "soap", "wsdl",
        "schéma xsd", "flux", "échange de données", "interopérabilité",
        "architecture technique", "environnement de production", "environnement de test",
        # English
        "technical specification", "technical protocol", "api documentation",
        "request", "response", "authentication", "authorization",
        "payload", "schema", "interface description",
    ],
    "scientific": [
        # French / universal
        "abstract", "résumé", "introduction", "methodology", "méthodologie",
        "references", "bibliographie", "keywords", "mots-clés", "doi:",
        "journal of", "proceedings", "arxiv", "issn", "peer-reviewed",
        "université", "laboratory", "fig.", "figure", "table",
        # English
        "conclusion", "discussion", "hypothesis", "experiment",
        "results", "citation", "literature review",
    ],
    "legal_notice": [
        # French
        "notice d'information", "conditions générales", "mentions légales",
        "règlement intérieur", "modalités", "en vigueur", "préambule",
        "cgu", "cgv", "article 1", "article 2", "conformément",
        # English
        "terms and conditions", "legal notice", "privacy policy",
        "terms of service", "general conditions", "in accordance with",
    ],
}

# Some invoice signals are too short or too variable for a plain substring:
# "ht" is inside "light" and "https", and an amount is any number followed by
# a currency. A regex adds word boundaries and shapes. Each pattern found adds
# +1 to its type, exactly like a keyword.
#
# Why (2026-11-12): a restaurant invoice typed in Word ("FC A21012026", a
# HT/TVA table in euros, "sarl - RCS BREST" in the footer) matched only "tva"
# and "siret", fell into "unknown", and an Acrobat edit then scored GENUINE 81.
#
# Measured on the 205-PDF corpus: ht/ttc, a VAT rate, RCS and an
# intra-community VAT number appear on invoices only. An amount in euros also
# appears on tax notices and legal notices, a legal form on one technical spec:
# alone they never reach the 3-signal minimum.
#
# Each pattern is one MEANING in French and English ("TVA 10%" and "VAT 20%"
# are the same signal), so a bilingual invoice does not count it twice. An
# English receipt with no word "invoice" ("£375.14 ... VAT 20% ... Ltd ...
# Registered in England") was "unknown" too before the English forms.
PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "invoice": [
        # An amount with its currency: "375.14 Euros", "1 200,00 €", "43.8 EUR",
        # "£375.14", "$129.90", "120.00 GBP"
        re.compile(r"[£$]\s?\d"
                   r"|\d[\d  .,]*\s?(?:€|£|\$|euros?\b|eur\b|gbp\b|usd\b)"),
        # Net / gross markers as whole words: "HT 10 %", "Total TTC", "excl. VAT".
        # Not "light", "https" or "private".
        re.compile(r"\b(?:ht|ttc|vat)\b"),
        # A tax rate: "TVA 10%", "TVA à 5,5 %", "VAT 20%", "VAT @ 20%",
        # "Sales tax 8.25%", "GST 10%"
        re.compile(r"\b(?:tva|vat|sales tax|gst)\s*(?:à|@)?\s*\d{1,2}(?:[.,]\d+)?\s?%"),
        # Company forms. "sa" is left out (a French word), "inc" needs a word
        # boundary ("incl." does not match).
        re.compile(r"\b(?:sarl|sas|sasu|eurl|snc|ltd|llc|llp|inc|plc|gmbh)\b"),
        # A credit note: "Avoir n° 12". Not the bare word, which is also the
        # verb "to have" ("vous devez avoir"): a 2D-Doc spec became an invoice.
        re.compile(r"(?<!\w)avoir\s*(?:n°|no\b|num[ée]ro)"),
        # Trade register: "RCS BREST B 789 397 759", "Registered in England
        # No 01234567", "Company No 01234567", "Company registration number"
        re.compile(r"\brcs\b|registered in (?:england|scotland|wales|northern ireland)"
                   r"|company (?:registration )?(?:no\b|number)"),
        # The seller's VAT number: "Numéro de TVA intracommunautaire", "N° TVA",
        # "VAT Reg No", "VAT registration number", "VAT No"
        re.compile(r"tva intracommunautaire|num[ée]ro de tva|n°\s?tva"
                   r"|vat (?:reg(?:istration)?\.? )?(?:no\b|number)"),
    ],
}


def _plain(text: str) -> str:
    """Lower case, no accent, one kind of apostrophe: titles in capitals are often printed "RELEVE DE COMPTE".

    Example:
        >>> _plain("Avis D’IMPÔT")
        "avis d'impot"
    """
    letters = unicodedata.normalize("NFD", text.lower().replace("’", "'"))
    return "".join(c for c in letters if not unicodedata.combining(c))


def _keyword_regex(keyword: str) -> re.Pattern[str]:
    """Compile a keyword so that it cannot match from inside another word.

    A plain substring test found "api" in "rapide", "rest" in "restaurant"
    and "table" in "acceptable", each adding a point to the wrong type.

    Every keyword must START a word (no letter or digit just before it), so
    plurals and derived forms still match: "certificat" finds "certificats",
    "certify" finds "certifying". Short keywords (4 characters or less:
    "api", "rest", "cgv", "tva"...) must also END the word: as prefixes
    they hide in too many words ("restaurant", "apiculture").

    Measured 2026-11-12: requiring whole words for every keyword broke 8
    corpus documents for 1 fixed (plurals, "certifies", German compounds).

    Examples:
        >>> bool(_keyword_regex("api").search("une api rest"))
        True
        >>> bool(_keyword_regex("api").search("un paiement rapide"))
        False
        >>> bool(_keyword_regex("rest").search("le restaurant"))
        False
        >>> bool(_keyword_regex("table").search("acceptable"))
        False
        >>> bool(_keyword_regex("certificat").search("les certificats"))
        True
    """
    kw = re.escape(keyword)
    end = r"(?!\w)" if len(keyword) <= 4 else ""
    return re.compile(r"(?<!\w)" + kw + end)


# Kinds that get the gentle rules: their words and titles are not searched without accents, or the
# English "references" would count each time a French letter says "Références".
_GENTLE = frozenset({"technical", "scientific", "legal_notice"})

# One compiled regex per DISTINCT keyword: "attestation" sits in both the
# French and the English list and used to count twice.
_KEYWORD_RES: dict[str, list[re.Pattern[str]]] = {
    doc_type: [_keyword_regex(kw) for kw in dict.fromkeys(map(str.lower if doc_type in _GENTLE else _plain, keywords))]
    for doc_type, keywords in KEYWORDS.items()
}
