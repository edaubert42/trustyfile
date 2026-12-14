"""
The site's content, as plain data: guides, checker tools, per-language chrome.

No rendering here. `GUIDES` and `TOOLS` are read by two consumers:
`src/site/render.py`, which turns them into the static pages, and the results
page (`src/web/views/links.py`), which links a finding to the guide or tool
that explains it. Keeping the data apart from the renderer is what lets the
app read a slug without importing 800 lines of HTML templating.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repository root — this file lives in src/site/, so two levels up.
ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = ROOT / "public" / "guides"

SITE = "https://www.trustyfile.com"


# Default `published` / `modified` date for the guides written before pages
# carried their own dates. Bumped by hand when a guide is substantially
# rewritten — never auto-set to "today" on every build: a lastmod that moves
# without the content moving is the kind of freshness signal Google discounts.
LAST_MODIFIED = "2026-08-13"

# The day the checker tools first went live; their sitemap <lastmod>.
TOOLS_LAUNCHED = "2026-09-03"


@dataclass
class Section:
    """One <h2> block: a heading plus its paragraphs and optional bullets."""

    heading: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)


@dataclass
class Guide:
    """A single guide page, in a single language.

    Attributes:
        slug: URL segment. FR pages live at /guides/<slug>, EN at
            /en/guides/<slug>. The two languages use *different* slugs on
            purpose — a French URL should read as French.
        title: <title> and og:title. Kept under ~60 chars so Google does not
            truncate it in the results page.
        description: meta description. ~150-160 chars is the display budget.
        heading: the on-page <h1>. Differs from `title` deliberately: the title
            competes in a results list, the h1 addresses a reader who already
            arrived.
        intro: lead paragraph, rendered right under the h1.
        sections: the body.
        counterpart: slug of the same guide in the other language, for the
            hreflang links. None while a translation does not exist yet.
        published: ISO date the page first went live (Article datePublished).
        modified: ISO date of the last substantive rewrite (dateModified, the
            visible "updated" line and the sitemap <lastmod>). Bump by hand.
        tools: slugs of the checker tools (TOOLS[lang]) worth offering at the
            end of this guide, e.g. the IBAN checker under the fake-RIB guide.
            Slugs rather than objects so a typo fails the tests, not the reader.
        audience: which section of the hub lists this guide — "individuals"
            (rental files, personal documents), "business" (suppliers, company
            paperwork) or "method" (how PDFs and 2D-Doc work, for everyone).
        key_points: the "In short" box under the intro — 3 or 4 plain-text
            sentences, each one answering on its own, so an AI answer engine
            can quote any single one without the rest of the page. Example:
            ["Check the PDF's Producer field: ...", "Count the revisions: ..."].
            Empty list = no box (the guide renders as before).
        faq: (question, answer) pairs shown at the end of the guide and
            mirrored as FAQPage JSON-LD. Plain text. Questions are phrased
            the way people ask an assistant, e.g. ("Does a valid IBAN prove
            the bank details are genuine?", "No. ...").
    """

    slug: str
    title: str
    description: str
    heading: str
    intro: str
    sections: list[Section]
    counterpart: str | None = None
    published: str = LAST_MODIFIED
    modified: str = LAST_MODIFIED
    tools: list[str] = field(default_factory=list)
    audience: str = ""
    # Empty by default so a guide without them still builds (no box, no FAQ).
    key_points: list[str] = field(default_factory=list)
    faq: list[tuple[str, str]] = field(default_factory=list)


AUDIENCES = ("individuals", "business", "method")  # hub section order


@dataclass
class Tool:
    """A standalone checker page (IBAN / SIRET / SIREN), in a single language.

    Same head/nav/footer as a guide, plus a form whose validation runs in the
    visitor's browser: nothing is sent anywhere. FR pages live at
    /outils/<slug>, EN at /en/tools/<slug>.

    Attributes:
        kind: "iban" | "siret" | "siren" | "vat" | "nir" — selects the JS validator and the
            result messages (CHROME[lang]["tool_i18n"]).
        placeholder: example value shown in the empty input.
        sections: the explanatory body under the form: what the check proves,
            what it does not, how the algorithm works.
        modified: ISO date of the last substantive change (sitemap <lastmod>).
        guides: slugs of the guides (GUIDES[lang]) to offer under the tool —
            the IBAN checker points at the fake-RIB and supplier-fraud guides.
    """

    slug: str
    title: str
    description: str
    heading: str
    intro: str
    kind: str
    placeholder: str
    sections: list[Section]
    counterpart: str | None = None
    modified: str = TOOLS_LAUNCHED
    guides: list[str] = field(default_factory=list)


# --- Per-language chrome -----------------------------------------------------
# Everything that wraps the content: labels, the index page, the back link.

CHROME = {
    "fr": {
        "lang": "fr",
        "locale": "fr_FR",
        "app_url": SITE + "/",
        "index_path": "/guides/",
        "guides_path": "/guides",
        "index_title": "Guides - Vérifier un document PDF | TrustyFile",
        "index_description": (
            "Guides pratiques pour vérifier un document : facture, RIB, Kbis, "
            "attestation Urssaf, justificatif de domicile, fiche de paie, avis "
            "d'imposition, PDF modifié."
        ),
        "audience_headings": {
            "individuals": "Particuliers et dossiers de location",
            "business": "Entreprises et fournisseurs",
            "method": "Méthode et technique",
        },
        "index_heading": "Guides de vérification documentaire",
        "index_intro": (
            "Comment reconnaître un document falsifié, quels indices techniques "
            "regarder, et ce qu'une vérification automatique peut ou ne peut pas "
            "prouver. Chaque guide traite une question précise."
        ),
        "index_outro": (
            "Ces guides décrivent la méthode. Pour l'appliquer à un document, "
            "TrustyFile effectue ces contrôles automatiquement et gratuitement."
        ),
        "cta": "Analyser un document gratuitement",
        "nav_guides": "Guides",
        "read_more": "Lire le guide",
        "toc": "Sommaire",
        "related": "Autres guides",
        "updated": "Mis à jour le {date}",
        "key_points": "En bref",
        # The method page (Organization.publishingPrinciples on the landing).
        "method_slug": "comment-fonctionne-trustyfile",
        # Landing page metadata (<head> only). The page itself is rendered by
        # the web app, see landing_head_args() and src/web/app.py.
        "landing_path": "/",
        "landing_title": "Détecteur de faux documents PDF gratuit en ligne | TrustyFile",
        "landing_description": (
            "Vérifiez gratuitement l'authenticité d'un document PDF : facture, "
            "bulletin de salaire, RIB, avis d'imposition. Les retouches repérées en "
            "quelques secondes."
        ),
        "landing_og_description": (
            "Déposez un PDF et obtenez un score de confiance instantané. Détecte les "
            "faux documents, falsifications, incohérences de polices et anomalies de dates."
        ),
        "landing_twitter_description": (
            "Vérificateur de documents PDF gratuit. Déposez un PDF et obtenez un "
            "score de confiance instantané."
        ),
        "landing_og_image_alt": "TrustyFile — détecteur de fraude documentaire",
        "landing_webapp_description": (
            "Détecteur de fraude documentaire gratuit en ligne. Analysez vos PDF pour "
            "détecter les modifications, falsifications et incohérences."
        ),
        "landing_feature_list": [
            "Analyse des métadonnées PDF",
            "Détection des incohérences de dates et de montants",
            "Analyse des polices et des images embarquées",
            "Analyse de la structure interne du PDF",
            "Détection du texte masqué ou recouvert",
            "Vérification SIRET / SIREN / TVA",
            "Lecture et vérification des codes 2D-Doc",
        ],
        "lang_switch": "EN",
        # Free checker tools (/outils/<slug>)
        "tools_path": "/outils",
        "tools_heading": "Outils gratuits",
        "tools_intro": (
            "Un numéro à vérifier plutôt qu'un document entier ? Ces outils "
            "contrôlent la clé d'un IBAN, d'un SIRET, d'un SIREN, d'un numéro de "
            "TVA ou d'un numéro de sécurité sociale directement dans votre navigateur."
        ),
        "tool_button": "Vérifier",
        "tool_privacy": (
            "Le calcul se fait dans votre navigateur : le numéro saisi n'est envoyé "
            "à aucun serveur."
        ),
        "related_tools": "Autres outils",
        "open_tool": "Ouvrir l'outil",
        "tool_i18n": {
            "format_iban": "Format inattendu : un IBAN commence par deux lettres (pays) et deux chiffres (clé), suivis de 11 à 30 caractères.",
            "valid_iban": "Clé de contrôle valide (mod 97)",
            "invalid_iban": "Clé de contrôle invalide : ce numéro n'est pas un IBAN correctement formé — chiffre erroné, caractère manquant ou numéro inventé.",
            "country": "Pays : {country}",
            "length_ok": "Longueur conforme pour {country} ({n} caractères)",
            "length_ko": "Longueur inhabituelle pour {country} : {n} caractères au lieu de {expected}",
            "length_unknown": "Longueur non vérifiée : pays hors de la table de référence",
            "rib_ok": "Clé RIB valide (IBAN français)",
            "rib_ko": "Clé RIB invalide : les deux derniers chiffres ne correspondent pas au compte",
            "format_siret": "Un SIRET compte exactement 14 chiffres",
            "valid_siret": "Clé de contrôle valide",
            "invalid_siret": "Clé de contrôle invalide : ce numéro n'est pas un SIRET correctement formé",
            "siren_part": "SIREN {siren} · NIC {nic}",
            "la_poste": "Établissement La Poste : règle spécifique appliquée (somme des chiffres multiple de 5)",
            "format_siren": "Un SIREN compte exactement 9 chiffres",
            "valid_siren": "Clé de contrôle valide",
            "invalid_siren": "Clé de contrôle invalide : ce numéro n'est pas un SIREN correctement formé",
            "vat_hint": "Numéro de TVA intracommunautaire correspondant : FR{key} {siren}",
            "format_vat": "Format inattendu : un numéro de TVA français s'écrit FR, deux chiffres de clé, puis les 9 chiffres du SIREN. Les clés comportant des lettres (rares) ne sont pas vérifiées par cet outil.",
            "valid_vat": "Clé de contrôle valide : la clé correspond au SIREN",
            "invalid_vat": "Clé de contrôle invalide : ce numéro de TVA n'est pas cohérent",
            "vat_parts": "Clé {key} · SIREN {siren}",
            "vat_siren_ko": "Le SIREN contenu dans le numéro échoue lui-même à la formule de Luhn : le numéro est mal recopié ou inventé",
            "vat_key_expected": "Le SIREN est bien formé mais sa clé de TVA devrait être {expected}",
            "format_nir": "Format inattendu : un numéro de sécurité sociale compte 13 chiffres (le département peut s'écrire 2A ou 2B) suivis d'une clé à deux chiffres, soit 15 caractères (13 sans la clé pour la calculer).",
            "valid_nir": "Clé de contrôle valide",
            "invalid_nir": "Clé de contrôle invalide : ce numéro n'est pas un NIR correctement formé — chiffre erroné ou numéro inventé",
            "nir_parts": "{sex} · naissance {month}/{year} · département ou pays {dept}",
            "nir_male": "Homme",
            "nir_female": "Femme",
            "nir_temporary": "Numéro provisoire",
            "nir_key_expected": "Clé attendue pour ces 13 chiffres : {expected}",
            "format_rib": "Format inattendu : un RIB s'écrit code banque (5 chiffres), code guichet (5 chiffres), numéro de compte (11 chiffres ou lettres) et clé (2 chiffres). Sans la clé, l'outil la calcule.",
            "valid_rib": "Clé RIB valide",
            "invalid_rib": "Clé RIB invalide : le numéro de compte, le guichet ou la banque a été mal recopié ou modifié",
            "computed_rib": "Clé RIB calculée : {key}",
            "computed_nir": "Clé calculée pour ces 13 caractères : {key}",
            "rib_parts": "Banque {bank} · Guichet {branch} · Compte {account}",
            "rib_key_expected": "Clé attendue pour ce compte : {expected}",
            "rib_iban": "IBAN correspondant : {iban}",
            "reminder_rib": "Une clé valide prouve seulement que le RIB est bien formé — pas que le compte existe, ni qu'il appartient à la personne ou à l'entreprise qui vous l'a transmis.",
            "format_mrz": "Format non reconnu : collez les 2 lignes (passeport, 44 caractères chacune ; ancienne carte d'identité, 36) ou les 3 lignes (carte d'identité depuis 2021, 30 caractères), uniquement des lettres, des chiffres et des chevrons <.",
            "valid_mrz": "Tous les chiffres de contrôle sont valides",
            "invalid_mrz": "Au moins un chiffre de contrôle est faux : la MRZ a été mal recopiée, mal lue ou modifiée",
            "mrz_format_TD3": "Format : passeport (2 lignes de 44 caractères)",
            "mrz_format_TD1": "Format : carte d'identité au format carte bancaire (3 lignes de 30 caractères)",
            "mrz_format_TD2": "Format : document d'identité à 2 lignes de 36 caractères",
            "mrz_format_FR1988": "Format : carte d'identité française délivrée de 1988 à 2021 (2 lignes de 36 caractères)",
            "mrz_field_number": "Numéro du document",
            "mrz_field_birth": "Date de naissance",
            "mrz_field_expiry": "Date d'expiration",
            "mrz_field_personal": "Données complémentaires",
            "mrz_field_composite": "Contrôle global",
            "mrz_expected": "chiffre de contrôle attendu : {digit}",
            "reminder_mrz": "Des chiffres de contrôle valides prouvent seulement que la MRZ est cohérente : l'algorithme est public, un faussaire soigneux sait les recalculer. Comparez aussi la MRZ avec le nom et les dates imprimés sur le document.",
            "reminder_nir": "Une clé valide prouve seulement que le numéro est bien formé — pas qu'il a été attribué, ni qu'il appartient à la personne nommée sur le document.",
            "reminder": "Une clé valide prouve seulement que le numéro est bien formé — pas que le compte ou l'entreprise existe, ni qu'il appartient à l'émetteur du document.",
        },
        # FAQ shown on the guides index (visible to everyone, hence eligible
        # for FAQPage structured data). Moved here from the crawler-only page.
        "faq_heading": "Questions fréquentes",
        "faq": [
            (
                "Comment fonctionne TrustyFile ?",
                "Déposez un PDF : il est analysé automatiquement par plus d'une "
                "dizaine de modules de détection, et chaque indice trouvé est versé "
                "dans un registre de preuves qui produit un score de confiance de 0 "
                "à 100, accompagné de la liste des anomalies et de leur explication.",
            ),
            (
                "Que vérifie TrustyFile exactement ?",
                "Les métadonnées du PDF (logiciel producteur, dates, convertisseurs en "
                "ligne), la cohérence des dates et des montants, les polices, les images "
                "embarquées (collages, résolutions, EXIF), la structure interne du "
                "fichier (révisions successives, objets supprimés, JavaScript), le texte "
                "masqué ou recouvert, les codes 2D-Doc et leur signature, et les "
                "identifiants d'entreprise (SIRET, SIREN, TVA, IBAN).",
            ),
            (
                "Est-ce que TrustyFile stocke mes documents ?",
                "Non. Votre document est analysé, puis n'est pas conservé. Seuls le "
                "hash du fichier et les identifiants d'entreprise (SIRET, TVA) peuvent "
                "être envoyés à des API externes (VirusTotal, INSEE, VIES) pour "
                "vérifier le document.",
            ),
            (
                "TrustyFile peut-il certifier qu'un document est authentique ?",
                "Non. TrustyFile est un outil d'aide à la décision, pas une autorité de "
                "certification : il calcule un score de risque à partir d'indices "
                "techniques. Un score élevé signale peu de traces de manipulation mais "
                "ne prouve pas l'authenticité ; un score bas mérite une vérification "
                "manuelle. Un document scanné puis aplati fournit peu de signal : dans ce "
                "cas TrustyFile le déclare non vérifiable plutôt que de le noter "
                "favorablement par défaut.",
            ),
            (
                "TrustyFile est-il gratuit ?",
                "Oui, entièrement gratuit et sans inscription.",
            ),
            (
                "Quels formats et quelles limites ?",
                "Uniquement des fichiers PDF, jusqu'à 10 Mo et 20 pages.",
            ),
        ],
    },
    "en": {
        "lang": "en",
        "locale": "en_US",
        "app_url": SITE + "/en",
        "index_path": "/en/guides/",
        "guides_path": "/en/guides",
        "index_title": "Guides - How to verify a PDF document | TrustyFile",
        "index_description": (
            "Practical guides to verifying a document: invoices, bank details, Kbis, "
            "URSSAF certificates, proof of address, pay slips, French tax notices, "
            "modified PDFs."
        ),
        "audience_headings": {
            "individuals": "Individuals and rental files",
            "business": "Businesses and suppliers",
            "method": "Method and technique",
        },
        "index_heading": "Document verification guides",
        "index_intro": (
            "How to recognise a forged document, which technical signals to look "
            "at, and what an automated check can and cannot prove. Each guide "
            "answers one question."
        ),
        "index_outro": (
            "These guides describe the method. To apply it to a document, "
            "TrustyFile runs these checks automatically and for free."
        ),
        "cta": "Analyse a document for free",
        "nav_guides": "Guides",
        "read_more": "Read the guide",
        "toc": "Contents",
        "related": "More guides",
        "updated": "Updated {date}",
        "key_points": "In short",
        "method_slug": "how-trustyfile-works",
        "landing_path": "/en",
        "landing_title": "Fake Document Detector: Free PDF Fraud Check | TrustyFile",
        "landing_description": (
            "Free online fake document detector. Upload a PDF invoice, pay slip or "
            "bank statement and see in seconds whether it was edited, and where. "
            "No sign-up."
        ),
        "landing_og_description": (
            "Upload a PDF and get an instant trust score. Detects metadata tampering, "
            "font inconsistencies, date anomalies and more."
        ),
        "landing_twitter_description": (
            "Free online document fraud detector. Upload a PDF and get an instant "
            "trust score."
        ),
        "landing_og_image_alt": "TrustyFile — document fraud detection",
        "landing_webapp_description": (
            "Free online PDF fraud detector. Upload a PDF and get an instant trust "
            "score. Detects metadata tampering, font inconsistencies, date anomalies, "
            "fake logos and more."
        ),
        "landing_feature_list": [
            "PDF metadata analysis",
            "Date and amount consistency checks",
            "Font and embedded image analysis",
            "PDF internal structure analysis",
            "Hidden or covered text detection",
            "Company identifier verification (SIRET / VAT)",
            "French 2D-Doc barcode decoding and signature verification",
        ],
        "lang_switch": "FR",
        "tools_path": "/en/tools",
        "tools_heading": "Free tools",
        "tools_intro": (
            "A single number to check rather than a whole document? These tools "
            "validate the check digits of an IBAN, a SIRET, a SIREN, a French VAT "
            "number or a French social security number right in your browser."
        ),
        "tool_button": "Check",
        "tool_privacy": (
            "The calculation runs in your browser: the number you type is not sent "
            "to any server."
        ),
        "related_tools": "Other tools",
        "open_tool": "Open the tool",
        "tool_i18n": {
            "format_iban": "Unexpected format: an IBAN starts with two letters (country) and two digits (check), followed by 11 to 30 characters.",
            "valid_iban": "Check digits valid (mod 97)",
            "invalid_iban": "Check digits invalid: this is not a well-formed IBAN — a wrong digit, a missing character or a made-up number.",
            "country": "Country: {country}",
            "length_ok": "Length matches {country} ({n} characters)",
            "length_ko": "Unusual length for {country}: {n} characters instead of {expected}",
            "length_unknown": "Length not checked: country outside the reference table",
            "rib_ok": "RIB key valid (French IBAN)",
            "rib_ko": "RIB key invalid: the last two digits do not match the account",
            "format_siret": "A SIRET has exactly 14 digits",
            "valid_siret": "Check digit valid",
            "invalid_siret": "Check digit invalid: this is not a well-formed SIRET",
            "siren_part": "SIREN {siren} · NIC {nic}",
            "la_poste": "La Poste establishment: specific rule applied (digit sum is a multiple of 5)",
            "format_siren": "A SIREN has exactly 9 digits",
            "valid_siren": "Check digit valid",
            "invalid_siren": "Check digit invalid: this is not a well-formed SIREN",
            "vat_hint": "Matching intra-EU VAT number: FR{key} {siren}",
            "format_vat": "Unexpected format: a French VAT number is FR, a two-digit key, then the 9 digits of the SIREN. Keys containing letters (rare) are not checked by this tool.",
            "valid_vat": "Check key valid: the key matches the SIREN",
            "invalid_vat": "Check key invalid: this VAT number is not self-consistent",
            "vat_parts": "Key {key} · SIREN {siren}",
            "vat_siren_ko": "The SIREN inside the number fails the Luhn formula itself: the number was miscopied or made up",
            "vat_key_expected": "The SIREN is well-formed but its VAT key should be {expected}",
            "format_nir": "Unexpected format: a French social security number is 13 digits (the département may read 2A or 2B) followed by a two-digit key — 15 characters (13 without the key, to compute it).",
            "valid_nir": "Check key valid",
            "invalid_nir": "Check key invalid: this is not a well-formed NIR — a wrong digit or a made-up number",
            "nir_parts": "{sex} · born {month}/{year} · département or country {dept}",
            "nir_male": "Male",
            "nir_female": "Female",
            "nir_temporary": "Provisional number",
            "nir_key_expected": "Expected key for these 13 digits: {expected}",
            "format_rib": "Unexpected format: a French RIB is a bank code (5 digits), a branch code (5 digits), an account number (11 digits or letters) and a key (2 digits). Leave the key out and the tool computes it.",
            "valid_rib": "Valid RIB key",
            "invalid_rib": "Invalid RIB key: the account, branch or bank code was mistyped or altered",
            "computed_rib": "Computed RIB key: {key}",
            "computed_nir": "Computed key for these 13 characters: {key}",
            "rib_parts": "Bank {bank} · Branch {branch} · Account {account}",
            "rib_key_expected": "Expected key for this account: {expected}",
            "rib_iban": "Matching IBAN: {iban}",
            "reminder_rib": "A valid key only proves the RIB is well-formed — not that the account exists, nor that it belongs to the person or company who sent it.",
            "format_mrz": "Format not recognised: paste the 2 lines (passport, 44 characters each; old French ID card, 36) or the 3 lines (card-size ID, 30 characters), using only letters, digits and < chevrons.",
            "valid_mrz": "Every check digit is valid",
            "invalid_mrz": "At least one check digit is wrong: the MRZ was mistyped, misread or altered",
            "mrz_format_TD3": "Format: passport (2 lines of 44 characters)",
            "mrz_format_TD1": "Format: card-size ID document (3 lines of 30 characters)",
            "mrz_format_TD2": "Format: ID document with 2 lines of 36 characters",
            "mrz_format_FR1988": "Format: French ID card issued 1988-2021 (2 lines of 36 characters)",
            "mrz_field_number": "Document number",
            "mrz_field_birth": "Date of birth",
            "mrz_field_expiry": "Expiry date",
            "mrz_field_personal": "Optional data",
            "mrz_field_composite": "Overall check",
            "mrz_expected": "expected check digit: {digit}",
            "reminder_mrz": "Valid check digits only prove the MRZ is consistent: the algorithm is public, and a careful forger can recompute them. Compare the MRZ with the name and dates printed on the document too.",
            "reminder_nir": "A valid key only proves the number is well-formed — not that it was ever assigned, nor that it belongs to the person named on the document.",
            "reminder": "A valid check digit only proves the number is well-formed — not that the account or company exists, nor that it belongs to whoever issued the document.",
        },
        "faq_heading": "Frequently asked questions",
        "faq": [
            (
                "How does TrustyFile work?",
                "Upload a PDF: it is analysed automatically by more than a dozen "
                "detection modules, and every signal found goes into an evidence ledger "
                "that produces a trust score from 0 to 100, with the list of anomalies "
                "and an explanation of each.",
            ),
            (
                "What exactly does TrustyFile check?",
                "PDF metadata (producer software, dates, online converters), date and "
                "amount consistency, fonts, embedded images (pasting, resolution, EXIF), "
                "the file's internal structure (successive revisions, deleted objects, "
                "JavaScript), hidden or covered text, 2D-Doc barcodes and their "
                "signature, and company identifiers (SIRET, SIREN, VAT, IBAN).",
            ),
            (
                "Does TrustyFile store my documents?",
                "No. Your document is analysed, then not retained. Only the file hash "
                "and company identifiers (SIRET, VAT) may be sent to external APIs "
                "(VirusTotal, INSEE, VIES) to verify the document.",
            ),
            (
                "Can TrustyFile certify that a document is authentic?",
                "No. TrustyFile is a decision-support tool, not a certification "
                "authority: it computes a risk score from technical indicators. A high "
                "score means few signs of manipulation but does not prove authenticity; "
                "a low score deserves a manual check. A scanned, flattened document "
                "yields little signal: in that case TrustyFile reports it as "
                "unverifiable rather than scoring it well by default.",
            ),
            (
                "Is TrustyFile free?",
                "Yes, completely free, with no registration.",
            ),
            (
                "Which formats and limits?",
                "PDF files only, up to 10 MB and 20 pages.",
            ),
        ],
    },
}


# --- Content -----------------------------------------------------------------

GUIDES: dict[str, list[Guide]] = {
    "fr": [
        Guide(
            slug="reperer-un-faux-dossier-de-location",
            audience="individuals",
            published="2026-11-11",
            modified="2026-12-14",
            tools=["verifier-une-mrz", "verifier-un-numero-de-securite-sociale", "verifier-un-siret"],
            counterpart="how-to-spot-a-fake-rental-application",
            title="Repérer un faux dossier de location",
            description=(
                "Bulletins de salaire, avis d'imposition, pièce d'identité : vérifier "
                "un dossier de location pièce par pièce, et ce qu'un bailleur ne peut "
                "pas demander."
            ),
            heading="Comment repérer un faux dossier de location",
            intro=(
                "Un faux dossier de location ne se voit presque jamais d'un coup "
                "d'œil : il est fait de vraies pièces retouchées, souvent juste "
                "assez pour franchir le seuil de revenus demandé. La méthode fiable "
                "consiste à vérifier chaque pièce avec ses propres contrôles, puis à "
                "croiser les pièces entre elles."
            ),
            key_points=[
                (
                    "Un faux dossier de location repose le plus souvent sur des "
                    "bulletins de salaire, un avis d'imposition ou un justificatif de "
                    "domicile retouchés : chaque pièce a ses propres contrôles."
                ),
                (
                    "L'avis d'imposition se vérifie sur le service officiel SVAIR des "
                    "impôts, avec le numéro fiscal et la référence de l'avis : c'est "
                    "le contrôle le plus fiable du dossier."
                ),
                (
                    "Croisez les pièces : même nom et même adresse partout, un salaire "
                    "cohérent avec le revenu déclaré, un employeur qui existe au "
                    "registre des entreprises."
                ),
                (
                    "Un bailleur ne peut demander que les pièces de la liste fixée par "
                    "le décret n° 2015-1437 : relevés bancaires et attestation de bonne "
                    "tenue de compte en sont exclus."
                ),
            ],
            sections=[
                Section(
                    heading="Les pièces qu'un bailleur peut demander",
                    paragraphs=[
                        "La liste est fermée : <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">le décret n° 2015-1437</a> fixe ce "
                        "qu'un bailleur peut exiger d'un candidat et de sa "
                        "caution. On y trouve une pièce d'identité, un justificatif "
                        "de domicile, des justificatifs d'activité professionnelle "
                        "(contrat de travail, attestation de l'employeur, extrait "
                        "Kbis pour un indépendant) et des justificatifs de "
                        "ressources (derniers bulletins de salaire, dernier avis "
                        "d'imposition).",
                        "Tout ce qui n'y figure pas est interdit, notamment les "
                        "relevés de compte, l'attestation de bonne tenue de compte, "
                        "la carte Vitale, l'extrait de casier judiciaire, le "
                        "dossier médical ou un chèque de réservation.",
                    ],
                ),
                Section(
                    heading="Vérifier chaque pièce",
                    bullets=[
                        "<strong>Bulletins de salaire</strong> : code 2D-Doc, "
                        "logiciel de paie, calculs et cumuls (<a href=\"/guides/"
                        "verifier-un-bulletin-de-salaire\">notre guide</a>).",
                        "<strong>Avis d'imposition</strong> : vérification SVAIR et "
                        "code 2D-Doc (<a href=\"/guides/verifier-un-avis-d-imposition"
                        "\">notre guide</a>).",
                        "<strong>Justificatif de domicile</strong> : facture "
                        "d'énergie ou quittance retouchée au nom du candidat "
                        "(<a href=\"/guides/verifier-un-justificatif-de-domicile\">"
                        "notre guide</a>).",
                        "<strong>Pièce d'identité</strong> : MRZ et cohérence avec "
                        "les autres pièces (<a href=\"/guides/verifier-une-carte-d-"
                        "identite\">notre guide</a>).",
                        "<strong>Indépendant</strong> : extrait Kbis récent et SIRET "
                        "actif (<a href=\"/guides/verifier-un-extrait-kbis\">notre "
                        "guide</a>).",
                    ],
                ),
                Section(
                    heading="Croiser les pièces entre elles",
                    paragraphs=[
                        "Une pièce falsifiée peut être soignée ; un dossier entier "
                        "cohérent est beaucoup plus difficile à fabriquer. Les "
                        "contradictions les plus fréquentes :",
                    ],
                    bullets=[
                        "<strong>Le nom et l'adresse</strong> diffèrent d'une pièce "
                        "à l'autre, ou l'adresse du justificatif ne correspond pas "
                        "à celle de l'avis d'imposition.",
                        "<strong>Le salaire</strong> des bulletins, ramené à "
                        "l'année, est sans rapport avec le revenu de l'avis "
                        "d'imposition, en tenant compte du décalage d'un an.",
                        "<strong>L'employeur</strong> : son SIRET n'existe pas, "
                        "désigne une autre entreprise, ou l'entreprise est fermée "
                        "(<a href=\"/outils/verifier-un-siret\">vérifier un "
                        "SIRET</a>).",
                        "<strong>Les dates</strong> : une ancienneté sur les "
                        "bulletins incompatible avec la date d'embauche du contrat, "
                        "des bulletins de trois mois strictement identiques sauf la "
                        "période.",
                    ],
                ),
                Section(
                    heading="Les signaux d'alerte",
                    bullets=[
                        "Des pièces envoyées uniquement en photo ou en scan alors "
                        "qu'elles existent en PDF : une copie aplatie efface la "
                        "plupart des traces de retouche.",
                        "Des PDF produits par un convertisseur en ligne ou un "
                        "éditeur de PDF, là où l'on attend un logiciel de paie ou "
                        "le site des impôts.",
                        "Des revenus pile au-dessus du seuil demandé, souvent trois "
                        "fois le loyer.",
                        "Un numéro de téléphone de l'employeur fourni dans le "
                        "dossier : appelez plutôt le standard trouvé par vous-même.",
                    ],
                ),
                Section(
                    heading="DossierFacile : utile, mais pas une preuve",
                    paragraphs=[
                        "DossierFacile est le service gratuit de l'État pour "
                        "constituer un dossier de location. Ses équipes contrôlent "
                        "la lisibilité, la cohérence et la conformité des pièces à "
                        "la liste autorisée, et les documents sont transmis avec un "
                        "filigrane. Le service ne certifie pas pour autant "
                        "l'authenticité des pièces : les contrôles ci-dessus "
                        "gardent tout leur sens.",
                    ],
                ),
                Section(
                    heading="Ce que risque l'auteur d'un faux",
                    paragraphs=[
                        "Fabriquer ou modifier un document et s'en servir relève du "
                        "faux et usage de faux (article 441-1 du code pénal), puni "
                        "de trois ans d'emprisonnement et de 45 000 euros d'amende. "
                        "Conservez les pièces reçues et les échanges si vous "
                        "envisagez de porter plainte.",
                    ],
                ),
                Section(
                    heading="Vérifier tout le dossier d'un coup",
                    paragraphs=[
                        "TrustyFile accepte jusqu'à dix fichiers à la fois : "
                        "déposez toutes les pièces PDF du dossier et chacune reçoit "
                        "son analyse (retouches, révisions, logiciel d'origine, "
                        "code 2D-Doc, identifiants d'entreprise).",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment savoir si un dossier de location est faux ?",
                    "Vérifiez chaque pièce avec ses propres contrôles (SVAIR pour l'avis "
                    "d'imposition, 2D-Doc et calculs pour les bulletins de salaire, MRZ "
                    "pour la pièce d'identité), puis croisez noms, adresses, revenus et "
                    "employeur d'une pièce à l'autre.",
                ),
                (
                    "Quels documents un propriétaire n'a-t-il pas le droit de demander ?",
                    "Tout ce qui ne figure pas dans la liste du décret n° 2015-1437, "
                    "notamment les relevés de compte, l'attestation de bonne tenue de "
                    "compte, la carte Vitale, l'extrait de casier judiciaire, le dossier "
                    "médical ou un chèque de réservation.",
                ),
                (
                    "DossierFacile garantit-il qu'un dossier est authentique ?",
                    "Non. DossierFacile contrôle la lisibilité, la cohérence et la "
                    "conformité des pièces, mais ne certifie pas leur authenticité. "
                    "Vérifier l'avis d'imposition sur SVAIR reste utile.",
                ),
            ],
        ),
        Guide(
            slug="verifier-une-facture-falsifiee",
            audience="business",
            modified="2026-12-14",
            counterpart="how-to-spot-a-tampered-invoice",
            tools=["verifier-un-siret", "verifier-un-numero-de-tva", "verifier-un-siren"],
            title="Vérifier si une facture a été falsifiée",
            description=(
                "Montant retouché, date modifiée, IBAN remplacé : les indices "
                "techniques qui trahissent une facture falsifiée dans un PDF, et "
                "comment les contrôler."
            ),
            heading="Comment vérifier qu'une facture n'a pas été falsifiée",
            intro=(
                "La fraude à la facture ne demande plus de compétences "
                "particulières : un éditeur PDF gratuit suffit pour changer un "
                "montant ou un IBAN. En revanche, ces modifications laissent "
                "presque toujours des traces dans le fichier — à condition de "
                "savoir où regarder."
            ),
            key_points=[
                (
                    "Une facture retouchée garde presque toujours des traces dans le PDF : "
                    "logiciel producteur, révisions, polices, texte recouvert."
                ),
                (
                    "Un champ Producer qui nomme un éditeur PDF ou un convertisseur en "
                    "ligne (iLovePDF, Smallpdf...) signifie que la facture a été "
                    "réenregistrée après émission : c'est un signal, pas une preuve."
                ),
                (
                    "Un montant ou un IBAN qui change entre deux révisions du PDF est l'un "
                    "des rares indices proches de la preuve."
                ),
                (
                    "Le SIRET, le numéro de TVA et la clé de l'IBAN se vérifient hors du "
                    "fichier ; en cas de doute sur un RIB, appelez le fournisseur sur un "
                    "numéro que vous connaissez déjà."
                ),
            ],
            sections=[
                Section(
                    heading="1. Regarder qui a produit le fichier",
                    paragraphs=[
                        "Un PDF conserve le nom du logiciel qui l'a écrit, dans un "
                        "champ appelé <em>Producer</em>, et celui de l'application "
                        "d'origine dans <em>Creator</em>. Une facture émise par un "
                        "logiciel de comptabilité porte la signature de ce logiciel. "
                        "Si elle porte celle d'un éditeur PDF grand public ou d'un "
                        "convertisseur en ligne, le fichier a été rouvert et "
                        "réenregistré après émission.",
                        "Ce n'est pas une preuve de fraude en soi : beaucoup de gens "
                        "compressent une pièce jointe trop lourde avant de "
                        "l'envoyer. C'est un signal à croiser avec les autres.",
                    ],
                    bullets=[
                        "<strong>Convertisseurs en ligne</strong> : iLovePDF, "
                        "Smallpdf, Sejda, PDF24, Canva, Nitro. Ils réécrivent "
                        "entièrement le fichier et effacent au passage l'historique "
                        "d'origine.",
                        "<strong>ModDate très postérieure à CreationDate</strong> : "
                        "le document a été modifié longtemps après sa création.",
                        "<strong>Métadonnées vides</strong> sur un document "
                        "prétendument émis par une grande entreprise : les chaînes "
                        "de facturation industrielles remplissent ces champs.",
                    ],
                ),
                Section(
                    heading="2. Compter les révisions du PDF",
                    paragraphs=[
                        "Le format PDF permet d'enregistrer une modification "
                        "<em>en ajoutant</em> des données à la fin du fichier plutôt "
                        "qu'en le réécrivant : c'est <a href=\"https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml\">la mise à jour incrémentale</a>. "
                        "L'état précédent reste physiquement présent dans le "
                        "fichier.",
                        "Conséquence directe : sur un document à plusieurs "
                        "révisions, on peut souvent afficher la version antérieure "
                        "et comparer. Un montant qui change entre deux révisions "
                        "est l'un des rares indices proches de la preuve.",
                        "Attention aux faux positifs : une signature électronique "
                        "ajoute légitimement une révision, et certains formulaires "
                        "administratifs en ajoutent une à chaque remplissage.",
                    ],
                ),
                Section(
                    heading="3. Examiner les polices ligne par ligne",
                    paragraphs=[
                        "Un document généré par un logiciel utilise un jeu de "
                        "polices cohérent et embarque ces polices dans le fichier. "
                        "Quand quelqu'un retouche un montant avec un éditeur, "
                        "l'éditeur ne dispose pas toujours de la police d'origine et "
                        "substitue une police système : Arial, Calibri, Helvetica.",
                    ],
                    bullets=[
                        "Un changement de police <strong>au milieu d'une ligne</strong> "
                        "ou d'un mot est très difficile à produire accidentellement.",
                        "Une police non embarquée au milieu de polices embarquées "
                        "signale un ajout tardif.",
                        "Une diversité anormale de polices sur une seule page "
                        "(au-delà de cinq ou six sur une facture) mérite un examen.",
                    ],
                ),
                Section(
                    heading="4. Chercher le texte recouvert",
                    paragraphs=[
                        "La retouche la plus courante ne supprime rien : elle "
                        "recouvre. Un rectangle blanc posé sur l'ancien montant, le "
                        "nouveau montant écrit par-dessus. Visuellement, c'est "
                        "parfait. Dans le fichier, l'ancien texte est toujours là, "
                        "sous le rectangle.",
                        "Copier-coller le texte du PDF dans un éditeur de texte "
                        "suffit parfois à faire réapparaître la valeur d'origine. "
                        "Variante : du texte rendu invisible (mode de rendu "
                        "\"invisible\", ou couleur de texte identique au fond) qui "
                        "contredit ce qui est affiché.",
                    ],
                ),
                Section(
                    heading="5. Vérifier ce qui est vérifiable de l'extérieur",
                    paragraphs=[
                        "Certaines données d'une facture se contrôlent hors du "
                        "fichier, et c'est ce qui rend cette étape utile : elle ne "
                        "dépend pas de la bonne foi de l'émetteur.",
                    ],
                    bullets=[
                        "<strong>SIREN / SIRET</strong> : l'INSEE expose un annuaire "
                        "public. Un numéro inexistant, ou rattaché à une entreprise "
                        "sans rapport, est décisif.",
                        "<strong>Numéro de TVA intracommunautaire</strong> : il "
                        "possède une clé de contrôle calculable, et se vérifie "
                        "auprès de VIES.",
                        "<strong>IBAN</strong> : sa clé de contrôle (modulo 97) se "
                        "vérifie sans réseau. Un IBAN retouché à la main échoue "
                        "presque toujours ce test.",
                        "<strong>Cohérence arithmétique</strong> : total HT + TVA = "
                        "total TTC. Une retouche partielle casse l'addition.",
                    ],
                ),
                Section(
                    heading="Le réflexe qui prime sur tous les autres",
                    paragraphs=[
                        "En cas de doute sur un RIB, aucune analyse de fichier ne "
                        "remplace un appel au fournisseur, sur un numéro que vous "
                        "connaissez déjà — jamais celui inscrit sur la facture "
                        "suspecte. La fraude au faux RIB fonctionne parce que la "
                        "victime vérifie l'information avec l'information "
                        "elle-même.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment savoir si une facture PDF a été modifiée ?",
                    "Regardez le logiciel qui a produit le fichier (champ Producer), le "
                    "nombre de révisions, les changements de police sur une même ligne "
                    "et le texte caché sous un rectangle blanc. TrustyFile fait ces "
                    "contrôles automatiquement sur le PDF déposé.",
                ),
                (
                    "Une facture passée par iLovePDF ou Smallpdf est-elle forcément "
                    "fausse ?",
                    "Non. Beaucoup de gens compressent une pièce jointe avant de "
                    "l'envoyer. C'est un signal à croiser avec les autres : révisions, "
                    "polices, texte recouvert, cohérence des montants.",
                ),
                (
                    "Peut-on retrouver le montant d'origine d'une facture retouchée ?",
                    "Souvent, oui. Si la retouche a été enregistrée en mise à jour "
                    "incrémentale, la version précédente reste dans le fichier. Si "
                    "l'ancien montant a été masqué par un rectangle blanc, il est "
                    "toujours dessous et réapparaît parfois par un simple copier-coller "
                    "du texte.",
                ),
            ],
        ),
        Guide(
            slug="verifier-un-justificatif-de-domicile",
            audience="individuals",
            modified="2026-12-14",
            counterpart="how-to-verify-a-proof-of-address",
            title="Vérifier un justificatif de domicile",
            description=(
                "Facture d'énergie, de téléphonie ou d'accès Internet fournie en "
                "justificatif de domicile : les contrôles techniques qui révèlent "
                "un document retouché."
            ),
            heading="Comment vérifier un justificatif de domicile",
            intro=(
                "Le justificatif de domicile est l'un des documents les plus "
                "falsifiés, parce qu'il est demandé partout et vérifié presque "
                "nulle part. Dans la majorité des cas, il s'agit d'une facture "
                "authentique appartenant à quelqu'un d'autre, dont on a remplacé "
                "le nom et l'adresse."
            ),
            key_points=[
                (
                    "Un faux justificatif de domicile est le plus souvent la vraie facture "
                    "d'un tiers dont on a remplacé le nom et l'adresse."
                ),
                (
                    "Une facture d'énergie ou de télécom produite par un traitement de "
                    "texte, un convertisseur en ligne ou une capture d'écran contredit le "
                    "fournisseur qu'elle annonce."
                ),
                (
                    "Un collage laisse des traces mesurables : rupture de résolution, blanc "
                    "différent du fond, bruit ou compression concentrés sur un seul bloc."
                ),
                (
                    "Un justificatif scanné ou photographié n'est pas vérifiable "
                    "techniquement : demandez le PDF d'origine."
                ),
            ],
            sections=[
                Section(
                    heading="Le scénario dominant : substitution de nom",
                    paragraphs=[
                        "Contrairement à la facture frauduleuse, le justificatif "
                        "falsifié part rarement de zéro. Le fraudeur reprend une "
                        "vraie facture — la sienne, ou une trouvée en ligne — et "
                        "remplace les seuls champs qui l'intéressent : nom, prénom, "
                        "adresse.",
                        "Cette retouche très localisée est justement ce qui la rend "
                        "détectable : le reste du document est authentique, donc "
                        "toute incohérence se concentre sur la zone modifiée.",
                    ],
                ),
                Section(
                    heading="Comparer le logiciel émetteur au fournisseur annoncé",
                    paragraphs=[
                        "Les grands fournisseurs d'énergie et opérateurs télécoms "
                        "génèrent leurs factures par des chaînes industrielles, avec "
                        "des empreintes techniques très stables : même producteur "
                        "PDF, mêmes polices embarquées, même structure interne d'un "
                        "mois sur l'autre.",
                        "Un document qui se présente comme émis par un grand "
                        "fournisseur mais dont le producteur est un éditeur de "
                        "bureautique, un convertisseur en ligne ou un outil de "
                        "capture d'écran, contredit ce qu'il prétend être.",
                    ],
                ),
                Section(
                    heading="Chercher les traces d'un collage",
                    paragraphs=[
                        "Quand le nom est remplacé par une image plutôt que par du "
                        "texte, le collage laisse des traces mesurables.",
                    ],
                    bullets=[
                        "<strong>Rupture de résolution</strong> : un bloc à 96 dpi "
                        "posé sur une page à 300 dpi.",
                        "<strong>Blanc qui n'est pas le même blanc</strong> : le "
                        "fond du document est rarement du blanc pur, celui d'un "
                        "rectangle collé l'est souvent.",
                        "<strong>Bruit local incohérent</strong> : un scan possède "
                        "un bruit homogène sur toute la page ; une zone recollée est "
                        "anormalement lisse ou anormalement bruitée.",
                        "<strong>Artefacts de compression JPEG</strong> concentrés "
                        "autour d'un seul bloc de texte.",
                    ],
                ),
                Section(
                    heading="Le cas du document scanné : savoir dire \"je ne sais pas\"",
                    paragraphs=[
                        "Un justificatif scanné puis aplati en image ne contient "
                        "plus ni couche texte, ni polices, ni historique de "
                        "révisions. La quasi-totalité des contrôles décrits ici "
                        "deviennent inapplicables.",
                        "C'est un point de méthode important : dans ce cas, "
                        "l'absence d'anomalie ne veut rien dire, puisqu'il n'y avait "
                        "rien à examiner. TrustyFile classe alors le document comme "
                        "<strong>non vérifiable</strong> plutôt que de lui attribuer "
                        "un bon score par défaut. Beaucoup d'outils font l'inverse, "
                        "ce qui est trompeur.",
                        "Demander l'original numérique, plutôt qu'un scan ou une "
                        "photo, transforme une vérification impossible en "
                        "vérification possible. C'est la meilleure chose à faire "
                        "quand on est en position de l'exiger.",
                    ],
                ),
                Section(
                    heading="Contrôles de cohérence non techniques",
                    paragraphs=[
                        "Pour une demande de carte d'identité ou de passeport, un "
                        "justificatif sécurisé par un code 2D-Doc ne peut pas être "
                        "refusé : voir la fiche "
                        "<a href=\"https://www.service-public.fr/particuliers/vosdroits/F14807\">service-public.fr</a>.",
                    ],
                    bullets=[
                        "La date de facture est-elle bien dans la fenêtre exigée "
                        "(souvent trois mois) ?",
                        "La période de consommation est-elle antérieure à la date "
                        "d'émission ? Une facture qui facture le futur est une "
                        "anomalie.",
                        "Le numéro de client suit-il le format du fournisseur ?",
                        "Le montant est-il plausible pour le logement et la saison ?",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment savoir si un justificatif de domicile est faux ?",
                    "Comparez le logiciel qui a produit le PDF au fournisseur annoncé, "
                    "cherchez les traces de collage autour du nom et de l'adresse, et "
                    "contrôlez la cohérence : date dans la fenêtre exigée, période de "
                    "consommation antérieure à l'émission, numéro client au format du "
                    "fournisseur.",
                ),
                (
                    "Un justificatif de domicile scanné peut-il être vérifié ?",
                    "Pas techniquement. Un scan aplati ne contient plus ni texte, ni "
                    "polices, ni historique : l'absence d'anomalie ne veut alors rien "
                    "dire. TrustyFile le classe non vérifiable plutôt que de lui donner "
                    "un bon score.",
                ),
                (
                    "Que demander pour pouvoir vérifier un justificatif de domicile ?",
                    "Le PDF original, téléchargé depuis l'espace client du fournisseur, "
                    "plutôt qu'un scan ou une photo.",
                ),
            ],
        ),
        Guide(
            slug="savoir-si-un-pdf-a-ete-modifie",
            audience="method",
            modified="2026-12-14",
            counterpart="how-to-tell-if-a-pdf-was-modified",
            title="Comment savoir si un PDF a été modifié : les traces à lire",
            description=(
                "Révisions, dates, logiciel, objets fantômes : les "
                "traces qu'un PDF retouché garde dans le fichier, comment les lire "
                "vous-même et les vérifier gratuitement."
            ),
            heading="Comment savoir si un PDF a été modifié",
            intro=(
                "Un PDF n'est pas une image figée : c'est un format documenté, qui "
                "conserve beaucoup plus d'informations sur son propre passé que ce "
                "que la page affiche. Voici ce qu'il garde, et ce qu'on peut en "
                "déduire."
            ),
            key_points=[
                (
                    "Un PDF garde la trace de ses enregistrements successifs : chaque mise "
                    "à jour incrémentale ajoute une révision au fichier, et l'état "
                    "précédent reste lisible."
                ),
                (
                    "Un élément supprimé dans un éditeur PDF peut rester dans le fichier "
                    "sous forme d'objet orphelin."
                ),
                (
                    "Les métadonnées Info et XMP divergent souvent quand un outil a "
                    "retouché le fichier, mais elles s'éditent librement et ne prouvent "
                    "rien à elles seules."
                ),
                (
                    "Un PDF modifié n'est pas forcément frauduleux : compression, signature "
                    "ou fusion le modifient aussi. C'est la convergence de plusieurs "
                    "indices sur une même zone qui compte."
                ),
            ],
            sections=[
                Section(
                    heading="Les révisions incrémentales",
                    paragraphs=[
                        "Quand un logiciel enregistre une modification, il peut "
                        "réécrire tout le fichier, ou bien ajouter les objets "
                        "modifiés à la fin en laissant intact ce qui précède. Le "
                        "second mode — <a href=\"https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml\">la mise à jour incrémentale</a> — est le mode par "
                        "défaut de plusieurs éditeurs, et c'est une aubaine pour "
                        "l'analyse : chaque révision est un instantané conservé.",
                        "Un fichier à trois révisions a donc été enregistré trois "
                        "fois. On peut le tronquer à la fin de la première pour "
                        "obtenir l'état d'origine, puis comparer.",
                    ],
                    bullets=[
                        "Une révision unique : le fichier n'a été écrit qu'une fois.",
                        "Plusieurs révisions <strong>avec</strong> signature "
                        "électronique : normal, la signature en ajoute une.",
                        "Plusieurs révisions <strong>sans</strong> signature sur un "
                        "document censé sortir d'une chaîne automatisée : anormal.",
                    ],
                ),
                Section(
                    heading="Les objets fantômes",
                    paragraphs=[
                        "Supprimer un élément dans un éditeur PDF le retire de "
                        "l'affichage, pas nécessairement du fichier. L'objet devient "
                        "orphelin : plus référencé, toujours présent. Retrouver dans "
                        "les octets un ancien montant, une ancienne adresse ou un "
                        "logo qui n'apparaît plus est un indice fort.",
                    ],
                ),
                Section(
                    heading="Les deux jeux de métadonnées",
                    paragraphs=[
                        "Un PDF peut porter ses métadonnées à deux endroits : le "
                        "dictionnaire <em>Info</em>, historique, et un flux "
                        "<em>XMP</em> en XML. Beaucoup d'outils mettent à jour l'un "
                        "et oublient l'autre.",
                        "Une divergence entre les deux — dates différentes, "
                        "producteurs différents — révèle un traitement par un outil "
                        "qui n'a pas nettoyé derrière lui. XMP conserve parfois un "
                        "<em>DocumentID</em> et un historique de versions plus "
                        "bavards que le champ Producer.",
                    ],
                ),
                Section(
                    heading="Ce que les métadonnées ne prouvent pas",
                    paragraphs=[
                        "Les champs de métadonnées sont du texte libre : n'importe "
                        "qui peut écrire le producteur de son choix. Un fraudeur "
                        "averti remet la bonne valeur après modification.",
                        "C'est pourquoi les indices <em>structurels</em> comptent "
                        "davantage : l'ordre des objets, le style de compression, la "
                        "façon dont la table de références croisées est écrite. Ces "
                        "détails-là sont produits par le code de la bibliothèque qui "
                        "a écrit le fichier, et un fraudeur ne les reproduit pas en "
                        "changeant une chaîne de caractères. Un fichier qui annonce "
                        "un producteur mais dont la structure correspond à un autre "
                        "est un cas intéressant.",
                    ],
                ),
                Section(
                    heading="Une modification n'est pas une fraude",
                    paragraphs=[
                        "Il faut le dire clairement : la plupart des PDF modifiés le "
                        "sont pour des raisons parfaitement banales — compression "
                        "avant envoi, ajout d'une signature, fusion de plusieurs "
                        "documents, aplatissement d'un formulaire, passage par un "
                        "outil d'archivage.",
                        "Détecter une modification ne fait donc que déplacer la "
                        "question : <em>qu'est-ce qui</em> a été modifié, et est-ce "
                        "que cela porte sur une donnée qui compte ? C'est la "
                        "conjonction de plusieurs signaux sur la même zone du "
                        "document qui fait un dossier, pas un signal isolé.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment voir si un PDF a été modifié ?",
                    "Comptez ses révisions incrémentales, comparez les dates de "
                    "création et de modification, confrontez les métadonnées Info et "
                    "XMP, et cherchez les objets orphelins. TrustyFile le fait "
                    "automatiquement et montre ce qui a changé entre les révisions.",
                ),
                (
                    "Peut-on retrouver la version d'origine d'un PDF modifié ?",
                    "Quand la modification a été enregistrée en mise à jour "
                    "incrémentale, oui : en tronquant le fichier à la fin de la "
                    "première révision, on obtient son état d'origine.",
                ),
                (
                    "Une signature électronique rend-elle un PDF suspect ?",
                    "Non. Une signature ajoute légitimement une révision. Ce sont "
                    "plusieurs révisions sans signature, sur un document censé sortir "
                    "d'une chaîne automatisée, qui méritent l'attention.",
                ),
            ],
        ),
        Guide(
            slug="2d-doc-verifier-un-document-officiel",
            audience="method",
            modified="2026-12-14",
            counterpart="2d-doc-verifying-official-documents",
            title="Lecteur 2D-Doc : lire et vérifier un code 2D-Doc en ligne",
            description=(
                "Lisez et vérifiez gratuitement le 2D-Doc d'un avis d'imposition, "
                "d'un bulletin de salaire ou d'une attestation, depuis le PDF ou une "
                "photo, sans application."
            ),
            heading="Code 2D-Doc : le lire, et vérifier qu'il est authentique",
            intro=(
                "Pour lire un code 2D-Doc, inutile d'installer une application : "
                "déposez le PDF, ou une photo du code, et TrustyFile le décode puis "
                "vérifie sa signature. "
                "Tous les contrôles décrits dans les autres guides sont des "
                "faisceaux d'indices : ils rendent une fraude probable ou "
                "improbable, jamais certaine. Le 2D-Doc est différent — il repose "
                "sur de la cryptographie, et permet une réponse tranchée."
            ),
            key_points=[
                (
                    "Le 2D-Doc est un code DataMatrix défini par l'ANTS, imprimé sur les "
                    "avis d'imposition, bulletins de salaire et attestations, qui contient "
                    "les données clés du document et leur signature."
                ),
                (
                    "Si les données du code diffèrent du texte imprimé, le visuel du "
                    "document a été retouché."
                ),
                (
                    "Une signature valide prouve que les données du code ont été émises par "
                    "l'organisme signataire et n'ont pas été modifiées ; elle ne couvre "
                    "pas le reste de la page."
                ),
                (
                    "TrustyFile décode le 2D-Doc et vérifie sa signature hors ligne, avec "
                    "les certificats publiés par l'ANTS."
                ),
            ],
            sections=[
                Section(
                    heading="Ce qu'est un 2D-Doc",
                    paragraphs=[
                        "Le 2D-Doc est un code-barres bidimensionnel, au format "
                        "DataMatrix, <a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">défini par l'ANTS</a> (Agence nationale des titres "
                        "sécurisés). On le trouve sur les avis d'imposition, les "
                        "bulletins de salaire, les attestations de la Sécurité "
                        "sociale, les justificatifs de domicile de certains "
                        "fournisseurs, et divers documents administratifs.",
                        "Il contient deux choses : les données clés du document en "
                        "clair (nom, montant, date, référence), et une "
                        "<strong>signature cryptographique</strong> de ces données, "
                        "produite par la clé privée de l'émetteur.",
                    ],
                ),
                Section(
                    heading="Pourquoi c'est plus fort que tout le reste",
                    paragraphs=[
                        "Les métadonnées se réécrivent, les polices se réimitent, un "
                        "scan efface les traces. Une signature cryptographique, non : "
                        "sans la clé privée de l'émetteur, on ne peut pas produire "
                        "une signature valide pour des données modifiées.",
                        "Cela donne deux contrôles distincts, et il faut les "
                        "distinguer :",
                    ],
                    bullets=[
                        "<strong>Le code est-il lisible et cohérent ?</strong> Les "
                        "données encodées correspondent-elles au texte imprimé sur le "
                        "document ? Si le PDF affiche un montant et que le code en "
                        "contient un autre, quelqu'un a retouché le visuel sans "
                        "pouvoir toucher au code.",
                        "<strong>La signature est-elle valide ?</strong> Cela demande "
                        "le certificat de l'émetteur et une vérification ECDSA. "
                        "C'est le seul contrôle qui permet d'affirmer qu'un document "
                        "est authentique, et non simplement \"sans anomalie "
                        "détectée\".",
                    ],
                ),
                Section(
                    heading="Où en est TrustyFile",
                    paragraphs=[
                        "TrustyFile fait les deux contrôles. Il décode le 2D-Doc et "
                        "compare les données encodées au texte visible, ce qui "
                        "attrape les retouches visuelles. Il vérifie ensuite la "
                        "signature ECDSA, hors ligne, avec les certificats publiés "
                        "par l'ANTS.",
                        "Une signature valide prouve une chose précise : les données "
                        "contenues dans le code ont bien été émises par l'organisme "
                        "signataire et n'ont pas été modifiées. Elle ne dit rien des "
                        "parties de la page que le code ne reprend pas, ni de "
                        "l'identité de la personne qui vous transmet le document. "
                        "Et quand le certificat de l'émetteur est introuvable, ou le "
                        "code illisible, TrustyFile le dit plutôt que de conclure.",
                    ],
                ),
                Section(
                    heading="Le contrôle officiel en parallèle",
                    paragraphs=[
                        "Pour un avis d'imposition, l'administration fiscale propose "
                        "un service de vérification en ligne (SVAIR) où saisir le "
                        "numéro fiscal et la référence de l'avis. La réponse vient "
                        "de la source elle-même, ce qui est plus fort que n'importe "
                        "quelle analyse de fichier.",
                        "Règle générale : quand l'émetteur offre un moyen de "
                        "vérifier directement auprès de lui, c'est toujours ce "
                        "moyen-là qu'il faut privilégier.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment vérifier un code 2D-Doc ?",
                    "Décodez-le, comparez ses données au texte imprimé, puis vérifiez "
                    "sa signature avec le certificat de l'émetteur. TrustyFile fait ces "
                    "trois étapes sur un PDF déposé ou sur une photo du code.",
                ),
                (
                    "Un 2D-Doc est-il un QR code ?",
                    "Non : c'est un DataMatrix, un autre code-barres carré. Certains "
                    "lecteurs de codes-barres l'affichent, mais comme une simple suite "
                    "de caractères, sans vérifier la signature ni comparer les données "
                    "au document.",
                ),
                (
                    "Un 2D-Doc valide prouve-t-il que le document est authentique ?",
                    "Il prouve que les données contenues dans le code sont "
                    "authentiques. Il ne dit rien des informations que le code ne "
                    "reprend pas, ni de l'identité de la personne qui présente le "
                    "document.",
                ),
                (
                    "Que conclure si un document n'a pas de 2D-Doc ?",
                    "Rien. Beaucoup d'émetteurs n'en impriment pas. Les autres "
                    "contrôles du fichier, et la vérification auprès de l'émetteur, "
                    "restent alors la référence.",
                ),
            ],
        ),
        Guide(
            slug="verifier-un-bulletin-de-salaire",
            audience="individuals",
            modified="2026-12-14",
            tools=["verifier-un-numero-de-securite-sociale"],
            counterpart="how-to-verify-a-pay-slip",
            title="Vérifier un bulletin de salaire",
            description=(
                "Faux bulletins de salaire dans les dossiers de location ou de "
                "crédit : logiciel de paie, calculs, code 2D-Doc — les contrôles "
                "qui révèlent une fiche retouchée."
            ),
            heading="Comment vérifier un bulletin de salaire",
            intro=(
                "Le bulletin de salaire falsifié est devenu un classique des "
                "dossiers de location et des demandes de crédit : un salaire "
                "gonflé sur sa propre fiche, ou un nom remplacé sur celle d'un "
                "tiers. Comme toute retouche, elle laisse des traces — et la "
                "fiche de paie française a une particularité qui la rend plus "
                "vérifiable que la plupart des documents."
            ),
            key_points=[
                (
                    "Sur un bulletin de salaire, cherchez d'abord le code 2D-Doc : si le "
                    "montant encodé diffère du montant affiché, la fiche a été retouchée."
                ),
                (
                    "Les logiciels de paie (Silae, PayFit, ADP, Sage, Cegid) laissent une "
                    "empreinte stable ; un bulletin produit par un traitement de texte ou "
                    "un convertisseur en ligne contredit ce qu'il prétend être."
                ),
                (
                    "Refaites les calculs : brut moins cotisations, net imposable, cumuls "
                    "annuels. Un salaire gonflé sans recalcul casse l'addition."
                ),
                (
                    "Vérifiez le SIRET de l'employeur à l'annuaire des entreprises, et "
                    "demandez le PDF d'origine plutôt qu'un scan."
                ),
            ],
            sections=[
                Section(
                    heading="Chercher d'abord le code 2D-Doc",
                    paragraphs=[
                        "Beaucoup de logiciels de paie français impriment un code "
                        "2D-Doc sur le bulletin : un petit carré de type "
                        "DataMatrix, généralement en haut ou en bas de page. Il "
                        "contient les données clés — nom, période, montant net — "
                        "signées cryptographiquement par l'émetteur.",
                        "Sa présence change tout : si le salaire affiché sur la "
                        "page ne correspond pas à celui encodé dans le code, "
                        "quelqu'un a retouché le visuel sans pouvoir toucher au "
                        "code. C'est l'un des rares contrôles proches de la "
                        "preuve. Le fonctionnement détaillé est décrit dans "
                        "<a href=\"/guides/2d-doc-verifier-un-document-officiel\">"
                        "notre guide sur le 2D-Doc</a>.",
                        "Son absence, en revanche, ne prouve rien : tous les "
                        "employeurs n'utilisent pas un logiciel qui en génère.",
                    ],
                ),
                Section(
                    heading="Identifier le logiciel qui a produit la fiche",
                    paragraphs=[
                        "Les bulletins de salaire sortent de chaînes de paie "
                        "industrielles — Silae, PayFit, ADP, Sage, Cegid — dont "
                        "l'empreinte technique est très stable : même producteur "
                        "PDF, mêmes polices embarquées, même structure d'un mois "
                        "sur l'autre.",
                        "Un bulletin dont les métadonnées annoncent un traitement "
                        "de texte, un convertisseur en ligne ou un outil de "
                        "capture d'écran contredit ce qu'il prétend être. Un "
                        "employeur ne rédige pas les fiches de paie dans Word.",
                    ],
                ),
                Section(
                    heading="Refaire les calculs",
                    paragraphs=[
                        "Une fiche de paie est une addition publique. Le faussaire "
                        "qui gonfle le net à payer oublie presque toujours de "
                        "corriger tout ce qui en dépend :",
                    ],
                    bullets=[
                        "<strong>Brut moins cotisations = net</strong> : chaque "
                        "ligne de cotisation applique un taux à une base ; un net "
                        "modifié sans recalcul des lignes casse l'addition.",
                        "<strong>Le montant net social</strong> et le net "
                        "imposable doivent rester cohérents avec le net à payer.",
                        "<strong>Les cumuls annuels</strong> : un cumul inférieur "
                        "au montant du mois, ou qui ne progresse pas d'un bulletin "
                        "à l'autre, trahit une retouche isolée.",
                        "<strong>Le salaire et le poste</strong> : un montant "
                        "hors de proportion avec l'intitulé et la classification "
                        "mérite une question.",
                    ],
                ),
                Section(
                    heading="Examiner la zone du nom et du montant",
                    paragraphs=[
                        "Comme pour le justificatif de domicile, la fraude "
                        "courante ne fabrique pas une fiche entière : elle "
                        "remplace un nom ou un montant sur une fiche authentique. "
                        "Les indices se concentrent donc sur ces zones : "
                        "changement de police au milieu d'une ligne, rectangle "
                        "blanc recouvrant l'ancienne valeur, bloc d'image collé "
                        "dont la résolution ne correspond pas au reste de la page.",
                    ],
                ),
                Section(
                    heading="Vérifier l'employeur",
                    paragraphs=[
                        "Le bulletin <a href=\"https://www.service-public.fr/particuliers/vosdroits/F559\">mentionne obligatoirement</a> le SIRET de "
                        "l'employeur, le code APE et la convention collective. "
                        "Tout cela se contrôle de l'extérieur :",
                    ],
                    bullets=[
                        "Le <strong>SIRET</strong> existe-t-il à l'annuaire des "
                        "entreprises (INSEE), et correspond-il au nom affiché ?",
                        "Le <strong>code APE</strong> est-il plausible pour le "
                        "poste occupé ?",
                        "La <strong>convention collective</strong> mentionnée "
                        "est-elle celle du secteur ?",
                        "L'entreprise est-elle toujours en activité à la période "
                        "du bulletin ?",
                    ],
                ),
                Section(
                    heading="Le scan, encore une fois : non vérifiable",
                    paragraphs=[
                        "Un bulletin scanné ou photographié ne conserve ni couche "
                        "texte, ni polices, ni métadonnées de paie. La plupart des "
                        "contrôles ci-dessus deviennent inapplicables, et "
                        "l'absence d'anomalie ne signifie alors rien. Quand vous "
                        "êtes en position d'exiger, demandez le PDF d'origine — "
                        "celui que le salarié télécharge depuis son espace RH — "
                        "plutôt qu'une copie aplatie.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment savoir si une fiche de paie est fausse ?",
                    "Contrôlez le code 2D-Doc s'il existe, le logiciel qui a produit le "
                    "PDF, la cohérence des calculs et des cumuls, et l'existence de "
                    "l'employeur via son SIRET. Les retouches se concentrent sur le nom "
                    "et le net à payer.",
                ),
                (
                    "Tous les bulletins de salaire ont-ils un code 2D-Doc ?",
                    "Non. Tous les logiciels de paie n'en génèrent pas : son absence ne "
                    "prouve rien, sa présence permet un contrôle proche de la preuve.",
                ),
                (
                    "Peut-on vérifier un bulletin de salaire scanné ?",
                    "Très peu : un scan perd la couche texte, les polices et les "
                    "métadonnées. Demandez le PDF téléchargé depuis l'espace RH du "
                    "salarié.",
                ),
            ],
        ),
        Guide(
            slug="verifier-un-releve-bancaire",
            audience="individuals",
            published="2026-11-11",
            modified="2026-12-14",
            tools=["verifier-un-iban"],
            counterpart="how-to-verify-a-bank-statement",
            title="Vérifier un relevé bancaire : repérer un faux",
            description=(
                "Faux relevé de compte dans un dossier de crédit ou de vente : soldes, "
                "logiciel d'origine, IBAN, virements de salaire — les contrôles qui "
                "trahissent la retouche."
            ),
            heading="Comment vérifier un relevé bancaire",
            intro=(
                "Un relevé de compte retouché sert à gonfler des revenus, à "
                "masquer un découvert ou à prouver un paiement qui n'a jamais eu "
                "lieu. C'est un document facile à imiter visuellement, mais "
                "difficile à falsifier proprement : il est fait de chiffres qui "
                "doivent tous tomber juste les uns par rapport aux autres."
            ),
            key_points=[
                (
                    "Refaites le calcul du relevé : solde précédent, plus les crédits, "
                    "moins les débits, doit donner exactement le nouveau solde."
                ),
                (
                    "Un relevé téléchargé depuis l'espace client est produit par le "
                    "système de la banque ; un PDF issu de Word, Canva ou d'un "
                    "convertisseur en ligne contredit ce qu'il prétend être."
                ),
                (
                    "Le code banque (les 5 chiffres après la clé de l'IBAN français) "
                    "désigne un établissement précis : il doit correspondre au nom de "
                    "la banque affiché sur le relevé."
                ),
                (
                    "En France, un bailleur n'a pas le droit de demander un relevé "
                    "bancaire à un candidat locataire ou à sa caution (loi du 6 juillet "
                    "1989, article 22-2)."
                ),
            ],
            sections=[
                Section(
                    heading="Qui peut demander un relevé bancaire ?",
                    paragraphs=[
                        "Les relevés de compte circulent surtout dans les demandes "
                        "de crédit, chez les courtiers, entre professionnels qui "
                        "vérifient une capacité de paiement, et dans les ventes "
                        "entre particuliers où l'acheteur « prouve » un virement.",
                        "Pour une location, c'est différent : le relevé de compte "
                        "et l'attestation de bonne tenue de compte figurent parmi "
                        "les pièces qu'un bailleur ne peut pas exiger d'un candidat "
                        "ni de sa caution (loi du 6 juillet 1989, article 22-2, et "
                        "<a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">décret n° 2015-1437</a>). Pour vérifier les revenus d'un "
                        "locataire, ce sont les <a href=\"/guides/verifier-un-bulletin-"
                        "de-salaire\">bulletins de salaire</a> et l'<a href=\"/guides/"
                        "verifier-un-avis-d-imposition\">avis d'imposition</a> qui "
                        "comptent.",
                    ],
                ),
                Section(
                    heading="Refaire les comptes",
                    paragraphs=[
                        "Un relevé est une suite d'additions. Le faussaire qui "
                        "modifie un montant oublie souvent de corriger tout ce qui "
                        "en dépend :",
                    ],
                    bullets=[
                        "<strong>Solde précédent + crédits − débits = nouveau "
                        "solde</strong> : la règle de base, à vérifier au centime.",
                        "<strong>Les totaux de colonnes</strong> : le total des "
                        "débits et celui des crédits, en bas de page, doivent "
                        "correspondre à la somme des lignes.",
                        "<strong>Le solde d'un relevé à l'autre</strong> : le solde "
                        "final d'un mois est le solde initial du suivant. Demander "
                        "deux ou trois relevés consécutifs rend la retouche "
                        "beaucoup plus difficile.",
                        "<strong>Le solde courant ligne par ligne</strong>, quand la "
                        "banque l'affiche : une seule ligne modifiée décale toutes "
                        "les suivantes.",
                    ],
                ),
                Section(
                    heading="Identifier le logiciel qui a produit le PDF",
                    paragraphs=[
                        "Un relevé téléchargé depuis l'espace client sort du "
                        "système documentaire de la banque : même producteur PDF, "
                        "mêmes polices, même structure d'un mois sur l'autre. Des "
                        "métadonnées qui annoncent un traitement de texte, un "
                        "éditeur de PDF ou un convertisseur en ligne contredisent "
                        "cette origine.",
                        "Méfiance aussi envers les modèles de relevés vendus en "
                        "ligne : ils imitent la mise en page d'une banque, pas son "
                        "empreinte technique. Les indices sont détaillés dans "
                        "<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">notre "
                        "guide sur les PDF modifiés</a>.",
                    ],
                ),
                Section(
                    heading="Examiner les zones sensibles",
                    paragraphs=[
                        "La fraude courante ne fabrique pas un relevé entier : elle "
                        "retouche un relevé authentique. Les indices se concentrent "
                        "sur le nom du titulaire, l'adresse, la ligne du salaire et "
                        "les soldes : police différente au milieu d'une colonne, "
                        "chiffres mal alignés, rectangle blanc posé sur l'ancienne "
                        "valeur, révision ajoutée au fichier après sa création.",
                    ],
                ),
                Section(
                    heading="Croiser avec les autres pièces",
                    bullets=[
                        "<strong>L'IBAN</strong> : sa clé doit être valide, et le "
                        "code banque doit désigner la banque dont le logo figure "
                        "sur le relevé (<a href=\"/outils/verifier-un-iban\">"
                        "vérifier un IBAN</a>).",
                        "<strong>Le virement de salaire</strong> : son montant doit "
                        "correspondre au net à payer du bulletin du même mois, et "
                        "le libellé à l'employeur qui y figure.",
                        "<strong>Le titulaire et l'adresse</strong> : identiques à "
                        "ceux des autres pièces du dossier.",
                    ],
                ),
                Section(
                    heading="Scan et capture d'écran : non vérifiables",
                    paragraphs=[
                        "Un relevé scanné, photographié ou capturé à l'écran ne "
                        "conserve ni métadonnées, ni polices, ni historique de "
                        "révisions. Seul le calcul des soldes reste possible, et "
                        "l'absence d'anomalie ne prouve alors rien.",
                        "Quand l'enjeu est réel, préférez le PDF téléchargé depuis "
                        "l'espace client, ou une solution d'accès aux comptes "
                        "agréée (DSP2), où les données viennent directement de la "
                        "banque, sans document intermédiaire à falsifier.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment savoir si un relevé bancaire est faux ?",
                    "Refaites le calcul des soldes, vérifiez le logiciel qui a produit le "
                    "PDF, la clé de l'IBAN et la cohérence du code banque, puis cherchez "
                    "les retouches sur le nom, le salaire et les soldes.",
                ),
                (
                    "Un propriétaire peut-il demander des relevés bancaires ?",
                    "Non. En France, le relevé de compte et l'attestation de bonne tenue "
                    "de compte font partie des pièces qu'un bailleur ne peut pas exiger "
                    "d'un candidat locataire ni de sa caution.",
                ),
                (
                    "Peut-on vérifier une capture d'écran de relevé ou de virement ?",
                    "Presque pas : une image ne garde ni métadonnées ni polices. Seule la "
                    "cohérence des chiffres se contrôle. Demandez le PDF de l'espace "
                    "client.",
                ),
            ],
        ),
        Guide(
            slug="faux-justificatif-de-virement",
            audience="individuals",
            published="2026-11-11",
            modified="2026-12-14",
            tools=["verifier-un-iban"],
            counterpart="how-to-spot-a-fake-payment-proof",
            title="Faux justificatif de virement : comment le repérer",
            description=(
                "Capture d'écran de virement, faux e-mail de la banque, paiement « en "
                "attente » : pourquoi un justificatif ne prouve rien, et la seule "
                "vérification qui compte."
            ),
            heading="Faux justificatif de virement : comment ne pas se faire avoir",
            intro=(
                "Vous vendez une voiture, un téléphone ou un meuble, et l'acheteur "
                "envoie une « preuve de virement » pour repartir avec l'objet tout "
                "de suite. C'est l'une des arnaques les plus répandues entre "
                "particuliers, et elle repose sur une confusion simple : un "
                "justificatif n'est pas de l'argent sur votre compte."
            ),
            key_points=[
                (
                    "Un justificatif de virement prouve au mieux qu'un ordre a été "
                    "saisi, jamais que l'argent est arrivé : seule votre propre banque "
                    "fait foi."
                ),
                (
                    "Ne remettez l'objet qu'une fois le montant crédité sur votre "
                    "compte, vérifié vous-même dans l'application de votre banque, "
                    "jamais via un lien reçu par message."
                ),
                (
                    "Depuis le 9 octobre 2025, les banques de la zone euro doivent "
                    "proposer le virement instantané au prix d'un virement classique : "
                    "l'argent peut arriver en quelques secondes."
                ),
                (
                    "Un e-mail annonçant un paiement « bloqué » ou « en attente » "
                    "jusqu'à ce que vous envoyiez l'objet ou payiez des frais est une "
                    "arnaque : aucune banque ne fonctionne ainsi."
                ),
            ],
            sections=[
                Section(
                    heading="Ce qu'un justificatif prouve vraiment",
                    paragraphs=[
                        "Le document que l'acheteur vous montre, capture d'écran "
                        "ou PDF, sort de son application à lui. Au mieux, il "
                        "prouve qu'un ordre de virement a été saisi. Un virement "
                        "programmé ou différé peut encore être annulé avant son "
                        "exécution, et un justificatif peut aussi être modifié, ou "
                        "fabriqué de toutes pièces, en quelques minutes.",
                        "La seule preuve de paiement est le crédit sur votre "
                        "compte, constaté par vous.",
                    ],
                ),
                Section(
                    heading="Les scénarios les plus courants",
                    bullets=[
                        "<strong>La capture « virement effectué »</strong>, envoyée "
                        "au moment de récupérer l'objet, avec une excuse pour le "
                        "délai : « ça met deux ou trois jours ».",
                        "<strong>Le faux e-mail de la banque</strong> ou d'un "
                        "service de paiement, qui annonce des fonds « en attente de "
                        "validation » jusqu'à ce que vous envoyiez un numéro de "
                        "suivi ou régliez des frais.",
                        "<strong>Le trop-perçu</strong> : l'acheteur affirme avoir "
                        "envoyé plus que le prix et demande que vous lui remboursiez "
                        "la différence.",
                        "<strong>Le lien de « réception du paiement »</strong> qui "
                        "mène vers une fausse page de votre banque et vous demande "
                        "vos identifiants ou les données de votre carte.",
                    ],
                ),
                Section(
                    heading="La seule vérification qui compte",
                    bullets=[
                        "Ouvrez vous-même l'application ou le site de votre "
                        "banque, jamais à partir d'un lien reçu.",
                        "Vérifiez que l'opération apparaît bien au crédit de votre "
                        "compte et que le solde a augmenté.",
                        "Proposez un virement instantané : l'acheteur qui est de "
                        "bonne foi peut payer en quelques secondes, devant vous.",
                        "Tant que l'argent n'est pas sur votre compte, l'objet ne "
                        "part pas, quelle que soit l'urgence invoquée.",
                    ],
                ),
                Section(
                    heading="Les indices de falsification sur le document",
                    paragraphs=[
                        "Ils servent à confirmer un doute, jamais à lever "
                        "l'obligation de vérifier votre compte :",
                    ],
                    bullets=[
                        "<strong>L'IBAN du bénéficiaire</strong> n'est pas "
                        "exactement le vôtre, ou il est tronqué là où il devrait "
                        "apparaître en entier.",
                        "<strong>Le montant ou le nom</strong> sont dans une police "
                        "légèrement différente du reste, mal alignés, ou posés sur "
                        "un fond qui ne correspond pas.",
                        "<strong>La date et l'heure</strong> ne collent pas avec "
                        "votre échange, ou un virement classique est annoncé "
                        "« exécuté » un dimanche alors qu'il est en principe traité "
                        "les jours ouvrés.",
                        "<strong>Le PDF</strong> a été produit par un éditeur de "
                        "PDF ou un convertisseur en ligne, pas par le site d'une "
                        "banque (<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">"
                        "comment le savoir</a>).",
                    ],
                ),
                Section(
                    heading="Ce que change la vérification du bénéficiaire",
                    paragraphs=[
                        "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement\">Depuis le 9 octobre 2025</a>, la banque de celui qui paie "
                        "vérifie, avant chaque virement en euros, que le nom saisi "
                        "correspond bien au titulaire de l'IBAN. Ce contrôle "
                        "protège celui qui envoie l'argent contre une erreur ou un "
                        "faux RIB. Il ne protège pas le vendeur contre un faux "
                        "justificatif : là encore, seul votre compte fait foi.",
                    ],
                ),
                Section(
                    heading="Si vous avez été victime",
                    bullets=[
                        "Gardez tout : annonce, messages, justificatif reçu, "
                        "coordonnées de l'acheteur, numéro de suivi si l'objet est "
                        "parti.",
                        "Signalez le compte de l'acheteur à la plateforme de "
                        "petites annonces.",
                        "Portez plainte. Pour une escroquerie commise sur internet, "
                        "la plainte peut se déposer en ligne (plateforme THESEE, "
                        "accessible depuis service-public.fr).",
                        "Si vous avez saisi vos identifiants bancaires ou votre "
                        "carte sur une fausse page, appelez votre banque "
                        "immédiatement.",
                    ],
                ),
            ],
            faq=[
                (
                    "Une capture d'écran de virement est-elle une preuve de paiement ?",
                    "Non. Elle sort de l'application de l'acheteur et peut être modifiée "
                    "ou fabriquée en quelques minutes. La seule preuve est le crédit "
                    "visible sur votre propre compte.",
                ),
                (
                    "Comment être sûr qu'un virement est bien arrivé ?",
                    "Ouvrez vous-même l'application de votre banque, sans passer par un "
                    "lien reçu, et vérifiez que l'opération figure au crédit de votre "
                    "compte. Un virement instantané arrive en quelques secondes.",
                ),
                (
                    "Un virement peut-il être annulé après l'envoi du justificatif ?",
                    "Oui, s'il est programmé ou différé : il peut être annulé tant qu'il "
                    "n'est pas exécuté. Un virement instantané est en revanche définitif "
                    "en quelques secondes.",
                ),
            ],
        ),
        Guide(
            slug="verifier-une-carte-d-identite",
            audience="individuals",
            published="2026-11-11",
            modified="2026-12-14",
            tools=["verifier-une-mrz"],
            counterpart="how-to-verify-an-id-card-or-passport",
            title="Vérifier une carte d'identité ou un passeport",
            description=(
                "Copie de carte d'identité ou de passeport : MRZ et chiffres de "
                "contrôle, cohérence avec la partie imprimée, dates de validité, "
                "retouches du fichier."
            ),
            heading="Comment vérifier une carte d'identité ou un passeport",
            intro=(
                "Dans un dossier de location, une ouverture de compte ou une vente, "
                "on reçoit presque toujours une copie de la pièce d'identité, en "
                "photo ou en PDF. Une copie ne laisse pas contrôler les sécurités "
                "physiques (hologramme, encres, gravure laser). Il reste trois "
                "choses à vérifier : la MRZ, la cohérence des informations et "
                "l'origine du fichier."
            ),
            key_points=[
                (
                    "Sur une copie de pièce d'identité, le contrôle le plus utile est "
                    "la MRZ : ses chiffres de contrôle doivent être justes et ses "
                    "données identiques à celles imprimées sur la pièce."
                ),
                (
                    "La carte d'identité française existe en deux formats : "
                    "l'ancienne (1988-2021) porte une MRZ de 2 lignes de 36 "
                    "caractères, la nouvelle au format carte bancaire 3 lignes de 30."
                ),
                (
                    "Des chiffres de contrôle justes ne prouvent pas l'authenticité, "
                    "car l'algorithme est public ; des chiffres faux sur un document "
                    "numérique sont en revanche un signal fort."
                ),
                (
                    "Pour protéger votre propre pièce, ajoutez un filigrane avec le "
                    "service gratuit de l'État FiligraneFacile avant de l'envoyer."
                ),
            ],
            sections=[
                Section(
                    heading="Lire et vérifier la MRZ",
                    paragraphs=[
                        "La MRZ est la bande de caractères terminée par des "
                        "chevrons (&lt;&lt;&lt;), en bas de la page photo d'un "
                        "passeport ou au dos de la carte d'identité. Elle reprend le "
                        "type de document, le pays, le nom, le numéro, la date de "
                        "naissance, le sexe et la date d'expiration, et plusieurs "
                        "champs sont suivis d'un chiffre de contrôle (norme OACI "
                        "9303).",
                        "Recopiez les lignes dans notre <a href=\"/outils/"
                        "verifier-une-mrz\">vérificateur de MRZ</a> : il reconnaît "
                        "le format (passeport, nouvelle carte, ancienne carte "
                        "française) et contrôle chaque chiffre. Sur une photo, "
                        "relisez les caractères ambigus : 0 et O, 8 et B, 1 et I.",
                    ],
                ),
                Section(
                    heading="Comparer la MRZ et la partie imprimée",
                    paragraphs=[
                        "C'est le contrôle le plus révélateur. Le faussaire qui "
                        "change le nom ou la date de naissance dans la partie "
                        "visible oublie souvent de refaire la MRZ, ou la refait "
                        "sans recalculer les chiffres de contrôle. Vérifiez que "
                        "correspondent :",
                    ],
                    bullets=[
                        "le nom et les prénoms (sans accents dans la MRZ) ;",
                        "la date de naissance, notée AAMMJJ dans la MRZ ;",
                        "le numéro du document ;",
                        "la date d'expiration, sauf sur l'ancienne carte française "
                        "dont la MRZ n'en contient pas.",
                    ],
                ),
                Section(
                    heading="Vérifier les dates de validité",
                    paragraphs=[
                        "Un passeport d'adulte est valable 10 ans, la nouvelle "
                        "carte d'identité aussi. Attention à l'ancienne carte : si "
                        "elle a été délivrée à un majeur entre le 2 janvier 2004 et "
                        "le 31 décembre 2013, elle <a href=\"https://www.service-public.fr/particuliers/vosdroits/F35005\">reste valable 15 ans</a>, même si la "
                        "date imprimée n'en indique que 10. Une carte « périmée » de "
                        "moins de cinq ans n'est donc pas forcément un faux.",
                    ],
                ),
                Section(
                    heading="Examiner le fichier lui-même",
                    paragraphs=[
                        "Quand la copie est un PDF, son origine se lit dans ses "
                        "métadonnées et sa structure : un fichier passé par un "
                        "éditeur d'image ou de PDF, une photo d'identité collée "
                        "dont la résolution diffère du reste, une police qui "
                        "change sur le nom ou la date, une révision ajoutée après "
                        "coup. Les indices sont détaillés dans <a href=\"/guides/"
                        "savoir-si-un-pdf-a-ete-modifie\">notre guide sur les PDF "
                        "modifiés</a>.",
                    ],
                ),
                Section(
                    heading="Protéger votre propre pièce d'identité",
                    paragraphs=[
                        "Une copie envoyée pour une location peut resservir à une "
                        "usurpation d'identité. Le service gratuit de l'État "
                        "FiligraneFacile (filigrane.beta.gouv.fr) ajoute sur le "
                        "document un filigrane précisant son destinataire et son "
                        "usage, par exemple « Document exclusivement destiné à la "
                        "location immobilière ».",
                    ],
                ),
                Section(
                    heading="Ce que fait TrustyFile",
                    paragraphs=[
                        "Sur une pièce d'identité au format numérique, TrustyFile "
                        "lit la MRZ et vérifie ses chiffres de contrôle. Sur un "
                        "scan ou une photo, où la lecture automatique introduit "
                        "des erreurs, il ne contrôle que la structure de la MRZ, et "
                        "cela pour ne pas accuser à tort un document authentique.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment vérifier une carte d'identité à partir d'une copie ?",
                    "Vérifiez les chiffres de contrôle de la MRZ, comparez la MRZ avec "
                    "le nom, la date de naissance et le numéro imprimés, contrôlez la "
                    "date de validité, puis l'origine du fichier s'il s'agit d'un PDF.",
                ),
                (
                    "Une carte d'identité périmée est-elle forcément invalide ?",
                    "Pas toujours. Une carte délivrée à un majeur entre le 2 janvier "
                    "2004 et le 31 décembre 2013 reste valable 15 ans, même si la date "
                    "imprimée indique 10 ans.",
                ),
                (
                    "Une MRZ valide prouve-t-elle que la pièce est authentique ?",
                    "Non. L'algorithme des chiffres de contrôle est public. Une MRZ "
                    "valide prouve seulement sa cohérence interne ; elle doit aussi "
                    "correspondre à la partie imprimée.",
                ),
            ],
        ),
        Guide(
            slug="detecter-un-faux-rib",
            audience="business",
            modified="2026-12-14",
            counterpart="how-to-spot-a-fake-iban",
            tools=["verifier-un-iban"],
            title="Détecter un faux RIB ou un IBAN falsifié",
            description=(
                "La fraude au faux RIB détourne les virements vers l'escroc. Clé IBAN, "
                "cohérence bancaire, traces de retouche : comment vérifier un RIB reçu "
                "par e-mail."
            ),
            heading="Comment détecter un faux RIB",
            intro=(
                "La fraude au faux RIB est l'une des plus coûteuses qui soient : "
                "un fournisseur annonce un « changement de coordonnées "
                "bancaires », le virement part vers le compte de l'escroc, et "
                "l'on s'en aperçoit des semaines plus tard, quand le vrai "
                "fournisseur relance. Le document envoyé est souvent authentique "
                "à un détail près : l'IBAN."
            ),
            key_points=[
                (
                    "La fraude au faux RIB remplace l'IBAN d'un document authentique pour "
                    "détourner un virement vers le compte de l'escroc."
                ),
                (
                    "Une clé IBAN fausse (modulo 97) condamne le document ; une clé valide "
                    "ne l'innocente pas, car les fraudeurs ouvrent de vrais comptes."
                ),
                (
                    "Le code banque de l'IBAN, le BIC et la banque affichée sur le RIB "
                    "doivent désigner le même établissement."
                ),
                (
                    "Tout changement de coordonnées bancaires se confirme par téléphone, "
                    "sur un numéro que vous possédiez déjà."
                ),
            ],
            sections=[
                Section(
                    heading="Comprendre le scénario",
                    paragraphs=[
                        "L'attaque prend trois formes principales : un e-mail "
                        "imitant le fournisseur avec un RIB frauduleux en pièce "
                        "jointe ; une boîte mail réellement compromise, d'où part "
                        "un message parfaitement crédible ; ou une facture "
                        "authentique interceptée puis renvoyée avec le seul IBAN "
                        "modifié.",
                        "Dans les trois cas, le fichier joint est le point de "
                        "contrôle : c'est souvent un vrai document dont un seul "
                        "champ a été retouché, et cette retouche localisée est "
                        "détectable.",
                    ],
                ),
                Section(
                    heading="Vérifier la clé de contrôle de l'IBAN",
                    paragraphs=[
                        "Un IBAN embarque sa propre somme de contrôle : les deux "
                        "chiffres après « FR » se calculent à partir du reste du "
                        "numéro (modulo 97), sans réseau ni base de données. Un "
                        "IBAN modifié à la main — un chiffre changé pour "
                        "ressembler à l'original — échoue presque toujours ce "
                        "test. La clé RIB, en fin de numéro, offre le même "
                        "contrôle au format français.",
                        "Attention au sens de ce test : une clé <em>fausse</em> "
                        "condamne le document, mais une clé <em>valide</em> ne "
                        "l'innocente pas. Les fraudeurs ouvrent de vrais comptes, "
                        "avec de vrais IBAN parfaitement valides.",
                    ],
                ),
                Section(
                    heading="Confronter l'IBAN à la banque affichée",
                    paragraphs=[
                        "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement/rib-iban-bic\">Dans un IBAN français</a>, les cinq chiffres qui suivent la "
                        "clé identifient la banque, les cinq suivants le guichet. "
                        "Un RIB qui affiche le logo d'une banque mais dont le "
                        "code établissement appartient à une autre — souvent un "
                        "établissement de paiement en ligne — se contredit "
                        "lui-même. Le BIC, quand il est imprimé, doit désigner le "
                        "même établissement.",
                        "Un IBAN étranger pour un fournisseur français n'est pas "
                        "une preuve de fraude, mais c'est un signal qui justifie "
                        "à lui seul une vérification téléphonique.",
                    ],
                ),
                Section(
                    heading="Chercher la retouche dans le fichier",
                    paragraphs=[
                        "Quand le RIB frauduleux est une facture ou un RIB "
                        "authentique modifié, les indices sont ceux décrits dans "
                        "<a href=\"/guides/verifier-une-facture-falsifiee\">le "
                        "guide sur les factures falsifiées</a> — concentrés sur "
                        "la ligne de l'IBAN :",
                    ],
                    bullets=[
                        "Un <strong>changement de police</strong> au milieu de la "
                        "ligne des coordonnées bancaires.",
                        "Un <strong>rectangle blanc</strong> recouvrant l'ancien "
                        "IBAN, le nouveau écrit par-dessus — l'ancien numéro est "
                        "souvent encore présent sous le cache.",
                        "Une <strong>révision du PDF</strong> où l'IBAN change "
                        "d'une version à l'autre : l'un des rares indices proches "
                        "de la preuve.",
                        "Des <strong>métadonnées d'éditeur PDF</strong> sur un "
                        "document censé sortir d'une chaîne de facturation "
                        "automatisée.",
                    ],
                ),
                Section(
                    heading="Le rappel téléphonique reste la règle",
                    paragraphs=[
                        "Depuis le 9 octobre 2025, les banques de la zone euro doivent "
                        "vérifier la concordance entre le nom du bénéficiaire et "
                        "l'IBAN au moment du virement (« vérification du "
                        "bénéficiaire »). C'est un filet supplémentaire, pas une "
                        "raison de baisser la garde : l'alerte arrive au moment "
                        "du paiement, pas au moment où la décision se prend.",
                        "La règle d'or ne change pas : tout changement de "
                        "coordonnées bancaires se confirme par téléphone, sur un "
                        "numéro que vous possédiez déjà — jamais celui du message "
                        "qui annonce le changement, ni celui imprimé sur le RIB "
                        "suspect.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment savoir si un RIB est faux ?",
                    "Vérifiez la clé de l'IBAN, la cohérence entre code banque, BIC et "
                    "banque affichée, et les traces de retouche sur la ligne de l'IBAN "
                    "dans le PDF. Confirmez ensuite par téléphone auprès du "
                    "fournisseur, sur un numéro que vous connaissez déjà.",
                ),
                (
                    "Un IBAN valide prouve-t-il que le RIB est authentique ?",
                    "Non. La clé de contrôle prouve seulement que le numéro est bien "
                    "formé. Un fraudeur peut fournir l'IBAN valide d'un compte qu'il a "
                    "ouvert ; seul le rappel du fournisseur établit à qui appartient le "
                    "compte.",
                ),
                (
                    "La vérification du bénéficiaire par la banque suffit-elle ?",
                    "Non. Depuis le 9 octobre 2025, les banques de la zone euro "
                    "comparent le nom du bénéficiaire et l'IBAN au moment du virement. "
                    "C'est un filet supplémentaire, mais l'alerte arrive au paiement, "
                    "pas quand la décision de changer de RIB se prend.",
                ),
            ],
        ),
        Guide(
            slug="fraude-au-faux-fournisseur-changement-de-rib",
            audience="business",
            counterpart="supplier-bank-detail-change-fraud",
            published="2026-09-03",
            modified="2026-12-14",
            tools=["verifier-un-iban", "verifier-un-siret"],
            title="Fraude au faux fournisseur : vérifier un changement de RIB",
            description=(
                "Un fournisseur annonce un nouveau RIB ? Le scénario de la fraude, les "
                "signaux d'alerte dans le message et le RIB, et la procédure à suivre "
                "avant de payer."
            ),
            heading="Fraude au faux fournisseur : que faire face à un changement de RIB",
            intro=(
                "La fraude au faux fournisseur consiste à se faire passer pour un "
                "fournisseur habituel afin de détourner ses paiements : un message "
                "annonce un « changement de coordonnées bancaires », la comptabilité "
                "met la fiche à jour, et le règlement suivant part sur le compte de "
                "l'escroc. Le vrai fournisseur ne s'en aperçoit qu'en relançant sa "
                "facture impayée, souvent des semaines plus tard. Ce guide s'adresse à "
                "ceux qui traitent les paiements : reconnaître l'attaque, contrôler le "
                "document reçu, et surtout appliquer la procédure qui la neutralise."
            ),
            key_points=[
                (
                    "La fraude au faux fournisseur consiste à usurper un fournisseur "
                    "habituel pour faire modifier ses coordonnées bancaires et détourner le "
                    "paiement suivant."
                ),
                (
                    "Domaine sosie, nouvel interlocuteur, urgence, banque à l'étranger ou "
                    "établissement de paiement en ligne : un seul de ces signaux suffit à "
                    "déclencher une vérification."
                ),
                (
                    "La protection qui fonctionne est le rappel du fournisseur sur un "
                    "numéro déjà connu, inscrit dans une procédure validée par deux "
                    "personnes."
                ),
                (
                    "Si le virement est parti, appelez votre banque immédiatement pour "
                    "demander un rappel de fonds, puis déposez plainte."
                ),
            ],
            sections=[
                Section(
                    heading="Comment se déroule l'attaque",
                    paragraphs=[
                        "Le fraudeur commence par se renseigner : qui sont vos "
                        "fournisseurs, qui traite les factures chez vous, quand tombent "
                        "les échéances. Sites web, appels d'offres, réseaux "
                        "professionnels et, de plus en plus souvent, une boîte mail "
                        "compromise chez le fournisseur lui-même fournissent tout cela.",
                        "Vient ensuite l'usurpation. Dans la version la plus simple, le "
                        "message part d'un domaine sosie — une lettre doublée, un "
                        "<em>.co</em> à la place d'un <em>.com</em>, un tiret ajouté. "
                        "Dans la version la plus dangereuse, il part de la vraie boîte "
                        "mail du fournisseur, piratée, en réponse à un échange réel : "
                        "l'expéditeur, le fil, la signature, tout est authentique. Seul "
                        "le RIB ne l'est pas.",
                        "Le déclencheur est un prétexte banal : changement de banque, "
                        "fusion, réorganisation comptable, « suite à un contrôle ». Un "
                        "RIB est joint, parfois une facture. Puis vient la pression : "
                        "un rappel téléphonique, une échéance proche, une remise si le "
                        "paiement est rapide. La <a href=\"/guides/detecter-un-faux-rib\">"
                        "fraude au faux RIB</a> est le volet documentaire de ce scénario ; "
                        "la « fraude au président », où l'ordre de virement urgent vient "
                        "d'un prétendu dirigeant, en est la cousine.",
                    ],
                ),
                Section(
                    heading="Les signaux d'alerte dans le message",
                    paragraphs=[
                        "Aucun de ces indices ne prouve la fraude ; un seul suffit à "
                        "déclencher la vérification décrite plus bas.",
                    ],
                    bullets=[
                        "L'<strong>adresse d'expédition</strong> diffère d'une lettre du "
                        "domaine habituel, ou l'adresse de réponse (<em>Reply-To</em>) "
                        "n'est pas celle de l'expéditeur affiché.",
                        "Un <strong>nouvel interlocuteur</strong> apparaît, ou l'on vous "
                        "demande de ne plus passer par le contact habituel, « en congé » "
                        "ou « parti ».",
                        "<strong>Urgence et confidentialité</strong> : régler avant telle "
                        "date, ne pas en parler, traiter « en direct ».",
                        "La nouvelle banque est dans un <strong>autre pays</strong> que "
                        "le fournisseur, ou c'est un établissement de paiement en ligne "
                        "pour une entreprise qui, jusque-là, était dans une banque de "
                        "réseau.",
                        "Le fournisseur <strong>évite le téléphone</strong> ou ne rappelle "
                        "que depuis un numéro inconnu.",
                        "Le message arrive <strong>juste après l'émission d'une facture "
                        "importante</strong> ou juste avant son échéance.",
                    ],
                ),
                Section(
                    heading="Ce que révèle le RIB joint",
                    paragraphs=[
                        "Le document est le seul élément tangible que vous tenez. Trois "
                        "contrôles se font en quelques minutes :",
                    ],
                    bullets=[
                        "La <strong>clé de l'IBAN</strong> (et la clé RIB pour un compte "
                        "français) : une clé fausse condamne le document. Une clé valide "
                        "ne l'innocente pas — les fraudeurs ouvrent de vrais comptes.",
                        "La <strong>cohérence bancaire</strong> : le code établissement "
                        "dans l'IBAN, le BIC et le nom de banque imprimé doivent désigner "
                        "le même établissement ; un logo de grande banque sur un IBAN "
                        "d'établissement de paiement se contredit.",
                        "Les <strong>traces de retouche</strong> : changement de police "
                        "sur la ligne de l'IBAN, rectangle blanc recouvrant l'ancien "
                        "numéro, révision du PDF postérieure à sa création, métadonnées "
                        "d'un éditeur PDF sur un document censé sortir de la banque. Le "
                        "guide <a href=\"/guides/verifier-une-facture-falsifiee\">sur "
                        "les factures falsifiées</a> détaille chacun de ces indices.",
                    ],
                ),
                Section(
                    heading="La procédure qui protège vraiment : le rappel",
                    paragraphs=[
                        "Aucun contrôle du document ne peut établir à qui appartient le "
                        "compte. Une seule chose le peut : demander au fournisseur, par "
                        "un canal que le fraudeur ne contrôle pas.",
                        "Rappelez à un <strong>numéro que vous possédiez déjà</strong> — "
                        "contrat, ancienne facture, fiche fournisseur, site officiel — "
                        "jamais celui du message ni celui imprimé sur le RIB reçu. "
                        "Parlez à une personne que vous connaissez, ou à défaut au "
                        "service comptable, et faites-lui lire l'IBAN. Si la boîte mail "
                        "du fournisseur est compromise, c'est aussi ainsi qu'il "
                        "l'apprendra.",
                        "Inscrivez ce rappel dans une <strong>procédure</strong> : tout "
                        "changement de coordonnées bancaires est validé par deux "
                        "personnes, après confirmation téléphonique tracée, et le premier "
                        "paiement vers un nouveau compte attend ce feu vert quelle que "
                        "soit l'urgence invoquée. L'urgence est l'outil du fraudeur ; la "
                        "procédure est le vôtre.",
                        "Depuis le 9 octobre 2025, les banques de la zone euro vérifient la "
                        "concordance entre le nom du bénéficiaire saisi et le titulaire "
                        "de l'IBAN avant d'exécuter un virement. C'est un filet "
                        "supplémentaire, pas une raison de sauter le rappel : le compte "
                        "frauduleux est souvent ouvert sous un nom proche de celui du "
                        "fournisseur, ou au nom d'une société écran.",
                    ],
                ),
                Section(
                    heading="Si le virement est déjà parti",
                    paragraphs=[
                        "<a href=\"https://www.cybermalveillance.gouv.fr/medias/2021/01/230602_FicheReflexe_FauxOrdresDeVirement.pdf\">Chaque heure compte</a> : les fonds sont généralement retirés ou "
                        "renvoyés à l'étranger en quelques heures ou quelques jours.",
                    ],
                    bullets=[
                        "<strong>Appelez votre banque</strong> immédiatement et demandez "
                        "un rappel de fonds (<em>recall</em>) ; les chances baissent "
                        "vite mais ne sont pas nulles tant que le compte destinataire "
                        "n'a pas été vidé.",
                        "<strong>Prévenez le vrai fournisseur</strong> : si sa messagerie "
                        "est compromise, il doit la sécuriser et alerter ses autres "
                        "clients.",
                        "<strong>Déposez plainte</strong> et conservez tout : e-mails "
                        "avec leurs en-têtes complets, RIB reçu, ordres de virement, "
                        "relevés d'appels.",
                        "<strong>Déclarez le sinistre</strong> à votre assureur si vous "
                        "avez une garantie fraude ou cyber, dans les délais du contrat.",
                        "<strong>Signalez</strong> l'attaque sur cybermalveillance.gouv.fr "
                        "et revoyez la procédure interne qui a laissé passer le "
                        "changement.",
                    ],
                ),
                Section(
                    heading="Ce qu'un contrôle automatique peut et ne peut pas faire",
                    paragraphs=[
                        "TrustyFile vérifie le document : clé de l'IBAN, cohérence des "
                        "identifiants d'entreprise (SIRET, TVA), traces de retouche, "
                        "révisions, texte recouvert. Il repère le RIB fabriqué ou modifié, "
                        "cas le plus fréquent. Il ne peut pas savoir à qui appartient un "
                        "compte parfaitement réel : ce dernier maillon reste le coup de "
                        "téléphone — et il n'est pas remplaçable.",
                    ],
                ),
            ],
            faq=[
                (
                    "Que faire quand un fournisseur annonce un changement de RIB ?",
                    "Ne modifiez rien sur la seule foi du message. Rappelez le "
                    "fournisseur sur un numéro que vous possédiez déjà, faites-lui lire "
                    "l'IBAN, et faites valider le changement par une deuxième personne "
                    "avant tout paiement.",
                ),
                (
                    "Que faire si on a payé un faux fournisseur ?",
                    "Appelez votre banque tout de suite pour demander un rappel de "
                    "fonds, prévenez le vrai fournisseur, déposez plainte en conservant "
                    "e-mails et RIB, déclarez le sinistre à votre assureur et signalez "
                    "l'attaque sur cybermalveillance.gouv.fr.",
                ),
                (
                    "Un logiciel peut-il détecter un faux RIB ?",
                    "Il peut repérer un RIB fabriqué ou retouché : clé IBAN fausse, "
                    "incohérence bancaire, traces d'édition dans le PDF. Il ne peut pas "
                    "savoir à qui appartient un compte réel : cela demande un appel au "
                    "fournisseur.",
                ),
            ],
        ),
        Guide(
            slug="verifier-un-extrait-kbis",
            audience="business",
            counterpart="how-to-verify-a-kbis-extract",
            published="2026-09-03",
            modified="2026-12-14",
            tools=["verifier-un-siret", "verifier-un-siren", "verifier-un-numero-de-tva"],
            title="Vérifier un extrait Kbis : authenticité et cohérence",
            description=(
                "Confronter un Kbis au registre (SIREN, dirigeants, siège, état de la "
                "société), repérer un faux dans le PDF, et savoir ce qu'un Kbis "
                "authentique ne prouve pas."
            ),
            heading="Comment vérifier un extrait Kbis",
            intro=(
                "L'extrait Kbis est la « carte d'identité » d'une société "
                "commerciale : il atteste de son immatriculation au registre du "
                "commerce et des sociétés (RCS) et résume ses informations légales. "
                "On l'exige d'un nouveau fournisseur, d'un sous-traitant, d'un "
                "locataire professionnel, d'un client en compte. C'est aussi l'un des "
                "documents les plus faciles à falsifier : un PDF, un modèle que tout "
                "le monde connaît, et une lecture souvent rapide. La bonne nouvelle : "
                "tout ce qu'il contient se vérifie dans des registres publics, "
                "gratuitement."
            ),
            key_points=[
                (
                    "Un extrait Kbis se vérifie gratuitement en le comparant ligne à ligne "
                    "à l'Annuaire des entreprises, à Infogreffe et au BODACC."
                ),
                (
                    "Une clé SIREN fausse (formule de Luhn), un greffe incohérent avec le "
                    "siège ou des dates impossibles trahissent un faux Kbis."
                ),
                (
                    "Un micro-entrepreneur, un artisan ou un professionnel libéral n'a pas "
                    "de Kbis : un « Kbis » présenté par un auto-entrepreneur est un signal "
                    "d'alerte."
                ),
                (
                    "Un Kbis authentique prouve qu'une société existe, pas que la personne "
                    "qui l'envoie la représente."
                ),
            ],
            sections=[
                Section(
                    heading="Ce que contient un Kbis, et ce qu'il n'est pas",
                    paragraphs=[
                        "<a href=\"https://entreprendre.service-public.gouv.fr/vosdroits/F21000\">Un extrait Kbis mentionne</a> la dénomination, la forme juridique, "
                        "le capital, l'adresse du siège, le numéro d'identification "
                        "(SIREN) et le greffe d'immatriculation (« RCS » suivi de la "
                        "ville), le code APE, la date d'immatriculation, la durée de la "
                        "société, son activité, l'identité et la date de naissance des "
                        "dirigeants, et le cas échéant les procédures collectives en "
                        "cours (sauvegarde, redressement, liquidation). Il est délivré "
                        "par le greffe du tribunal de commerce, en ligne via Infogreffe, "
                        "et daté du jour de sa délivrance : c'est une photographie, "
                        "d'où l'usage d'exiger un extrait de moins de trois mois.",
                        "Deux confusions fréquentes. L'« extrait K » est l'équivalent "
                        "pour un commerçant personne physique. Et un micro-entrepreneur, "
                        "un artisan ou un professionnel libéral n'a <em>pas</em> de "
                        "Kbis : il justifie de son existence par un avis de situation au "
                        "répertoire SIRENE (INSEE) ou un extrait d'immatriculation au "
                        "Registre national des entreprises (INPI). Un « Kbis » présenté "
                        "par un auto-entrepreneur est, à lui seul, un signal d'alerte.",
                    ],
                ),
                Section(
                    heading="Confronter le document au registre",
                    paragraphs=[
                        "C'est le contrôle qui compte, et il est gratuit. L'<a "
                        "href=\"https://annuaire-entreprises.data.gouv.fr\">Annuaire des "
                        "entreprises</a> (service public) agrège les données de l'INSEE, "
                        "de l'INPI et des greffes : état administratif (active ou "
                        "cessée), siège, dirigeants, établissements, date de création. "
                        "Infogreffe donne la fiche du RCS et délivre l'extrait officiel ; "
                        "le BODACC publie les annonces légales — immatriculation, "
                        "modifications, procédures collectives, radiation.",
                        "Reprenez le Kbis ligne à ligne et comparez : même SIREN, même "
                        "dénomination, même forme, même siège, mêmes dirigeants, même "
                        "date d'immatriculation, même greffe. Un dirigeant absent du "
                        "registre, une adresse différente, une société « active » sur le "
                        "papier mais radiée ou en liquidation dans le registre : chacun "
                        "de ces écarts vaut refus jusqu'à explication. Une modification "
                        "toute récente peut ne pas être encore publiée — demandez alors "
                        "le récépissé du greffe, pas un nouveau Kbis.",
                    ],
                ),
                Section(
                    heading="Les indices d'un faux dans le document lui-même",
                    paragraphs=[
                        "Avant même d'ouvrir le registre, le fichier peut se trahir :",
                    ],
                    bullets=[
                        "Un <strong>SIREN dont la clé est fausse</strong> : les neuf "
                        "chiffres obéissent à la formule de Luhn ; un numéro inventé ou "
                        "modifié échoue presque toujours à ce test.",
                        "Un <strong>greffe incohérent avec le siège</strong> : une "
                        "société immatriculée « RCS Paris » dont le siège est à Lyon. "
                        "Les transferts de siège existent, mais le décalage doit "
                        "s'expliquer.",
                        "Des <strong>dates impossibles</strong> : immatriculation "
                        "postérieure à la date de délivrance, dirigeant né après la "
                        "création, extrait « de moins de trois mois » daté de l'an "
                        "dernier.",
                        "Une <strong>mise en page approximative</strong> : police qui "
                        "change au milieu d'une ligne, alignements irréguliers, "
                        "rectangle blanc sous un champ. Le guide "
                        "<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">sur les PDF "
                        "modifiés</a> explique comment les révisions et les objets "
                        "fantômes trahissent la retouche.",
                        "Des <strong>métadonnées d'éditeur PDF</strong> ou de "
                        "convertisseur en ligne sur un document censé sortir de la chaîne "
                        "du greffe.",
                    ],
                ),
                Section(
                    heading="Ce qu'un Kbis authentique ne prouve pas",
                    paragraphs=[
                        "Un Kbis authentique prouve qu'une société existe. Il ne prouve "
                        "pas que la personne qui vous l'envoie la représente. Les "
                        "usurpations d'identité de sociétés réelles, les sociétés "
                        "dormantes rachetées pour servir de façade et les « sociétés "
                        "éphémères » créées pour quelques mois d'escroquerie présentent "
                        "toutes un Kbis parfaitement valide.",
                        "Vérifiez donc aussi que votre interlocuteur figure parmi les "
                        "dirigeants — ou dispose d'un mandat —, que le domaine de son "
                        "adresse e-mail est bien celui de l'entreprise, et que la "
                        "société n'est ni radiée ni en procédure collective. Une "
                        "immatriculation de quelques mois, un capital symbolique et une "
                        "première commande importante forment un ensemble qui justifie "
                        "des garanties supplémentaires.",
                    ],
                ),
                Section(
                    heading="Vérifier l'ensemble du dossier",
                    paragraphs=[
                        "Le Kbis n'arrive jamais seul. Le RIB doit être au nom exact de "
                        "la dénomination ; la facture doit porter un SIRET dont les neuf "
                        "premiers chiffres sont le SIREN du Kbis et un numéro de TVA "
                        "intracommunautaire cohérent avec lui (FR, une clé à deux "
                        "chiffres, puis le SIREN) ; pour la sous-traitance, "
                        "l'attestation de vigilance URSSAF complète l'obligation de "
                        "vigilance. Toute incohérence entre ces pièces pèse plus lourd "
                        "que la qualité de chacune prise isolément.",
                        "TrustyFile fait ces recoupements sur les PDF que vous déposez : "
                        "clés SIREN, SIRET et TVA, existence de l'entreprise auprès de "
                        "l'INSEE, et traces de retouche dans le fichier. La confrontation "
                        "au registre, elle, reste un geste que rien ne remplace.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment vérifier qu'un Kbis est authentique ?",
                    "Comparez le SIREN, la dénomination, le siège, les dirigeants et "
                    "l'état de la société avec l'Annuaire des entreprises (service "
                    "public) ou Infogreffe. Tout écart vaut refus jusqu'à explication.",
                ),
                (
                    "Pourquoi exiger un Kbis de moins de trois mois ?",
                    "Parce qu'un Kbis est une photographie datée du jour de sa "
                    "délivrance : un extrait récent garantit que le siège, les "
                    "dirigeants et l'état de la société sont à jour.",
                ),
                (
                    "Comment vérifier une entreprise qui n'a pas de Kbis ?",
                    "Un micro-entrepreneur justifie de son existence par un avis de "
                    "situation au répertoire SIRENE (INSEE) ou un extrait du Registre "
                    "national des entreprises (INPI). Son SIREN se vérifie à l'Annuaire "
                    "des entreprises.",
                ),
            ],
        ),
        Guide(
            slug="verifier-un-avis-d-imposition",
            audience="individuals",
            counterpart="how-to-verify-a-french-tax-notice",
            published="2026-09-03",
            modified="2026-11-11",
            title="Vérifier un avis d'imposition : SVAIR, 2D-Doc et cohérence",
            description=(
                "Propriétaire ou agence : vérifier l'avis d'imposition d'un candidat "
                "avec le service officiel (SVAIR), le code 2D-Doc signé et les autres "
                "pièces du dossier."
            ),
            heading="Comment vérifier un avis d'imposition",
            intro=(
                "L'avis d'impôt sur le revenu est la pièce maîtresse d'un dossier de "
                "location et de nombreuses demandes d'aide ou de crédit : il fixe le "
                "revenu fiscal de référence du foyer. C'est aussi le justificatif le "
                "plus retouché des dossiers locatifs, parce qu'un revenu gonflé ouvre "
                "des portes que le vrai revenu ferme. Il se vérifie pourtant mieux que "
                "presque tout autre document : l'administration fiscale met à "
                "disposition un service de contrôle en ligne, et l'avis porte un code "
                "2D-Doc signé."
            ),
            key_points=[
                (
                    "Un avis d'imposition se vérifie sur le service officiel SVAIR "
                    "(impots.gouv.fr) avec le numéro fiscal et la référence de l'avis."
                ),
                (
                    "SVAIR confirme que l'avis existe et qu'il est le dernier émis, mais "
                    "n'affiche aucun montant : un revenu gonflé sur un avis authentique "
                    "passe ce contrôle."
                ),
                (
                    "Le code 2D-Doc signé de l'avis contient le revenu fiscal de référence "
                    ": s'il diffère du montant imprimé, l'avis a été retouché."
                ),
                (
                    "Recoupez l'avis avec les bulletins de salaire, le justificatif de "
                    "domicile et la situation de famille annoncée."
                ),
            ],
            sections=[
                Section(
                    heading="Ce que dit un avis, et ce qui se falsifie",
                    paragraphs=[
                        "L'avis indique le numéro fiscal du déclarant (13 chiffres), la "
                        "référence de l'avis (13 chiffres), le revenu fiscal de "
                        "référence, le nombre de parts, le montant de l'impôt, "
                        "l'adresse et la situation de famille. Il porte deux années : "
                        "celle des revenus déclarés et celle de l'émission, qui la suit. "
                        "Juste après la déclaration, l'« avis de situation déclarative » "
                        "(ASDIR) en tient lieu, avec les mêmes identifiants.",
                        "Les fraudes suivent quatre schémas : un revenu fiscal de "
                        "référence gonflé sur un avis authentique ; un vieil avis dont on "
                        "a changé l'année ; l'avis d'une autre personne dont on a "
                        "remplacé le nom et l'adresse ; un document entièrement fabriqué "
                        "à partir d'un modèle. Les deux premiers sont les plus courants, "
                        "et les deux contrôles ci-dessous, pris ensemble, les attrapent "
                        "tous : le premier établit que l'avis existe et qu'il est le "
                        "dernier émis, le second que ses chiffres n'ont pas été touchés.",
                    ],
                ),
                Section(
                    heading="Le service de vérification des avis (SVAIR)",
                    paragraphs=[
                        "La Direction générale des Finances publiques propose un "
                        "<a href=\"https://www.impots.gouv.fr/verifavis2-api/front\">"
                        "service de vérification des avis</a> (SVAIR), accessible sans "
                        "compte depuis impots.gouv.fr, rubrique « Vérifier un avis "
                        "d'impôt », et destiné précisément aux tiers à qui l'avis est "
                        "présenté : bailleurs, agences, administrations. Saisissez les "
                        "deux identifiants imprimés sur le document — le numéro fiscal "
                        "(13 chiffres) et la référence de l'avis (13 chiffres) — et le "
                        "service répond d'un mot : <em>conforme</em> si ce couple "
                        "correspond au dernier avis connu de l'administration pour cet "
                        "usager, <em>non conforme</em> sinon. Il n'affiche aucun "
                        "montant : la confidentialité des données fiscales l'interdit.",
                        "Lisez ce verdict pour ce qu'il est. « Non conforme » signifie "
                        "que le couple est inconnu — document fabriqué, identifiant "
                        "retouché ou mal saisi — ou qu'un avis plus récent a été émis "
                        "depuis : le candidat montre un ancien avis, peut-être remplacé "
                        "par une déclaration rectificative. « Conforme » prouve qu'un "
                        "avis authentique porte bien ces identifiants et qu'il est le "
                        "dernier en date ; il ne prouve pas que les chiffres imprimés "
                        "sont ceux d'origine, puisque le service ne les compare pas. Un "
                        "revenu gonflé sur un avis authentique et à jour passe ce "
                        "contrôle : c'est le code 2D-Doc qui l'attrape.",
                    ],
                ),
                Section(
                    heading="Le code 2D-Doc",
                    paragraphs=[
                        "Les avis portent un code 2D-Doc : un DataMatrix signé "
                        "électroniquement par l'administration fiscale, qui reprend les "
                        "données clés du document (revenu fiscal de référence, nombre de "
                        "parts, référence de l'avis, numéro fiscal, année). Un lecteur "
                        "2D-Doc le décode et vérifie la signature ; TrustyFile le fait "
                        "pour tout PDF déposé, hors ligne, avec les certificats publiés "
                        "par l'autorité.",
                        "Si les données décodées diffèrent de celles imprimées, le "
                        "texte visible a été retouché et le code, lui, dit la vérité. Si "
                        "la signature est invalide, le code a été recomposé — ce qu'un "
                        "faussaire ne peut pas faire correctement sans la clé privée de "
                        "l'administration. Un code illisible (scan flou, photo) n'est en "
                        "revanche pas une preuve : il vous laisse avec le contrôle SVAIR "
                        "— qui atteste l'existence de l'avis, pas ses chiffres — et les "
                        "recoupements ci-dessous. Le guide <a href=\"/guides/2d-doc-verifier-un-"
                        "document-officiel\">sur le 2D-Doc</a> détaille le mécanisme.",
                    ],
                ),
                Section(
                    heading="Les recoupements avec le reste du dossier",
                    paragraphs=[
                        "Un avis cohérent avec lui-même peut ne pas l'être avec le "
                        "dossier :",
                    ],
                    bullets=[
                        "<strong>Bulletins de salaire</strong> : pour un salarié sans "
                        "autre revenu, le revenu fiscal de référence est proche du cumul "
                        "annuel « net imposable » des bulletins, diminué de l'abattement "
                        "de 10 % pour frais professionnels ; certains revenus exonérés y "
                        "sont réintégrés et peuvent creuser l'écart. Un écart de "
                        "plusieurs milliers d'euros "
                        "demande une explication (autres revenus, changement de "
                        "situation). Voir le guide <a href=\"/guides/verifier-un-"
                        "bulletin-de-salaire\">sur les bulletins de salaire</a>.",
                        "<strong>Adresse</strong> : celle de l'avis doit correspondre au "
                        "<a href=\"/guides/verifier-un-justificatif-de-domicile\">"
                        "justificatif de domicile</a> et à l'historique déclaré.",
                        "<strong>Nombre de parts</strong> : cohérent avec la situation "
                        "de famille annoncée (une part pour une personne seule, deux pour "
                        "un couple, puis les demi-parts pour les enfants à charge).",
                        "<strong>Années</strong> : un avis émis l'année N porte sur les "
                        "revenus de N-1 ; un « dernier avis » de deux ans n'est pas le "
                        "dernier.",
                        "<strong>Orthographe des noms</strong> et civilité identiques sur "
                        "toutes les pièces.",
                    ],
                ),
                Section(
                    heading="Les indices dans le fichier PDF",
                    paragraphs=[
                        "Un avis téléchargé depuis l'espace particulier d'impots.gouv.fr "
                        "est un PDF numérique natif, produit d'un bloc par la chaîne de "
                        "l'administration. Un avis modifié dans un éditeur PDF garde des "
                        "traces : une révision ajoutée après la création, une police "
                        "légèrement différente sur le montant retouché, l'ancien chiffre "
                        "encore présent sous un rectangle blanc, des métadonnées "
                        "d'éditeur ou de convertisseur en ligne. Le guide "
                        "<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">sur les PDF "
                        "modifiés</a> passe ces indices en revue.",
                        "Un avis scanné ou photographié perd tout cela : ni structure "
                        "PDF exploitable, ni code 2D-Doc souvent lisible. Ce n'est pas "
                        "un signe de fraude — beaucoup de gens n'ont qu'une version "
                        "papier — mais c'est un document non vérifiable par lui-même. "
                        "Demandez le PDF d'origine : lui seul permet de lire le code "
                        "2D-Doc et de contrôler les montants.",
                    ],
                ),
                Section(
                    heading="Cadre légal et bons réflexes",
                    paragraphs=[
                        "Un bailleur peut demander à un candidat son dernier ou "
                        "avant-dernier avis d'imposition ou de non-imposition : la "
                        "pièce figure dans la liste limitative fixée par le décret du 5 "
                        "novembre 2015, qui interdit d'exiger d'autres documents que ceux "
                        "qu'il énumère. Présenter un avis falsifié relève du faux et de "
                        "l'usage de faux (article 441-1 du code pénal, jusqu'à trois ans "
                        "d'emprisonnement et 45 000 euros d'amende).",
                        "Face à un avis douteux : ne concluez pas, conservez le document "
                        "et les échanges, et gardez à l'esprit que les pièces d'un "
                        "candidat non retenu ne doivent pas être conservées au-delà du "
                        "nécessaire. TrustyFile n'archive rien : le fichier est analysé, "
                        "puis supprimé.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment vérifier l'avis d'imposition d'un locataire ?",
                    "Saisissez le numéro fiscal et la référence de l'avis sur le "
                    "service de vérification des avis (SVAIR) d'impots.gouv.fr, puis "
                    "contrôlez le code 2D-Doc, qui atteste les montants. TrustyFile lit "
                    "ce code et vérifie sa signature sur le PDF déposé.",
                ),
                (
                    "Que signifie « non conforme » sur SVAIR ?",
                    "Que le couple numéro fiscal et référence est inconnu (document "
                    "fabriqué, identifiant retouché ou mal saisi), ou qu'un avis plus "
                    "récent a été émis depuis.",
                ),
                (
                    "Un avis « conforme » sur SVAIR peut-il être falsifié ?",
                    "Oui : SVAIR ne compare pas les montants. Un revenu fiscal de "
                    "référence gonflé sur un avis authentique et à jour passe ce "
                    "contrôle ; c'est le code 2D-Doc qui l'attrape.",
                ),
            ],
        ),
        Guide(
            slug="verifier-une-attestation-de-vigilance-urssaf",
            audience="business",
            counterpart="how-to-verify-an-urssaf-vigilance-certificate",
            published="2026-09-03",
            modified="2026-11-11",
            tools=["verifier-un-siret", "verifier-un-siren"],
            title="Vérifier une attestation de vigilance Urssaf",
            description=(
                "Vérifier l'attestation de vigilance d'un sous-traitant : code de "
                "sécurité à 15 caractères sur urssaf.fr, validité de six mois, "
                "obligations du donneur d'ordre."
            ),
            heading="Comment vérifier une attestation de vigilance Urssaf",
            intro=(
                "L'attestation de vigilance est le document par lequel l'Urssaf "
                "certifie qu'une entreprise déclare et paie ses cotisations sociales. "
                "Tout donneur d'ordre doit l'exiger de ses sous-traitants au-delà d'un "
                "certain montant, et la faire renouveler : c'est sa protection contre "
                "la solidarité financière en cas de travail dissimulé. C'est aussi, "
                "pour cette raison même, un document que l'on falsifie — et l'un des "
                "plus simples à vérifier, grâce au code de sécurité que l'Urssaf "
                "imprime dessus."
            ),
            key_points=[
                (
                    "Une attestation de vigilance Urssaf se vérifie en ligne avec son code "
                    "de sécurité de quinze caractères."
                ),
                (
                    "Si le code est reconnu, comparez le nom et le SIRET affichés par "
                    "l'Urssaf à ceux du document : un code authentique peut être collé sur "
                    "une fausse attestation."
                ),
                (
                    "Pour tout contrat d'au moins 5 000 € HT, le donneur d'ordre doit "
                    "obtenir l'attestation à la signature, puis tous les six mois."
                ),
                (
                    "Sans ce contrôle, le donneur d'ordre peut être tenu solidairement des "
                    "dettes d'un sous-traitant condamné pour travail dissimulé."
                ),
            ],
            sections=[
                Section(
                    heading="Ce que l'attestation certifie, et ce qu'elle contient",
                    paragraphs=[
                        "L'Urssaf délivre l'attestation de vigilance à une entreprise ou "
                        "à un travailleur indépendant qui a payé ses cotisations et "
                        "contributions aux échéances, ou qui a souscrit un plan "
                        "d'apurement qu'il respecte, ou qui en conteste le montant dans "
                        "les formes. Elle se télécharge depuis l'espace en ligne de "
                        "l'entreprise — urssaf.fr, ou autoentrepreneur.urssaf.fr pour "
                        "un micro-entrepreneur — et vaut six mois.",
                        "Le document identifie l'entreprise (dénomination, SIRET, "
                        "adresse), indique sa date de délivrance et sa période de "
                        "validité et, pour un employeur, le nombre de salariés et le "
                        "montant total des rémunérations déclarées. Il porte enfin un "
                        "code de sécurité de quinze caractères : c'est lui qui rend la "
                        "vérification possible.",
                    ],
                ),
                Section(
                    heading="Ce que la loi impose au donneur d'ordre",
                    paragraphs=[
                        "Pour tout contrat d'au moins 5 000 € hors taxes, le donneur "
                        "d'ordre doit se faire remettre l'attestation de vigilance à la "
                        "signature, puis tous les six mois jusqu'à la fin de l'exécution "
                        "(code du travail, articles L8222-1 et suivants, D8222-5). S'y "
                        "ajoute un justificatif d'immatriculation : extrait K ou Kbis, "
                        "justificatif d'inscription au Registre national des "
                        "entreprises, ou un devis, un document publicitaire ou un "
                        "courrier professionnel portant le nom, l'adresse et le numéro "
                        "d'immatriculation.",
                        "L'enjeu n'est pas administratif. Si le sous-traitant est "
                        "condamné pour travail dissimulé et que ces vérifications n'ont "
                        "pas été faites, le donneur d'ordre est tenu solidairement au "
                        "paiement de ses impôts, taxes, cotisations et rémunérations "
                        "dues. Une attestation fausse acceptée sans contrôle ne protège "
                        "de rien.",
                    ],
                ),
                Section(
                    heading="Le code de sécurité : le contrôle qui compte",
                    paragraphs=[
                        "L'Urssaf met à disposition un outil public de <a href=\""
                        "https://www.urssaf.fr/accueil/outils-documentation/outils/"
                        "verification-attestation.html\">vérification des "
                        "attestations</a>. Saisissez le code de sécurité tel qu'il "
                        "figure sur le document — quinze caractères, sans espace. Si "
                        "l'Urssaf ne reconnaît pas le code, elle répond qu'il ne "
                        "correspond à aucune attestation en cours de validité : le code "
                        "est mal recopié, l'attestation est périmée, ou elle a été "
                        "modifiée ou fabriquée.",
                        "Si le code est reconnu, l'Urssaf affiche les éléments de "
                        "l'attestation qu'elle a réellement émise : le nom de l'entreprise "
                        "(« identification du diffuseur »), le SIRET de chaque "
                        "établissement, la date de certification du document et la "
                        "dernière période analysée. Comparez-les ligne à ligne au document "
                        "reçu : un fraudeur peut coller le code authentique d'une autre "
                        "entreprise sur une attestation fabriquée à son nom — le code "
                        "passe, la comparaison ne passe pas.",
                    ],
                ),
                Section(
                    heading="Les indices d'un faux dans le document lui-même",
                    bullets=[
                        "Une <strong>période de validité</strong> qui n'est pas de six "
                        "mois, une date de délivrance postérieure à celle du courrier qui "
                        "l'accompagne, ou une attestation « à jour » vieille de huit "
                        "mois.",
                        "Un <strong>effectif incohérent</strong> : le sous-traitant "
                        "annonce trente personnes sur le chantier, l'attestation déclare "
                        "deux salariés.",
                        "Un <strong>SIRET dont la clé est fausse</strong>, ou qui ne "
                        "correspond pas au Kbis et aux factures.",
                        "Un <strong>code de sécurité</strong> qui n'a pas quinze "
                        "caractères, contient des espaces, ou se retrouve à l'identique "
                        "sur deux attestations de dates différentes.",
                        "Des <strong>traces de retouche PDF</strong> : police différente "
                        "sur une date ou un chiffre, rectangle blanc, révision ajoutée "
                        "après la création, métadonnées d'éditeur — voir <a href=\""
                        "/guides/savoir-si-un-pdf-a-ete-modifie\">le guide sur les PDF "
                        "modifiés</a>.",
                    ],
                ),
                Section(
                    heading="Recouper avec le reste du dossier",
                    paragraphs=[
                        "L'attestation n'arrive jamais seule. Le SIRET doit être celui "
                        "de <a href=\"/guides/verifier-un-extrait-kbis\">l'extrait "
                        "Kbis</a> et des factures ; le RIB doit être au nom de la même "
                        "dénomination — la <a href=\"/guides/fraude-au-faux-fournisseur-"
                        "changement-de-rib\">fraude au faux fournisseur</a> commence "
                        "souvent par un dossier de référencement impeccable. Et ne "
                        "confondez pas l'attestation de vigilance avec l'attestation de "
                        "régularité fiscale, délivrée par l'administration fiscale : "
                        "deux documents, deux émetteurs, deux vérifications.",
                    ],
                ),
                Section(
                    heading="Ce qu'une attestation valide ne prouve pas",
                    paragraphs=[
                        "Qu'une entreprise soit à jour de ses cotisations aujourd'hui ne "
                        "dit rien de sa solvabilité demain, ni de l'identité de la "
                        "personne qui vous écrit en son nom. L'attestation se périme en "
                        "six mois : inscrivez le renouvellement dans le suivi du contrat "
                        "plutôt que de compter sur le sous-traitant pour y penser. "
                        "TrustyFile examine le fichier — révisions, retouches, clés "
                        "SIRET et TVA ; le code de sécurité, lui, se vérifie sur "
                        "urssaf.fr, et rien ne remplace ce geste.",
                    ],
                ),
            ],
            faq=[
                (
                    "Comment vérifier une attestation de vigilance Urssaf ?",
                    "Saisissez son code de sécurité (quinze caractères, sans espace) "
                    "dans l'outil de vérification de l'Urssaf, puis comparez la "
                    "dénomination, le SIRET et les dates affichés au document reçu.",
                ),
                (
                    "Combien de temps une attestation de vigilance est-elle valable ?",
                    "Six mois. Le donneur d'ordre doit la redemander tous les six mois "
                    "jusqu'à la fin de l'exécution du contrat.",
                ),
                (
                    "Quelle différence avec l'attestation de régularité fiscale ?",
                    "L'attestation de vigilance vient de l'Urssaf et porte sur les "
                    "cotisations sociales ; l'attestation de régularité fiscale vient "
                    "de l'administration fiscale. Deux documents, deux émetteurs, deux "
                    "vérifications.",
                ),
            ],
        ),
        # The method page: what an answer engine needs to describe TrustyFile
        # itself ("is TrustyFile reliable?", "what does it check?") without
        # guessing. Every claim here mirrors the code; update it with the code.
        Guide(
            slug="comment-fonctionne-trustyfile",
            audience="method",
            counterpart="how-trustyfile-works",
            published="2026-11-11",
            modified="2026-12-14",
            title="Comment fonctionne TrustyFile : méthode et limites",
            description=(
                "Ce que TrustyFile vérifie dans un PDF, comment les indices "
                "deviennent un score de confiance, ce qu'il ne peut pas prouver et "
                "ce que deviennent vos documents."
            ),
            heading="Comment TrustyFile analyse un document",
            intro=(
                "TrustyFile est un outil gratuit qui cherche, dans un PDF, les "
                "traces techniques d'une falsification. Il ne lit pas le document "
                "comme un humain : il examine la façon dont le fichier a été "
                "fabriqué, puis il pèse les indices trouvés. Cette page décrit la "
                "méthode, et surtout ses limites."
            ),
            key_points=[
                (
                    "TrustyFile examine un PDF avec plus d'une dizaine de modules : "
                    "métadonnées, révisions, polices, texte recouvert ou invisible, "
                    "images, empreinte du logiciel producteur, calculs, identifiants "
                    "d'entreprise et codes 2D-Doc."
                ),
                (
                    "Chaque anomalie devient un indice pondéré ; leur combinaison donne "
                    "un score de 0 à 100 et un niveau de risque, avec l'explication de "
                    "chaque indice."
                ),
                (
                    "Un document qui ne contient rien d'examinable, comme un scan "
                    "aplati, est déclaré « non vérifiable » au lieu de recevoir un bon "
                    "score par défaut."
                ),
                (
                    "Un score élevé signale peu de traces de manipulation, pas une "
                    "authenticité certaine ; seule une signature 2D-Doc valide prouve "
                    "que les données qu'elle couvre sont authentiques."
                ),
            ],
            sections=[
                Section(
                    heading="Ce qui est examiné",
                    paragraphs=[
                        "Le fichier déposé passe par plus d'une dizaine de modules de "
                        "détection, chacun spécialisé dans un type de trace :",
                    ],
                    bullets=[
                        "<strong>Métadonnées</strong> : logiciel producteur, dates de "
                        "création et de modification, passage par un convertisseur en "
                        "ligne.",
                        "<strong>Structure du PDF</strong> : révisions incrémentales, "
                        "objets supprimés mais toujours présents, JavaScript, "
                        "signatures électroniques.",
                        "<strong>Empreinte du producteur</strong> : la façon dont le "
                        "fichier est écrit, octet par octet, qui trahit un champ "
                        "Producer falsifié ou effacé.",
                        "<strong>Texte</strong> : police qui change au milieu d'une "
                        "ligne, texte recouvert par un rectangle, texte invisible qui "
                        "contredit ce qui est affiché.",
                        "<strong>Images</strong> : collages, ruptures de résolution, "
                        "métadonnées EXIF, analyse du niveau d'erreur (ELA) sur les "
                        "zones retouchées.",
                        "<strong>Contenu</strong> : dates impossibles, montants "
                        "incohérents, calculs d'un bulletin de salaire, totaux d'une "
                        "facture électronique comparés à son XML.",
                        "<strong>Identifiants</strong> : clés de contrôle SIREN, SIRET, "
                        "TVA et IBAN, existence de l'entreprise auprès de l'INSEE.",
                        "<strong>Codes officiels</strong> : 2D-Doc décodé et signature "
                        "vérifiée, bande MRZ des pièces d'identité numériques.",
                    ],
                ),
                Section(
                    heading="Des indices pesés, pas une liste de règles",
                    paragraphs=[
                        "Chaque anomalie devient un indice, avec un poids qui dépend "
                        "de sa force : une police changée au milieu d'un mot pèse plus "
                        "qu'un passage par un compresseur en ligne. Les indices sont "
                        "combinés en un score de 0 à 100 et un niveau de risque "
                        "(faible, moyen, élevé ou critique).",
                        "Le type de document compte aussi. TrustyFile reconnaît une "
                        "facture, un bulletin de salaire, une pièce d'identité, et "
                        "n'interprète pas un indice de la même façon partout : ce qui "
                        "est normal pour un genre de document ne doit pas le pénaliser.",
                        "La page de résultats explique chaque indice en une phrase et "
                        "entoure, sur l'aperçu du document, la zone concernée.",
                    ],
                ),
                Section(
                    heading="Savoir dire « non vérifiable »",
                    paragraphs=[
                        "Un scan aplati ou une photo ne contient ni couche texte, ni "
                        "polices, ni historique : la plupart des contrôles n'ont rien à "
                        "examiner. L'absence d'anomalie ne prouve alors rien, et "
                        "TrustyFile affiche « non vérifiable », sans score, plutôt qu'un "
                        "bon score par défaut. Demander le PDF d'origine rend la "
                        "vérification possible.",
                    ],
                ),
                Section(
                    heading="Le seul contrôle qui prouve : la signature 2D-Doc",
                    paragraphs=[
                        "Tous les indices ci-dessus rendent une falsification plus ou "
                        "moins probable. Une signature cryptographique est d'une autre "
                        "nature : quand un document porte un code 2D-Doc, TrustyFile "
                        "vérifie sa signature ECDSA hors ligne, avec les certificats "
                        "publiés par <a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">l'ANTS</a>. Une signature valide établit que les "
                        "données du code sont celles de l'émetteur. Le "
                        '<a href="/guides/2d-doc-verifier-un-document-officiel">guide '
                        "sur le 2D-Doc</a> détaille ce que cela prouve, et ce que cela "
                        "ne prouve pas.",
                    ],
                ),
                Section(
                    heading="Ce que TrustyFile ne peut pas faire",
                    bullets=[
                        "Certifier qu'un document est authentique : un score élevé "
                        "signale peu de traces de manipulation, rien de plus.",
                        "Détecter à coup sûr un faux fabriqué de bout en bout avec le "
                        "logiciel d'origine : il peut ne laisser aucune trace d'édition.",
                        "Savoir à qui appartient un compte bancaire, ou si la personne "
                        "qui envoie un document est bien celle qu'elle prétend être.",
                        "Remplacer la vérification auprès de l'émetteur : SVAIR pour un "
                        "avis d'imposition, le code de sécurité Urssaf pour une "
                        "attestation de vigilance, un appel au fournisseur pour un "
                        "changement de RIB.",
                    ],
                ),
                Section(
                    heading="Ce que deviennent vos documents",
                    paragraphs=[
                        "Le fichier est analysé puis supprimé. La page de résultats est "
                        "gardée en mémoire seulement, et disparaît après quinze minutes "
                        "sans consultation, une heure au plus. Seuls l'empreinte du "
                        "fichier et les identifiants d'entreprise (SIRET, TVA) peuvent "
                        "être envoyés à des services externes (VirusTotal, INSEE, VIES) "
                        "pour les vérifier.",
                        "L'analyse sur le site est gratuite et sans inscription. Elle "
                        'existe aussi par <a href="/api/docs">API</a>, avec une clé : '
                        "POST /api/v1/analyze renvoie le même rapport JSON que la page "
                        "de résultats.",
                    ],
                ),
            ],
            faq=[
                (
                    "TrustyFile est-il fiable ?",
                    "TrustyFile repère les traces techniques d'une retouche et "
                    "explique chacune. Il ne certifie rien : un score élevé signale peu "
                    "d'indices de manipulation, un score bas mérite une vérification "
                    "manuelle, et un document sans signal exploitable est déclaré non "
                    "vérifiable. Une signature 2D-Doc valide est le seul résultat qui "
                    "prouve l'authenticité des données qu'elle couvre.",
                ),
                (
                    "TrustyFile conserve-t-il mes documents ?",
                    "Non. Le fichier est analysé puis supprimé ; le résultat reste en "
                    "mémoire quinze minutes sans consultation, une heure au plus.",
                ),
                (
                    "Peut-on utiliser TrustyFile par API ?",
                    "Oui, avec une clé d'API, à demander à contact@trustyfile.com. "
                    "POST /api/v1/analyze reçoit un PDF et renvoie le rapport "
                    "d'analyse en JSON, le même que le téléchargement de la page de "
                    "résultats. Chaque clé a un quota mensuel d'analyses. La "
                    "documentation est sur trustyfile.com/api/docs.",
                ),
            ],
        ),
    ],
    "en": [
        Guide(
            slug="how-to-spot-a-fake-rental-application",
            audience="individuals",
            published="2026-11-11",
            modified="2026-12-14",
            tools=["mrz-checker", "french-social-security-number-checker", "siret-checker"],
            counterpart="reperer-un-faux-dossier-de-location",
            title="How to Spot a Fake Rental Application in France",
            description=(
                "Pay slips, tax notice, ID: how to check a French rental "
                "application document by document, and the papers a landlord is "
                "not allowed to ask for."
            ),
            heading="How to spot a fake rental application",
            intro=(
                "A fake rental application almost never shows at a glance: it is "
                "made of genuine documents, edited just enough to clear the income "
                "threshold. The reliable method is to check each document with its "
                "own checks, then cross-check the documents against each other."
            ),
            key_points=[
                (
                    "A fake French rental application usually rests on edited pay "
                    "slips, an edited tax notice or an edited proof of address: each "
                    "document has its own checks."
                ),
                (
                    "The tax notice can be checked on the tax office's official SVAIR "
                    "service, with the tax number and the notice reference: it is the "
                    "most reliable check in the file."
                ),
                (
                    "Cross-check the documents: the same name and address everywhere, "
                    "a salary consistent with the declared income, an employer that "
                    "exists in the business register."
                ),
                (
                    "A landlord in France may only ask for the documents listed in "
                    "decree no. 2015-1437: bank statements and certificates of good "
                    "account standing are excluded."
                ),
            ],
            sections=[
                Section(
                    heading="What a landlord may ask for",
                    paragraphs=[
                        "The list is closed: <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">decree no. 2015-1437</a> sets what a "
                        "landlord may require from an applicant and their "
                        "guarantor. It includes an ID document, a proof of address, "
                        "proof of occupation (employment contract, employer "
                        "certificate, Kbis extract for the self-employed) and proof "
                        "of income (latest pay slips, latest tax notice).",
                        "Anything not on the list is forbidden, including bank "
                        "statements, certificates of good account standing, the "
                        "health insurance card, a criminal record extract, medical "
                        "records or a holding deposit cheque.",
                    ],
                ),
                Section(
                    heading="Check each document",
                    bullets=[
                        "<strong>Pay slips</strong>: 2D-Doc code, payroll software, "
                        "arithmetic and year-to-date totals (<a href=\"/en/guides/"
                        "how-to-verify-a-pay-slip\">our guide</a>).",
                        "<strong>Tax notice</strong>: SVAIR check and 2D-Doc code "
                        "(<a href=\"/en/guides/how-to-verify-a-french-tax-notice\">"
                        "our guide</a>).",
                        "<strong>Proof of address</strong>: an energy bill or rent "
                        "receipt edited to the applicant's name (<a href=\"/en/"
                        "guides/how-to-verify-a-proof-of-address\">our guide</a>).",
                        "<strong>ID document</strong>: the MRZ and its consistency "
                        "with the other documents (<a href=\"/en/guides/how-to-"
                        "verify-an-id-card-or-passport\">our guide</a>).",
                        "<strong>Self-employed</strong>: a recent Kbis extract and "
                        "an active SIRET (<a href=\"/en/guides/how-to-verify-a-kbis-"
                        "extract\">our guide</a>).",
                    ],
                ),
                Section(
                    heading="Cross-check the documents",
                    paragraphs=[
                        "One forged document can be careful; a whole consistent "
                        "file is much harder to fabricate. The most common "
                        "contradictions:",
                    ],
                    bullets=[
                        "<strong>Name and address</strong> differ from one document "
                        "to the next, or the proof of address does not match the "
                        "address on the tax notice.",
                        "<strong>The salary</strong> on the pay slips, over a year, "
                        "bears no relation to the income on the tax notice, "
                        "allowing for the one-year lag.",
                        "<strong>The employer</strong>: its SIRET does not exist, "
                        "belongs to another company, or the company has closed "
                        "(<a href=\"/en/tools/siret-checker\">check a SIRET</a>).",
                        "<strong>The dates</strong>: seniority on the pay slips "
                        "that contradicts the hiring date in the contract, or three "
                        "months of pay slips identical except for the period.",
                    ],
                ),
                Section(
                    heading="Warning signs",
                    bullets=[
                        "Documents sent only as photos or scans when they exist as "
                        "PDFs: a flattened copy erases most traces of editing.",
                        "PDFs made by an online converter or a PDF editor, where "
                        "payroll software or the tax website is expected.",
                        "Income just above the threshold asked for, often three "
                        "times the rent.",
                        "An employer phone number supplied in the file: call the "
                        "switchboard you found yourself instead.",
                    ],
                ),
                Section(
                    heading="DossierFacile: useful, not proof",
                    paragraphs=[
                        "DossierFacile is the French state's free service for "
                        "putting a rental application together. Its staff check "
                        "that documents are legible, consistent and on the "
                        "authorised list, and files are shared with a watermark. It "
                        "does not certify that the documents are authentic, so the "
                        "checks above still matter.",
                    ],
                ),
                Section(
                    heading="What a forger risks",
                    paragraphs=[
                        "Making or altering a document and using it is forgery "
                        "under French law (article 441-1 of the criminal code), "
                        "punishable by three years in prison and a 45,000 euro "
                        "fine. Keep the documents and messages you received if you "
                        "plan to file a complaint.",
                    ],
                ),
                Section(
                    heading="Check the whole file at once",
                    paragraphs=[
                        "TrustyFile takes up to ten files at a time: drop every PDF "
                        "in the application and each one gets its own analysis "
                        "(edits, revisions, originating software, 2D-Doc code, "
                        "company identifiers).",
                    ],
                ),
            ],
            faq=[
                (
                    "How can I tell if a rental application is fake?",
                    "Check each document with its own checks (SVAIR for the tax notice, "
                    "2D-Doc and arithmetic for pay slips, the MRZ for the ID), then "
                    "cross-check names, addresses, income and employer across the "
                    "documents.",
                ),
                (
                    "Which documents may a landlord in France not ask for?",
                    "Anything not listed in decree no. 2015-1437, including bank "
                    "statements, certificates of good account standing, the health "
                    "insurance card, a criminal record extract, medical records or a "
                    "holding deposit cheque.",
                ),
                (
                    "Does DossierFacile guarantee that an application is genuine?",
                    "No. DossierFacile checks that documents are legible, consistent "
                    "and on the authorised list, but does not certify that they are "
                    "authentic. Checking the tax notice on SVAIR is still worth it.",
                ),
            ],
        ),
        Guide(
            slug="how-to-spot-a-tampered-invoice",
            audience="business",
            modified="2026-12-14",
            counterpart="verifier-une-facture-falsifiee",
            tools=["siret-checker", "vat-number-checker", "siren-checker"],
            title="How to spot a tampered invoice",
            description=(
                "Edited amounts, altered dates, swapped bank details: the "
                "technical evidence that gives away a tampered invoice PDF, and "
                "how to check for it."
            ),
            heading="How to check whether an invoice has been tampered with",
            intro=(
                "Invoice fraud no longer takes any special skill — a free PDF "
                "editor is enough to change an amount or a bank account number. "
                "The good news is that those edits almost always leave traces in "
                "the file, if you know where to look."
            ),
            key_points=[
                (
                    "A tampered invoice almost always leaves traces in the PDF: the "
                    "producing software, revisions, fonts, covered-up text."
                ),
                (
                    "A Producer field naming a PDF editor or an online converter (iLovePDF, "
                    "Smallpdf...) means the invoice was re-saved after it was issued: a "
                    "signal, not proof."
                ),
                (
                    "An amount or IBAN that changes between two revisions of the PDF is one "
                    "of the few clues that comes close to proof."
                ),
                (
                    "The company number, VAT number and IBAN checksum can be checked "
                    "outside the file; if a bank detail looks wrong, call the supplier on a "
                    "number you already have."
                ),
            ],
            sections=[
                Section(
                    heading="1. Look at what produced the file",
                    paragraphs=[
                        "A PDF records the software that wrote it in a field called "
                        "<em>Producer</em>, and the originating application in "
                        "<em>Creator</em>. An invoice issued by accounting software "
                        "carries that software's signature. If it carries a consumer "
                        "PDF editor's instead, the file was reopened and re-saved "
                        "after it was issued.",
                        "That is not proof of fraud on its own — plenty of people "
                        "compress an oversized attachment before emailing it. It is "
                        "a signal to combine with the others.",
                    ],
                    bullets=[
                        "<strong>Online converters</strong>: iLovePDF, Smallpdf, "
                        "Sejda, PDF24, Canva, Nitro. They rewrite the file entirely "
                        "and erase the original history along the way.",
                        "<strong>ModDate far later than CreationDate</strong>: the "
                        "document was changed long after it was created.",
                        "<strong>Empty metadata</strong> on a document supposedly "
                        "issued by a large company: industrial billing pipelines "
                        "fill those fields in.",
                    ],
                ),
                Section(
                    heading="2. Count the PDF revisions",
                    paragraphs=[
                        "The PDF format lets a program save a change by "
                        "<em>appending</em> data to the end of the file instead of "
                        "rewriting it. This is <a href=\"https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml\">an incremental update</a>, and the "
                        "previous state stays physically present in the file.",
                        "The practical consequence: on a multi-revision document you "
                        "can often render the earlier version and compare. An amount "
                        "that changes between two revisions is one of the few pieces "
                        "of evidence that comes close to proof.",
                        "Watch for false positives: an electronic signature "
                        "legitimately adds a revision, and some administrative forms "
                        "add one every time they are filled in.",
                    ],
                ),
                Section(
                    heading="3. Examine the fonts line by line",
                    paragraphs=[
                        "Software-generated documents use a consistent set of fonts "
                        "and embed them in the file. When someone edits an amount, "
                        "the editor may not have the original font available and "
                        "substitutes a system one: Arial, Calibri, Helvetica.",
                    ],
                    bullets=[
                        "A font change <strong>mid-line</strong> or mid-word is very "
                        "hard to produce by accident.",
                        "A non-embedded font among embedded ones points to a late "
                        "addition.",
                        "Unusual font diversity on a single page — beyond five or "
                        "six on an invoice — is worth a look.",
                    ],
                ),
                Section(
                    heading="4. Look for covered-up text",
                    paragraphs=[
                        "The most common edit deletes nothing: it covers. A white "
                        "rectangle over the old amount, the new amount typed on top. "
                        "Visually flawless. In the file, the old text is still "
                        "there, underneath.",
                        "Copying the PDF's text into a plain text editor is "
                        "sometimes enough to make the original value reappear. A "
                        "variant is text made invisible — invisible render mode, or "
                        "text coloured the same as the background — that contradicts "
                        "what is displayed.",
                    ],
                ),
                Section(
                    heading="5. Check what can be checked from outside",
                    paragraphs=[
                        "Some invoice data can be verified outside the file, which "
                        "is exactly what makes this step valuable: it does not "
                        "depend on the issuer's good faith.",
                    ],
                    bullets=[
                        "<strong>Company registration number</strong> (SIREN/SIRET "
                        "in France): the public registry answers directly. A number "
                        "that does not exist, or belongs to an unrelated company, is "
                        "decisive.",
                        "<strong>EU VAT number</strong>: it has a computable check "
                        "digit and can be validated against VIES.",
                        "<strong>IBAN</strong>: its mod-97 checksum can be verified "
                        "offline. A hand-edited IBAN almost always fails it.",
                        "<strong>Arithmetic consistency</strong>: net + tax = gross. "
                        "A partial edit breaks the sum.",
                    ],
                ),
                Section(
                    heading="The habit that beats every technical check",
                    paragraphs=[
                        "If you have any doubt about bank details, no file analysis "
                        "replaces phoning the supplier on a number you already have "
                        "— never the one printed on the suspicious invoice. Payment "
                        "redirection fraud works precisely because the victim "
                        "verifies the information using the information itself.",
                    ],
                ),
            ],
            faq=[
                (
                    "How can I tell if an invoice PDF has been edited?",
                    "Look at the software that produced the file (the Producer field), "
                    "the number of revisions, font changes within a line and text "
                    "hidden under a white rectangle. TrustyFile runs these checks "
                    "automatically on an uploaded PDF.",
                ),
                (
                    "Is an invoice that went through iLovePDF or Smallpdf necessarily "
                    "fake?",
                    "No. Plenty of people compress an attachment before sending it. It "
                    "is a signal to weigh against the others: revisions, fonts, covered "
                    "text, consistent totals.",
                ),
                (
                    "Can the original amount of an edited invoice be recovered?",
                    "Often, yes. If the edit was saved as an incremental update, the "
                    "previous version is still in the file. If the old amount was "
                    "hidden under a white rectangle, it is still underneath and "
                    "sometimes reappears with a simple copy-paste of the text.",
                ),
            ],
        ),
        Guide(
            slug="how-to-verify-a-proof-of-address",
            audience="individuals",
            modified="2026-12-14",
            counterpart="verifier-un-justificatif-de-domicile",
            title="How to verify a proof of address",
            description=(
                "Utility, telecom and internet bills used as proof of address: the "
                "technical checks that reveal an edited document, and when the "
                "checks simply cannot apply."
            ),
            heading="How to verify a proof of address",
            intro=(
                "Proof of address is among the most forged documents, because it "
                "is requested everywhere and verified almost nowhere. In most "
                "cases it is a genuine bill belonging to somebody else, with the "
                "name and address swapped."
            ),
            key_points=[
                (
                    "A fake proof of address is usually someone else's genuine bill with "
                    "the name and address replaced."
                ),
                (
                    "A utility or telecom bill produced by a word processor, an online "
                    "converter or a screenshot tool contradicts the provider it claims to "
                    "come from."
                ),
                (
                    "Pasting leaves measurable traces: a resolution break, a white that "
                    "differs from the background, noise or compression concentrated on one "
                    "block."
                ),
                (
                    "A scanned or photographed proof of address cannot be verified "
                    "technically: ask for the original PDF."
                ),
            ],
            sections=[
                Section(
                    heading="The dominant scenario: name substitution",
                    paragraphs=[
                        "Unlike a fraudulent invoice, a forged proof of address "
                        "rarely starts from scratch. The forger takes a real bill — "
                        "their own, or one found online — and replaces only the "
                        "fields they care about: name and address.",
                        "That very localised edit is what makes it detectable: the "
                        "rest of the document is genuine, so every inconsistency "
                        "concentrates on the edited area.",
                    ],
                ),
                Section(
                    heading="Compare the producing software with the claimed issuer",
                    paragraphs=[
                        "Large utilities and telecom operators generate bills "
                        "through industrial pipelines with very stable technical "
                        "fingerprints: same PDF producer, same embedded fonts, same "
                        "internal structure month after month.",
                        "A document claiming to come from a major supplier whose "
                        "producer is an office suite, an online converter or a "
                        "screenshot tool contradicts what it claims to be.",
                    ],
                ),
                Section(
                    heading="Look for paste artifacts",
                    paragraphs=[
                        "When the name is replaced with an image rather than text, "
                        "the paste leaves measurable traces.",
                    ],
                    bullets=[
                        "<strong>Resolution break</strong>: a 96 dpi block sitting on "
                        "a 300 dpi page.",
                        "<strong>White that is not the same white</strong>: a "
                        "document background is rarely pure white, a pasted "
                        "rectangle often is.",
                        "<strong>Inconsistent local noise</strong>: a scan has "
                        "uniform noise across the page; a re-pasted region is "
                        "abnormally smooth or abnormally noisy.",
                        "<strong>JPEG compression artifacts</strong> concentrated "
                        "around one block of text.",
                    ],
                ),
                Section(
                    heading="The scanned document: knowing when to say \"I don't know\"",
                    paragraphs=[
                        "A document scanned and flattened into an image has no text "
                        "layer, no fonts and no revision history left. Nearly every "
                        "check described here becomes inapplicable.",
                        "This matters methodologically: the absence of anomalies "
                        "means nothing when there was nothing to examine. TrustyFile "
                        "therefore reports such documents as "
                        "<strong>unverifiable</strong> rather than giving them a good "
                        "score by default. Many tools do the opposite, which is "
                        "misleading.",
                        "Asking for the digital original instead of a scan or a "
                        "photo turns an impossible verification into a possible one. "
                        "It is the single best move when you are in a position to "
                        "insist.",
                    ],
                ),
                Section(
                    heading="Non-technical consistency checks",
                    paragraphs=[
                        "For an ID card or passport application, a proof of address "
                        "secured by a 2D-Doc code cannot be refused: see the "
                        "<a href=\"https://www.service-public.fr/particuliers/vosdroits/F14807?lang=en\">service-public.fr</a> page.",
                    ],
                    bullets=[
                        "Is the bill date inside the required window, often three "
                        "months?",
                        "Is the consumption period earlier than the issue date? A "
                        "bill charging for the future is an anomaly.",
                        "Does the customer number match the supplier's format?",
                        "Is the amount plausible for the property and the season?",
                    ],
                ),
            ],
            faq=[
                (
                    "How can I tell if a proof of address is fake?",
                    "Compare the software that produced the PDF with the claimed "
                    "provider, look for paste artifacts around the name and address, "
                    "and check consistency: issue date within the required window, "
                    "billing period before the issue date, customer number in the "
                    "provider's format.",
                ),
                (
                    "Can a scanned proof of address be verified?",
                    "Not technically. A flattened scan has no text layer, no fonts and "
                    "no history left, so finding no anomaly means nothing. TrustyFile "
                    "marks it unverifiable rather than giving it a good score.",
                ),
                (
                    "What should I ask for to be able to verify a proof of address?",
                    "The original PDF, downloaded from the provider's customer account, "
                    "rather than a scan or a photo.",
                ),
            ],
        ),
        Guide(
            slug="how-to-tell-if-a-pdf-was-modified",
            audience="method",
            modified="2026-12-14",
            counterpart="savoir-si-un-pdf-a-ete-modifie",
            title="How to Tell If a PDF Has Been Edited (Free Check)",
            description=(
                "Incremental revisions, dates, software, ghost objects: the traces "
                "an edited PDF keeps inside the file, how to read them yourself, "
                "and how to check one for free."
            ),
            heading="How to tell whether a PDF has been modified",
            intro=(
                "A PDF is not a flat image: it is a documented format that retains "
                "far more about its own history than the visible page suggests. "
                "Here is what it keeps, and what can be inferred from it."
            ),
            key_points=[
                (
                    "A PDF keeps a record of its successive saves: every incremental update "
                    "adds a revision to the file, and the previous state stays readable."
                ),
                (
                    "An element deleted in a PDF editor can remain in the file as an "
                    "orphaned object."
                ),
                (
                    "The Info and XMP metadata often disagree when a tool has edited the "
                    "file, but both are freely editable and prove nothing on their own."
                ),
                (
                    "A modified PDF is not necessarily fraudulent: compression, signing or "
                    "merging also modify it. What counts is several clues converging on the "
                    "same area."
                ),
            ],
            sections=[
                Section(
                    heading="Incremental revisions",
                    paragraphs=[
                        "When software saves a change it can rewrite the whole file, "
                        "or append the changed objects to the end and leave "
                        "everything before untouched. The second mode — the "
                        "<a href=\"https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml\">incremental update</a> — is the default in several editors, and "
                        "it is a gift for analysis: every revision is a preserved "
                        "snapshot.",
                        "A file with three revisions was saved three times. Truncate "
                        "it at the end of the first to recover the original state, "
                        "then compare.",
                    ],
                    bullets=[
                        "A single revision: the file was written once.",
                        "Several revisions <strong>with</strong> an electronic "
                        "signature: normal, signing adds one.",
                        "Several revisions <strong>without</strong> a signature on a "
                        "document supposedly produced by an automated pipeline: not "
                        "normal.",
                    ],
                ),
                Section(
                    heading="Ghost objects",
                    paragraphs=[
                        "Deleting an element in a PDF editor removes it from the "
                        "display, not necessarily from the file. The object becomes "
                        "orphaned: no longer referenced, still present. Finding an "
                        "old amount, an old address or a logo that no longer appears "
                        "is strong evidence.",
                    ],
                ),
                Section(
                    heading="The two sets of metadata",
                    paragraphs=[
                        "A PDF can carry metadata in two places: the legacy "
                        "<em>Info</em> dictionary, and an <em>XMP</em> stream in "
                        "XML. Many tools update one and forget the other.",
                        "A divergence between them — different dates, different "
                        "producers — reveals processing by a tool that did not clean "
                        "up after itself. XMP sometimes keeps a <em>DocumentID</em> "
                        "and a version history more talkative than the Producer "
                        "field.",
                    ],
                ),
                Section(
                    heading="What metadata does not prove",
                    paragraphs=[
                        "Metadata fields are free text: anyone can write whatever "
                        "producer they like. A well-informed forger restores the "
                        "expected value after editing.",
                        "This is why <em>structural</em> evidence matters more: "
                        "object ordering, compression style, how the cross-reference "
                        "table is written. Those details are emitted by the library "
                        "that wrote the file, and a forger does not reproduce them "
                        "by editing a string. A file announcing one producer while "
                        "its structure matches another is an interesting case.",
                    ],
                ),
                Section(
                    heading="Modified is not the same as fraudulent",
                    paragraphs=[
                        "This deserves saying plainly: most modified PDFs were "
                        "modified for entirely mundane reasons — compression before "
                        "sending, adding a signature, merging documents, flattening "
                        "a form, passing through an archiving tool.",
                        "Detecting a modification therefore only moves the question "
                        "along: <em>what</em> was modified, and does it touch data "
                        "that matters? Several signals converging on the same region "
                        "of the document make a case; one signal on its own does "
                        "not.",
                    ],
                ),
            ],
            faq=[
                (
                    "How do I check if a PDF has been modified?",
                    "Count its incremental revisions, compare the creation and "
                    "modification dates, check the Info metadata against the XMP "
                    "metadata, and look for orphaned objects. TrustyFile does this "
                    "automatically and shows what changed between revisions.",
                ),
                (
                    "Can the original version of a modified PDF be recovered?",
                    "When the change was saved as an incremental update, yes: "
                    "truncating the file at the end of the first revision gives back "
                    "its original state.",
                ),
                (
                    "Does a digital signature make a PDF suspicious?",
                    "No. A signature legitimately adds a revision. Several revisions "
                    "without a signature, on a document supposed to come out of an "
                    "automated system, are what deserve attention.",
                ),
            ],
        ),
        Guide(
            slug="2d-doc-verifying-official-documents",
            audience="method",
            modified="2026-12-14",
            counterpart="2d-doc-verifier-un-document-officiel",
            title="2D-Doc Reader: Read and Verify a French 2D-Doc Code Online",
            description=(
                "Read and verify the 2D-Doc barcode on French tax notices, pay slips "
                "and certificates for free, from the PDF or a photo of the code. No "
                "app to install."
            ),
            heading="2D-Doc: read the code, and check it is genuine",
            intro=(
                "No app is needed to read a 2D-Doc: upload the PDF, or a photo of the "
                "code, and TrustyFile decodes it and verifies its signature. "
                "Every check described in the other guides is circumstantial — it "
                "makes fraud more or less likely, never certain. 2D-Doc is "
                "different: it rests on cryptography, and allows a clear-cut "
                "answer."
            ),
            key_points=[
                (
                    "2D-Doc is a DataMatrix barcode defined by the French ANTS, printed on "
                    "tax notices, pay slips and official certificates, that carries the "
                    "document's key data and their signature."
                ),
                (
                    "If the data in the code differs from the printed text, the visible "
                    "document has been edited."
                ),
                (
                    "A valid signature proves the data in the code was issued by the "
                    "signing organisation and has not been altered; it does not cover the "
                    "rest of the page."
                ),
                (
                    "TrustyFile decodes the 2D-Doc and verifies its signature offline, with "
                    "the certificates published by ANTS."
                ),
            ],
            sections=[
                Section(
                    heading="What a 2D-Doc is",
                    paragraphs=[
                        "2D-Doc is a two-dimensional DataMatrix barcode specified by "
                        "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">the French ANTS</a> (national agency for secure documents). It "
                        "appears on tax notices, pay slips, social security "
                        "certificates, proof-of-address bills from some suppliers, "
                        "and assorted administrative documents.",
                        "It holds two things: the document's key data in clear text "
                        "(name, amount, date, reference), and a "
                        "<strong>cryptographic signature</strong> of that data, "
                        "produced with the issuer's private key.",
                    ],
                ),
                Section(
                    heading="Why it beats everything else",
                    paragraphs=[
                        "Metadata can be rewritten, fonts can be imitated, a scan "
                        "erases the traces. A cryptographic signature cannot: "
                        "without the issuer's private key you cannot produce a valid "
                        "signature over modified data.",
                        "That yields two distinct checks, and the difference between "
                        "them matters:",
                    ],
                    bullets=[
                        "<strong>Is the code readable and consistent?</strong> Does "
                        "the encoded data match the text printed on the document? If "
                        "the PDF shows one amount and the code holds another, "
                        "somebody edited the visual without being able to touch the "
                        "code.",
                        "<strong>Is the signature valid?</strong> This requires the "
                        "issuer's certificate and an ECDSA verification. It is the "
                        "only check that can assert a document is genuine, rather "
                        "than merely \"no anomaly detected\".",
                    ],
                ),
                Section(
                    heading="Where TrustyFile stands",
                    paragraphs=[
                        "TrustyFile runs both checks. It decodes the 2D-Doc and "
                        "compares the encoded data against the visible text, which "
                        "catches visual edits. It then verifies the ECDSA "
                        "signature, offline, with the certificates published by "
                        "ANTS.",
                        "A valid signature proves one precise thing: the data held "
                        "in the code was issued by the signing organisation and has "
                        "not been altered. It says nothing about the parts of the "
                        "page the code does not carry, nor about who is sending you "
                        "the document. And when the issuer's certificate cannot be "
                        "found, or the code cannot be read, TrustyFile says so "
                        "rather than conclude.",
                    ],
                ),
                Section(
                    heading="Check with the issuer in parallel",
                    paragraphs=[
                        "For a French tax notice, the tax administration runs an "
                        "online verification service (SVAIR) where you enter the tax "
                        "number and the notice reference. The answer comes from the "
                        "source itself, which beats any file analysis.",
                        "General rule: when the issuer offers a way to verify "
                        "directly with them, that is always the route to take "
                        "first.",
                    ],
                ),
            ],
            faq=[
                (
                    "How do I verify a 2D-Doc barcode?",
                    "Decode it, compare its data with the printed text, then verify its "
                    "signature against the issuer's certificate. TrustyFile runs all "
                    "three steps on an uploaded PDF or on a photo of the code.",
                ),
                (
                    "Is a 2D-Doc a QR code?",
                    "No: it is a DataMatrix, another square barcode. Some barcode "
                    "scanners display it, but only as a string of characters, without "
                    "verifying the signature or comparing the data with the document.",
                ),
                (
                    "Does a valid 2D-Doc prove the document is genuine?",
                    "It proves the data held in the code is genuine. It says nothing "
                    "about information the code does not carry, nor about who is "
                    "presenting the document.",
                ),
                (
                    "What if a document has no 2D-Doc?",
                    "Nothing can be concluded. Many issuers do not print one. The other "
                    "checks on the file, and checking with the issuer, remain the "
                    "reference.",
                ),
            ],
        ),
        Guide(
            slug="how-to-verify-a-pay-slip",
            audience="individuals",
            modified="2026-12-14",
            tools=["french-social-security-number-checker"],
            counterpart="verifier-un-bulletin-de-salaire",
            title="How to verify a pay slip",
            description=(
                "Fake pay slips in rental files and loan applications: payroll "
                "software fingerprints, arithmetic checks and the 2D-Doc barcode that "
                "expose an edited document."
            ),
            heading="How to verify a pay slip",
            intro=(
                "The forged pay slip has become a staple of rental files and "
                "loan applications: an inflated salary on one's own slip, or a "
                "swapped name on somebody else's. Like every edit it leaves "
                "traces — and the French pay slip has one feature that makes it "
                "more verifiable than most documents."
            ),
            key_points=[
                (
                    "On a French pay slip, look for the 2D-Doc code first: if the amount it "
                    "encodes differs from the printed amount, the slip has been edited."
                ),
                (
                    "Payroll software (Silae, PayFit, ADP, Sage, Cegid) leaves a stable "
                    "fingerprint; a pay slip produced by a word processor or an online "
                    "converter contradicts what it claims to be."
                ),
                (
                    "Redo the arithmetic: gross minus contributions, taxable net, year-to-"
                    "date totals. An inflated salary that was not recalculated breaks the "
                    "sums."
                ),
                (
                    "Check the employer's SIRET in the public company directory, and ask "
                    "for the original PDF rather than a scan."
                ),
            ],
            sections=[
                Section(
                    heading="Look for the 2D-Doc code first",
                    paragraphs=[
                        "Many French payroll systems print a 2D-Doc code on the "
                        "slip: a small DataMatrix square, usually near the top or "
                        "bottom of the page. It holds the key data — name, "
                        "period, net amount — cryptographically signed by the "
                        "issuer.",
                        "Its presence changes everything: if the salary printed "
                        "on the page does not match the one encoded in the "
                        "square, somebody edited the visual without being able "
                        "to touch the code. It is one of the few checks close to "
                        "proof. The details are in "
                        "<a href=\"/en/guides/2d-doc-verifying-official-documents\">"
                        "our 2D-Doc guide</a>.",
                        "Its absence, on the other hand, proves nothing: not "
                        "every employer uses software that generates one.",
                    ],
                ),
                Section(
                    heading="Identify the software that produced the slip",
                    paragraphs=[
                        "Pay slips come out of industrial payroll pipelines — "
                        "Silae, PayFit, ADP, Sage, Cegid — whose technical "
                        "fingerprint is very stable: same PDF producer, same "
                        "embedded fonts, same structure month after month.",
                        "A slip whose metadata announces a word processor, an "
                        "online converter or a screenshot tool contradicts what "
                        "it claims to be. Employers do not type pay slips in "
                        "Word.",
                    ],
                ),
                Section(
                    heading="Redo the arithmetic",
                    paragraphs=[
                        "A pay slip is a public addition. A forger who inflates "
                        "the net pay almost always forgets to fix everything "
                        "that depends on it:",
                    ],
                    bullets=[
                        "<strong>Gross minus contributions = net</strong>: each "
                        "contribution line applies a rate to a base; a net "
                        "edited without recomputing the lines breaks the sum.",
                        "<strong>The taxable and social net amounts</strong> "
                        "must stay consistent with the net pay.",
                        "<strong>Year-to-date totals</strong>: a cumulative "
                        "figure lower than the month's amount, or one that does "
                        "not grow from one slip to the next, betrays an isolated "
                        "edit.",
                        "<strong>Salary versus job title</strong>: an amount out "
                        "of proportion with the position and grade deserves a "
                        "question.",
                    ],
                ),
                Section(
                    heading="Examine the name and amount areas",
                    paragraphs=[
                        "As with proof of address, the common fraud does not "
                        "build a slip from scratch: it swaps a name or an amount "
                        "on a genuine one. The evidence therefore concentrates "
                        "on those areas: a font change mid-line, a white "
                        "rectangle covering the old value, a pasted image block "
                        "whose resolution does not match the rest of the page.",
                    ],
                ),
                Section(
                    heading="Verify the employer",
                    paragraphs=[
                        "A French pay slip <a href=\"https://www.service-public.fr/particuliers/vosdroits/F559?lang=en\">must state</a> the employer's company "
                        "registration number (SIRET), activity code and "
                        "collective agreement. All of it can be checked from "
                        "outside:",
                    ],
                    bullets=[
                        "Does the <strong>SIRET</strong> exist in the public "
                        "registry, and does it match the displayed name?",
                        "Is the <strong>activity code</strong> plausible for the "
                        "job held?",
                        "Is the <strong>collective agreement</strong> the one "
                        "for that sector?",
                        "Was the company still active during the slip's period?",
                    ],
                ),
                Section(
                    heading="Scans, once again: unverifiable",
                    paragraphs=[
                        "A scanned or photographed slip keeps no text layer, no "
                        "fonts, no payroll metadata. Most of the checks above "
                        "become inapplicable, and the absence of anomalies then "
                        "means nothing. When you are in a position to insist, "
                        "ask for the original PDF — the one the employee "
                        "downloads from the HR portal — rather than a flattened "
                        "copy.",
                    ],
                ),
            ],
            faq=[
                (
                    "How can I tell if a pay slip is fake?",
                    "Check the 2D-Doc code if there is one, the software that produced "
                    "the PDF, the arithmetic and year-to-date totals, and that the "
                    "employer exists, through its SIRET. Edits concentrate on the name "
                    "and the net pay.",
                ),
                (
                    "Do all French pay slips carry a 2D-Doc code?",
                    "No. Not every payroll package generates one: its absence proves "
                    "nothing, its presence allows a check that comes close to proof.",
                ),
                (
                    "Can a scanned pay slip be verified?",
                    "Barely: a scan loses the text layer, the fonts and the metadata. "
                    "Ask for the PDF the employee downloads from their HR portal.",
                ),
            ],
        ),
        Guide(
            slug="how-to-verify-a-bank-statement",
            audience="individuals",
            published="2026-11-11",
            modified="2026-12-14",
            tools=["iban-checker"],
            counterpart="verifier-un-releve-bancaire",
            title="How to Verify a Bank Statement and Spot a Fake",
            description=(
                "Fake bank statements in loan files and private sales: balances, the "
                "software that made the PDF, the IBAN, salary credits — the checks "
                "that expose an edit."
            ),
            heading="How to verify a bank statement",
            intro=(
                "An edited bank statement inflates income, hides an overdraft or "
                "proves a payment that never happened. It is easy to imitate "
                "visually and hard to forge cleanly: it is made of figures that "
                "all have to add up against each other."
            ),
            key_points=[
                (
                    "Redo the statement's arithmetic: the opening balance, plus "
                    "credits, minus debits, must give the closing balance exactly."
                ),
                (
                    "A statement downloaded from online banking is produced by the "
                    "bank's own system; a PDF made in Word, Canva or an online "
                    "converter contradicts what it claims to be."
                ),
                (
                    "In a French IBAN, the bank code (the 5 digits after the check "
                    "digits) identifies one specific bank: it must match the bank "
                    "named on the statement."
                ),
                (
                    "In France, a landlord may not ask a prospective tenant or their "
                    "guarantor for bank statements (law of 6 July 1989, article 22-2)."
                ),
            ],
            sections=[
                Section(
                    heading="Who asks for bank statements?",
                    paragraphs=[
                        "Bank statements mostly change hands in loan "
                        "applications, at mortgage brokers, between businesses "
                        "checking a customer's ability to pay, and in private "
                        "sales where the buyer \"proves\" a transfer.",
                        "Renting in France is different: bank statements and "
                        "certificates of good account standing are among the "
                        "documents a landlord may not require from an applicant "
                        "or their guarantor (law of 6 July 1989, article 22-2, "
                        "and <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">decree no. 2015-1437</a>). To check a tenant's income, "
                        "use the <a href=\"/en/guides/how-to-verify-a-pay-slip\">"
                        "pay slips</a> and the <a href=\"/en/guides/how-to-verify-"
                        "a-french-tax-notice\">tax notice</a>.",
                    ],
                ),
                Section(
                    heading="Redo the arithmetic",
                    paragraphs=[
                        "A statement is a chain of additions. Whoever changes one "
                        "amount usually forgets to fix everything that depends on "
                        "it:",
                    ],
                    bullets=[
                        "<strong>Opening balance + credits − debits = closing "
                        "balance</strong>: the basic rule, to the cent.",
                        "<strong>Column totals</strong>: the debit and credit "
                        "totals at the bottom of the page must equal the sum of "
                        "the lines.",
                        "<strong>From one statement to the next</strong>: one "
                        "month's closing balance is the next month's opening "
                        "balance. Asking for two or three consecutive statements "
                        "makes an edit much harder.",
                        "<strong>The running balance</strong>, when the bank "
                        "prints one: a single edited line shifts every line after "
                        "it.",
                    ],
                ),
                Section(
                    heading="Identify the software that made the PDF",
                    paragraphs=[
                        "A statement downloaded from online banking comes out of "
                        "the bank's document system: same PDF producer, same "
                        "fonts, same structure month after month. Metadata naming "
                        "a word processor, a PDF editor or an online converter "
                        "contradicts that origin.",
                        "Be wary of statement templates sold online too: they "
                        "copy a bank's layout, not its technical fingerprint. The "
                        "tells are covered in <a href=\"/en/guides/how-to-tell-if-"
                        "a-pdf-was-modified\">our guide to modified PDFs</a>.",
                    ],
                ),
                Section(
                    heading="Look at the sensitive areas",
                    paragraphs=[
                        "Most fraud does not build a whole statement: it edits a "
                        "genuine one. The tells cluster around the account "
                        "holder's name, the address, the salary line and the "
                        "balances: a different font in the middle of a column, "
                        "misaligned figures, a white box laid over the old value, "
                        "a revision added to the file after it was created.",
                    ],
                ),
                Section(
                    heading="Cross-check against the other documents",
                    bullets=[
                        "<strong>The IBAN</strong>: its check digits must be "
                        "valid, and the bank code must match the bank whose logo "
                        "is on the statement (<a href=\"/en/tools/iban-checker\">"
                        "check an IBAN</a>).",
                        "<strong>The salary credit</strong>: its amount must match "
                        "the net pay on the same month's pay slip, and its label "
                        "the employer named there.",
                        "<strong>The account holder and address</strong>: the "
                        "same as on the rest of the file.",
                    ],
                ),
                Section(
                    heading="Scans and screenshots: unverifiable",
                    paragraphs=[
                        "A scanned, photographed or screenshotted statement keeps "
                        "no metadata, no fonts and no revision history. Only the "
                        "balance arithmetic can still be checked, and finding "
                        "nothing wrong then proves nothing.",
                        "When the stakes are real, ask for the PDF downloaded "
                        "from online banking, or use a licensed account-access "
                        "service (PSD2), where the data comes straight from the "
                        "bank with no document in between to forge.",
                    ],
                ),
            ],
            faq=[
                (
                    "How can I tell if a bank statement is fake?",
                    "Redo the balance arithmetic, check which software produced the "
                    "PDF, validate the IBAN and its bank code, then look for edits "
                    "around the name, the salary line and the balances.",
                ),
                (
                    "Can a landlord in France ask for bank statements?",
                    "No. Bank statements and certificates of good account standing are "
                    "among the documents a landlord may not require from a "
                    "prospective tenant or their guarantor.",
                ),
                (
                    "Can a screenshot of a statement or transfer be verified?",
                    "Barely: an image keeps no metadata and no fonts. Only the "
                    "consistency of the figures can be checked. Ask for the PDF from "
                    "online banking.",
                ),
            ],
        ),
        Guide(
            slug="how-to-spot-a-fake-payment-proof",
            audience="individuals",
            published="2026-11-11",
            modified="2026-12-14",
            tools=["iban-checker"],
            counterpart="faux-justificatif-de-virement",
            title="Fake Bank Transfer Proof: How to Spot It",
            description=(
                "Selling to a stranger: a transfer screenshot, a fake bank email, a "
                "payment \"on hold\". Why a payment proof proves nothing, and the "
                "one check that counts."
            ),
            heading="Fake bank transfer proof: how not to get caught",
            intro=(
                "You are selling a car, a phone or a sofa, and the buyer sends "
                "\"proof of transfer\" so they can leave with the item right away. "
                "It is one of the most common scams between private sellers and "
                "buyers, and it rests on one simple confusion: a payment proof is "
                "not money in your account."
            ),
            key_points=[
                (
                    "A bank transfer proof shows at best that an order was entered, "
                    "never that the money arrived: only your own bank's records count."
                ),
                (
                    "Hand the item over only once the amount is credited to your "
                    "account, checked yourself in your bank's app, never through a "
                    "link you were sent."
                ),
                (
                    "Since 9 October 2025, banks in the euro area must offer instant "
                    "transfers at the price of a regular transfer: the money can "
                    "arrive in seconds."
                ),
                (
                    "An email saying a payment is \"blocked\" or \"on hold\" until "
                    "you ship the item or pay a fee is a scam: no bank works that way."
                ),
            ],
            sections=[
                Section(
                    heading="What a payment proof really proves",
                    paragraphs=[
                        "The document the buyer shows you, a screenshot or a PDF, "
                        "comes out of their own banking app. At best it proves a "
                        "transfer order was entered. A scheduled or deferred "
                        "transfer can still be cancelled before it runs, and a "
                        "proof can be edited, or made up from scratch, in a few "
                        "minutes.",
                        "The only proof of payment is the credit on your account, "
                        "seen by you.",
                    ],
                ),
                Section(
                    heading="The most common scenarios",
                    bullets=[
                        "<strong>The \"transfer sent\" screenshot</strong>, sent "
                        "when collecting the item, with an excuse for the delay: "
                        "\"it takes two or three days\".",
                        "<strong>The fake email from a bank</strong> or a payment "
                        "service, announcing funds \"pending validation\" until you "
                        "send a tracking number or pay a fee.",
                        "<strong>The overpayment</strong>: the buyer claims to have "
                        "sent more than the price and asks you to refund the "
                        "difference.",
                        "<strong>The \"receive your payment\" link</strong> leading "
                        "to a fake page of your bank that asks for your login or "
                        "card details.",
                    ],
                ),
                Section(
                    heading="The one check that counts",
                    bullets=[
                        "Open your bank's app or website yourself, never from a "
                        "link you received.",
                        "Check that the transaction appears as a credit on your "
                        "account and that the balance went up.",
                        "Suggest an instant transfer: a buyer acting in good faith "
                        "can pay in seconds, in front of you.",
                        "Until the money is in your account, the item does not "
                        "leave, whatever the urgency.",
                    ],
                ),
                Section(
                    heading="Signs of forgery on the document",
                    paragraphs=[
                        "They confirm a doubt; they never replace checking your "
                        "account:",
                    ],
                    bullets=[
                        "<strong>The payee IBAN</strong> is not exactly yours, or "
                        "it is cut short where it should appear in full.",
                        "<strong>The amount or the name</strong> is in a slightly "
                        "different font, misaligned, or laid on a background that "
                        "does not match.",
                        "<strong>The date and time</strong> do not fit your "
                        "conversation, or a regular transfer is shown as "
                        "\"executed\" on a Sunday, when such transfers are normally "
                        "processed on business days.",
                        "<strong>The PDF</strong> was produced by a PDF editor or "
                        "an online converter, not by a bank's website (<a href=\"/"
                        "en/guides/how-to-tell-if-a-pdf-was-modified\">how to "
                        "tell</a>).",
                    ],
                ),
                Section(
                    heading="What Verification of Payee changes",
                    paragraphs=[
                        "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement\">Since 9 October 2025</a>, the payer's bank checks, before "
                        "every euro transfer, that the name entered matches the "
                        "IBAN's holder. That protects whoever sends the money "
                        "against a mistake or fake bank details. It does not "
                        "protect the seller against a fake proof: again, only your "
                        "account counts.",
                    ],
                ),
                Section(
                    heading="If you have been scammed",
                    bullets=[
                        "Keep everything: the ad, the messages, the proof you "
                        "received, the buyer's details, the tracking number if the "
                        "item was shipped.",
                        "Report the buyer's account to the listings platform.",
                        "File a police report. In France, a complaint about an "
                        "online scam can be filed online (the THESEE platform, "
                        "reached from service-public.fr).",
                        "If you typed your bank login or card details on a fake "
                        "page, call your bank at once.",
                    ],
                ),
            ],
            faq=[
                (
                    "Is a screenshot of a bank transfer proof of payment?",
                    "No. It comes out of the buyer's app and can be edited or made up "
                    "in minutes. The only proof is the credit showing on your own "
                    "account.",
                ),
                (
                    "How can I be sure a bank transfer has arrived?",
                    "Open your bank's app yourself, not through a link you received, "
                    "and check that the transaction appears as a credit on your "
                    "account. An instant transfer arrives in seconds.",
                ),
                (
                    "Can a transfer be cancelled after the proof was sent?",
                    "Yes, if it was scheduled or deferred: it can be cancelled until it "
                    "runs. An instant transfer, on the other hand, is final within "
                    "seconds.",
                ),
            ],
        ),
        Guide(
            slug="how-to-verify-an-id-card-or-passport",
            audience="individuals",
            published="2026-11-11",
            modified="2026-12-14",
            tools=["mrz-checker"],
            counterpart="verifier-une-carte-d-identite",
            title="How to Verify an ID Card or Passport Copy",
            description=(
                "An ID card or passport copy in an application: the MRZ and its "
                "check digits, consistency with the printed data, validity dates, "
                "edits to the file."
            ),
            heading="How to verify an ID card or passport",
            intro=(
                "In a rental application, an account opening or a sale, what you "
                "receive is almost always a copy of the ID, as a photo or a PDF. A "
                "copy does not let you check the physical security features "
                "(hologram, inks, laser engraving). Three things remain to check: "
                "the MRZ, the consistency of the data and the origin of the file."
            ),
            key_points=[
                (
                    "On a copy of an ID document, the most useful check is the MRZ: "
                    "its check digits must be right and its data identical to what is "
                    "printed on the document."
                ),
                (
                    "The French ID card comes in two formats: the old one (1988-2021) "
                    "has a 2-line MRZ of 36 characters, the new card-size one 3 lines "
                    "of 30."
                ),
                (
                    "Right check digits do not prove authenticity, since the "
                    "algorithm is public; wrong check digits on a digital document "
                    "are a strong signal."
                ),
                (
                    "To protect your own ID, add a watermark with the French state's "
                    "free FiligraneFacile service before sending it."
                ),
            ],
            sections=[
                Section(
                    heading="Read and check the MRZ",
                    paragraphs=[
                        "The MRZ is the band of characters ending in chevrons "
                        "(&lt;&lt;&lt;), at the bottom of a passport's photo page or "
                        "on the back of an ID card. It repeats the document type, "
                        "country, name, number, date of birth, sex and expiry date, "
                        "and several fields are followed by a check digit (ICAO "
                        "9303).",
                        "Copy the lines into our <a href=\"/en/tools/mrz-checker\">"
                        "MRZ checker</a>: it recognises the format (passport, new "
                        "card, old French card) and checks every digit. On a photo, "
                        "re-read the ambiguous characters: 0 and O, 8 and B, 1 and I.",
                    ],
                ),
                Section(
                    heading="Compare the MRZ with the printed data",
                    paragraphs=[
                        "This is the most telling check. A forger who changes the "
                        "name or date of birth in the visible part often forgets to "
                        "redo the MRZ, or redoes it without recomputing the check "
                        "digits. Make sure these match:",
                    ],
                    bullets=[
                        "surname and given names (without accents in the MRZ);",
                        "the date of birth, written YYMMDD in the MRZ;",
                        "the document number;",
                        "the expiry date, except on the old French card, whose MRZ "
                        "has none.",
                    ],
                ),
                Section(
                    heading="Check the validity dates",
                    paragraphs=[
                        "An adult passport is valid for 10 years, and so is the new "
                        "French ID card. Beware of the old card: if it was issued "
                        "to an adult between 2 January 2004 and 31 December 2013, "
                        "it <a href=\"https://www.service-public.fr/particuliers/vosdroits/F35005?lang=en\">stays valid for 15 years</a>, even though the printed date "
                        "says 10. A card \"expired\" for less than five years is "
                        "therefore not necessarily fake.",
                    ],
                ),
                Section(
                    heading="Look at the file itself",
                    paragraphs=[
                        "When the copy is a PDF, its origin shows in its metadata "
                        "and structure: a file run through an image or PDF editor, "
                        "a pasted ID photo whose resolution differs from the rest, "
                        "a font that changes on the name or the date, a revision "
                        "added afterwards. The tells are covered in <a href=\"/en/"
                        "guides/how-to-tell-if-a-pdf-was-modified\">our guide to "
                        "modified PDFs</a>.",
                    ],
                ),
                Section(
                    heading="Protect your own ID",
                    paragraphs=[
                        "A copy sent for a rental can be reused for identity theft. "
                        "The French state's free FiligraneFacile service "
                        "(filigrane.beta.gouv.fr) adds a watermark naming who the "
                        "document is for and why, for example \"For a rental "
                        "application only\".",
                    ],
                ),
                Section(
                    heading="What TrustyFile does",
                    paragraphs=[
                        "On a digital ID document, TrustyFile reads the MRZ and "
                        "checks its check digits. On a scan or a photo, where "
                        "automatic reading introduces errors, it checks only the "
                        "MRZ's structure, so as not to wrongly accuse a genuine "
                        "document.",
                    ],
                ),
            ],
            faq=[
                (
                    "How do I verify an ID card from a copy?",
                    "Check the MRZ check digits, compare the MRZ with the printed name, "
                    "date of birth and number, check the validity date, then the "
                    "file's origin if it is a PDF.",
                ),
                (
                    "Is an expired French ID card necessarily invalid?",
                    "Not always. A card issued to an adult between 2 January 2004 and "
                    "31 December 2013 stays valid for 15 years, even though the printed "
                    "date says 10.",
                ),
                (
                    "Does a valid MRZ prove the ID is genuine?",
                    "No. The check-digit algorithm is public. A valid MRZ only proves "
                    "it is internally consistent; it must also match the printed data.",
                ),
            ],
        ),
        Guide(
            slug="how-to-spot-a-fake-iban",
            audience="business",
            modified="2026-12-14",
            counterpart="detecter-un-faux-rib",
            tools=["iban-checker"],
            title="How to spot a fake IBAN on an invoice",
            description=(
                "Payment redirection fraud swaps the bank details on a real invoice. "
                "IBAN checksum, bank-code consistency, PDF tampering traces: how to "
                "check emailed details."
            ),
            heading="How to spot fake bank details",
            intro=(
                "Payment redirection fraud is among the most expensive there "
                "is: a supplier announces \"new bank details\", the transfer "
                "goes to the fraudster's account, and nobody notices until the "
                "real supplier chases the unpaid invoice weeks later. The "
                "attached document is often genuine in every detail but one: "
                "the IBAN."
            ),
            key_points=[
                (
                    "Fake bank-detail fraud swaps the IBAN on a genuine document to "
                    "redirect a payment to the fraudster's account."
                ),
                (
                    "A wrong IBAN checksum (mod 97) condemns the document; a valid one does "
                    "not clear it, because fraudsters open real accounts."
                ),
                (
                    "The bank code inside the IBAN, the BIC and the bank shown on the "
                    "document must all point to the same institution."
                ),
                (
                    "Any change of bank details is confirmed by phone, on a number you "
                    "already had."
                ),
            ],
            sections=[
                Section(
                    heading="Understand the scenario",
                    paragraphs=[
                        "The attack takes three main forms: an email imitating "
                        "the supplier with a fraudulent bank-details document "
                        "attached; a genuinely compromised mailbox, from which a "
                        "perfectly credible message is sent; or an authentic "
                        "invoice intercepted and re-sent with only the IBAN "
                        "changed.",
                        "In all three cases the attachment is the control point: "
                        "it is often a real document with a single edited field, "
                        "and that localised edit is detectable.",
                    ],
                ),
                Section(
                    heading="Verify the IBAN checksum",
                    paragraphs=[
                        "An IBAN carries its own checksum: the two digits after "
                        "the country code are computed from the rest of the "
                        "number (modulo 97), offline, with no database needed. A "
                        "hand-edited IBAN — one digit changed to resemble the "
                        "original — almost always fails this test.",
                        "Mind what the test means: a <em>wrong</em> checksum "
                        "condemns the document, but a <em>valid</em> one does "
                        "not clear it. Fraudsters open real accounts, with real, "
                        "perfectly valid IBANs.",
                    ],
                ),
                Section(
                    heading="Match the IBAN against the displayed bank",
                    paragraphs=[
                        "The digits at the start of the account portion identify "
                        "the bank (<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement/rib-iban-bic\">in a French IBAN</a>, the five digits after the "
                        "check digits). A document showing one bank's logo while "
                        "the bank code belongs to another — often an online "
                        "payment institution — contradicts itself. The BIC, when "
                        "printed, must name the same institution.",
                        "A foreign IBAN for a domestic supplier is not proof of "
                        "fraud, but it is a signal that alone justifies a phone "
                        "check.",
                    ],
                ),
                Section(
                    heading="Look for the edit in the file",
                    paragraphs=[
                        "When the fraudulent document is a genuine invoice or "
                        "bank-details sheet that was modified, the evidence is "
                        "the same as in "
                        "<a href=\"/en/guides/how-to-spot-a-tampered-invoice\">"
                        "the tampered-invoice guide</a> — concentrated on the "
                        "IBAN line:",
                    ],
                    bullets=[
                        "A <strong>font change</strong> in the middle of the "
                        "bank-details line.",
                        "A <strong>white rectangle</strong> covering the old "
                        "IBAN with the new one typed on top — the old number is "
                        "often still present underneath.",
                        "A <strong>PDF revision</strong> in which the IBAN "
                        "differs from one version to the next: one of the few "
                        "pieces of evidence close to proof.",
                        "<strong>PDF-editor metadata</strong> on a document "
                        "supposedly produced by an automated billing pipeline.",
                    ],
                ),
                Section(
                    heading="The phone call remains the rule",
                    paragraphs=[
                        "Since 9 October 2025, euro-area banks must check that the "
                        "beneficiary name matches the IBAN at transfer time "
                        "(verification of payee). That is an extra net, not a "
                        "reason to relax: the alert comes when the payment is "
                        "made, not when the decision is taken.",
                        "The golden rule does not change: any change of bank "
                        "details is confirmed by phone, on a number you already "
                        "had — never the one in the message announcing the "
                        "change, nor the one printed on the suspicious "
                        "document.",
                    ],
                ),
            ],
            faq=[
                (
                    "How can I tell if an IBAN on an invoice is fake?",
                    "Check the IBAN checksum, the consistency between bank code, BIC "
                    "and displayed bank, and the editing traces on the IBAN line in the "
                    "PDF. Then confirm by phone with the supplier, on a number you "
                    "already know.",
                ),
                (
                    "Does a valid IBAN prove the bank details are genuine?",
                    "No. The checksum only proves the number is well formed. A "
                    "fraudster can supply the valid IBAN of an account they opened; "
                    "only calling the supplier establishes who owns the account.",
                ),
                (
                    "Is the bank's payee name check enough?",
                    "No. Since 9 October 2025, euro-area banks compare the payee name "
                    "with the IBAN when a transfer is made. It is an extra safety net, "
                    "but the alert comes at payment time, not when the decision to "
                    "change bank details is taken.",
                ),
            ],
        ),
        Guide(
            slug="supplier-bank-detail-change-fraud",
            audience="business",
            counterpart="fraude-au-faux-fournisseur-changement-de-rib",
            published="2026-09-03",
            modified="2026-12-14",
            tools=["iban-checker", "siret-checker"],
            title="Supplier bank-detail change fraud: verifying a new IBAN",
            description=(
                "A supplier announces new bank details? How the fraud works, the "
                "warning signs in the message and in the attached document, and the "
                "checks to run before you pay."
            ),
            heading="Supplier bank-detail change fraud: what to do with a new IBAN",
            intro=(
                "Supplier impersonation fraud — also called invoice redirection or "
                "payment diversion fraud — consists of posing as a regular supplier "
                "to hijack its payments: a message announces a \"change of bank "
                "details\", accounts payable updates the vendor record, and the "
                "next payment lands in the fraudster's account. The real supplier "
                "only notices when it chases the unpaid invoice, often weeks later. "
                "This guide is for whoever handles payments: recognise the attack, "
                "check the document you received, and above all follow the one "
                "procedure that defeats it."
            ),
            key_points=[
                (
                    "Supplier fraud means impersonating a regular supplier to get its bank "
                    "details changed and divert the next payment."
                ),
                (
                    "Look-alike domain, new contact, urgency, a bank abroad or an online "
                    "payment institution: any one of these signals is enough to trigger a "
                    "check."
                ),
                (
                    "The protection that works is calling the supplier back on a number you "
                    "already had, written into a procedure approved by two people."
                ),
                (
                    "If the payment has gone out, call your bank immediately to request a "
                    "recall of funds, then file a police report."
                ),
            ],
            sections=[
                Section(
                    heading="How the attack unfolds",
                    paragraphs=[
                        "The fraudster starts with reconnaissance: who your suppliers "
                        "are, who processes invoices on your side, when payments fall "
                        "due. Websites, tender notices, professional networks and, "
                        "increasingly, a compromised mailbox at the supplier itself "
                        "provide all of it.",
                        "Then comes the impersonation. In the simplest version the "
                        "message comes from a look-alike domain — a doubled letter, "
                        "<em>.co</em> instead of <em>.com</em>, an added hyphen. In the "
                        "most dangerous version it comes from the supplier's real, "
                        "hacked mailbox, as a reply inside a genuine thread: sender, "
                        "history and signature are all authentic. Only the bank details "
                        "are not.",
                        "The trigger is a mundane pretext: a change of bank, a merger, "
                        "an accounting reorganisation, \"following an audit\". A bank "
                        "details document is attached, sometimes an invoice. Then the "
                        "pressure: a follow-up call, a close due date, a discount for "
                        "fast payment. <a href=\"/en/guides/how-to-spot-a-fake-iban\">"
                        "Fake IBAN fraud</a> is the document side of this scenario; "
                        "\"CEO fraud\", where the urgent transfer order comes from a "
                        "supposed executive, is its cousin.",
                    ],
                ),
                Section(
                    heading="Warning signs in the message",
                    paragraphs=[
                        "None of these proves fraud; any one of them is enough to "
                        "trigger the verification described below.",
                    ],
                    bullets=[
                        "The <strong>sender address</strong> differs from the usual "
                        "domain by one letter, or the reply address (<em>Reply-To</em>) "
                        "is not the displayed sender.",
                        "A <strong>new contact</strong> appears, or you are asked to stop "
                        "going through the usual person, who is \"on leave\" or \"has "
                        "left\".",
                        "<strong>Urgency and secrecy</strong>: pay before a given date, "
                        "keep it quiet, deal \"directly\".",
                        "The new bank is in a <strong>different country</strong> from the "
                        "supplier, or it is an online payment institution for a company "
                        "that had always banked with a high-street bank.",
                        "The supplier <strong>avoids the phone</strong> or only calls "
                        "back from an unknown number.",
                        "The message arrives <strong>right after a large invoice was "
                        "issued</strong> or just before it falls due.",
                    ],
                ),
                Section(
                    heading="What the attached bank-detail document reveals",
                    paragraphs=[
                        "The document is the only tangible thing you hold. Three checks "
                        "take a few minutes:",
                    ],
                    bullets=[
                        "The <strong>IBAN check digits</strong> (and the RIB key for a "
                        "French account): a wrong key condemns the document. A valid "
                        "key does not clear it — fraudsters open real accounts.",
                        "<strong>Bank consistency</strong>: the bank code inside the "
                        "IBAN, the BIC and the printed bank name must all point to the "
                        "same institution; a major bank's logo over a payment "
                        "institution's IBAN contradicts itself.",
                        "<strong>Traces of editing</strong>: a font change on the IBAN "
                        "line, a white rectangle covering the old number, a PDF "
                        "revision later than its creation, PDF-editor metadata on a "
                        "document supposedly issued by a bank. The guide "
                        "<a href=\"/en/guides/how-to-spot-a-tampered-invoice\">on "
                        "tampered invoices</a> details each of these signals.",
                    ],
                ),
                Section(
                    heading="The procedure that actually protects you: the call-back",
                    paragraphs=[
                        "No check of the document can establish who owns the account. "
                        "Only one thing can: asking the supplier, through a channel the "
                        "fraudster does not control.",
                        "Call a <strong>number you already had</strong> — the contract, "
                        "an old invoice, the vendor record, the official website — never "
                        "the one in the message or the one printed on the document you "
                        "just received. Speak to someone you know, or failing that to "
                        "the accounts department, and have them read the IBAN back. If "
                        "the supplier's mailbox is compromised, this is also how they "
                        "will find out.",
                        "Write the call-back into a <strong>procedure</strong>: every "
                        "change of bank details is approved by two people after a logged "
                        "phone confirmation, and the first payment to a new account "
                        "waits for that approval whatever urgency is claimed. Urgency is "
                        "the fraudster's tool; the procedure is yours.",
                        "Since 9 October 2025, banks in the euro area check that the payee "
                        "name entered matches the IBAN holder before executing a "
                        "transfer. That is an extra net, not a reason to skip the call: "
                        "the fraudulent account is often opened under a name close to "
                        "the supplier's, or in the name of a shell company.",
                    ],
                ),
                Section(
                    heading="If the payment has already gone out",
                    paragraphs=[
                        "<a href=\"https://www.cybermalveillance.gouv.fr/medias/2021/01/230602_FicheReflexe_FauxOrdresDeVirement.pdf\">Every hour counts</a>: the funds are usually withdrawn or moved "
                        "abroad within hours or days.",
                    ],
                    bullets=[
                        "<strong>Call your bank</strong> immediately and request a "
                        "recall of the transfer; the odds fall quickly but are not zero "
                        "while the receiving account has not been emptied.",
                        "<strong>Warn the real supplier</strong>: if its mailbox is "
                        "compromised it must secure it and alert its other customers.",
                        "<strong>File a police report</strong> and keep everything: "
                        "e-mails with full headers, the bank-detail document, payment "
                        "orders, call logs.",
                        "<strong>Notify your insurer</strong> if you hold fraud or cyber "
                        "cover, within the policy's deadlines.",
                        "<strong>Review the internal process</strong> that let the "
                        "change through, and report the attack to your national "
                        "cybercrime service.",
                    ],
                ),
                Section(
                    heading="What an automated check can and cannot do",
                    paragraphs=[
                        "TrustyFile checks the document: IBAN check digits, consistency "
                        "of company identifiers (SIRET, VAT), traces of editing, "
                        "revisions, covered text. It catches the fabricated or altered "
                        "bank-detail document, which is the most common case. It cannot "
                        "know who owns a perfectly real account: that last link remains "
                        "the phone call — and nothing replaces it.",
                    ],
                ),
            ],
            faq=[
                (
                    "What should I do when a supplier announces new bank details?",
                    "Change nothing on the strength of the message alone. Call the "
                    "supplier back on a number you already had, have them read out the "
                    "IBAN, and have a second person approve the change before any "
                    "payment.",
                ),
                (
                    "What should I do if I paid a fake supplier?",
                    "Call your bank right away to request a recall of funds, warn the "
                    "real supplier, file a police report keeping the emails and bank "
                    "details, notify your insurer and report the attack to your "
                    "national cybercrime service.",
                ),
                (
                    "Can software detect fake bank details?",
                    "It can spot fabricated or edited bank details: a wrong IBAN "
                    "checksum, inconsistent bank codes, editing traces in the PDF. It "
                    "cannot know who owns a real account: that takes a call to the "
                    "supplier.",
                ),
            ],
        ),
        Guide(
            slug="how-to-verify-a-kbis-extract",
            audience="business",
            counterpart="verifier-un-extrait-kbis",
            published="2026-09-03",
            modified="2026-12-14",
            tools=["siret-checker", "siren-checker", "vat-number-checker"],
            title="How to verify a Kbis extract (French company registration)",
            description=(
                "Check a Kbis against the public registers (SIREN, directors, "
                "registered office, company status), spot a forged PDF, and know "
                "what a genuine Kbis does not prove."
            ),
            heading="How to verify a Kbis extract",
            intro=(
                "The Kbis extract is the \"identity card\" of a French commercial "
                "company: it certifies its registration in the trade and companies "
                "register (RCS) and summarises its legal particulars. It is asked of "
                "any new supplier, subcontractor, business tenant or trade-credit "
                "customer. It is also one of the easiest documents to forge: a PDF, "
                "a layout everyone knows, and a reading that is often quick. The good "
                "news: everything it contains can be checked in public registers, "
                "for free."
            ),
            key_points=[
                (
                    "A Kbis extract is verified for free by comparing it line by line with "
                    "the Annuaire des entreprises, Infogreffe and the BODACC."
                ),
                (
                    "A wrong SIREN check digit (Luhn formula), a registry inconsistent with "
                    "the registered office or impossible dates give away a forged Kbis."
                ),
                (
                    "Sole traders, craftspeople and liberal professionals have no Kbis: a "
                    "\"Kbis\" from a micro-entrepreneur is a warning sign."
                ),
                (
                    "A genuine Kbis proves a company exists, not that the person sending it "
                    "represents the company."
                ),
            ],
            sections=[
                Section(
                    heading="What a Kbis contains, and what it is not",
                    paragraphs=[
                        "<a href=\"https://entreprendre.service-public.gouv.fr/vosdroits/F21000?lang=en\">A Kbis states</a> the company name, legal form, share capital, "
                        "registered office address, identification number (SIREN) and "
                        "registering court (\"RCS\" followed by a city), APE activity "
                        "code, registration date, duration, activity, the identity and "
                        "date of birth of its directors, and any ongoing insolvency "
                        "proceedings (safeguard, receivership, liquidation). It is "
                        "issued by the clerk of the commercial court, online through "
                        "Infogreffe, and dated the day it is issued: it is a snapshot, "
                        "hence the custom of demanding one less than three months old.",
                        "Two frequent confusions. The \"extrait K\" is the equivalent for "
                        "a sole trader. And a micro-entrepreneur, a craftsperson or a "
                        "liberal professional has <em>no</em> Kbis: they prove their "
                        "existence with a SIRENE status notice (INSEE) or an extract "
                        "from the National Business Register (INPI). A \"Kbis\" "
                        "presented by a micro-entrepreneur is, by itself, a warning "
                        "sign.",
                    ],
                ),
                Section(
                    heading="Check the document against the register",
                    paragraphs=[
                        "This is the check that matters, and it is free. The official "
                        "<a href=\"https://annuaire-entreprises.data.gouv.fr\">Annuaire "
                        "des entreprises</a> aggregates data from INSEE, INPI and the "
                        "court clerks: administrative status (active or ceased), "
                        "registered office, directors, establishments, creation date. "
                        "Infogreffe shows the RCS record and issues the official "
                        "extract; the BODACC publishes legal notices — registration, "
                        "amendments, insolvency proceedings, deregistration.",
                        "Go through the Kbis line by line and compare: same SIREN, same "
                        "name, same legal form, same office, same directors, same "
                        "registration date, same court. A director missing from the "
                        "register, a different address, a company \"active\" on paper "
                        "but struck off or in liquidation in the register: each of these "
                        "gaps means refusal until explained. A very recent amendment may "
                        "not be published yet — then ask for the court's filing receipt, "
                        "not for another Kbis.",
                    ],
                ),
                Section(
                    heading="Signs of a forgery in the document itself",
                    paragraphs=[
                        "Before you even open the register, the file can give itself "
                        "away:",
                    ],
                    bullets=[
                        "A <strong>SIREN with a wrong check digit</strong>: the nine "
                        "digits follow the Luhn formula; an invented or altered number "
                        "almost always fails it.",
                        "A <strong>court inconsistent with the office</strong>: a company "
                        "registered \"RCS Paris\" whose office is in Lyon. Office "
                        "transfers happen, but the gap must be explained.",
                        "<strong>Impossible dates</strong>: registration later than the "
                        "issue date, a director born after the company was created, an "
                        "extract \"less than three months old\" dated last year.",
                        "<strong>Sloppy layout</strong>: a font that changes mid-line, "
                        "uneven alignment, a white rectangle under a field. The guide "
                        "<a href=\"/en/guides/how-to-tell-if-a-pdf-was-modified\">on "
                        "modified PDFs</a> explains how revisions and ghost objects "
                        "betray editing.",
                        "<strong>PDF-editor or online-converter metadata</strong> on a "
                        "document supposedly produced by the court clerk's system.",
                    ],
                ),
                Section(
                    heading="What a genuine Kbis does not prove",
                    paragraphs=[
                        "A genuine Kbis proves that a company exists. It does not prove "
                        "that the person sending it represents that company. "
                        "Impersonation of real companies, dormant companies bought as a "
                        "front, and short-lived companies created for a few months of "
                        "fraud all come with a perfectly valid Kbis.",
                        "So also check that your contact is among the directors — or "
                        "holds a mandate —, that their e-mail domain is the company's, "
                        "and that the company is neither struck off nor in insolvency "
                        "proceedings. A registration a few months old, a token share "
                        "capital and a large first order together justify additional "
                        "guarantees.",
                    ],
                ),
                Section(
                    heading="Check the whole file",
                    paragraphs=[
                        "A Kbis never comes alone. The bank-detail document must be in "
                        "the exact company name; the invoice must carry a SIRET whose "
                        "first nine digits are the Kbis SIREN and an intra-EU VAT number "
                        "consistent with it (FR, a two-digit key, then the SIREN); for "
                        "subcontracting, the URSSAF compliance certificate completes the "
                        "statutory due-diligence file. Any inconsistency between these "
                        "documents weighs more than the quality of each taken alone.",
                        "TrustyFile runs these cross-checks on the PDFs you upload: "
                        "SIREN, SIRET and VAT check digits, the company's existence in "
                        "the INSEE register, and traces of editing in the file. "
                        "Comparing with the register itself remains a step nothing "
                        "replaces.",
                    ],
                ),
            ],
            faq=[
                (
                    "How do I check that a Kbis is genuine?",
                    "Compare the SIREN, company name, registered office, directors and "
                    "company status with the Annuaire des entreprises (a French public "
                    "service) or Infogreffe. Any mismatch means refusal until "
                    "explained.",
                ),
                (
                    "Why ask for a Kbis less than three months old?",
                    "Because a Kbis is a snapshot dated the day it was issued: a recent "
                    "extract makes sure the registered office, directors and company "
                    "status are current.",
                ),
                (
                    "How do I check a French business that has no Kbis?",
                    "A micro-entrepreneur proves their existence with a SIRENE "
                    "situation notice (INSEE) or an extract from the national business "
                    "register (INPI). Their SIREN can be checked in the Annuaire des "
                    "entreprises.",
                ),
            ],
        ),
        Guide(
            slug="how-to-verify-a-french-tax-notice",
            audience="individuals",
            counterpart="verifier-un-avis-d-imposition",
            published="2026-09-03",
            modified="2026-11-11",
            title="How to verify a French tax notice (avis d'imposition)",
            description=(
                "Landlord or agency: verify a tenant's French income-tax notice with "
                "the tax office's online service (SVAIR), the signed 2D-Doc code and "
                "the rest of the file."
            ),
            heading="How to verify a French tax notice",
            intro=(
                "The income-tax notice (<em>avis d'imposition</em>) is the "
                "cornerstone of a French rental application and of many credit or "
                "benefit requests: it sets the household's reference taxable income "
                "(<em>revenu fiscal de référence</em>). It is also the most tampered "
                "document in rental files, because an inflated income opens doors the "
                "real one keeps shut. Yet it is easier to verify than almost any "
                "other document: the tax administration offers an online check, and "
                "the notice carries a signed 2D-Doc code."
            ),
            key_points=[
                (
                    "A French tax notice is verified on the official SVAIR service "
                    "(impots.gouv.fr) with the tax number and the notice reference."
                ),
                (
                    "SVAIR confirms the notice exists and is the latest one issued, but "
                    "shows no amounts: an inflated income on a genuine notice passes this "
                    "check."
                ),
                (
                    "The notice's signed 2D-Doc code carries the reference taxable income: "
                    "if it differs from the printed amount, the notice has been edited."
                ),
                (
                    "Cross-check the notice with the pay slips, the proof of address and "
                    "the declared household situation."
                ),
            ],
            sections=[
                Section(
                    heading="What a notice says, and what gets forged",
                    paragraphs=[
                        "The notice shows the taxpayer's tax number (13 digits), the "
                        "notice reference (13 digits), the reference taxable "
                        "income, the number of household shares (<em>parts</em>), the "
                        "tax due, the address and the family situation. It carries two "
                        "years: the year of the income declared and the following year, "
                        "when it is issued. Right after filing, the declarative status "
                        "notice (ASDIR) stands in for it, with the same identifiers.",
                        "Forgeries follow four patterns: an inflated reference income "
                        "on a genuine notice; an old notice with the year changed; "
                        "someone else's notice with the name and address replaced; a "
                        "document built from scratch on a template. The first two are "
                        "the most common, and the two checks below, taken together, "
                        "catch all four: the first establishes that the notice exists "
                        "and is the latest issued, the second that its figures were not "
                        "touched.",
                    ],
                ),
                Section(
                    heading="The tax office's verification service (SVAIR)",
                    paragraphs=[
                        "The French tax administration runs a "
                        "<a href=\"https://www.impots.gouv.fr/verifavis2-api/front\">"
                        "notice verification service</a> (SVAIR), open without an "
                        "account from impots.gouv.fr under \"Vérifier un avis d'impôt\" "
                        "and meant precisely for the third parties a notice is shown to: "
                        "landlords, agencies, public bodies. Enter the two identifiers "
                        "printed on the document — the tax number (13 digits) and the "
                        "notice reference (13 digits) — and the service answers with one "
                        "word: <em>conforme</em> if that pair matches the latest notice "
                        "the administration holds for that taxpayer, <em>non "
                        "conforme</em> otherwise. It displays no amounts: tax "
                        "confidentiality forbids it.",
                        "Read that verdict for what it is. \"Non conforme\" means the "
                        "pair is unknown — a fabricated document, an altered or mistyped "
                        "identifier — or that a more recent notice has since been "
                        "issued: the applicant is showing you an old notice, perhaps "
                        "superseded by a corrective return. \"Conforme\" proves that a "
                        "genuine notice carries these identifiers and that it is the "
                        "latest one; it does not prove that the printed figures are the "
                        "original ones, since the service does not compare them. An "
                        "inflated income on a genuine, current notice passes this check: "
                        "the 2D-Doc code is what catches it.",
                    ],
                ),
                Section(
                    heading="The 2D-Doc code",
                    paragraphs=[
                        "Notices carry a 2D-Doc code: a DataMatrix electronically signed "
                        "by the tax administration that repeats the document's key data "
                        "(reference income, number of shares, notice reference, tax "
                        "number, year). A 2D-Doc reader decodes it and verifies the "
                        "signature; TrustyFile does so for every uploaded PDF, offline, "
                        "with the certificates the authority publishes.",
                        "If the decoded data differs from what is printed, the visible "
                        "text was edited and the code tells the truth. If the signature "
                        "is invalid, the code was recomposed — something a forger cannot "
                        "do correctly without the administration's private key. An "
                        "unreadable code (blurry scan, photo) is not proof of anything, "
                        "though: it leaves you with the SVAIR check — which attests that "
                        "the notice exists, not its figures — and the cross-checks "
                        "below. The guide "
                        "<a href=\"/en/guides/2d-doc-verifying-official-documents\">on "
                        "2D-Doc</a> explains the mechanism.",
                    ],
                ),
                Section(
                    heading="Cross-checks with the rest of the file",
                    paragraphs=[
                        "A notice consistent with itself may not be consistent with the "
                        "file:",
                    ],
                    bullets=[
                        "<strong>Pay slips</strong>: for an employee with no other "
                        "income, the reference taxable income is close to the annual "
                        "cumulative \"net imposable\" on the pay slips, less the 10% flat "
                        "deduction for professional expenses; some tax-exempt income is "
                        "added back and can widen the gap. A gap of several thousand "
                        "euros needs an "
                        "explanation (other income, a change of situation). See the "
                        "guide <a href=\"/en/guides/how-to-verify-a-pay-slip\">on pay "
                        "slips</a>.",
                        "<strong>Address</strong>: the one on the notice must match the "
                        "<a href=\"/en/guides/how-to-verify-a-proof-of-address\">proof "
                        "of address</a> and the declared history.",
                        "<strong>Number of shares</strong>: consistent with the stated "
                        "family situation (one share for a single person, two for a "
                        "couple, then half-shares for dependent children).",
                        "<strong>Years</strong>: a notice issued in year N covers income "
                        "of N-1; a two-year-old \"latest notice\" is not the latest.",
                        "<strong>Spelling of names</strong> and title identical across "
                        "every document.",
                    ],
                ),
                Section(
                    heading="Signs inside the PDF file",
                    paragraphs=[
                        "A notice downloaded from the taxpayer's personal space on "
                        "impots.gouv.fr is a born-digital PDF, produced in one go by the "
                        "administration's system. A notice altered in a PDF editor keeps "
                        "traces: a revision added after creation, a slightly different "
                        "font on the edited amount, the old figure still present under a "
                        "white rectangle, editor or online-converter metadata. The guide "
                        "<a href=\"/en/guides/how-to-tell-if-a-pdf-was-modified\">on "
                        "modified PDFs</a> reviews these signals.",
                        "A scanned or photographed notice loses all of this: no usable "
                        "PDF structure, and often no readable 2D-Doc. That is not a sign "
                        "of fraud — many people only have a paper copy — but it is a "
                        "document that cannot be verified on its own. Ask for the "
                        "original PDF: it alone lets you read the 2D-Doc code and check "
                        "the amounts.",
                    ],
                ),
                Section(
                    heading="Legal framework and good habits",
                    paragraphs=[
                        "A landlord may ask an applicant for their latest or "
                        "previous-year tax notice: it is on the exhaustive list of "
                        "documents set by the decree of 5 November 2015, which forbids "
                        "demanding anything not listed. Presenting a forged notice is "
                        "forgery and use of forged documents (article 441-1 of the "
                        "French criminal code, up to three years' imprisonment and a "
                        "€45,000 fine).",
                        "Faced with a doubtful notice: do not sign, keep the document "
                        "and the exchanges, and remember that an unsuccessful "
                        "applicant's documents must not be kept longer than necessary. "
                        "TrustyFile archives nothing: the file is analysed, then "
                        "deleted.",
                    ],
                ),
            ],
            faq=[
                (
                    "How do I verify a tenant's French tax notice?",
                    "Enter the tax number and the notice reference in the tax office's "
                    "verification service (SVAIR) on impots.gouv.fr, then check the "
                    "2D-Doc code, which vouches for the amounts. TrustyFile reads that "
                    "code and verifies its signature on the uploaded PDF.",
                ),
                (
                    "What does \"non conforme\" mean on SVAIR?",
                    "That the pair of tax number and reference is unknown (fabricated "
                    "document, edited or mistyped identifier), or that a more recent "
                    "notice has been issued since.",
                ),
                (
                    "Can a notice marked \"conforme\" on SVAIR still be forged?",
                    "Yes: SVAIR does not compare amounts. An inflated reference taxable "
                    "income on a genuine, up-to-date notice passes that check; the "
                    "2D-Doc code is what catches it.",
                ),
            ],
        ),
        Guide(
            slug="how-to-verify-an-urssaf-vigilance-certificate",
            audience="business",
            counterpart="verifier-une-attestation-de-vigilance-urssaf",
            published="2026-09-03",
            modified="2026-11-11",
            tools=["siret-checker", "siren-checker"],
            title="How to verify an URSSAF vigilance certificate (France)",
            description=(
                "Checking a French subcontractor's attestation de vigilance: the "
                "15-character code on urssaf.fr, the six-month validity, and what the "
                "law requires of the client."
            ),
            heading="How to verify an URSSAF vigilance certificate",
            intro=(
                "The <em>attestation de vigilance</em> is the document by which URSSAF, "
                "the French social-security collector, certifies that a business "
                "declares and pays its social contributions. Any client must demand it "
                "from subcontractors above a certain contract value, and have it "
                "renewed: it is the client's protection against joint liability if "
                "the subcontractor turns out to use undeclared labour. For that very "
                "reason it gets forged — and it is one of the easiest documents to "
                "verify, thanks to the security code URSSAF prints on it."
            ),
            key_points=[
                (
                    "An URSSAF vigilance certificate is verified online with its "
                    "15-character security code."
                ),
                (
                    "If the code is recognised, compare the name and SIRET URSSAF displays "
                    "with the document's: a genuine code can be pasted onto a fake "
                    "certificate."
                ),
                (
                    "For any contract of at least €5,000 excluding VAT, the client must "
                    "obtain the certificate at signature, then every six months."
                ),
                (
                    "Without that check, the client can be held jointly liable for the "
                    "debts of a subcontractor convicted of undeclared work."
                ),
            ],
            sections=[
                Section(
                    heading="What the certificate certifies, and what it contains",
                    paragraphs=[
                        "URSSAF issues the certificate to a business or self-employed "
                        "person that has paid its contributions when due, or holds and "
                        "honours a payment plan, or formally disputes the amount. It is "
                        "downloaded from the business's online account — urssaf.fr, or "
                        "autoentrepreneur.urssaf.fr for a micro-entrepreneur — and is "
                        "valid for six months.",
                        "The document identifies the business (name, SIRET, address), "
                        "states its issue date and validity period and, for an employer, "
                        "the number of employees and the total remuneration declared. It "
                        "carries a fifteen-character security code: that code is what "
                        "makes verification possible.",
                    ],
                ),
                Section(
                    heading="What the law requires of the client",
                    paragraphs=[
                        "For any contract worth at least €5,000 excluding VAT, the client "
                        "must obtain the vigilance certificate at signature, then every "
                        "six months until the work is complete (French labour code, "
                        "articles L8222-1 and following, D8222-5). A proof of "
                        "registration comes with it: a K or Kbis extract, proof of entry "
                        "in the National Business Register, or a quote, advertising "
                        "document or business letter showing the name, address and "
                        "registration number.",
                        "The stakes are not administrative. If the subcontractor is "
                        "convicted of undeclared labour and these checks were not made, "
                        "the client is jointly liable for its unpaid taxes, "
                        "contributions and wages. A forged certificate accepted without "
                        "checking protects against nothing.",
                    ],
                ),
                Section(
                    heading="The security code: the check that matters",
                    paragraphs=[
                        "URSSAF runs a public <a href=\"https://www.urssaf.fr/accueil/"
                        "outils-documentation/outils/verification-attestation.html\">"
                        "certificate verification tool</a>. Enter the security code "
                        "exactly as printed — fifteen characters, no spaces. If URSSAF "
                        "does not recognise it, it answers that the code matches no "
                        "certificate currently in force: the code was miscopied, the "
                        "certificate has expired, or it was altered or fabricated.",
                        "If the code is recognised, URSSAF displays the details of the "
                        "certificate it actually issued: the company name (\"identification "
                        "du diffuseur\"), the SIRET of each establishment, the document's "
                        "certification date and the last period analysed. Compare them line "
                        "by line with the document you received: a fraudster can paste "
                        "another company's genuine code onto a certificate fabricated in "
                        "their own name — the code passes, the comparison does not.",
                    ],
                ),
                Section(
                    heading="Signs of a forgery in the document itself",
                    bullets=[
                        "A <strong>validity period</strong> that is not six months, an "
                        "issue date later than the letter it came with, or an "
                        "\"up to date\" certificate that is eight months old.",
                        "An <strong>inconsistent headcount</strong>: the subcontractor "
                        "promises thirty people on site, the certificate declares two "
                        "employees.",
                        "A <strong>SIRET with a wrong check digit</strong>, or one that "
                        "does not match the Kbis and the invoices.",
                        "A <strong>security code</strong> that is not fifteen characters, "
                        "contains spaces, or appears identically on two certificates "
                        "with different dates.",
                        "<strong>Traces of PDF editing</strong>: a different font on a "
                        "date or figure, a white rectangle, a revision added after "
                        "creation, editor metadata — see <a href=\"/en/guides/"
                        "how-to-tell-if-a-pdf-was-modified\">the guide on modified "
                        "PDFs</a>.",
                    ],
                ),
                Section(
                    heading="Cross-check with the rest of the file",
                    paragraphs=[
                        "The certificate never comes alone. The SIRET must be the one on "
                        "the <a href=\"/en/guides/how-to-verify-a-kbis-extract\">Kbis "
                        "extract</a> and the invoices; the bank details must be in the "
                        "same company name — <a href=\"/en/guides/"
                        "supplier-bank-detail-change-fraud\">supplier impersonation "
                        "fraud</a> often starts with a flawless onboarding file. And do "
                        "not confuse the vigilance certificate with the tax-compliance "
                        "certificate issued by the tax administration: two documents, "
                        "two issuers, two checks.",
                    ],
                ),
                Section(
                    heading="What a valid certificate does not prove",
                    paragraphs=[
                        "That a business is up to date with its contributions today says "
                        "nothing about its solvency tomorrow, nor about who is actually "
                        "writing to you in its name. The certificate expires in six "
                        "months: put the renewal in the contract's follow-up rather than "
                        "relying on the subcontractor to remember. TrustyFile examines "
                        "the file — revisions, edits, SIRET and VAT check digits; the "
                        "security code is verified on urssaf.fr, and nothing replaces "
                        "that step.",
                    ],
                ),
            ],
            faq=[
                (
                    "How do I verify an URSSAF vigilance certificate?",
                    "Enter its security code (15 characters, no spaces) in URSSAF's "
                    "verification tool, then compare the company name, SIRET and dates "
                    "displayed with the document you received.",
                ),
                (
                    "How long is a vigilance certificate valid?",
                    "Six months. The client must ask for a new one every six months "
                    "until the contract is completed.",
                ),
                (
                    "What is the difference with the tax-compliance certificate?",
                    "The vigilance certificate comes from URSSAF and covers social "
                    "contributions; the tax-compliance certificate comes from the tax "
                    "administration. Two documents, two issuers, two checks.",
                ),
            ],
        ),
        # The method page — see its French counterpart for why it exists.
        Guide(
            slug="how-trustyfile-works",
            audience="method",
            counterpart="comment-fonctionne-trustyfile",
            published="2026-11-11",
            modified="2026-12-14",
            title="How TrustyFile works: method and limits",
            description=(
                "What TrustyFile checks in a PDF, how the evidence becomes a trust "
                "score, what it cannot prove, and what happens to your documents."
            ),
            heading="How TrustyFile analyses a document",
            intro=(
                "TrustyFile is a free tool that looks for the technical traces of "
                "forgery in a PDF. It does not read the document the way a person "
                "does: it examines how the file was made, then weighs the evidence "
                "it finds. This page describes the method, and above all its limits."
            ),
            key_points=[
                (
                    "TrustyFile examines a PDF with more than a dozen modules: "
                    "metadata, revisions, fonts, covered or invisible text, images, "
                    "the producing software's fingerprint, arithmetic, company "
                    "identifiers and 2D-Doc codes."
                ),
                (
                    "Every anomaly becomes a weighted piece of evidence; together they "
                    "give a score from 0 to 100 and a risk level, with an explanation "
                    "for each finding."
                ),
                (
                    "A document with nothing to examine, such as a flattened scan, is "
                    "marked \"unverifiable\" instead of receiving a good score by "
                    "default."
                ),
                (
                    "A high score means few signs of manipulation, not certain "
                    "authenticity; only a valid 2D-Doc signature proves the data it "
                    "covers is genuine."
                ),
            ],
            sections=[
                Section(
                    heading="What gets examined",
                    paragraphs=[
                        "The uploaded file goes through more than a dozen detection "
                        "modules, each one specialised in one kind of trace:",
                    ],
                    bullets=[
                        "<strong>Metadata</strong>: producing software, creation and "
                        "modification dates, a pass through an online converter.",
                        "<strong>PDF structure</strong>: incremental revisions, deleted "
                        "objects still present, JavaScript, digital signatures.",
                        "<strong>Producer fingerprint</strong>: the way the file is "
                        "written, byte by byte, which gives away a forged or stripped "
                        "Producer field.",
                        "<strong>Text</strong>: a font change mid-line, text covered by "
                        "a rectangle, invisible text that contradicts what is shown.",
                        "<strong>Images</strong>: pasted blocks, resolution breaks, EXIF "
                        "metadata, error level analysis (ELA) on edited areas.",
                        "<strong>Content</strong>: impossible dates, inconsistent "
                        "amounts, pay slip arithmetic, e-invoice totals compared with "
                        "their XML.",
                        "<strong>Identifiers</strong>: SIREN, SIRET, VAT and IBAN check "
                        "digits, the company's existence in the French INSEE register.",
                        "<strong>Official codes</strong>: 2D-Doc decoded and its "
                        "signature verified, the MRZ of digital identity documents.",
                    ],
                ),
                Section(
                    heading="Weighed evidence, not a checklist",
                    paragraphs=[
                        "Every anomaly becomes a piece of evidence, weighted by its "
                        "strength: a font changed in the middle of a word weighs more "
                        "than a pass through an online compressor. The evidence is "
                        "combined into a score from 0 to 100 and a risk level (low, "
                        "medium, high or critical).",
                        "The type of document matters too. TrustyFile recognises an "
                        "invoice, a pay slip, an identity document, and does not read "
                        "a clue the same way everywhere: what is normal for a kind of "
                        "document must not count against it.",
                        "The results page explains each finding in one sentence and "
                        "outlines, on the document preview, the area it concerns.",
                    ],
                ),
                Section(
                    heading="Knowing when to say \"unverifiable\"",
                    paragraphs=[
                        "A flattened scan or a photo has no text layer, no fonts and "
                        "no history: most checks have nothing to examine. Finding no "
                        "anomaly then proves nothing, and TrustyFile shows "
                        "\"unverifiable\", with no score, rather than a good score by "
                        "default. Asking for the original PDF makes verification "
                        "possible.",
                    ],
                ),
                Section(
                    heading="The one check that proves: the 2D-Doc signature",
                    paragraphs=[
                        "All the clues above make forgery more or less likely. A "
                        "cryptographic signature is different in kind: when a document "
                        "carries a 2D-Doc code, TrustyFile verifies its ECDSA "
                        "signature offline, with the certificates published by the "
                        "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">French ANTS</a>. A valid signature establishes that the data in "
                        "the code is the issuer's. The "
                        '<a href="/en/guides/2d-doc-verifying-official-documents">2D-Doc '
                        "guide</a> details what that proves, and what it does not.",
                    ],
                ),
                Section(
                    heading="What TrustyFile cannot do",
                    bullets=[
                        "Certify that a document is genuine: a high score means few "
                        "signs of manipulation, nothing more.",
                        "Reliably detect a forgery built from scratch with the "
                        "original software: it may leave no editing trace at all.",
                        "Tell who owns a bank account, or whether the person sending "
                        "a document is who they claim to be.",
                        "Replace checking with the issuer: SVAIR for a French tax "
                        "notice, the URSSAF security code for a vigilance certificate, "
                        "a call to the supplier for a change of bank details.",
                    ],
                ),
                Section(
                    heading="What happens to your documents",
                    paragraphs=[
                        "The file is analysed, then deleted. The results page is kept "
                        "in memory only, and disappears after fifteen minutes without "
                        "being viewed, one hour at most. Only the file's hash and the "
                        "company identifiers (SIRET, VAT) may be sent to outside "
                        "services (VirusTotal, INSEE, VIES) to check them.",
                        "The analysis on the site is free, with no sign-up. It is also "
                        'available through the <a href="/api/docs">API</a>, with a key: '
                        "POST /api/v1/analyze returns the same JSON report as the "
                        "results page.",
                    ],
                ),
            ],
            faq=[
                (
                    "Is TrustyFile reliable?",
                    "TrustyFile finds the technical traces of editing and explains "
                    "each one. It certifies nothing: a high score means few signs of "
                    "manipulation, a low score deserves a manual check, and a document "
                    "with no usable signal is marked unverifiable. A valid 2D-Doc "
                    "signature is the only result that proves the data it covers is "
                    "genuine.",
                ),
                (
                    "Does TrustyFile keep my documents?",
                    "No. The file is analysed, then deleted; the result stays in "
                    "memory for fifteen minutes without being viewed, one hour at most.",
                ),
                (
                    "Can TrustyFile be used through an API?",
                    "Yes, with an API key: ask for one at contact@trustyfile.com. "
                    "POST /api/v1/analyze takes a PDF and returns the analysis "
                    "report as JSON, the same as the results-page download. Each key "
                    "has a monthly quota of analyses. The documentation is at "
                    "trustyfile.com/api/docs.",
                ),
            ],
        ),
    ],
}


# --- Rendering ---------------------------------------------------------------

# --- Checker tools -----------------------------------------------------------

TOOLS: dict[str, list[Tool]] = {
    "fr": [
        Tool(
            slug="verifier-un-iban",
            guides=["detecter-un-faux-rib", "fraude-au-faux-fournisseur-changement-de-rib"],
            kind="iban",
            counterpart="iban-checker",
            title="Vérifier un IBAN : clé de contrôle et clé RIB",
            description=(
                "Vérifiez gratuitement la clé de contrôle d'un IBAN (mod 97), sa "
                "longueur selon le pays et la clé RIB d'un IBAN français. Le calcul "
                "reste dans votre navigateur."
            ),
            heading="Vérifier un IBAN",
            intro=(
                "Collez un IBAN pour contrôler sa clé (mod 97), sa longueur pour le "
                "pays et, pour un IBAN français, la clé RIB. Tout se calcule dans "
                "votre navigateur : le numéro n'est envoyé nulle part."
            ),
            placeholder="FR76 3000 6000 0112 3456 7890 189",
            sections=[
                Section(
                    "Ce que ce contrôle prouve",
                    paragraphs=[
                        "Un IBAN porte deux chiffres de contrôle (positions 3 et 4) "
                        "calculés à partir de tout le reste. Si la clé est valide, le "
                        "numéro est bien formé : une faute de frappe, deux chiffres "
                        "inversés ou un numéro inventé au hasard échouent dans la "
                        "quasi-totalité des cas.",
                        "Pour un IBAN français, l'outil vérifie aussi la clé RIB (les "
                        "deux derniers chiffres), un second contrôle indépendant hérité "
                        "du relevé d'identité bancaire.",
                    ],
                ),
                Section(
                    "Ce qu'il ne prouve pas",
                    paragraphs=[
                        "Que le compte existe, qu'il est ouvert, ou qu'il appartient à "
                        "l'entreprise dont le nom figure sur la facture. La fraude au "
                        "faux fournisseur — un e-mail annonçant un « changement de "
                        "coordonnées bancaires » — utilise des IBAN parfaitement "
                        "valides : le compte est simplement celui du fraudeur.",
                        "La seule vérification qui vaille avant de payer sur un nouvel "
                        "IBAN : rappeler le fournisseur à un numéro que vous connaissiez "
                        "déjà, jamais celui indiqué dans le message.",
                    ],
                    bullets=[
                        '<a href="/guides/detecter-un-faux-rib">Détecter un faux RIB ou '
                        "un IBAN falsifié</a> : les indices à chercher dans le document "
                        "lui-même.",
                    ],
                ),
                Section(
                    "Comment lire le résultat",
                    bullets=[
                        "Clé valide, longueur conforme : le numéro est bien formé — rien "
                        "de plus.",
                        "Clé invalide : recopiez le numéro depuis le document original ; "
                        "si l'erreur persiste, le RIB a été mal saisi ou trafiqué.",
                        "Longueur inhabituelle : chaque pays fixe une longueur (27 "
                        "caractères en France, 22 en Allemagne, 16 en Belgique) ; un "
                        "écart signale un caractère perdu ou ajouté.",
                    ],
                ),
                Section(
                    "L'algorithme, en quatre étapes (ISO 13616)",
                    bullets=[
                        "Déplacer les quatre premiers caractères (pays et clé) à la fin.",
                        "Remplacer chaque lettre par un nombre : A = 10, B = 11 … Z = 35.",
                        "Calculer le reste de la division du grand nombre obtenu par 97.",
                        "Le reste doit valoir 1. Pour un IBAN français, la clé RIB doit "
                        "valoir 97 moins le reste de « banque, guichet, compte » × 100 "
                        "divisé par 97.",
                    ],
                ),
                Section(
                    "Vérifier toute la facture, pas seulement l'IBAN",
                    paragraphs=[
                        "TrustyFile fait ce contrôle sur les IBAN trouvés dans un PDF, "
                        "puis cherche ce qu'un IBAN valide ne dira jamais : un montant "
                        "recouvert, une révision ajoutée après coup, un texte masqué, un "
                        "identifiant d'entreprise inconnu du registre.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="calculer-une-cle-rib",
            guides=["detecter-un-faux-rib", "verifier-un-releve-bancaire"],
            kind="rib",
            counterpart="rib-key-calculator",
            modified="2026-11-11",
            title="Calculer une clé RIB et vérifier un RIB",
            description=(
                "Calculez la clé d'un RIB à partir du code banque, du guichet et du "
                "compte, ou vérifiez un RIB complet et obtenez son IBAN. Gratuit, "
                "dans votre navigateur."
            ),
            heading="Calculer une clé RIB",
            intro=(
                "Saisissez le code banque, le code guichet et le numéro de compte "
                "pour obtenir la clé RIB, ou un RIB complet pour la vérifier. "
                "L'outil donne aussi l'IBAN français correspondant. Tout se calcule "
                "dans votre navigateur : le numéro n'est envoyé nulle part."
            ),
            placeholder="30006 00001 12345678901 89",
            sections=[
                Section(
                    "Les quatre parties d'un RIB",
                    bullets=[
                        "<strong>Code banque</strong> (5 chiffres) : l'établissement, "
                        "par exemple 30006 pour l'exemple ci-dessus.",
                        "<strong>Code guichet</strong> (5 chiffres) : l'agence qui "
                        "tient le compte.",
                        "<strong>Numéro de compte</strong> (11 caractères) : des "
                        "chiffres, parfois des lettres.",
                        "<strong>Clé RIB</strong> (2 chiffres) : calculée à partir "
                        "des trois autres, elle détecte une faute de frappe.",
                    ],
                ),
                Section(
                    "Comment la clé est calculée",
                    bullets=[
                        "Remplacer chaque lettre du numéro de compte par un chiffre : "
                        "A et J valent 1, B, K et S valent 2, C, L et T valent 3, et "
                        "ainsi de suite jusqu'à I, R et Z qui valent 9.",
                        "Accoler banque, guichet et compte en un nombre de 21 "
                        "chiffres, puis le multiplier par 100.",
                        "Calculer le reste de la division par 97.",
                        "La clé vaut 97 moins ce reste. Exemple : 30006 00001 "
                        "12345678901 donne la clé 89.",
                    ],
                ),
                Section(
                    "Ce que la clé prouve, et ce qu'elle ne prouve pas",
                    paragraphs=[
                        "Une clé valide signifie que le RIB est bien formé : un "
                        "chiffre mal recopié ou deux chiffres inversés la font "
                        "presque toujours échouer.",
                        "Elle ne dit pas si le compte existe, ni à qui il "
                        "appartient. Un faux RIB envoyé par un escroc a une clé "
                        "parfaitement valide : c'est simplement son compte à lui. "
                        "Avant un premier virement vers un nouveau RIB, confirmez-le "
                        "par téléphone à un numéro que vous connaissiez déjà.",
                    ],
                    bullets=[
                        '<a href="/guides/detecter-un-faux-rib">Détecter un faux RIB</a> : '
                        "les indices à chercher dans le document lui-même.",
                        '<a href="/outils/verifier-un-iban">Vérifier un IBAN</a> : si vous '
                        "avez l'IBAN plutôt que le RIB.",
                    ],
                ),
                Section(
                    "RIB et IBAN : le même compte",
                    paragraphs=[
                        "L'IBAN français reprend le RIB en entier, précédé de FR et "
                        "de deux chiffres de contrôle propres à l'IBAN : FR76 3000 "
                        "6000 0112 3456 7890 189 contient le RIB 30006 00001 "
                        "12345678901 89. Les deux contrôles sont indépendants : un "
                        "IBAN peut avoir une clé IBAN juste et une clé RIB fausse.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="verifier-un-siret",
            guides=["verifier-une-facture-falsifiee", "verifier-un-extrait-kbis", "verifier-une-attestation-de-vigilance-urssaf"],
            kind="siret",
            counterpart="siret-checker",
            title="Vérifier un SIRET : clé de Luhn et exception La Poste",
            description=(
                "Vérifiez la clé d'un numéro SIRET (14 chiffres, formule de Luhn), y "
                "compris la règle spécifique aux établissements de La Poste. Calcul "
                "local, sans envoi."
            ),
            heading="Vérifier un SIRET",
            intro=(
                "Collez un SIRET : l'outil contrôle ses 14 chiffres avec la formule de "
                "Luhn et applique la règle particulière des établissements de La "
                "Poste. Le numéro reste dans votre navigateur."
            ),
            placeholder="552 081 317 66522",
            sections=[
                Section(
                    "SIRET, SIREN, NIC",
                    paragraphs=[
                        "Le SIRET identifie un établissement : les 9 chiffres du SIREN "
                        "(l'entreprise) suivis des 5 chiffres du NIC (l'établissement). "
                        "Une même entreprise a autant de SIRET que de sites.",
                    ],
                ),
                Section(
                    "Ce que ce contrôle prouve",
                    paragraphs=[
                        "Que le numéro est bien formé : le dernier chiffre est une clé "
                        "de Luhn calculée sur les treize autres. Une faute de frappe ou "
                        "un numéro inventé échouent.",
                    ],
                ),
                Section(
                    "Ce qu'il ne prouve pas",
                    paragraphs=[
                        "Que l'entreprise existe, qu'elle est active, ou qu'elle porte "
                        "le nom indiqué sur le document. Pour cela il faut interroger le "
                        'registre : l\'<a href="https://annuaire-entreprises.data.gouv.fr/">'
                        "Annuaire des entreprises</a> (gratuit, officiel) donne la raison "
                        "sociale, l'adresse et l'état de l'établissement. TrustyFile "
                        "effectue cette interrogation automatiquement lors de l'analyse "
                        "d'un document.",
                    ],
                ),
                Section(
                    "L'exception La Poste",
                    paragraphs=[
                        "La Poste (SIREN 356 000 000) compte tant d'établissements que "
                        "l'INSEE lui a attribué sa propre règle : seul le siège "
                        "(356 000 000 00048) suit la formule de Luhn ; pour tout autre "
                        "SIRET de La Poste, la somme des 14 chiffres doit être un "
                        "multiple de 5. Un vérificateur qui l'ignore déclare fausses "
                        "toutes les factures de La Poste.",
                    ],
                ),
                Section(
                    "La formule de Luhn",
                    bullets=[
                        "Doubler un chiffre sur deux, en commençant par le premier.",
                        "Si un chiffre doublé dépasse 9, lui retirer 9.",
                        "Additionner les 14 chiffres obtenus.",
                        "Le total doit être un multiple de 10.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="verifier-un-siren",
            guides=["verifier-un-extrait-kbis", "verifier-une-facture-falsifiee"],
            kind="siren",
            counterpart="siren-checker",
            title="Vérifier un SIREN et retrouver le numéro de TVA",
            description=(
                "Vérifiez la clé de Luhn d'un numéro SIREN (9 chiffres) et obtenez le "
                "numéro de TVA intracommunautaire correspondant. Calcul dans votre "
                "navigateur, sans envoi."
            ),
            heading="Vérifier un SIREN",
            intro=(
                "Collez un SIREN : l'outil contrôle ses 9 chiffres avec la formule de "
                "Luhn et calcule le numéro de TVA intracommunautaire attendu (FR, clé, "
                "SIREN). Le numéro reste dans votre navigateur."
            ),
            placeholder="552 081 317",
            sections=[
                Section(
                    "Ce que ce contrôle prouve",
                    paragraphs=[
                        "Que le numéro est bien formé : le neuvième chiffre est une clé "
                        "de Luhn calculée sur les huit autres. Une faute de frappe ou un "
                        "numéro inventé échouent.",
                    ],
                ),
                Section(
                    "Ce qu'il ne prouve pas",
                    paragraphs=[
                        "Que l'entreprise existe ou qu'elle porte le nom indiqué. "
                        'L\'<a href="https://annuaire-entreprises.data.gouv.fr/">Annuaire '
                        "des entreprises</a> répond à cette question gratuitement ; "
                        "TrustyFile l'interroge automatiquement pendant l'analyse d'un "
                        "document.",
                    ],
                ),
                Section(
                    "Du SIREN au numéro de TVA",
                    paragraphs=[
                        "En France, le numéro de TVA intracommunautaire dérive du "
                        "SIREN : FR, une clé à deux chiffres, puis le SIREN. La clé vaut "
                        "(12 + 3 × (SIREN modulo 97)) modulo 97. Un numéro de TVA dont "
                        "la clé ne correspond pas au SIREN imprimé à côté est un signal "
                        "d'alerte fort — l'une des incohérences que TrustyFile recherche "
                        "dans une facture.",
                    ],
                ),
                Section(
                    "La formule de Luhn",
                    bullets=[
                        "Doubler un chiffre sur deux, en commençant par le deuxième.",
                        "Si un chiffre doublé dépasse 9, lui retirer 9.",
                        "Additionner les 9 chiffres obtenus.",
                        "Le total doit être un multiple de 10.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="verifier-un-numero-de-tva",
            guides=["verifier-une-facture-falsifiee", "verifier-un-extrait-kbis"],
            kind="vat",
            counterpart="vat-number-checker",
            title="Vérifier un numéro de TVA intracommunautaire français",
            description=(
                "Vérifiez la clé d'un numéro de TVA français (FR + clé + SIREN) et sa "
                "cohérence avec le SIREN. Calcul local, sans envoi ; pour l'existence "
                "du numéro, VIES."
            ),
            heading="Vérifier un numéro de TVA intracommunautaire",
            intro=(
                "Collez un numéro de TVA français : l'outil vérifie que la clé à deux "
                "chiffres correspond bien au SIREN qui la suit, et que ce SIREN est "
                "lui-même bien formé. Tout se calcule dans votre navigateur : le numéro "
                "n'est envoyé nulle part."
            ),
            placeholder="FR03 552 081 317",
            sections=[
                Section(
                    "Ce que ce contrôle prouve",
                    paragraphs=[
                        "Qu'un numéro de TVA français est cohérent avec lui-même : la clé "
                        "se calcule à partir du SIREN — (12 + 3 × (SIREN modulo 97)) "
                        "modulo 97 — et le SIREN porte sa propre clé de Luhn. Un numéro "
                        "recopié avec une faute, ou inventé pour habiller une fausse "
                        "facture, échoue presque toujours.",
                        "Sur une facture, le numéro de TVA doit correspondre au SIRET "
                        "imprimé à côté : les neuf premiers chiffres du SIRET sont le "
                        "SIREN qui suit la clé. Un écart entre les deux est l'une des "
                        "incohérences les plus parlantes, et l'une de celles que "
                        "TrustyFile recherche dans un document.",
                    ],
                ),
                Section(
                    "Ce qu'il ne prouve pas",
                    paragraphs=[
                        "Que le numéro est attribué, actif et enregistré pour les "
                        "échanges intracommunautaires. Seule la base "
                        '<a href="https://ec.europa.eu/taxation_customs/vies/">VIES</a> '
                        "de la Commission européenne répond à cette question, en "
                        "interrogeant l'administration fiscale du pays. Une entreprise "
                        "française en franchise en base de TVA peut n'avoir aucun numéro "
                        "intracommunautaire tout en étant parfaitement réelle.",
                        "Certains numéros français ont une clé qui contient des lettres, "
                        "calculée selon un autre algorithme : cet outil les signale comme "
                        "hors de son périmètre plutôt que de les valider ou de les "
                        "rejeter à tort.",
                    ],
                ),
                Section(
                    "Comment lire le résultat",
                    bullets=[
                        "Clé valide : le numéro est cohérent. Comparez-le au SIRET de la "
                        "facture et, pour un nouveau fournisseur, vérifiez-le dans VIES.",
                        "Clé invalide, SIREN bien formé : la clé attendue est affichée. "
                        "Une seule faute de frappe suffit à l'expliquer — un numéro "
                        "fabriqué aussi.",
                        "SIREN invalide : le cœur du numéro est faux ; recopiez-le depuis "
                        "le document original avant de conclure.",
                    ],
                ),
                Section(
                    "Vérifier toute la facture, pas seulement le numéro de TVA",
                    paragraphs=[
                        "TrustyFile fait ce contrôle sur les numéros trouvés dans un PDF, "
                        "confronte la TVA au SIRET, interroge le registre des entreprises, "
                        "puis cherche ce qu'un numéro cohérent ne dira jamais : un montant "
                        "recouvert, une révision ajoutée après coup, un texte masqué.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="verifier-un-numero-de-securite-sociale",
            guides=["verifier-un-bulletin-de-salaire", "verifier-un-justificatif-de-domicile"],
            kind="nir",
            counterpart="french-social-security-number-checker",
            title="Calcul et vérification de la clé NIR (sécurité sociale)",
            description=(
                "Calculez ou vérifiez la clé d'un numéro de sécurité sociale (NIR) : "
                "13 chiffres, Corse 2A/2B comprise. Gratuit, le numéro reste dans "
                "votre navigateur."
            ),
            heading="Vérifier un numéro de sécurité sociale",
            intro=(
                "Collez un numéro de sécurité sociale tel qu'il figure sur un bulletin "
                "de salaire ou une attestation : l'outil recalcule sa clé à deux "
                "chiffres et décode ce que les 13 premiers chiffres disent. Sans la "
                "clé, il la calcule à partir des 13 premiers caractères. Il s'agit "
                "d'une donnée personnelle : tout se calcule dans votre navigateur, "
                "le numéro n'est envoyé nulle part."
            ),
            placeholder="1 85 05 78 006 084 91",
            sections=[
                Section(
                    "Ce que ce contrôle prouve",
                    paragraphs=[
                        "Que le numéro est bien formé. Les deux derniers chiffres sont une "
                        "clé calculée sur les treize autres : 97 moins le reste de leur "
                        "division par 97 — pour la Corse, 2A compte pour 19 et 2B pour 18. "
                        "Un chiffre mal recopié, deux chiffres inversés ou un numéro tapé "
                        "au hasard échouent dans la quasi-totalité des cas.",
                    ],
                ),
                Section(
                    "Ce qu'il ne prouve pas",
                    paragraphs=[
                        "Que le numéro a été attribué, ni qu'il appartient à la personne "
                        "nommée sur le document. Le répertoire national (RNIPP, tenu par "
                        "l'Insee) n'est pas consultable par le public ; seuls les "
                        "organismes de protection sociale et, via la déclaration sociale "
                        "nominative, les employeurs y ont accès. Les générateurs de faux "
                        "bulletins de salaire calculent une clé correcte : une clé valide "
                        "ne vaut donc pas authentification. Ce sont les autres indices du "
                        "<a href=\"/guides/verifier-un-bulletin-de-salaire\">guide sur les "
                        "bulletins de salaire</a> qui font la différence.",
                    ],
                ),
                Section(
                    "Comment lire le numéro",
                    bullets=[
                        "<strong>1er chiffre</strong> : sexe (1 homme, 2 femme). 3, 4, 7 "
                        "ou 8 signalent un numéro provisoire.",
                        "<strong>Chiffres 2 à 5</strong> : année puis mois de naissance. Un "
                        "mois de 20, ou de 30 à 99, correspond à une date incomplète ou à "
                        "un cas particulier, pas à une erreur.",
                        "<strong>Chiffres 6 et 7</strong> : département de naissance (2A ou "
                        "2B pour la Corse, 99 pour une naissance à l'étranger — les trois "
                        "chiffres suivants donnent alors le pays).",
                        "<strong>Chiffres 8 à 10</strong> : commune (ou pays), puis "
                        "<strong>11 à 13</strong> : numéro d'ordre dans le registre.",
                        "<strong>Clé</strong> : les deux derniers chiffres, recalculés ici.",
                    ],
                ),
                Section(
                    "Recouper avec le document",
                    paragraphs=[
                        "Sur un bulletin de salaire, le sexe et l'année de naissance décodés "
                        "doivent correspondre à la personne ; un numéro « féminin » sur le "
                        "bulletin d'un homme, ou une année de naissance incompatible avec "
                        "l'âge annoncé, trahit un modèle rempli à la hâte. Le numéro doit "
                        "aussi être identique d'un bulletin à l'autre et sur l'attestation "
                        "employeur.",
                    ],
                ),
                Section(
                    "Vérifier tout le bulletin, pas seulement le numéro",
                    paragraphs=[
                        "TrustyFile examine le fichier PDF dans son ensemble : révisions "
                        "successives, texte recouvert, polices incohérentes, métadonnées de "
                        "générateur en ligne, cohérence des montants. Un faux bulletin "
                        "moderne a presque toujours une clé NIR valide et presque toujours "
                        "l'un de ces autres défauts.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="verifier-une-mrz",
            guides=["verifier-une-carte-d-identite", "reperer-un-faux-dossier-de-location"],
            kind="mrz",
            counterpart="mrz-checker",
            modified="2026-11-11",
            title="Vérifier et calculer la MRZ d'un passeport ou d'une carte",
            description=(
                "Contrôlez gratuitement chaque chiffre de contrôle de la MRZ d'un "
                "passeport ou d'une carte d'identité, ancienne ou nouvelle, et voyez "
                "celui attendu."
            ),
            heading="Vérifier une MRZ",
            intro=(
                "Collez les lignes de la bande MRZ, la zone de caractères "
                "<code>&lt;&lt;&lt;</code> en bas d'un passeport ou au dos d'une "
                "carte d'identité. L'outil reconnaît le format et vérifie chaque "
                "chiffre de contrôle. Tout se calcule dans votre navigateur : rien "
                "n'est envoyé nulle part."
            ),
            placeholder=(
                "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
                "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
            ),
            sections=[
                Section(
                    "Qu'est-ce que la MRZ ?",
                    paragraphs=[
                        "La MRZ (machine readable zone, zone de lecture "
                        "automatique) reprend les informations essentielles du "
                        "document sous une forme lisible par les machines : type de "
                        "document, pays, nom, numéro, date de naissance, sexe, date "
                        "d'expiration. Son format est fixé par la norme "
                        "internationale OACI 9303.",
                        "Plusieurs champs sont suivis d'un chiffre de contrôle "
                        "calculé à partir de ce champ, et un dernier chiffre "
                        "contrôle l'ensemble. Une erreur de recopie ou une "
                        "modification maladroite les fait échouer.",
                    ],
                ),
                Section(
                    "Les formats reconnus",
                    bullets=[
                        "<strong>Passeport</strong> : 2 lignes de 44 caractères.",
                        "<strong>Carte d'identité française depuis 2021</strong>, et "
                        "la plupart des cartes européennes : 3 lignes de 30 "
                        "caractères.",
                        "<strong>Carte d'identité française de 1988 à 2021</strong> : "
                        "2 lignes de 36 caractères, dans un format propre à la "
                        "France.",
                        "<strong>Autres documents à 2 lignes de 36 caractères</strong> "
                        "(format OACI TD2).",
                    ],
                ),
                Section(
                    "Le calcul d'un chiffre de contrôle",
                    bullets=[
                        "Chaque caractère reçoit une valeur : les chiffres gardent la "
                        "leur, A vaut 10, B 11 … Z 35, et le chevron &lt; vaut 0.",
                        "On multiplie ces valeurs, dans l'ordre, par 7, 3, 1, 7, 3, "
                        "1…",
                        "Le chiffre de contrôle est le dernier chiffre de la somme "
                        "(le reste de la division par 10).",
                    ],
                ),
                Section(
                    "Ce que le contrôle prouve, et ce qu'il ne prouve pas",
                    paragraphs=[
                        "Des chiffres faux sur un document numérique sont un signal "
                        "fort : la MRZ a été mal recopiée ou modifiée. Sur une photo "
                        "ou un scan, vérifiez d'abord que vous avez bien lu chaque "
                        "caractère, car un 0 et un O, ou un 8 et un B, se confondent "
                        "facilement.",
                        "Des chiffres justes ne prouvent pas que le document est "
                        "authentique : l'algorithme est public. Le contrôle le plus "
                        "utile consiste à comparer la MRZ avec la partie imprimée : "
                        "nom, date de naissance et date d'expiration doivent être "
                        "identiques. Un faussaire qui modifie le nom ou la date "
                        "imprimés oublie souvent la MRZ.",
                    ],
                    bullets=[
                        '<a href="/guides/verifier-une-carte-d-identite">Vérifier une '
                        "carte d'identité ou un passeport</a> : tous les contrôles, "
                        "MRZ comprise.",
                    ],
                ),
            ],
        ),
    ],
    "en": [
        Tool(
            slug="iban-checker",
            guides=["how-to-spot-a-fake-iban", "supplier-bank-detail-change-fraud"],
            kind="iban",
            counterpart="verifier-un-iban",
            title="IBAN checker: validate the check digits and the length",
            description=(
                "Free IBAN checker: validates the mod-97 check digits, the expected "
                "length for the country and, for French IBANs, the RIB key. "
                "Everything runs in your browser."
            ),
            heading="Check an IBAN",
            intro=(
                "Paste an IBAN to validate its check digits (mod 97), its length for "
                "the country and, for a French IBAN, the RIB key. Everything is "
                "computed in your browser: the number is sent nowhere."
            ),
            placeholder="GB82 WEST 1234 5698 7654 32",
            sections=[
                Section(
                    "What this check proves",
                    paragraphs=[
                        "An IBAN carries two check digits (positions 3 and 4) computed "
                        "from everything else. If they validate, the number is "
                        "well-formed: a typo, two swapped digits or a number made up at "
                        "random fail almost every time.",
                        "For a French IBAN the tool also verifies the RIB key (the last "
                        "two digits), a second, independent check inherited from the "
                        "French bank account statement.",
                    ],
                ),
                Section(
                    "What it does not prove",
                    paragraphs=[
                        "That the account exists, is open, or belongs to the company "
                        "named on the invoice. Vendor-impersonation fraud — an e-mail "
                        "announcing “new bank details” — uses perfectly valid IBANs: "
                        "the account simply belongs to the fraudster.",
                        "The only check that matters before paying a new IBAN: call the "
                        "supplier on a number you already had, never the one in the "
                        "message.",
                    ],
                    bullets=[
                        '<a href="/en/guides/how-to-spot-a-fake-iban">How to spot a fake '
                        "IBAN on an invoice</a>: the signals to look for in the document "
                        "itself.",
                    ],
                ),
                Section(
                    "How to read the result",
                    bullets=[
                        "Valid check digits, expected length: the number is well-formed "
                        "— nothing more.",
                        "Invalid check digits: copy the number again from the original "
                        "document; if it still fails, the IBAN was mistyped or tampered "
                        "with.",
                        "Unusual length: every country fixes one (27 characters in "
                        "France, 22 in Germany and the UK, 16 in Belgium); a mismatch "
                        "means a character was lost or added.",
                    ],
                ),
                Section(
                    "The algorithm in four steps (ISO 13616)",
                    bullets=[
                        "Move the first four characters (country and check digits) to the end.",
                        "Replace every letter with a number: A = 10, B = 11 … Z = 35.",
                        "Take the remainder of the resulting large number divided by 97.",
                        "The remainder must be 1. For a French IBAN, the RIB key must "
                        "equal 97 minus the remainder of “bank, branch, account” × 100 "
                        "divided by 97.",
                    ],
                ),
                Section(
                    "Check the whole invoice, not only the IBAN",
                    paragraphs=[
                        "TrustyFile runs this check on the IBANs found in a PDF, then "
                        "looks for what a valid IBAN will never tell you: a covered "
                        "amount, a revision added afterwards, hidden text, a company "
                        "identifier the registry does not know.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="rib-key-calculator",
            guides=["how-to-spot-a-fake-iban", "how-to-verify-a-bank-statement"],
            kind="rib",
            counterpart="calculer-une-cle-rib",
            modified="2026-11-11",
            title="French RIB Key Calculator and RIB Checker",
            description=(
                "Compute the key of a French RIB from its bank, branch and account "
                "codes, or check a full RIB and get its IBAN. Free; the calculation "
                "stays in your browser."
            ),
            heading="French RIB key calculator",
            intro=(
                "Enter the bank code, branch code and account number to get the RIB "
                "key, or a full RIB to check it. The tool also gives the matching "
                "French IBAN. Everything runs in your browser: the number is sent "
                "nowhere."
            ),
            placeholder="30006 00001 12345678901 89",
            sections=[
                Section(
                    "The four parts of a RIB",
                    paragraphs=[
                        "A RIB (relevé d'identité bancaire) is the French "
                        "bank-details slip. It predates the IBAN and lives on "
                        "inside it.",
                    ],
                    bullets=[
                        "<strong>Bank code</strong> (5 digits): the bank, e.g. "
                        "30006 in the example above.",
                        "<strong>Branch code</strong> (5 digits): the branch "
                        "holding the account.",
                        "<strong>Account number</strong> (11 characters): digits, "
                        "sometimes letters.",
                        "<strong>RIB key</strong> (2 digits): computed from the "
                        "other three, it catches typing mistakes.",
                    ],
                ),
                Section(
                    "How the key is computed",
                    bullets=[
                        "Replace each letter in the account number with a digit: A "
                        "and J are 1, B, K and S are 2, C, L and T are 3, and so on "
                        "up to I, R and Z, which are 9.",
                        "Join bank, branch and account into a 21-digit number, then "
                        "multiply it by 100.",
                        "Take the remainder of the division by 97.",
                        "The key is 97 minus that remainder. Example: 30006 00001 "
                        "12345678901 gives the key 89.",
                    ],
                ),
                Section(
                    "What the key proves, and what it does not",
                    paragraphs=[
                        "A valid key means the RIB is well-formed: one mistyped "
                        "digit or two swapped digits almost always break it.",
                        "It says nothing about whether the account exists or whose "
                        "it is. A fake RIB sent by a fraudster has a perfectly "
                        "valid key: the account is simply theirs. Before a first "
                        "payment to new bank details, confirm them by phone on a "
                        "number you already knew.",
                    ],
                    bullets=[
                        '<a href="/en/guides/how-to-spot-a-fake-iban">How to spot a fake '
                        "IBAN</a>: the tells to look for in the document itself.",
                        '<a href="/en/tools/iban-checker">IBAN checker</a>: if you have '
                        "the IBAN rather than the RIB.",
                    ],
                ),
                Section(
                    "RIB and IBAN: the same account",
                    paragraphs=[
                        "A French IBAN contains the whole RIB, preceded by FR and "
                        "two IBAN check digits: FR76 3000 6000 0112 3456 7890 189 "
                        "contains the RIB 30006 00001 12345678901 89. The two checks "
                        "are independent: an IBAN can pass its own check and still "
                        "carry a wrong RIB key.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="siret-checker",
            guides=["how-to-spot-a-tampered-invoice", "how-to-verify-a-kbis-extract", "how-to-verify-an-urssaf-vigilance-certificate"],
            kind="siret",
            counterpart="verifier-un-siret",
            title="SIRET checker: Luhn check digit and the La Poste rule",
            description=(
                "Free SIRET checker: validates the 14-digit French establishment "
                "number with the Luhn formula, including the rule for La Poste "
                "establishments. Runs locally."
            ),
            heading="Check a SIRET",
            intro=(
                "Paste a SIRET: the tool validates its 14 digits with the Luhn formula "
                "and applies the special rule for La Poste establishments. The number "
                "stays in your browser."
            ),
            placeholder="552 081 317 66522",
            sections=[
                Section(
                    "SIRET, SIREN, NIC",
                    paragraphs=[
                        "A SIRET identifies an establishment: the 9 digits of the SIREN "
                        "(the company) followed by the 5 digits of the NIC (the site). "
                        "One company has as many SIRETs as it has sites.",
                    ],
                ),
                Section(
                    "What this check proves",
                    paragraphs=[
                        "That the number is well-formed: the last digit is a Luhn check "
                        "digit computed from the other thirteen. A typo or a made-up "
                        "number fails.",
                    ],
                ),
                Section(
                    "What it does not prove",
                    paragraphs=[
                        "That the company exists, is active, or bears the name printed "
                        "on the document. For that you need the registry: the official, "
                        'free <a href="https://annuaire-entreprises.data.gouv.fr/">Annuaire '
                        "des entreprises</a> returns the legal name, address and status "
                        "of the establishment. TrustyFile queries it automatically while "
                        "analysing a document.",
                    ],
                ),
                Section(
                    "The La Poste exception",
                    paragraphs=[
                        "La Poste (SIREN 356 000 000) has so many establishments that "
                        "INSEE gave it a rule of its own: only the head office "
                        "(356 000 000 00048) follows Luhn; for any other La Poste SIRET "
                        "the sum of the 14 digits must be a multiple of 5. A checker "
                        "that ignores this calls every La Poste invoice a forgery.",
                    ],
                ),
                Section(
                    "The Luhn formula",
                    bullets=[
                        "Double every other digit, starting with the first.",
                        "If a doubled digit exceeds 9, subtract 9.",
                        "Add up the 14 resulting digits.",
                        "The total must be a multiple of 10.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="siren-checker",
            guides=["how-to-verify-a-kbis-extract", "how-to-spot-a-tampered-invoice"],
            kind="siren",
            counterpart="verifier-un-siren",
            title="SIREN checker: Luhn check and matching French VAT number",
            description=(
                "Free SIREN checker: validates the 9-digit company number with the "
                "Luhn formula and derives its intra-EU VAT number. Runs in your "
                "browser; nothing is sent."
            ),
            heading="Check a SIREN",
            intro=(
                "Paste a SIREN: the tool validates its 9 digits with the Luhn formula "
                "and derives the intra-EU VAT number to expect (FR, key, SIREN). The "
                "number stays in your browser."
            ),
            placeholder="552 081 317",
            sections=[
                Section(
                    "What this check proves",
                    paragraphs=[
                        "That the number is well-formed: the ninth digit is a Luhn check "
                        "digit computed from the other eight. A typo or a made-up number "
                        "fails.",
                    ],
                ),
                Section(
                    "What it does not prove",
                    paragraphs=[
                        "That the company exists or bears the name shown. The "
                        '<a href="https://annuaire-entreprises.data.gouv.fr/">Annuaire des '
                        "entreprises</a> answers that for free; TrustyFile queries it "
                        "automatically while analysing a document.",
                    ],
                ),
                Section(
                    "From SIREN to VAT number",
                    paragraphs=[
                        "In France the intra-EU VAT number derives from the SIREN: FR, "
                        "a two-digit key, then the SIREN. The key is (12 + 3 × (SIREN "
                        "mod 97)) mod 97. A VAT number whose key does not match the "
                        "SIREN printed next to it is a strong warning sign — one of the "
                        "inconsistencies TrustyFile looks for in an invoice.",
                    ],
                ),
                Section(
                    "The Luhn formula",
                    bullets=[
                        "Double every other digit, starting with the second.",
                        "If a doubled digit exceeds 9, subtract 9.",
                        "Add up the 9 resulting digits.",
                        "The total must be a multiple of 10.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="vat-number-checker",
            guides=["how-to-spot-a-tampered-invoice", "how-to-verify-a-kbis-extract"],
            kind="vat",
            counterpart="verifier-un-numero-de-tva",
            title="French VAT number checker: key and SIREN consistency",
            description=(
                "Free French VAT number checker: validates the two-digit key against "
                "the SIREN and the SIREN's own Luhn digit. Runs in your browser; use "
                "VIES for registration."
            ),
            heading="Check a French VAT number",
            intro=(
                "Paste a French intra-EU VAT number: the tool checks that its two-digit "
                "key matches the SIREN that follows, and that the SIREN is itself "
                "well-formed. Everything runs in your browser: the number is not sent "
                "anywhere."
            ),
            placeholder="FR03 552 081 317",
            sections=[
                Section(
                    "What this check proves",
                    paragraphs=[
                        "That a French VAT number is self-consistent: the key is computed "
                        "from the SIREN — (12 + 3 × (SIREN mod 97)) mod 97 — and the "
                        "SIREN carries its own Luhn digit. A number copied with a typo, "
                        "or invented to dress up a fake invoice, almost always fails.",
                        "On an invoice the VAT number must match the SIRET printed next "
                        "to it: the first nine digits of the SIRET are the SIREN that "
                        "follows the key. A gap between the two is one of the most "
                        "telling inconsistencies, and one TrustyFile looks for in a "
                        "document.",
                    ],
                ),
                Section(
                    "What it does not prove",
                    paragraphs=[
                        "That the number is assigned, active and registered for intra-EU "
                        "trade. Only the European Commission's "
                        '<a href="https://ec.europa.eu/taxation_customs/vies/">VIES</a> '
                        "database answers that, by querying the country's tax "
                        "administration. A French business under the VAT exemption "
                        "threshold may have no intra-EU number at all and still be "
                        "perfectly real.",
                        "Some French numbers have a key containing letters, computed with "
                        "a different algorithm: this tool reports them as out of scope "
                        "rather than validating or rejecting them wrongly.",
                    ],
                ),
                Section(
                    "How to read the result",
                    bullets=[
                        "Key valid: the number is consistent. Compare it with the SIRET "
                        "on the invoice and, for a new supplier, look it up in VIES.",
                        "Key invalid, SIREN well-formed: the expected key is shown. A "
                        "single typo explains it — so does a fabricated number.",
                        "SIREN invalid: the core of the number is wrong; copy it again "
                        "from the original document before concluding.",
                    ],
                ),
                Section(
                    "Check the whole invoice, not just the VAT number",
                    paragraphs=[
                        "TrustyFile runs this check on the numbers found in a PDF, matches "
                        "the VAT number against the SIRET, queries the company register, "
                        "then looks for what a consistent number will never reveal: a "
                        "covered amount, a revision added afterwards, hidden text.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="french-social-security-number-checker",
            guides=["how-to-verify-a-pay-slip", "how-to-verify-a-proof-of-address"],
            kind="nir",
            counterpart="verifier-un-numero-de-securite-sociale",
            title="French NIR Key Calculator and Checker (Social Security)",
            description=(
                "Compute or check the two-digit key of a French social security number "
                "(NIR), Corsica's 2A/2B included. Free; the number stays in your "
                "browser."
            ),
            heading="Check a French social security number",
            intro=(
                "Paste a French social security number as printed on a pay slip or a "
                "certificate: the tool recomputes its two-digit key and decodes what the "
                "first 13 digits say. Without the key, it computes it from the first 13 "
                "characters. This is personal data: everything is computed in "
                "your browser and the number is not sent anywhere."
            ),
            placeholder="1 85 05 78 006 084 91",
            sections=[
                Section(
                    "What this check proves",
                    paragraphs=[
                        "That the number is well-formed. The last two digits are a key "
                        "computed from the other thirteen: 97 minus the remainder of their "
                        "division by 97 — for Corsica, 2A counts as 19 and 2B as 18. A "
                        "miscopied digit, two swapped digits or a number typed at random "
                        "fail in almost every case.",
                    ],
                ),
                Section(
                    "What it does not prove",
                    paragraphs=[
                        "That the number was ever assigned, or that it belongs to the "
                        "person named on the document. The national register (RNIPP, kept "
                        "by INSEE) is not open to the public; only social-protection "
                        "bodies and, through payroll declarations, employers can query it. "
                        "Fake pay-slip generators compute a correct key, so a valid key is "
                        "no authentication. The other signals in the "
                        "<a href=\"/en/guides/how-to-verify-a-pay-slip\">pay-slip guide</a> "
                        "are what make the difference.",
                    ],
                ),
                Section(
                    "How to read the number",
                    bullets=[
                        "<strong>1st digit</strong>: sex (1 male, 2 female). 3, 4, 7 or 8 "
                        "mark a provisional number.",
                        "<strong>Digits 2 to 5</strong>: year then month of birth. A month "
                        "of 20, or 30 to 99, means an incomplete date or a special case, "
                        "not an error.",
                        "<strong>Digits 6 and 7</strong>: département of birth (2A or 2B "
                        "for Corsica, 99 for a birth abroad — the next three digits then "
                        "give the country).",
                        "<strong>Digits 8 to 10</strong>: municipality (or country), then "
                        "<strong>11 to 13</strong>: order number in the register.",
                        "<strong>Key</strong>: the last two digits, recomputed here.",
                    ],
                ),
                Section(
                    "Cross-check with the document",
                    paragraphs=[
                        "On a pay slip, the decoded sex and birth year must match the "
                        "person; a \"female\" number on a man's pay slip, or a birth year "
                        "incompatible with the stated age, betrays a template filled in a "
                        "hurry. The number must also be identical from one pay slip to the "
                        "next and on the employer's certificate.",
                    ],
                ),
                Section(
                    "Check the whole pay slip, not just the number",
                    paragraphs=[
                        "TrustyFile examines the PDF as a whole: successive revisions, "
                        "covered text, inconsistent fonts, online-generator metadata, "
                        "arithmetic consistency. A modern fake pay slip almost always has a "
                        "valid NIR key — and almost always one of these other defects.",
                    ],
                ),
            ],
        ),
        Tool(
            slug="mrz-checker",
            guides=["how-to-verify-an-id-card-or-passport", "how-to-spot-a-fake-rental-application"],
            kind="mrz",
            counterpart="verifier-une-mrz",
            modified="2026-11-11",
            title="MRZ Checker and Check Digit Calculator (Passport, ID)",
            description=(
                "Free MRZ checker for passports and ID cards: each check digit is "
                "recomputed and the expected one shown. Nothing leaves your browser."
            ),
            heading="MRZ checker",
            intro=(
                "Paste the lines of the MRZ, the band of <code>&lt;&lt;&lt;</code> "
                "characters at the bottom of a passport or on the back of an ID "
                "card. The tool recognises the format and checks every check digit. "
                "Everything runs in your browser: nothing is sent anywhere."
            ),
            placeholder=(
                "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
                "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
            ),
            sections=[
                Section(
                    "What is the MRZ?",
                    paragraphs=[
                        "The MRZ (machine readable zone) repeats the document's key "
                        "data in a form machines can read: document type, country, "
                        "name, number, date of birth, sex, expiry date. Its format "
                        "is set by the international standard ICAO 9303.",
                        "Several fields are followed by a check digit computed from "
                        "that field, and a final digit checks the whole. A copying "
                        "mistake or a clumsy edit breaks them.",
                    ],
                ),
                Section(
                    "Supported formats",
                    bullets=[
                        "<strong>Passport</strong>: 2 lines of 44 characters.",
                        "<strong>French ID card since 2021</strong>, and most "
                        "European ID cards: 3 lines of 30 characters.",
                        "<strong>French ID card issued 1988-2021</strong>: 2 lines of "
                        "36 characters, in a France-specific layout.",
                        "<strong>Other documents with 2 lines of 36 characters</strong> "
                        "(ICAO TD2).",
                    ],
                ),
                Section(
                    "How a check digit is computed",
                    bullets=[
                        "Each character gets a value: digits keep theirs, A is 10, B "
                        "11 … Z 35, and the &lt; chevron is 0.",
                        "Multiply those values, in order, by 7, 3, 1, 7, 3, 1…",
                        "The check digit is the last digit of the sum (the remainder "
                        "of the division by 10).",
                    ],
                ),
                Section(
                    "What the check proves, and what it does not",
                    paragraphs=[
                        "Wrong digits on a digital document are a strong signal: the "
                        "MRZ was mistyped or edited. On a photo or a scan, first make "
                        "sure you read every character right: 0 and O, or 8 and B, "
                        "are easy to confuse.",
                        "Right digits do not prove the document is genuine: the "
                        "algorithm is public. The most useful check is to compare "
                        "the MRZ with the printed part: name, date of birth and "
                        "expiry date must match. A forger who edits the printed name "
                        "or date often forgets the MRZ.",
                    ],
                    bullets=[
                        '<a href="/en/guides/how-to-verify-an-id-card-or-passport">How to '
                        "verify an ID card or passport</a>: every check, the MRZ "
                        "included.",
                    ],
                ),
            ],
        ),
    ],
}
