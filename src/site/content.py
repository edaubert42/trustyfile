"""
What the site's pages share: constants, the data classes, per-language chrome.

The content itself is plain data too: `src/site/guides/` and `src/site/tools/`,
one module per page. No rendering here. It is read by the renderer and by the
results page (`src/web/views/links.py`), which links a finding to the guide or
tool that explains it. Keeping the data apart from the renderer is what lets
the app read a slug without importing the HTML templating.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY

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
    """One <h2> block: a heading plus its paragraphs, optional table and bullets.

    `table` is `(headers, rows)`: `headers` are plain strings (escaped on render),
    each cell of `rows` is an HTML fragment like `paragraphs` and `bullets`.
    """

    heading: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    table: tuple[tuple[str, ...], list[tuple[str, ...]]] | None = None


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
    related: list[str] = field(default_factory=list)
    document_type: str = ""
    scanner: bool = False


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
    key_points: list[str] = field(default_factory=list)
    faq: list[tuple[str, str]] = field(default_factory=list)


# --- Per-language chrome -----------------------------------------------------
# Everything that wraps the content: labels, the index page, the back link.

CHROME = {
    "fr": {
        "lang": "fr",
        "locale": "fr_FR",
        "app_url": SITE + "/",
        "index_path": "/guides/",
        "guides_path": "/guides",
        "index_title": "Guides - Vérifier un document PDF | trustyfile",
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
            "trustyfile effectue ces contrôles automatiquement et gratuitement."
        ),
        "cta": "Analyser un document gratuitement",
        "nav_guides": "Guides",
        "read_more": "Lire le guide",
        "toc": "Sommaire",
        "related": "Autres guides",
        "updated": "Mis à jour le {date}",
        "key_points": "En bref",
        "guide_check_prompt": "Vous avez ce document en PDF ?",
        "guide_check_cta": "Analyser le fichier gratuitement",
        # The method page (Organization.publishingPrinciples on the landing).
        "method_slug": "comment-fonctionne-trustyfile",
        # Landing page metadata (<head> only). The page itself is rendered by
        # the web app, see landing_head_args() and src/web/pages/landing.py.
        "landing_path": "/",
        "landing_title": "Détecteur de faux documents PDF gratuit en ligne | trustyfile",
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
        "landing_og_image_alt": "trustyfile — détecteur de fraude documentaire",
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
        "tool_privacy_pdfmeta": (
            "L'inspection se fait dans votre navigateur : votre PDF n'est envoyé "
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
            "format_nif": "Format inattendu : un numéro fiscal français compte 13 chiffres commençant par 0, 1, 2 ou 3 (ou les 10 premiers chiffres pour calculer la clé).",
            "valid_nif": "Clé de contrôle valide (modulo 511)",
            "invalid_nif": "Clé de contrôle invalide : les trois derniers chiffres ne correspondent pas aux dix premiers",
            "computed_nif": "Clé fiscale calculée : {key}",
            "nif_key_expected": "Clé attendue pour ces 10 chiffres : {expected}",
            "reminder_nif": "Une clé modulo 511 valide prouve seulement que le numéro fiscal est bien formé — pas que l'avis d'imposition est authentique. Contrôlez-le sur le service SVAIR d'impots.gouv.fr ou via son code 2D-Doc.",
            "format_ics": "Format inattendu : un ICS SEPA commence par 2 lettres (pays), 2 chiffres (clé), 3 caractères de code activité (souvent ZZZ) et 1 à 28 caractères d'identifiant national.",
            "valid_ics": "Clé de contrôle valide (ISO 7064 mod 97)",
            "invalid_ics": "Clé de contrôle invalide : cet Identifiant Créancier SEPA comporte une erreur ou a été inventé",
            "ics_parts": "Pays {country} · Code activité {code} · Identifiant national {id}",
            "ics_key_expected": "Clé attendue pour cet identifiant : {expected}",
            "reminder_ics": "Une clé valide prouve seulement que l'ICS est bien formé — pas que le créancier existe ni que le prélèvement SEPA est autorisé.",
            "format_pdfmeta": "Fichier non reconnu : sélectionnez un véritable fichier PDF (en-tête %PDF-1.x ou %PDF-2.x).",
            "valid_pdfmeta": "Métadonnées lues — aucune alerte basique détectée",
            "invalid_pdfmeta": "Impossible de lire les métadonnées de ce fichier PDF",
            "warn_pdfmeta": "Points d'attention détectés dans les métadonnées ou révisions",
            "pdfmeta_no_file": "Sélectionnez d'abord un fichier PDF sur votre appareil.",
            "pdfmeta_file": "Fichier : {name} · PDF {version} · {kb} Ko",
            "pdfmeta_revisions_ok": "Révisions (%%EOF) : {n} (enregistrement unique)",
            "pdfmeta_revisions_warn": "Révisions (%%EOF) : {n} — le PDF contient des mises à jour incrémentales",
            "pdfmeta_producer": "Logiciel producteur (Producer) : {value}",
            "pdfmeta_creator": "Application créatrice (Creator) : {value}",
            "pdfmeta_editor_warn": "Éditeur ou convertisseur en ligne détecté : {editor}",
            "pdfmeta_created": "Date de création : {value}",
            "pdfmeta_modified": "Date de modification : {value}",
            "pdfmeta_dates_warn": "Écart supérieur à 1 heure entre création et modification",
            "pdfmeta_author": "Auteur : {value}",
            "pdfmeta_title": "Titre : {value}",
            "pdfmeta_empty_meta": "Aucun champ Info ou XMP non compressé trouvé dans ce fichier",
            "pdfmeta_signed_yes": "Signature numérique détectée (/ByteRange + /Sig)",
            "pdfmeta_signed_no": "Aucune signature numérique détectée",
            "pdfmeta_encrypted": "Fichier chiffré (/Encrypt) : certains champs peuvent être illisibles localement",
            "reminder_pdfmeta": "Cet inspecteur lit uniquement les métadonnées brutes dans votre navigateur. Pour détecter texte recouvert, changements de police, révisions avant/après et 2D-Doc, lancez une analyse complète avec trustyfile.",
            "reminder": "Une clé valide prouve seulement que le numéro est bien formé — pas que le compte ou l'entreprise existe, ni qu'il appartient à l'émetteur du document.",
        },
        # FAQ shown on the guides index (visible to everyone, hence eligible
        # for FAQPage structured data). Moved here from the crawler-only page.
        "faq_heading": "Questions fréquentes",
        "faq": [
            (
                "Comment fonctionne trustyfile ?",
                "Déposez un PDF : il est analysé automatiquement par plus d'une "
                "dizaine de modules de détection, et chaque indice trouvé est versé "
                "dans un registre de preuves qui produit un score de confiance de 0 "
                "à 100, accompagné de la liste des anomalies et de leur explication.",
            ),
            (
                "Que vérifie trustyfile exactement ?",
                "Les métadonnées du PDF (logiciel producteur, dates, convertisseurs en "
                "ligne), la cohérence des dates et des montants, les polices, les images "
                "embarquées (collages, EXIF), la structure interne du "
                "fichier (révisions successives, objets supprimés, JavaScript), le texte "
                "masqué ou recouvert, les codes 2D-Doc et leur signature, et les "
                "identifiants d'entreprise (SIRET, SIREN, TVA, IBAN).",
            ),
            (
                "Est-ce que trustyfile stocke mes documents ?",
                "Non. Votre document est analysé, puis n'est pas conservé. Seuls le "
                "hash du fichier et les identifiants d'entreprise (SIRET, TVA) peuvent "
                "être envoyés à des API externes (VirusTotal, INSEE, VIES) pour "
                "vérifier le document.",
            ),
            (
                "trustyfile peut-il certifier qu'un document est authentique ?",
                "Non. trustyfile est un outil d'aide à la décision, pas une autorité de "
                "certification : il calcule un score de risque à partir d'indices "
                "techniques. Un score élevé signale peu de traces de manipulation mais "
                "ne prouve pas l'authenticité ; un score bas mérite une vérification "
                "manuelle. Un document scanné puis aplati fournit peu de signal : dans ce "
                "cas trustyfile le déclare non vérifiable plutôt que de le noter "
                "favorablement par défaut.",
            ),
            (
                "trustyfile est-il gratuit ?",
                f"Oui : {FREE_PER_DAY} PDF par jour sans inscription, {ACCOUNT_PER_DAY} avec un compte gratuit.",
            ),
            (
                "Quels formats et quelles limites ?",
                "Uniquement des fichiers PDF, jusqu'à 10 Mo et 20 pages.",
            ),
        ],
        "landing_faq": [
            (
                "Quels documents PDF trustyfile permet-il de vérifier ?",
                "trustyfile analyse les factures (y compris Factur-X), les bulletins de "
                "salaire, les relevés bancaires, les RIB, les avis d'imposition, les "
                "justificatifs de domicile, les extraits Kbis, les attestations Urssaf et "
                "les copies numériques de pièces d'identité, jusqu'à 10 Mo et 20 pages.",
            ),
            (
                "Comment trustyfile détecte-t-il qu'un PDF a été modifié ?",
                "L'analyse combine dix-huit modules techniques : révisions incrémentales et "
                "comparaison avant/après, empreinte du logiciel producteur, polices changées "
                "en milieu de ligne, texte recouvert ou invisible, cohérence des calculs, "
                "clés SIRET/TVA/IBAN, signatures électroniques PAdES et codes 2D-Doc.",
            ),
            (
                "Mes documents sont-ils conservés après l'analyse ?",
                "Non. Le PDF est analysé puis effacé, et la page de résultats expire en "
                "mémoire après quinze minutes sans consultation (une heure au plus). Avec un "
                "compte gratuit, seuls le rapport JSON chiffré et une vignette de 160 px sont "
                "gardés 1 jour par défaut, ou 0 jour si vous désactivez l'historique.",
            ),
            (
                "Combien d'analyses gratuites peut-on faire par jour ?",
                f"{FREE_PER_DAY} PDF par jour est gratuit sans inscription, et {ACCOUNT_PER_DAY} PDF par jour "
                "avec un compte gratuit sans mot de passe (sur le site comme via l'API ou le "
                "serveur MCP). Les outils de vérification IBAN, SIRET, SIREN, TVA, NIR et MRZ "
                "sont illimités dans le navigateur.",
            ),
        ],
    },
    "en": {
        "lang": "en",
        "locale": "en_US",
        "app_url": SITE + "/en",
        "index_path": "/en/guides/",
        "guides_path": "/en/guides",
        "index_title": "Guides - How to verify a PDF document | trustyfile",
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
            "trustyfile runs these checks automatically and for free."
        ),
        "cta": "Analyse a document for free",
        "nav_guides": "Guides",
        "read_more": "Read the guide",
        "toc": "Contents",
        "related": "More guides",
        "updated": "Updated {date}",
        "key_points": "In short",
        "guide_check_prompt": "Have this document as a PDF?",
        "guide_check_cta": "Analyse the file for free",
        "method_slug": "how-trustyfile-works",
        "landing_path": "/en",
        "landing_title": "Fake Document Detector: Free PDF Fraud Check | trustyfile",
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
        "landing_og_image_alt": "trustyfile — document fraud detection",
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
        "tool_privacy_pdfmeta": (
            "The inspection runs in your browser: your PDF is not sent "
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
            "format_nif": "Unexpected format: a French tax number has 13 digits starting with 0, 1, 2 or 3 (or enter the first 10 digits to compute the control key).",
            "valid_nif": "Check key valid (modulo 511)",
            "invalid_nif": "Check key invalid: the last three digits do not match the first ten",
            "computed_nif": "Computed tax number key: {key}",
            "nif_key_expected": "Expected key for these 10 digits: {expected}",
            "reminder_nif": "A valid modulo-511 key only proves the tax number is well-formed — not that the tax notice is genuine. Verify the notice on impots.gouv.fr (SVAIR) or via its 2D-Doc barcode.",
            "format_ics": "Unexpected format: a SEPA Creditor Identifier starts with 2 letters (country), 2 check digits, a 3-character business code (often ZZZ) and 1 to 28 national ID characters.",
            "valid_ics": "Check digits valid (ISO 7064 mod 97)",
            "invalid_ics": "Check digits invalid: this SEPA Creditor Identifier has a typo or was made up",
            "ics_parts": "Country {country} · Business code {code} · National ID {id}",
            "ics_key_expected": "Expected check digits for this identifier: {expected}",
            "reminder_ics": "Valid check digits only prove the ICS is well-formed — not that the creditor exists or that a SEPA direct debit is authorised.",
            "format_pdfmeta": "Unrecognised file: select a genuine PDF file (%PDF-1.x or %PDF-2.x header).",
            "valid_pdfmeta": "Metadata read — no basic warning detected",
            "invalid_pdfmeta": "Could not read metadata from this PDF file",
            "warn_pdfmeta": "Warning signals found in PDF metadata or revisions",
            "pdfmeta_no_file": "Select a PDF file from your device first.",
            "pdfmeta_file": "File: {name} · PDF {version} · {kb} KB",
            "pdfmeta_revisions_ok": "Revisions (%%EOF): {n} (single save)",
            "pdfmeta_revisions_warn": "Revisions (%%EOF): {n} — incremental updates present",
            "pdfmeta_producer": "Producer software: {value}",
            "pdfmeta_creator": "Creator tool: {value}",
            "pdfmeta_editor_warn": "Online PDF editor or converter detected: {editor}",
            "pdfmeta_created": "Creation date: {value}",
            "pdfmeta_modified": "Modification date: {value}",
            "pdfmeta_dates_warn": "Modification date is more than 1 hour after creation",
            "pdfmeta_author": "Author: {value}",
            "pdfmeta_title": "Title: {value}",
            "pdfmeta_empty_meta": "No uncompressed Info or XMP metadata fields found in this file",
            "pdfmeta_signed_yes": "Digital signature markers detected (/ByteRange + /Sig)",
            "pdfmeta_signed_no": "No digital signature detected",
            "pdfmeta_encrypted": "Encrypted PDF (/Encrypt): some fields may be unreadable locally",
            "reminder_pdfmeta": "This inspector reads raw metadata locally in your browser only. To detect covered text, mid-line font switches, revision diffs and 2D-Doc signatures, run a full trustyfile analysis.",
            "reminder": "A valid check digit only proves the number is well-formed — not that the account or company exists, nor that it belongs to whoever issued the document.",
        },
        "faq_heading": "Frequently asked questions",
        "faq": [
            (
                "How does trustyfile work?",
                "Upload a PDF: it is analysed automatically by more than a dozen "
                "detection modules, and every signal found goes into an evidence ledger "
                "that produces a trust score from 0 to 100, with the list of anomalies "
                "and an explanation of each.",
            ),
            (
                "What exactly does trustyfile check?",
                "PDF metadata (producer software, dates, online converters), date and "
                "amount consistency, fonts, embedded images (pasting, EXIF), "
                "the file's internal structure (successive revisions, deleted objects, "
                "JavaScript), hidden or covered text, 2D-Doc barcodes and their "
                "signature, and company identifiers (SIRET, SIREN, VAT, IBAN).",
            ),
            (
                "Does trustyfile store my documents?",
                "No. Your document is analysed, then not retained. Only the file hash "
                "and company identifiers (SIRET, VAT) may be sent to external APIs "
                "(VirusTotal, INSEE, VIES) to verify the document.",
            ),
            (
                "Can trustyfile certify that a document is authentic?",
                "No. trustyfile is a decision-support tool, not a certification "
                "authority: it computes a risk score from technical indicators. A high "
                "score means few signs of manipulation but does not prove authenticity; "
                "a low score deserves a manual check. A scanned, flattened document "
                "yields little signal: in that case trustyfile reports it as "
                "unverifiable rather than scoring it well by default.",
            ),
            (
                "Is trustyfile free?",
                f"Yes: {FREE_PER_DAY} PDF a day with no registration, {ACCOUNT_PER_DAY} with a free account.",
            ),
            (
                "Which formats and limits?",
                "PDF files only, up to 10 MB and 20 pages.",
            ),
        ],
        "landing_faq": [
            (
                "Which PDF documents can trustyfile check?",
                "trustyfile analyses invoices (including e-invoices with embedded XML), pay "
                "slips, bank statements, bank-detail slips (RIB/IBAN), French tax notices, "
                "proofs of address, Kbis company extracts, URSSAF certificates and digital ID "
                "copies, up to 10 MB and 20 pages.",
            ),
            (
                "How does trustyfile detect whether a PDF was edited?",
                "Eighteen technical modules inspect the file itself: incremental revisions and "
                "before/after diffs, producer software fingerprints, mid-line font switches, "
                "covered or invisible text, arithmetic consistency, company and IBAN check "
                "digits, offline PAdES signatures and French 2D-Doc barcodes.",
            ),
            (
                "Are my uploaded documents kept after the check?",
                "No. The PDF is analysed and deleted, and the results page expires from memory "
                "after fifteen minutes unread (one hour at most). With a free account, only the "
                "encrypted JSON report and a 160 px thumbnail are kept for 1 day by default, or "
                "not at all if you switch history off.",
            ),
            (
                "How many PDFs can I check for free each day?",
                f"{FREE_PER_DAY} PDF a day is free with no sign-up, and {ACCOUNT_PER_DAY} PDFs a day with a "
                "passwordless free account (shared across the website, the JSON API and the MCP "
                "server). The browser-side IBAN, SIRET, SIREN, VAT, NIR and MRZ checkers have no "
                "daily limit.",
            ),
        ],
    },
}
