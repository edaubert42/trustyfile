"""The French tax number (NIF / SPI) checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-un-numero-fiscal",
    guides=["verifier-un-avis-d-imposition", "reperer-un-faux-dossier-de-location"],
    kind="nif",
    counterpart="french-tax-number-checker",
    modified="2026-12-30",
    title="Vérifier un numéro fiscal (NIF / SPI) et sa clé",
    description=(
        "Vérifiez gratuitement la clé de contrôle d'un numéro fiscal "
        "français à 13 chiffres (modulo 511), ou calculez-la sur 10 chiffres "
        "dans votre navigateur."
    ),
    heading="Vérifier un numéro fiscal français",
    intro=(
        "Collez un numéro fiscal de référence (SPI, 13 chiffres) pour "
        "contrôler ses trois derniers chiffres, ou les 10 premiers chiffres "
        "pour calculer la clé. Ce numéro figure en haut à gauche d'un avis "
        "d'imposition. Tout se calcule dans votre navigateur : rien n'est "
        "envoyé nulle part."
    ),
    placeholder="30 23 217 600 053",
    key_points=[
        "Un numéro fiscal français (NIF ou SPI) compte 13 chiffres commençant par 0, 1, 2 ou 3, dont les 3 derniers forment une clé calculée par le reste de la division des 10 premiers par 511.",
        "Une clé invalide trahit une erreur de saisie ou un numéro inventé ; une clé valide ne prouve jamais à elle seule que l'avis d'imposition est authentique.",
        "Pour vérifier l'existence et les montants d'un avis d'impôt, contrôlez le numéro fiscal et la référence de l'avis sur le service officiel SVAIR ou lisez le code 2D-Doc du document.",
    ],
    sections=[
        Section(
            "Ce que ce contrôle prouve",
            paragraphs=[
                "Le numéro fiscal français (NIF, aussi appelé numéro SPI) "
                "commence par 0, 1, 2 ou 3 et comporte 13 chiffres : 10 chiffres "
                "d'identifiant suivis d'une clé de 3 chiffres. Si la clé "
                "correspond au reste de la division des 10 premiers chiffres "
                "par 511, le numéro est mathématiquement cohérent.",
                "Un chiffre mal recopié, une inversion ou un numéro tapé au "
                "hasard échouent presque à chaque fois. Saisir uniquement les "
                "10 premiers chiffres permet aussi de recalculer la clé attendue.",
            ],
        ),
        Section(
            "Ce qu'il ne prouve pas",
            paragraphs=[
                "Qu'un foyer fiscal correspond réellement à ce numéro, ni que "
                "les revenus affichés sur l'avis d'imposition sont vrais. La "
                "règle modulo 511 est publique : un document retouché peut "
                "conserver un vrai numéro fiscal tout en gonflant le revenu "
                "fiscal de référence.",
                "Pour authentifier un avis d'imposition, recoupez le numéro "
                "fiscal et la référence de l'avis sur le "
                '<a href="https://www.impots.gouv.fr/verifavis2-api/front" '
                'rel="noopener noreferrer" target="_blank">service officiel '
                "SVAIR d'impots.gouv.fr</a>, et vérifiez la signature du "
                '<a href="/guides/2d-doc-verifier-un-document-officiel">code '
                "2D-Doc</a> imprimé sur la page.",
            ],
            bullets=[
                '<a href="/guides/verifier-un-avis-d-imposition">Vérifier un '
                "avis d'imposition</a> : SVAIR, 2D-Doc et cohérence du dossier.",
                '<a href="/guides/reperer-un-faux-dossier-de-location">Repérer '
                "un faux dossier de location</a> : les points de contrôle entre "
                "avis d'impôt, fiches de paie et justificatif de domicile.",
            ],
        ),
        Section(
            "Comment la clé modulo 511 est calculée",
            paragraphs=[
                "La structure du NIF français est publiée dans le "
                '<a href="https://ec.europa.eu/taxation_customs/tin/#/tin-country" '
                'rel="noopener noreferrer" target="_blank">référentiel des '
                "numéros d'identification fiscale de la Commission "
                "européenne</a>.",
            ],
            bullets=[
                "Retirer les espaces, points et tirets : il doit rester 13 "
                "chiffres (ou 10 pour calculer la clé), commençant par 0, 1, 2 "
                "ou 3.",
                "Prendre le nombre formé par les 10 premiers chiffres.",
                "Calculer le reste de sa division entière par 511, complété à "
                "gauche par des zéros sur 3 chiffres.",
                "Exemple : 3023217600 divisé par 511 laisse un reste de 53, "
                "soit la clé 053 et le numéro complet 30 23 217 600 053.",
            ],
        ),
        Section(
            "Vérifier tout l'avis d'imposition, pas seulement le numéro",
            paragraphs=[
                "trustyfile vérifie automatiquement la clé du numéro fiscal "
                "extrait d'un PDF, décode le code 2D-Doc et sa signature "
                "cryptographique, et inspecte la structure du fichier "
                "(révisions, texte recouvert, polices, métadonnées) pour "
                "repérer une retouche des montants.",
            ],
        ),
    ],
    faq=[
        (
            "Où trouver le numéro fiscal sur un avis d'imposition ?",
            "Le numéro fiscal (13 chiffres) apparaît en haut à gauche de la "
            "première page de l'avis d'impôt sur le revenu, dans le cadre "
            "« Vos références », juste au-dessus de la référence de l'avis.",
        ),
        (
            "Un numéro fiscal valide suffit-il à prouver qu'un avis est authentique ?",
            "Non. La formule modulo 511 détecte une faute de frappe ou un "
            "numéro inventé, mais pas un revenu modifié sur un vrai avis. "
            "Vérifiez toujours le document sur le service SVAIR "
            "d'impots.gouv.fr ou via son code 2D-Doc.",
        ),
        (
            "Mon numéro fiscal est-il envoyé sur un serveur ?",
            "Non. Le calcul du reste modulo 511 s'exécute entièrement en "
            "JavaScript dans votre navigateur et aucune donnée n'est transmise.",
        ),
    ],
)

EN = Tool(
    slug="french-tax-number-checker",
    guides=["how-to-verify-a-french-tax-notice", "how-to-spot-a-fake-rental-application"],
    kind="nif",
    counterpart="verifier-un-numero-fiscal",
    modified="2026-12-30",
    title="French Tax Number Checker (NIF / SPI Modulo 511)",
    description=(
        "Check the 3-digit modulo-511 control key of a 13-digit French tax "
        "number (NIF / SPI), or compute it from the first 10 digits right in "
        "your browser."
    ),
    heading="Check a French tax number",
    intro=(
        "Paste a 13-digit French tax identification number (numéro fiscal / "
        "SPI) to check its last three digits, or paste the first 10 digits to "
        "compute the control key. It appears in the top-left corner of a "
        "French tax notice. Everything runs in your browser: nothing is sent "
        "anywhere."
    ),
    placeholder="30 23 217 600 053",
    key_points=[
        "A French personal tax number (NIF or SPI) has 13 digits starting with 0, 1, 2 or 3, where the last 3 digits equal the first 10 digits modulo 511.",
        "An invalid key catches typos and invented numbers, but a valid key never proves that a French tax notice or its income figures are genuine.",
        "To verify an actual tax notice, check both the tax number and notice reference on the official SVAIR portal or verify the signed 2D-Doc barcode.",
    ],
    sections=[
        Section(
            "What this check proves",
            paragraphs=[
                "A French personal tax number (NIF, also called SPI) starts "
                "with 0, 1, 2 or 3 and has 13 digits: a 10-digit identifier "
                "followed by a 3-digit check key. When those last three digits "
                "equal the remainder of the first ten divided by 511, the "
                "number is well-formed.",
                "A mistyped digit, swapped digits or a made-up number almost "
                "always fail. Entering only the first 10 digits switches the "
                "tool to calculator mode and shows the expected 3-digit key.",
            ],
        ),
        Section(
            "What it does not prove",
            paragraphs=[
                "That a taxpayer record exists for this number, or that the "
                "income printed on the tax notice has not been altered. The "
                "modulo-511 rule is public, and a forged notice often keeps a "
                "real tax number while inflating the declared income.",
                "To verify a French tax notice, enter the tax number and the "
                "notice reference on the "
                '<a href="https://www.impots.gouv.fr/verifavis2-api/front" '
                'rel="noopener noreferrer" target="_blank">official '
                "impots.gouv.fr SVAIR verification service</a>, and inspect "
                'the signed <a href="/en/guides/2d-doc-verifying-official-documents">'
                "2D-Doc barcode</a> printed on the page.",
            ],
            bullets=[
                '<a href="/en/guides/how-to-verify-a-french-tax-notice">How to '
                "verify a French tax notice</a>: SVAIR, 2D-Doc and cross-checks.",
                '<a href="/en/guides/how-to-spot-a-fake-rental-application">How '
                "to spot a fake rental application</a>: checking tax notices "
                "alongside pay slips and proof of address.",
            ],
        ),
        Section(
            "How the modulo-511 key works",
            paragraphs=[
                "The format of the French TIN is documented in the "
                '<a href="https://ec.europa.eu/taxation_customs/tin/#/tin-country" '
                'rel="noopener noreferrer" target="_blank">European Commission '
                "TIN on-line check reference</a>.",
            ],
            bullets=[
                "Strip spaces, dots and hyphens: you need 13 digits (or 10 to "
                "compute the key) starting with 0, 1, 2 or 3.",
                "Take the integer formed by the first 10 digits.",
                "Divide it by 511 and left-pad the remainder with zeros to "
                "3 digits.",
                "Example: 3023217600 mod 511 is 53, giving the key 053 and "
                "the full number 30 23 217 600 053.",
            ],
        ),
        Section(
            "Check the whole tax notice, not only the number",
            paragraphs=[
                "trustyfile checks the tax number key inside a PDF "
                "automatically, decodes and verifies the signed 2D-Doc "
                "barcode, and inspects the PDF structure (revisions, covered "
                "text, font switches and metadata) to catch edited amounts.",
            ],
        ),
    ],
    faq=[
        (
            "Where is the tax number printed on a French tax notice?",
            "The 13-digit numéro fiscal appears in the top-left box labelled "
            "\"Vos références\" on the first page of the avis d'impôt, right "
            "above the notice reference (référence de l'avis).",
        ),
        (
            "Does a valid French tax number prove the document is genuine?",
            "No. The modulo-511 check only catches typos or made-up numbers; "
            "it cannot detect edited income figures on a real notice. Always "
            "confirm the notice on SVAIR or verify its signed 2D-Doc barcode.",
        ),
        (
            "Is the tax number sent to any server?",
            "No. The modulo-511 calculation runs locally in your browser in "
            "JavaScript and nothing is uploaded.",
        ),
    ],
)
