"""The siren checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-un-siren",
    guides=["verifier-un-extrait-kbis", "verifier-une-facture-falsifiee"],
    kind="siren",
    counterpart="siren-checker",
    modified="2026-12-30",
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
    key_points=[
        "L'outil contrôle la clé de Luhn d'un numéro SIREN à 9 chiffres et "
        "calcule la clé à deux chiffres du numéro de TVA intracommunautaire "
        "français correspondant.",
        "Le calcul se fait localement dans votre navigateur : le numéro saisi "
        "n'est transmis à aucun serveur extérieur.",
        "Un SIREN mathématiquement valide prouve que l'identifiant est bien "
        "formé, mais ne confirme ni l'immatriculation réelle de la société ni "
        "son activité actuelle.",
    ],
    sections=[
        Section(
            "Ce que ce contrôle prouve",
            paragraphs=[
                "Que le <a href=\"https://www.insee.fr/fr/metadonnee/definition/c1898\">"
                "numéro SIREN défini par l'INSEE</a> est bien formé : le "
                "neuvième chiffre est une clé de Luhn calculée sur les huit "
                "autres. Une faute de frappe ou un numéro inventé échouent. "
                "Si vous disposez d'un numéro à 14 chiffres identifiant un "
                "établissement, utilisez plutôt l'outil pour "
                '<a href="/outils/verifier-un-siret">vérifier un SIRET</a>.',
            ],
        ),
        Section(
            "Ce qu'il ne prouve pas",
            paragraphs=[
                "Que l'entreprise existe ou qu'elle porte le nom indiqué. "
                'L\'<a href="https://annuaire-entreprises.data.gouv.fr/">Annuaire '
                "des entreprises</a> répond à cette question gratuitement ; "
                "trustyfile l'interroge automatiquement pendant l'analyse d'un "
                "document.",
            ],
            bullets=[
                '<a href="/guides/verifier-un-extrait-kbis">Vérifier un extrait '
                "Kbis</a> : contrôler l'existence légale, les dirigeants et "
                "l'état de la société.",
            ],
        ),
        Section(
            "Du SIREN au numéro de TVA",
            paragraphs=[
                "En France, le numéro de TVA intracommunautaire dérive du "
                "SIREN : FR, une clé à deux chiffres, puis le SIREN. La clé vaut "
                "(12 + 3 × (SIREN modulo 97)) modulo 97. Vous pouvez aussi "
                "contrôler directement une mention fiscale existante avec l'outil "
                'pour <a href="/outils/verifier-un-numero-de-tva">vérifier un '
                "numéro de TVA intracommunautaire</a>. Un numéro de TVA dont la "
                "clé ne correspond pas au SIREN imprimé à côté est un signal "
                "d'alerte fort — l'une des incohérences que trustyfile recherche "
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
    faq=[
        (
            "Quelle est la différence entre un numéro SIREN et un numéro SIRET ?",
            "Le SIREN compte 9 chiffres et identifie l'unité légale (société, "
            "association ou entrepreneur individuel) de manière unique auprès "
            "de l'INSEE, même en cas de déménagement. Le SIRET compte 14 "
            "chiffres et désigne un établissement géographique précis en "
            "ajoutant un code NIC de 5 chiffres à la suite du SIREN.",
        ),
        (
            "Comment calculer le numéro de TVA intracommunautaire à partir du SIREN ?",
            "Pour la majorité des entreprises françaises, le numéro de TVA "
            "intracommunautaire associe le préfixe FR, une clé numérique à "
            "deux chiffres et les 9 chiffres du SIREN. Cette clé s'obtient par "
            "la formule (12 + 3 × (SIREN mod 97)) mod 97, complétée d'un zéro "
            "initial en dessous de 10.",
        ),
        (
            "Où vérifier l'existence légale et le statut d'une entreprise à partir de son SIREN ?",
            "Le contrôle de Luhn filtre les erreurs de frappe mais n'interroge "
            "aucun registre officiel. Pour confirmer qu'une société existe "
            "réellement, vérifier sa dénomination sociale et s'assurer qu'elle "
            "n'est pas radiée, recherchez gratuitement son SIREN sur "
            "annuaire-entreprises.data.gouv.fr, le portail public connecté au "
            "répertoire Sirene de l'INSEE.",
        ),
    ],
)

EN = Tool(
    slug="siren-checker",
    guides=["how-to-verify-a-kbis-extract", "how-to-spot-a-tampered-invoice"],
    kind="siren",
    counterpart="verifier-un-siren",
    modified="2026-12-30",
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
    key_points=[
        "The tool validates the 9-digit French SIREN company identifier with "
        "the Luhn algorithm and computes the expected two-digit French "
        "intra-EU VAT key.",
        "Validation runs entirely in your browser: no company number is "
        "transmitted to or logged by any server.",
        "A valid Luhn check digit confirms only that the SIREN is properly "
        "formatted, never that the company exists or remains active in the "
        "official register.",
    ],
    sections=[
        Section(
            "What this check proves",
            paragraphs=[
                "That the <a href=\"https://www.insee.fr/fr/metadonnee/definition/c1898\">"
                "SIREN number defined by INSEE</a> is well-formed: the ninth "
                "digit is a Luhn check digit computed from the other eight. A "
                "typo or a made-up number fails. If you have a 14-digit "
                "establishment number instead, use the "
                '<a href="/en/tools/siret-checker">SIRET checker</a>.',
            ],
        ),
        Section(
            "What it does not prove",
            paragraphs=[
                "That the company exists or bears the name shown. The "
                '<a href="https://annuaire-entreprises.data.gouv.fr/">Annuaire des '
                "entreprises</a> answers that for free; trustyfile queries it "
                "automatically while analysing a document.",
            ],
            bullets=[
                '<a href="/en/guides/how-to-verify-a-kbis-extract">How to verify '
                "a Kbis extract</a>: checking legal registration, officers and "
                "active company status.",
            ],
        ),
        Section(
            "From SIREN to VAT number",
            paragraphs=[
                "In France the intra-EU VAT number derives from the SIREN: FR, "
                "a two-digit key, then the SIREN. The key is (12 + 3 × (SIREN "
                "mod 97)) mod 97. You can validate a full printed VAT number "
                'with the <a href="/en/tools/vat-number-checker">French VAT '
                "number checker</a>. A VAT number whose key does not match the "
                "SIREN printed next to it is a strong warning sign — one of the "
                "inconsistencies trustyfile looks for in an invoice.",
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
    faq=[
        (
            "What is the difference between a SIREN number and a SIRET number?",
            "A SIREN has 9 digits and identifies the legal business entity "
            "itself (company, association or sole trader) throughout its "
            "lifetime, even when it relocates. A SIRET has 14 digits: it "
            "appends a 5-digit establishment code (NIC) to the 9-digit SIREN "
            "to identify one specific office, shop or warehouse.",
        ),
        (
            "How is a French intra-EU VAT number calculated from a SIREN?",
            "Standard French intra-EU VAT numbers combine the country prefix "
            "FR, a two-digit numeric check key, and the 9-digit SIREN. The "
            "two-digit key is calculated with the formula "
            "(12 + 3 × (SIREN mod 97)) mod 97, padded with a leading zero "
            "whenever the result is less than 10.",
        ),
        (
            "How do I check whether a company SIREN is active in France?",
            "Passing the Luhn check only rules out typing errors; it never "
            "queries official company registers. To verify that a French "
            "company exists, check its registered legal name and confirm that "
            "it has not been dissolved, search its 9-digit SIREN for free on "
            "annuaire-entreprises.data.gouv.fr, powered by INSEE's Sirene "
            "database.",
        ),
    ],
)
