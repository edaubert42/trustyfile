"""The siren checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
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
)

EN = Tool(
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
)
