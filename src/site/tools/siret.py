"""The siret checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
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
                "sociale, l'adresse et l'état de l'établissement. trustyfile "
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
)

EN = Tool(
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
                "of the establishment. trustyfile queries it automatically while "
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
)
