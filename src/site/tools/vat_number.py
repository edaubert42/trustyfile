"""The vat number checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-un-numero-de-tva",
    guides=["verifier-une-facture-falsifiee", "verifier-un-extrait-kbis"],
    kind="vat",
    counterpart="vat-number-checker",
    modified="2026-12-30",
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
    key_points=[
        "L'outil vérifie la cohérence d'un numéro de TVA intracommunautaire "
        "français (FR suivi de 2 chiffres de clé et des 9 chiffres du SIREN) "
        "via la formule modulo 97 et le contrôle de Luhn du SIREN.",
        "La vérification s'exécute intégralement dans votre navigateur : aucun "
        "identifiant fiscal n'est transmis à un serveur.",
        "Une clé de TVA cohérente ne prouve pas que l'entreprise est "
        "assujettie ni active pour les échanges intracommunautaires ; seule la "
        "base européenne VIES l'atteste.",
    ],
    sections=[
        Section(
            "Ce que ce contrôle prouve",
            paragraphs=[
                "Qu'un numéro de TVA français est cohérent avec lui-même : la clé "
                "se calcule à partir du SIREN, par la formule (12 + 3 × (SIREN modulo 97)) "
                "modulo 97, et le SIREN porte sa propre clé de Luhn. Un numéro "
                "recopié avec une faute, ou inventé pour habiller une fausse "
                "facture, échoue presque toujours.",
                "Sur une facture, le numéro de TVA doit correspondre au "
                '<a href="/outils/verifier-un-siret">SIRET</a> imprimé à côté : '
                "les neuf premiers chiffres du SIRET sont le "
                '<a href="/outils/verifier-un-siren">SIREN</a> qui suit la clé. '
                "Un écart entre les deux est l'une des incohérences les plus "
                "parlantes, et l'une de celles que trustyfile recherche dans un "
                "document.",
            ],
        ),
        Section(
            "Ce qu'il ne prouve pas",
            paragraphs=[
                "Que le numéro est attribué, actif et enregistré pour les "
                "échanges intracommunautaires. Seule la base "
                '<a href="https://ec.europa.eu/taxation_customs/vies/">VIES</a> '
                "de la Commission européenne répond à cette question, en "
                "interrogeant l'administration fiscale du pays, tandis que "
                'l\'<a href="https://annuaire-entreprises.data.gouv.fr/">Annuaire '
                "des entreprises</a> permet de vérifier l'existence légale du "
                "SIREN en France. Une entreprise française en franchise en base "
                "de TVA peut n'avoir aucun numéro intracommunautaire tout en "
                "étant parfaitement réelle.",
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
                "Une seule faute de frappe suffit à l'expliquer, un numéro "
                "fabriqué aussi.",
                "SIREN invalide : le cœur du numéro est faux ; recopiez-le depuis "
                "le document original avant de conclure.",
            ],
        ),
        Section(
            "Vérifier toute la facture, pas seulement le numéro de TVA",
            paragraphs=[
                "trustyfile fait ce contrôle sur les numéros trouvés dans un PDF, "
                "confronte la TVA au SIRET, interroge le registre des entreprises, "
                "puis cherche ce qu'un numéro cohérent ne dira jamais : un montant "
                "recouvert, une révision ajoutée après coup, un texte masqué.",
            ],
            bullets=[
                '<a href="/guides/verifier-une-facture-falsifiee">Vérifier une '
                "facture falsifiée</a> : tous les points de contrôle techniques "
                "sur une facture PDF.",
            ],
        ),
    ],
    faq=[
        (
            "Comment fonctionne la clé numérique de TVA française et pourquoi existe-t-il des clés avec lettres ?",
            "Les numéros standards portent une clé à deux chiffres égale à "
            "(12 + 3 × (SIREN mod 97)) mod 97. Pour certaines nouvelles "
            "immatriculations à la TVA, l'administration fiscale attribue une "
            "clé alphanumérique comportant une ou deux lettres (hors O et I) "
            "selon un calcul distinct, signalée hors périmètre ici.",
        ),
        (
            "Quelle différence entre ce contrôle de clé local et la vérification sur la base VIES ?",
            "Le contrôle local vérifie hors ligne que la clé mathématique "
            "correspond au SIREN et repère aussitôt une faute de frappe ou un "
            "numéro inventé. Le portail européen VIES interroge en direct "
            "l'administration fiscale nationale pour confirmer que le numéro "
            "est réellement attribué et actif pour les échanges "
            "intracommunautaires.",
        ),
        (
            "Comment recouper le numéro de TVA avec le SIRET sur une facture fournisseur ?",
            "Sur toute facture française, les neuf derniers chiffres du numéro "
            "de TVA doivent correspondre exactement aux neuf premiers chiffres "
            "du SIRET imprimé sur le document. Une discordance entre ces deux "
            "identifiants révèle une erreur de facturation ou une fausse "
            "facture assemblée à partir des numéros de deux sociétés.",
        ),
    ],
)

EN = Tool(
    slug="vat-number-checker",
    guides=["how-to-spot-a-tampered-invoice", "how-to-verify-a-kbis-extract"],
    kind="vat",
    counterpart="verifier-un-numero-de-tva",
    modified="2026-12-30",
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
    key_points=[
        "The checker verifies that a French VAT number (FR plus a 2-digit "
        "numeric key and 9-digit SIREN) satisfies both the modulo-97 VAT key "
        "formula and the SIREN's own Luhn checksum.",
        "All checks run locally in your browser: the tax identifier you paste "
        "is never sent to any external server.",
        "Mathematical consistency does not prove active VAT registration; only "
        "the European Commission's VIES portal confirms whether a number is "
        "valid for intra-EU trade.",
    ],
    sections=[
        Section(
            "What this check proves",
            paragraphs=[
                "That a French VAT number is self-consistent: the key is computed "
                "from the SIREN, as (12 + 3 × (SIREN mod 97)) mod 97, and the "
                "SIREN carries its own Luhn digit. A number copied with a typo, "
                "or invented to dress up a fake invoice, almost always fails.",
                "On an invoice the VAT number must match the "
                '<a href="/en/tools/siret-checker">SIRET</a> printed next '
                "to it: the first nine digits of the SIRET are the "
                '<a href="/en/tools/siren-checker">SIREN</a> that follows the '
                "key. A gap between the two is one of the most telling "
                "inconsistencies, and one trustyfile looks for in a document.",
            ],
        ),
        Section(
            "What it does not prove",
            paragraphs=[
                "That the number is assigned, active and registered for intra-EU "
                "trade. Only the European Commission's "
                '<a href="https://ec.europa.eu/taxation_customs/vies/">VIES</a> '
                "database answers that, by querying the country's tax "
                "administration, while the official "
                '<a href="https://annuaire-entreprises.data.gouv.fr/">Annuaire '
                "des entreprises</a> confirms the underlying French company "
                "record. A French business under the VAT exemption threshold "
                "may have no intra-EU number at all and still be perfectly real.",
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
                "single typo explains it, and so does a fabricated number.",
                "SIREN invalid: the core of the number is wrong; copy it again "
                "from the original document before concluding.",
            ],
        ),
        Section(
            "Check the whole invoice, not just the VAT number",
            paragraphs=[
                "trustyfile runs this check on the numbers found in a PDF, matches "
                "the VAT number against the SIRET, queries the company register, "
                "then looks for what a consistent number will never reveal: a "
                "covered amount, a revision added afterwards, hidden text.",
            ],
            bullets=[
                '<a href="/en/guides/how-to-spot-a-tampered-invoice">How to spot '
                "a tampered invoice</a>: every technical check to run on a PDF "
                "invoice.",
            ],
        ),
    ],
    faq=[
        (
            "How is the French numeric VAT key calculated, and why do some keys contain letters?",
            "Most French VAT numbers carry a two-digit numeric key computed as "
            "(12 + 3 × (SIREN mod 97)) mod 97. For certain newer VAT "
            "registrations, the French tax authority issues an alphanumeric "
            "key containing letters (excluding O and I) under a separate "
            "formula, which this numeric checker flags as out of scope.",
        ),
        (
            "What is the difference between a local VAT checksum check and an EU VIES lookup?",
            "A local checksum test instantly verifies offline whether the "
            "two-digit key matches the embedded SIREN, catching typos and "
            "crudely invented numbers. The European Commission's VIES portal "
            "queries the national tax authority in real time to confirm that "
            "the business holds an active VAT registration valid for intra-EU "
            "trade.",
        ),
        (
            "How do I cross-check a French VAT number against the SIRET on an invoice?",
            "On any genuine French invoice, the final nine digits of the "
            "intra-EU VAT number must match the first nine digits of the "
            "14-digit SIRET printed on the same page. Whenever those two "
            "nine-digit SIREN blocks differ, the invoice often combines "
            "identifiers copied from two unrelated companies.",
        ),
    ],
)
