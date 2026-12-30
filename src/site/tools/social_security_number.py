"""The social security number checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-un-numero-de-securite-sociale",
    guides=["verifier-un-bulletin-de-salaire", "verifier-un-justificatif-de-domicile"],
    kind="nir",
    counterpart="french-social-security-number-checker",
    modified="2026-12-30",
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
    key_points=[
        "L'outil calcule ou vérifie la clé NIR à deux chiffres selon la "
        "formule 97 - (NIR mod 97) sur les 13 premiers caractères, en "
        "remplaçant les codes corses 2A par 19 et 2B par 18.",
        "S'agissant d'une donnée personnelle sensible, tout le calcul reste "
        "confiné dans votre navigateur sans aucun envoi réseau.",
        "Une clé NIR valide prouve uniquement que les 15 caractères sont "
        "cohérents entre eux, jamais que le numéro figure au RNIPP ni qu'il "
        "appartient au salarié nommé.",
    ],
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
                "Que le <a href=\"https://www.insee.fr/fr/metadonnee/definition/c1409\">"
                "NIR défini par l'Insee</a> a été attribué, ni qu'il appartient "
                "à la personne nommée sur le document. Le répertoire national "
                "(RNIPP, tenu par l'Insee) n'est pas consultable par le public ; "
                "seuls les organismes de protection sociale et, via la déclaration "
                "sociale nominative, les employeurs y ont accès. Les générateurs "
                "de faux bulletins de salaire calculent une clé correcte : une clé "
                "valide ne vaut donc pas authentification. Ce sont les autres "
                "indices du <a href=\"/guides/verifier-un-bulletin-de-salaire\">"
                "guide sur les bulletins de salaire</a> qui font la différence.",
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
                "trustyfile examine le fichier PDF dans son ensemble : révisions "
                "successives, texte recouvert, polices incohérentes, métadonnées de "
                "générateur en ligne, cohérence des montants. Un faux bulletin "
                "moderne a presque toujours une clé NIR valide et presque toujours "
                "l'un de ces autres défauts.",
            ],
            bullets=[
                '<a href="/guides/savoir-si-un-pdf-a-ete-modifie">Savoir si un '
                "PDF a été modifié</a> : comment repérer une retouche dans la "
                "structure interne d'un fichier.",
            ],
        ),
    ],
    faq=[
        (
            "Que signifient les 13 caractères et la clé d'un numéro de sécurité sociale (NIR) ?",
            "Les 13 caractères du NIR indiquent le sexe ou le statut "
            "provisoire (1 chiffre), l'année et le mois de naissance (4 "
            "chiffres), le département ou 99 pour l'étranger (2 caractères), "
            "la commune ou le pays (3 chiffres) et le numéro d'ordre (3 "
            "chiffres), suivis de la clé 97 - (NIR mod 97).",
        ),
        (
            "Comment calculer la clé d'un numéro de sécurité sociale pour la Corse (2A et 2B) ?",
            "Les départements de Corse-du-Sud et de Haute-Corse s'écrivent 2A "
            "et 2B aux positions 6 et 7 du NIR, ce qui empêche une division "
            "directe. Selon la règle officielle de l'INSEE, on remplace 2A par "
            "19 et 2B par 18 pour reconstituer 13 chiffres avant de calculer "
            "97 - (nombre mod 97).",
        ),
        (
            "Une clé NIR valide prouve-t-elle qu'un bulletin de salaire est authentique ?",
            "Non. Le répertoire national d'identification (RNIPP) géré par "
            "l'INSEE n'est pas accessible au public, et les générateurs de "
            "fausses fiches de paie calculent tous une clé valide. Recoupez le "
            "sexe et l'année de naissance décodés avec la pièce d'identité, "
            "puis inspectez le fichier PDF pour repérer d'éventuelles "
            "retouches.",
        ),
    ],
)

EN = Tool(
    slug="french-social-security-number-checker",
    guides=["how-to-verify-a-pay-slip", "how-to-verify-a-proof-of-address"],
    kind="nir",
    counterpart="verifier-un-numero-de-securite-sociale",
    modified="2026-12-30",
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
    key_points=[
        "The tool computes or validates the two-digit French NIR key using "
        "97 - (NIR mod 97) across the 13 core characters, substituting 19 for "
        "Corsica's 2A and 18 for 2B.",
        "Because a social security number is sensitive personal data, every "
        "calculation stays strictly inside your browser with zero network "
        "transmission.",
        "A valid NIR key proves only mathematical consistency among the 15 "
        "characters, never that INSEE assigned the number or that it belongs "
        "to the person named.",
    ],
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
                "That the <a href=\"https://www.insee.fr/fr/metadonnee/definition/c1409\">"
                "NIR defined by INSEE</a> was ever assigned, or that it belongs "
                "to the person named on the document. The national register "
                "(RNIPP, kept by INSEE) is not open to the public; only "
                "social-protection bodies and, through payroll declarations, "
                "employers can query it. Fake pay-slip generators compute a "
                "correct key, so a valid key is no authentication. The other "
                "signals in the <a href=\"/en/guides/how-to-verify-a-pay-slip\">"
                "pay-slip guide</a> are what make the difference.",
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
                "trustyfile examines the PDF as a whole: successive revisions, "
                "covered text, inconsistent fonts, online-generator metadata, "
                "arithmetic consistency. A modern fake pay slip almost always has a "
                "valid NIR key — and almost always one of these other defects.",
            ],
            bullets=[
                '<a href="/en/guides/how-to-tell-if-a-pdf-was-modified">How to '
                "tell if a PDF was modified</a>: spotting edits inside a PDF's "
                "internal structure.",
            ],
        ),
    ],
    faq=[
        (
            "What do the 13 characters and 2-digit key of a French NIR mean?",
            "The 13 NIR characters encode sex or provisional status (1 digit), "
            "birth year and month (4 digits), birth département or 99 for "
            "births abroad (2 characters), municipality or foreign country "
            "code (3 digits), and birth register sequence number (3 digits), "
            "followed by the two-digit key 97 - (NIR mod 97).",
        ),
        (
            "How are Corsica's 2A and 2B codes handled when computing a French NIR key?",
            "Corsica's two départements appear as 2A (Corse-du-Sud) and 2B "
            "(Haute-Corse) in positions 6 and 7 of the NIR. Before dividing by "
            "97, INSEE's official rule replaces 2A with 19 and 2B with 18, "
            "turning the 13-character identifier into a 13-digit integer for "
            "the 97 - (number mod 97) calculation.",
        ),
        (
            "Does a valid NIR key prove that a French pay slip is genuine?",
            "No. France's national identity register (RNIPP, kept by INSEE) "
            "cannot be queried by private individuals or landlords, and online "
            "fake pay-slip generators automatically produce valid NIR keys. "
            "Always cross-check the decoded sex and birth year against the "
            "applicant's ID, and inspect the PDF file itself for editing "
            "traces.",
        ),
    ],
)
