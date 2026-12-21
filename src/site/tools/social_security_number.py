"""The social security number checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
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
)

EN = Tool(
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
)
