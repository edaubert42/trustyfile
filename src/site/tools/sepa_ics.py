"""The SEPA Creditor Identifier (ICS / AT-02) checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-un-ics-sepa",
    guides=["detecter-un-faux-rib", "verifier-un-releve-bancaire"],
    kind="ics",
    counterpart="sepa-creditor-identifier-checker",
    modified="2026-12-30",
    title="Vérifier un ICS SEPA (Identifiant Créancier SEPA)",
    description=(
        "Vérifiez gratuitement la clé ISO 7064 (mod 97) d'un Identifiant "
        "Créancier SEPA (ICS) français ou européen, code activité exclu, "
        "dans votre navigateur."
    ),
    heading="Vérifier un ICS SEPA",
    intro=(
        "Collez un Identifiant Créancier SEPA (ICS, par exemple "
        "<code>FR46 ZZZ 005002</code>) pour contrôler sa clé ISO 7064 "
        "(modulo 97), son code pays et sa longueur. Tout se calcule dans "
        "votre navigateur : rien n'est envoyé nulle part."
    ),
    placeholder="FR46 ZZZ 005002",
    key_points=[
        "Un Identifiant Créancier SEPA (ICS) comporte un code pays, 2 chiffres de clé ISO 7064 mod 97, un code activité de 3 caractères (souvent ZZZ) et un identifiant national.",
        "Le code activité (positions 5 à 7) n'entre pas dans le calcul de la clé : changer ZZZ en un autre code ne modifie pas la clé de contrôle.",
        "En France, un ICS attribué par la Banque de France mesure exactement 13 caractères ; une clé valide vérifie le format, pas l'identité réelle du créancier.",
    ],
    sections=[
        Section(
            "Ce que ce contrôle prouve",
            paragraphs=[
                "L'Identifiant Créancier SEPA (ICS, attribut AT-02 du "
                "prélèvement SEPA) porte deux chiffres de contrôle calculés "
                "selon la norme ISO 7064 Mod 97-10. Si la clé est valide, "
                "l'identifiant est bien formé : une faute de frappe ou un "
                "numéro inventé échoue dans presque tous les cas.",
                "Pour un ICS français (préfixe FR), l'outil vérifie en plus "
                "que la longueur est bien de 13 caractères, conformément au "
                "format attribué par la Banque de France. Si la clé est "
                "fausse, la clé attendue s'affiche.",
            ],
        ),
        Section(
            "Ce qu'il ne prouve pas",
            paragraphs=[
                "Que le créancier existe encore, qu'il est autorisé à vous "
                "prélever ou que le mandat correspond au nom imprimé sur le "
                "document. Un fraudeur peut recopier l'ICS d'une entreprise "
                "existante ou générer un identifiant dont la clé est juste.",
                "Avant de signer un mandat ou de contester un prélèvement "
                "inconnu sur un relevé bancaire, recoupez l'ICS avec le nom "
                "du créancier et les coordonnées bancaires du document.",
            ],
            bullets=[
                '<a href="/outils/verifier-un-iban">Vérifier un IBAN</a> : '
                "contrôler également le compte bancaire associé au mandat.",
                '<a href="/guides/detecter-un-faux-rib">Détecter un faux '
                "RIB</a> et "
                '<a href="/guides/verifier-un-releve-bancaire">vérifier un '
                "relevé bancaire</a> : les indices à contrôler dans le PDF.",
            ],
        ),
        Section(
            "L'algorithme ISO 7064 Mod 97-10 (spécification EPC)",
            paragraphs=[
                "La structure de l'ICS est définie par le "
                '<a href="https://www.europeanpaymentscouncil.eu/document-library/guidance-documents/creditor-identifier-overview" '
                'rel="noopener noreferrer" target="_blank">guide Creditor '
                "Identifier Overview du Conseil Européen des Paiements "
                "(EPC)</a>.",
            ],
            bullets=[
                "Retirer les espaces, points et tirets puis passer en "
                "majuscules (8 à 35 caractères au total).",
                "Retirer le code activité aux positions 5 à 7 (souvent ZZZ), "
                "qui n'intervient pas dans la clé.",
                "Déplacer les 4 premiers caractères (code pays + clé) après "
                "l'identifiant national.",
                "Remplacer chaque lettre par un nombre (A = 10, B = 11 … "
                "Z = 35) : le reste de la division par 97 doit valoir 1.",
            ],
        ),
        Section(
            "Vérifier tout le document bancaire avec trustyfile",
            paragraphs=[
                "trustyfile contrôle automatiquement les ICS SEPA, IBAN et "
                "identifiants d'entreprise détectés dans un PDF, puis analyse "
                "la structure du fichier (révisions, polices, texte masqué, "
                "cohérence des soldes) pour repérer une falsification.",
            ],
        ),
    ],
    faq=[
        (
            "Pourquoi le code ZZZ ne change-t-il pas la clé d'un ICS ?",
            "Les positions 5 à 7 correspondent au code activité (Creditor "
            "Business Code), que le créancier peut librement personnaliser "
            "par filiale ou ligne de métier. La norme EPC l'exclut donc du "
            "calcul de la clé modulo 97.",
        ),
        (
            "Quelle est la longueur d'un ICS français ?",
            "Un ICS français compte 13 caractères : FR, 2 chiffres de clé, "
            "3 caractères de code activité (souvent ZZZ) et 6 caractères "
            "d'identifiant national attribués par la Banque de France.",
        ),
        (
            "Un ICS valide prouve-t-il qu'un prélèvement SEPA est légitime ?",
            "Non. Une clé valide confirme seulement que le numéro respecte "
            "le calcul ISO 7064. Vérifiez toujours le mandat signé et "
            "l'identité du créancier auprès de votre banque en cas de doute.",
        ),
    ],
)

EN = Tool(
    slug="sepa-creditor-identifier-checker",
    guides=["how-to-spot-a-fake-iban", "how-to-verify-a-bank-statement"],
    kind="ics",
    counterpart="verifier-un-ics-sepa",
    modified="2026-12-30",
    title="SEPA Creditor Identifier Checker (ICS / AT-02 Mod 97)",
    description=(
        "Validate the ISO 7064 mod-97 check digits of a French or European "
        "SEPA Creditor Identifier (ICS / AT-02), ignoring the business code, "
        "in your browser."
    ),
    heading="Check a SEPA Creditor Identifier",
    intro=(
        "Paste a SEPA Creditor Identifier (ICS / AT-02, such as "
        "<code>FR46 ZZZ 005002</code>) to validate its ISO 7064 mod-97 check "
        "digits, country prefix and length. Everything runs in your browser: "
        "nothing is sent anywhere."
    ),
    placeholder="FR46 ZZZ 005002",
    key_points=[
        "A SEPA Creditor Identifier (ICS / AT-02) combines a country code, 2 ISO 7064 mod-97 check digits, a 3-character business code (often ZZZ) and a national creditor ID.",
        "Positions 5 to 7 (the business code) are excluded from the checksum: changing ZZZ does not change the check digits.",
        "French SEPA Creditor Identifiers issued by Banque de France are always 13 characters long; a valid checksum proves format only, not the creditor's identity.",
    ],
    sections=[
        Section(
            "What this check proves",
            paragraphs=[
                "A SEPA Creditor Identifier (attribute AT-02 in SEPA Direct "
                "Debit) embeds two ISO 7064 Mod 97-10 check digits. When they "
                "validate, the identifier is well-formed: a typo, a missing "
                "character or a random value fails almost every time.",
                "For French identifiers (FR prefix), the tool also flags an "
                "unusual length if the code is not 13 characters long. When "
                "the check digits are wrong, the expected two-digit key is "
                "shown.",
            ],
        ),
        Section(
            "What it does not prove",
            paragraphs=[
                "That the creditor is still active, authorised to debit your "
                "account, or matches the company name printed on the mandate "
                "or statement. A fraudster can copy a real company's ICS or "
                "compute valid check digits for a made-up national ID.",
                "Before signing a mandate or accepting an unfamiliar direct "
                "debit on a bank statement, cross-check the creditor name and "
                "bank details on the document.",
            ],
            bullets=[
                '<a href="/en/tools/iban-checker">IBAN checker</a>: validate '
                "the bank account linked to the SEPA mandate as well.",
                '<a href="/en/guides/how-to-spot-a-fake-iban">How to spot a '
                "fake IBAN</a> and "
                '<a href="/en/guides/how-to-verify-a-bank-statement">how to '
                "verify a bank statement</a>: what to inspect in the PDF.",
            ],
        ),
        Section(
            "The ISO 7064 Mod 97-10 algorithm (EPC specification)",
            paragraphs=[
                "The structure and national rules of the Creditor Identifier "
                "are defined in the "
                '<a href="https://www.europeanpaymentscouncil.eu/document-library/guidance-documents/creditor-identifier-overview" '
                'rel="noopener noreferrer" target="_blank">European Payments '
                "Council Creditor Identifier Overview</a>.",
            ],
            bullets=[
                "Strip spaces, dots and hyphens and convert to uppercase "
                "(8 to 35 characters in total).",
                "Drop characters 5 to 7 (the 3-character Creditor Business "
                "Code, usually ZZZ): they do not affect the checksum.",
                "Move the first 4 characters (country code and check digits) "
                "after the national identifier.",
                "Convert letters to numbers (A = 10, B = 11 … Z = 35): the "
                "remainder of dividing the resulting number by 97 must be 1.",
            ],
        ),
        Section(
            "Check the full banking PDF with trustyfile",
            paragraphs=[
                "trustyfile automatically validates SEPA Creditor Identifiers, "
                "IBANs and company IDs found inside a PDF, then inspects the "
                "file structure (revisions, fonts, hidden text and balance "
                "consistency) to spot tampering.",
            ],
        ),
    ],
    faq=[
        (
            "Why does changing ZZZ not break the SEPA Creditor Identifier checksum?",
            "Characters 5 to 7 hold the Creditor Business Code, which a "
            "creditor can vary per business line or subsidiary. The EPC "
            "specification excludes those three characters from the mod-97 "
            "calculation.",
        ),
        (
            "How long is a French SEPA Creditor Identifier?",
            "A French ICS is always 13 characters: FR, 2 check digits, a "
            "3-character business code (often ZZZ) and a 6-character national "
            "identifier assigned by Banque de France.",
        ),
        (
            "Does a valid ICS prove a SEPA direct debit is legitimate?",
            "No. Valid check digits only confirm that the code obeys ISO "
            "7064 Mod 97-10. Always check the mandate and contact your bank "
            "if you do not recognise a direct debit.",
        ),
    ],
)
