"""The iban checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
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
)

EN = Tool(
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
)
