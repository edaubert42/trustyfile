"""The rib key checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="calculer-une-cle-rib",
    guides=["detecter-un-faux-rib", "verifier-un-releve-bancaire"],
    kind="rib",
    counterpart="rib-key-calculator",
    modified="2026-12-30",
    title="Calculer une clé RIB et vérifier un RIB",
    description=(
        "Calculez la clé d'un RIB à partir du code banque, du guichet et du "
        "compte, ou vérifiez un RIB complet et obtenez son IBAN. Gratuit, "
        "dans votre navigateur."
    ),
    heading="Calculer une clé RIB",
    intro=(
        "Saisissez le code banque, le code guichet et le numéro de compte "
        "pour obtenir la clé RIB, ou un RIB complet pour la vérifier. "
        "L'outil donne aussi l'IBAN français correspondant. Tout se calcule "
        "dans votre navigateur : le numéro n'est envoyé nulle part."
    ),
    placeholder="30006 00001 12345678901 89",
    key_points=[
        "L'outil calcule ou vérifie la clé RIB à deux chiffres modulo 97 à "
        "partir du code banque (5 chiffres), du code guichet (5 chiffres) et "
        "du numéro de compte (11 caractères), puis génère l'IBAN français "
        "correspondant.",
        "Tout le calcul s'effectue localement dans votre navigateur, sans "
        "transmettre vos coordonnées bancaires à un serveur.",
        "Une clé RIB exacte garantit uniquement l'absence d'erreur de saisie "
        "dans le numéro, jamais l'existence du compte ni l'identité de son "
        "titulaire.",
    ],
    sections=[
        Section(
            "Les quatre parties d'un RIB",
            paragraphs=[
                "Le format du "
                '<a href="https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement/rib-iban-bic">'
                "relevé d'identité bancaire (Banque de France)</a> rassemble "
                "vingt-trois caractères répartis en quatre champs :",
            ],
            bullets=[
                "<strong>Code banque</strong> (5 chiffres) : l'établissement, "
                "par exemple 30006 pour l'exemple ci-dessus.",
                "<strong>Code guichet</strong> (5 chiffres) : l'agence qui "
                "tient le compte.",
                "<strong>Numéro de compte</strong> (11 caractères) : des "
                "chiffres, parfois des lettres.",
                "<strong>Clé RIB</strong> (2 chiffres) : calculée à partir "
                "des trois autres, elle détecte une faute de frappe.",
            ],
        ),
        Section(
            "Comment la clé est calculée",
            bullets=[
                "Remplacer chaque lettre du numéro de compte par un chiffre : "
                "A et J valent 1, B, K et S valent 2, C, L et T valent 3, et "
                "ainsi de suite jusqu'à I, R et Z qui valent 9.",
                "Accoler banque, guichet et compte en un nombre de 21 "
                "chiffres, puis le multiplier par 100.",
                "Calculer le reste de la division par 97.",
                "La clé vaut 97 moins ce reste. Exemple : 30006 00001 "
                "12345678901 donne la clé 89.",
            ],
        ),
        Section(
            "Ce que la clé prouve, et ce qu'elle ne prouve pas",
            paragraphs=[
                "Une clé valide signifie que le RIB est bien formé : un "
                "chiffre mal recopié ou deux chiffres inversés la font "
                "presque toujours échouer.",
                "Elle ne dit pas si le compte existe, ni à qui il "
                "appartient. Un faux RIB envoyé par un escroc a une clé "
                "parfaitement valide : c'est simplement son compte à lui. "
                "Avant un premier virement vers un nouveau RIB, confirmez-le "
                "par téléphone à un numéro que vous connaissiez déjà.",
            ],
            bullets=[
                '<a href="/guides/detecter-un-faux-rib">Détecter un faux RIB</a> : '
                "les indices à chercher dans le document lui-même.",
                '<a href="/outils/verifier-un-iban">Vérifier un IBAN</a> : si vous '
                "avez l'IBAN plutôt que le RIB.",
            ],
        ),
        Section(
            "RIB et IBAN : le même compte",
            paragraphs=[
                "L'IBAN français reprend le RIB en entier, précédé de FR et "
                "de deux chiffres de contrôle propres à l'IBAN "
                '(<a href="https://www.iso.org/standard/81090.html">norme ISO 13616</a>) : '
                "FR76 3000 6000 0112 3456 7890 189 contient le RIB 30006 00001 "
                "12345678901 89. Les deux contrôles sont indépendants : un "
                "IBAN peut avoir une clé IBAN juste et une clé RIB fausse.",
            ],
        ),
    ],
    faq=[
        (
            "Quelle est la formule mathématique officielle de la clé RIB ?",
            "Après conversion des éventuelles lettres du compte en chiffres, "
            "la clé RIB se calcule par la formule "
            "97 - ((89×banque + 15×guichet + 3×compte) mod 97). Les "
            "coefficients 89, 15 et 3 correspondent aux restes modulo 97 des "
            "puissances de dix du numéro de 21 chiffres multiplié par 100.",
        ),
        (
            "Comment convertir les lettres d'un numéro de compte bancaire pour calculer la clé RIB ?",
            "Chaque lettre du numéro de compte est remplacée par un chiffre de "
            "1 à 9 selon une grille fixe en trois lignes alphabétiques où A et "
            "J valent 1, B, K et S valent 2, C, L et T valent 3, D, M et U "
            "valent 4, jusqu'à I, R et Z qui valent 9.",
        ),
        (
            "Comment transformer un RIB français en numéro IBAN ?",
            "Un IBAN français reprend les 23 caractères du RIB précédés de FR "
            "et de deux chiffres de contrôle modulo 97. Pour obtenir ces deux "
            "chiffres, on ajoute FR00 à la fin du RIB, on convertit les "
            "lettres selon la table ISO (A=10 à Z=35), puis on calcule 98 "
            "moins le reste modulo 97.",
        ),
    ],
)

EN = Tool(
    slug="rib-key-calculator",
    guides=["how-to-spot-a-fake-iban", "how-to-verify-a-bank-statement"],
    kind="rib",
    counterpart="calculer-une-cle-rib",
    modified="2026-12-30",
    title="French RIB Key Calculator and RIB Checker",
    description=(
        "Compute the key of a French RIB from its bank, branch and account "
        "codes, or check a full RIB and get its IBAN. Free; the calculation "
        "stays in your browser."
    ),
    heading="French RIB key calculator",
    intro=(
        "Enter the bank code, branch code and account number to get the RIB "
        "key, or a full RIB to check it. The tool also gives the matching "
        "French IBAN. Everything runs in your browser: the number is sent "
        "nowhere."
    ),
    placeholder="30006 00001 12345678901 89",
    key_points=[
        "The calculator computes or verifies the two-digit French RIB key "
        "modulo 97 from the 5-digit bank code, 5-digit branch code and "
        "11-character account number, and derives the matching French IBAN.",
        "Every step runs locally inside your browser: your bank details are "
        "never sent to any remote server.",
        "A valid RIB key confirms only that the 23 characters are "
        "mathematically consistent, not that the account is open or belongs "
        "to the stated beneficiary.",
    ],
    sections=[
        Section(
            "The four parts of a RIB",
            paragraphs=[
                "A RIB ("
                '<a href="https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement/rib-iban-bic">'
                "relevé d'identité bancaire</a>) is the French bank-details "
                "slip. It predates the IBAN and lives on inside it.",
            ],
            bullets=[
                "<strong>Bank code</strong> (5 digits): the bank, e.g. "
                "30006 in the example above.",
                "<strong>Branch code</strong> (5 digits): the branch "
                "holding the account.",
                "<strong>Account number</strong> (11 characters): digits, "
                "sometimes letters.",
                "<strong>RIB key</strong> (2 digits): computed from the "
                "other three, it catches typing mistakes.",
            ],
        ),
        Section(
            "How the key is computed",
            bullets=[
                "Replace each letter in the account number with a digit: A "
                "and J are 1, B, K and S are 2, C, L and T are 3, and so on "
                "up to I, R and Z, which are 9.",
                "Join bank, branch and account into a 21-digit number, then "
                "multiply it by 100.",
                "Take the remainder of the division by 97.",
                "The key is 97 minus that remainder. Example: 30006 00001 "
                "12345678901 gives the key 89.",
            ],
        ),
        Section(
            "What the key proves, and what it does not",
            paragraphs=[
                "A valid key means the RIB is well-formed: one mistyped "
                "digit or two swapped digits almost always break it.",
                "It says nothing about whether the account exists or whose "
                "it is. A fake RIB sent by a fraudster has a perfectly "
                "valid key: the account is simply theirs. Before a first "
                "payment to new bank details, confirm them by phone on a "
                "number you already knew.",
            ],
            bullets=[
                '<a href="/en/guides/how-to-spot-a-fake-iban">How to spot a fake '
                "IBAN</a>: the tells to look for in the document itself.",
                '<a href="/en/tools/iban-checker">IBAN checker</a>: if you have '
                "the IBAN rather than the RIB.",
            ],
        ),
        Section(
            "RIB and IBAN: the same account",
            paragraphs=[
                "A French IBAN contains the whole RIB, preceded by FR and "
                "two IBAN check digits "
                '(<a href="https://www.iso.org/standard/81090.html">ISO 13616</a>): '
                "FR76 3000 6000 0112 3456 7890 189 "
                "contains the RIB 30006 00001 12345678901 89. The two checks "
                "are independent: an IBAN can pass its own check and still "
                "carry a wrong RIB key.",
            ],
        ),
    ],
    faq=[
        (
            "What is the exact mathematical formula for a French RIB key?",
            "Once any letters in the account number are mapped to digits, the "
            "French RIB key equals "
            "97 - ((89×bank + 15×branch + 3×account) mod 97). The weights 89, "
            "15 and 3 are the remainders modulo 97 of the positional powers "
            "of ten when the 21-digit concatenation is multiplied by 100.",
        ),
        (
            "How are letters in a French bank account number converted into digits?",
            "Letters in the 11-character account field are replaced with "
            "digits from 1 to 9 across three alphabetical rows: A and J "
            "become 1, B, K and S become 2, C, L and T become 3, D, M and U "
            "become 4, continuing in order up to I, R and Z, which become 9.",
        ),
        (
            "How do you convert a French RIB into an IBAN?",
            "A French IBAN consists of FR, two modulo-97 check digits, and the "
            "full 23-character RIB. To compute those two check digits, append "
            "FR00 to the 23-character RIB, convert every letter to two digits "
            "using A=10 through Z=35, divide the resulting integer by 97, and "
            "subtract the remainder from 98.",
        ),
    ],
)
