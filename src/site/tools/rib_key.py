"""The rib key checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="calculer-une-cle-rib",
    guides=["detecter-un-faux-rib", "verifier-un-releve-bancaire"],
    kind="rib",
    counterpart="rib-key-calculator",
    modified="2026-11-11",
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
    sections=[
        Section(
            "Les quatre parties d'un RIB",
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
                "de deux chiffres de contrôle propres à l'IBAN : FR76 3000 "
                "6000 0112 3456 7890 189 contient le RIB 30006 00001 "
                "12345678901 89. Les deux contrôles sont indépendants : un "
                "IBAN peut avoir une clé IBAN juste et une clé RIB fausse.",
            ],
        ),
    ],
)

EN = Tool(
    slug="rib-key-calculator",
    guides=["how-to-spot-a-fake-iban", "how-to-verify-a-bank-statement"],
    kind="rib",
    counterpart="calculer-une-cle-rib",
    modified="2026-11-11",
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
    sections=[
        Section(
            "The four parts of a RIB",
            paragraphs=[
                "A RIB (relevé d'identité bancaire) is the French "
                "bank-details slip. It predates the IBAN and lives on "
                "inside it.",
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
                "two IBAN check digits: FR76 3000 6000 0112 3456 7890 189 "
                "contains the RIB 30006 00001 12345678901 89. The two checks "
                "are independent: an IBAN can pass its own check and still "
                "carry a wrong RIB key.",
            ],
        ),
    ],
)
