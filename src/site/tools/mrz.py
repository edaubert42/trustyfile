"""The mrz checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-une-mrz",
    guides=["verifier-une-carte-d-identite", "reperer-un-faux-dossier-de-location"],
    kind="mrz",
    counterpart="mrz-checker",
    modified="2026-12-30",
    title="Vérifier et calculer la MRZ d'un passeport ou d'une carte",
    description=(
        "Contrôlez gratuitement chaque chiffre de contrôle de la MRZ d'un "
        "passeport ou d'une carte d'identité, ancienne ou nouvelle, et voyez "
        "celui attendu."
    ),
    heading="Vérifier une MRZ",
    intro=(
        "Collez les lignes de la bande MRZ, la zone de caractères "
        "<code>&lt;&lt;&lt;</code> en bas d'un passeport ou au dos d'une "
        "carte d'identité. L'outil reconnaît le format et vérifie chaque "
        "chiffre de contrôle. Tout se calcule dans votre navigateur : rien "
        "n'est envoyé nulle part."
    ),
    placeholder=(
        "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
        "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
    ),
    key_points=[
        "L'outil recalcule chaque chiffre de contrôle individuel et composite "
        "d'une bande MRZ selon la pondération 7-3-1 modulo 10 de la norme OACI "
        "9303 (passeports TD3, cartes TD1/TD2 et cartes françaises 1988-2021).",
        "La lecture s'effectue entièrement dans votre navigateur : ni le numéro "
        "de titre ni les données d'état civil ne quittent votre appareil.",
        "Des chiffres de contrôle valides attestent la cohérence interne de la "
        "bande MRZ, mais n'excluent pas un document falsifié dont les clés "
        "publiques auraient été recalculées.",
    ],
    sections=[
        Section(
            "Qu'est-ce que la MRZ ?",
            paragraphs=[
                "La MRZ (machine readable zone, zone de lecture "
                "automatique) reprend les informations essentielles du "
                "document sous une forme lisible par les machines : type de "
                "document, pays, nom, numéro, date de naissance, sexe, date "
                "d'expiration. Son format est fixé par la norme "
                'internationale <a href="https://www.icao.int/publications/pages/publication.aspx?docnum=9303">'
                "OACI 9303</a>.",
                "Plusieurs champs sont suivis d'un chiffre de contrôle "
                "calculé à partir de ce champ, et un dernier chiffre "
                "contrôle l'ensemble. Une erreur de recopie ou une "
                "modification maladroite les fait échouer.",
            ],
        ),
        Section(
            "Les formats reconnus",
            bullets=[
                "<strong>Passeport</strong> : 2 lignes de 44 caractères.",
                "<strong>Carte d'identité française depuis 2021</strong>, et "
                "la plupart des cartes européennes : 3 lignes de 30 "
                "caractères.",
                "<strong>Carte d'identité française de 1988 à 2021</strong> : "
                "2 lignes de 36 caractères, dans un format propre à la "
                "France.",
                "<strong>Autres documents à 2 lignes de 36 caractères</strong> "
                "(format OACI TD2).",
            ],
        ),
        Section(
            "Le calcul d'un chiffre de contrôle",
            bullets=[
                "Chaque caractère reçoit une valeur : les chiffres gardent la "
                "leur, A vaut 10, B 11 … Z 35, et le chevron &lt; vaut 0.",
                "On multiplie ces valeurs, dans l'ordre, par 7, 3, 1, 7, 3, "
                "1…",
                "Le chiffre de contrôle est le dernier chiffre de la somme "
                "(le reste de la division par 10).",
            ],
        ),
        Section(
            "Ce que le contrôle prouve, et ce qu'il ne prouve pas",
            paragraphs=[
                "Des chiffres faux sur un document numérique sont un signal "
                "fort : la MRZ a été mal recopiée ou modifiée. Sur une photo "
                "ou un scan, vérifiez d'abord que vous avez bien lu chaque "
                "caractère, car un 0 et un O, ou un 8 et un B, se confondent "
                "facilement.",
                "Des chiffres justes ne prouvent pas que le document est "
                "authentique : l'algorithme est public. Le contrôle le plus "
                "utile consiste à comparer la MRZ avec la partie imprimée : "
                "nom, date de naissance et date d'expiration doivent être "
                "identiques. Un faussaire qui modifie le nom ou la date "
                "imprimés oublie souvent la MRZ.",
            ],
            bullets=[
                '<a href="/guides/verifier-une-carte-d-identite">Vérifier une '
                "carte d'identité ou un passeport</a> : tous les contrôles, "
                "MRZ comprise.",
                '<a href="/guides/savoir-si-un-pdf-a-ete-modifie">Savoir si un '
                "PDF a été modifié</a> : repérer une retouche numérique sur un "
                "justificatif d'identité en PDF.",
            ],
        ),
    ],
    faq=[
        (
            "Comment fonctionne le calcul OACI 7-3-1 modulo 10 des chiffres de contrôle MRZ ?",
            "Selon la norme OACI 9303, chaque caractère de la MRZ reçoit une "
            "valeur numérique où 0 à 9 gardent leur chiffre, les lettres A à Z "
            "valent 10 à 35 et le chevron de remplissage vaut 0. On multiplie "
            "chaque valeur par les poids cycliques 7, 3, 1, puis on retient le "
            "reste modulo 10.",
        ),
        (
            "Quelle différence entre une MRZ de passeport TD3, une carte d'identité 2021 TD1 et l'ancienne carte française ?",
            "Un passeport suit le format OACI TD3 sur 2 lignes de 44 "
            "caractères (88 au total). La carte d'identité française format "
            "carte bancaire émise depuis 2021 adopte le format TD1 sur 3 "
            "lignes de 30 caractères. L'ancienne carte plastifiée française "
            "(1988-2021) utilise un format national de 2 lignes de 36 "
            "caractères débutant par IDFRA.",
        ),
        (
            "Pourquoi une MRZ aux clés valides ne garantit-elle pas qu'un PDF de pièce d'identité est authentique ?",
            "La formule OACI 9303 étant publique, un faussaire soigneux ou un "
            "générateur automatisé sait recalculer tous les chiffres de "
            "contrôle après avoir modifié un nom ou une date de naissance. Il "
            "faut systématiquement comparer les champs de la MRZ avec la zone "
            "visuelle imprimée et vérifier l'absence de retouche dans la "
            "structure du PDF.",
        ),
    ],
)

EN = Tool(
    slug="mrz-checker",
    guides=["how-to-verify-an-id-card-or-passport", "how-to-spot-a-fake-rental-application"],
    kind="mrz",
    counterpart="verifier-une-mrz",
    modified="2026-12-30",
    title="MRZ Checker and Check Digit Calculator (Passport, ID)",
    description=(
        "Free MRZ checker for passports and ID cards: each check digit is "
        "recomputed and the expected one shown. Nothing leaves your browser."
    ),
    heading="MRZ checker",
    intro=(
        "Paste the lines of the MRZ, the band of <code>&lt;&lt;&lt;</code> "
        "characters at the bottom of a passport or on the back of an ID "
        "card. The tool recognises the format and checks every check digit. "
        "Everything runs in your browser: nothing is sent anywhere."
    ),
    placeholder=(
        "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
        "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
    ),
    key_points=[
        "The checker recomputes every field and composite MRZ check digit "
        "using the ICAO 9303 7-3-1 weights modulo 10 across TD3 passports, "
        "TD1/TD2 cards and 1988-2021 French ID cards.",
        "All checks run locally inside your browser: document numbers, names "
        "and birth dates never leave your device.",
        "Valid MRZ check digits confirm only internal consistency of the "
        "machine-readable lines, never that an ID document is genuine or "
        "unedited.",
    ],
    sections=[
        Section(
            "What is the MRZ?",
            paragraphs=[
                "The MRZ (machine readable zone) repeats the document's key "
                "data in a form machines can read: document type, country, "
                "name, number, date of birth, sex, expiry date. Its format "
                "is set by the international standard "
                '<a href="https://www.icao.int/publications/pages/publication.aspx?docnum=9303">'
                "ICAO 9303</a>.",
                "Several fields are followed by a check digit computed from "
                "that field, and a final digit checks the whole. A copying "
                "mistake or a clumsy edit breaks them.",
            ],
        ),
        Section(
            "Supported formats",
            bullets=[
                "<strong>Passport</strong>: 2 lines of 44 characters.",
                "<strong>French ID card since 2021</strong>, and most "
                "European ID cards: 3 lines of 30 characters.",
                "<strong>French ID card issued 1988-2021</strong>: 2 lines of "
                "36 characters, in a France-specific layout.",
                "<strong>Other documents with 2 lines of 36 characters</strong> "
                "(ICAO TD2).",
            ],
        ),
        Section(
            "How a check digit is computed",
            bullets=[
                "Each character gets a value: digits keep theirs, A is 10, B "
                "11 … Z 35, and the &lt; chevron is 0.",
                "Multiply those values, in order, by 7, 3, 1, 7, 3, 1…",
                "The check digit is the last digit of the sum (the remainder "
                "of the division by 10).",
            ],
        ),
        Section(
            "What the check proves, and what it does not",
            paragraphs=[
                "Wrong digits on a digital document are a strong signal: the "
                "MRZ was mistyped or edited. On a photo or a scan, first make "
                "sure you read every character right: 0 and O, or 8 and B, "
                "are easy to confuse.",
                "Right digits do not prove the document is genuine: the "
                "algorithm is public. The most useful check is to compare "
                "the MRZ with the printed part: name, date of birth and "
                "expiry date must match. A forger who edits the printed name "
                "or date often forgets the MRZ.",
            ],
            bullets=[
                '<a href="/en/guides/how-to-verify-an-id-card-or-passport">How to '
                "verify an ID card or passport</a>: every check, the MRZ "
                "included.",
                '<a href="/en/guides/how-to-tell-if-a-pdf-was-modified">How to '
                "tell if a PDF was modified</a>: spotting digital edits on an "
                "ID PDF.",
            ],
        ),
    ],
    faq=[
        (
            "How does the ICAO 7-3-1 modulo 10 check-digit calculation work?",
            "Under ICAO Doc 9303, each MRZ character converts to an integer: "
            "digits 0 to 9 keep their face value, letters A through Z map to "
            "10 through 35, and filler chevrons count as 0. Values are "
            "multiplied cyclically by the weights 7, 3, 1, and the sum modulo "
            "10 gives the check digit.",
        ),
        (
            "What is the difference between TD3 passport, TD1 2021 ID card and 1988-2021 French ID MRZ formats?",
            "Passports worldwide follow the ICAO TD3 layout of 2 lines of 44 "
            "characters (88 total). Credit-card-sized European IDs, including "
            "the French ID card issued since 2021, use the TD1 layout of 3 "
            "lines of 30 characters. Older laminated French ID cards "
            "(1988-2021) use a national 2-by-36 layout starting with IDFRA.",
        ),
        (
            "Why does a valid MRZ not rule out a forged ID PDF?",
            "Because the ICAO 9303 checksum formula is public, careful forgers "
            "and automated template generators recompute every check digit "
            "whenever they alter a name, birth date or document number. Always "
            "cross-check the decoded MRZ fields against the printed visual "
            "inspection zone and inspect the PDF file structure for signs of "
            "tampering.",
        ),
    ],
)
