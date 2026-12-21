"""The mrz checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-une-mrz",
    guides=["verifier-une-carte-d-identite", "reperer-un-faux-dossier-de-location"],
    kind="mrz",
    counterpart="mrz-checker",
    modified="2026-11-11",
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
    sections=[
        Section(
            "Qu'est-ce que la MRZ ?",
            paragraphs=[
                "La MRZ (machine readable zone, zone de lecture "
                "automatique) reprend les informations essentielles du "
                "document sous une forme lisible par les machines : type de "
                "document, pays, nom, numéro, date de naissance, sexe, date "
                "d'expiration. Son format est fixé par la norme "
                "internationale OACI 9303.",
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
            ],
        ),
    ],
)

EN = Tool(
    slug="mrz-checker",
    guides=["how-to-verify-an-id-card-or-passport", "how-to-spot-a-fake-rental-application"],
    kind="mrz",
    counterpart="verifier-une-mrz",
    modified="2026-11-11",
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
    sections=[
        Section(
            "What is the MRZ?",
            paragraphs=[
                "The MRZ (machine readable zone) repeats the document's key "
                "data in a form machines can read: document type, country, "
                "name, number, date of birth, sex, expiry date. Its format "
                "is set by the international standard ICAO 9303.",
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
            ],
        ),
    ],
)
