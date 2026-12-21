"""The id card guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-une-carte-d-identite",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-14",
    tools=["verifier-une-mrz"],
    counterpart="how-to-verify-an-id-card-or-passport",
    title="Vérifier une carte d'identité ou un passeport",
    description=(
        "Copie de carte d'identité ou de passeport : MRZ et chiffres de "
        "contrôle, cohérence avec la partie imprimée, dates de validité, "
        "retouches du fichier."
    ),
    heading="Comment vérifier une carte d'identité ou un passeport",
    intro=(
        "Dans un dossier de location, une ouverture de compte ou une vente, "
        "on reçoit presque toujours une copie de la pièce d'identité, en "
        "photo ou en PDF. Une copie ne laisse pas contrôler les sécurités "
        "physiques (hologramme, encres, gravure laser). Il reste trois "
        "choses à vérifier : la MRZ, la cohérence des informations et "
        "l'origine du fichier."
    ),
    key_points=[
        (
            "Sur une copie de pièce d'identité, le contrôle le plus utile est "
            "la MRZ : ses chiffres de contrôle doivent être justes et ses "
            "données identiques à celles imprimées sur la pièce."
        ),
        (
            "La carte d'identité française existe en deux formats : "
            "l'ancienne (1988-2021) porte une MRZ de 2 lignes de 36 "
            "caractères, la nouvelle au format carte bancaire 3 lignes de 30."
        ),
        (
            "Des chiffres de contrôle justes ne prouvent pas l'authenticité, "
            "car l'algorithme est public ; des chiffres faux sur un document "
            "numérique sont en revanche un signal fort."
        ),
        (
            "Pour protéger votre propre pièce, ajoutez un filigrane avec le "
            "service gratuit de l'État FiligraneFacile avant de l'envoyer."
        ),
    ],
    sections=[
        Section(
            heading="Lire et vérifier la MRZ",
            paragraphs=[
                "La MRZ est la bande de caractères terminée par des "
                "chevrons (&lt;&lt;&lt;), en bas de la page photo d'un "
                "passeport ou au dos de la carte d'identité. Elle reprend le "
                "type de document, le pays, le nom, le numéro, la date de "
                "naissance, le sexe et la date d'expiration, et plusieurs "
                "champs sont suivis d'un chiffre de contrôle (norme OACI "
                "9303).",
                "Recopiez les lignes dans notre <a href=\"/outils/"
                "verifier-une-mrz\">vérificateur de MRZ</a> : il reconnaît "
                "le format (passeport, nouvelle carte, ancienne carte "
                "française) et contrôle chaque chiffre. Sur une photo, "
                "relisez les caractères ambigus : 0 et O, 8 et B, 1 et I.",
            ],
        ),
        Section(
            heading="Comparer la MRZ et la partie imprimée",
            paragraphs=[
                "C'est le contrôle le plus révélateur. Le faussaire qui "
                "change le nom ou la date de naissance dans la partie "
                "visible oublie souvent de refaire la MRZ, ou la refait "
                "sans recalculer les chiffres de contrôle. Vérifiez que "
                "correspondent :",
            ],
            bullets=[
                "le nom et les prénoms (sans accents dans la MRZ) ;",
                "la date de naissance, notée AAMMJJ dans la MRZ ;",
                "le numéro du document ;",
                "la date d'expiration, sauf sur l'ancienne carte française "
                "dont la MRZ n'en contient pas.",
            ],
        ),
        Section(
            heading="Vérifier les dates de validité",
            paragraphs=[
                "Un passeport d'adulte est valable 10 ans, la nouvelle "
                "carte d'identité aussi. Attention à l'ancienne carte : si "
                "elle a été délivrée à un majeur entre le 2 janvier 2004 et "
                "le 31 décembre 2013, elle <a href=\"https://www.service-public.fr/particuliers/vosdroits/F35005\">reste valable 15 ans</a>, même si la "
                "date imprimée n'en indique que 10. Une carte « périmée » de "
                "moins de cinq ans n'est donc pas forcément un faux.",
            ],
        ),
        Section(
            heading="Examiner le fichier lui-même",
            paragraphs=[
                "Quand la copie est un PDF, son origine se lit dans ses "
                "métadonnées et sa structure : un fichier passé par un "
                "éditeur d'image ou de PDF, une photo d'identité collée "
                "dont la résolution diffère du reste, une police qui "
                "change sur le nom ou la date, une révision ajoutée après "
                "coup. Les indices sont détaillés dans <a href=\"/guides/"
                "savoir-si-un-pdf-a-ete-modifie\">notre guide sur les PDF "
                "modifiés</a>.",
            ],
        ),
        Section(
            heading="Protéger votre propre pièce d'identité",
            paragraphs=[
                "Une copie envoyée pour une location peut resservir à une "
                "usurpation d'identité. Le service gratuit de l'État "
                "FiligraneFacile (filigrane.beta.gouv.fr) ajoute sur le "
                "document un filigrane précisant son destinataire et son "
                "usage, par exemple « Document exclusivement destiné à la "
                "location immobilière ».",
            ],
        ),
        Section(
            heading="Ce que fait TrustyFile",
            paragraphs=[
                "Sur une pièce d'identité au format numérique, TrustyFile "
                "lit la MRZ et vérifie ses chiffres de contrôle. Sur un "
                "scan ou une photo, où la lecture automatique introduit "
                "des erreurs, il ne contrôle que la structure de la MRZ, et "
                "cela pour ne pas accuser à tort un document authentique.",
            ],
        ),
    ],
    faq=[
        (
            "Comment vérifier une carte d'identité à partir d'une copie ?",
            "Vérifiez les chiffres de contrôle de la MRZ, comparez la MRZ avec "
            "le nom, la date de naissance et le numéro imprimés, contrôlez la "
            "date de validité, puis l'origine du fichier s'il s'agit d'un PDF.",
        ),
        (
            "Une carte d'identité périmée est-elle forcément invalide ?",
            "Pas toujours. Une carte délivrée à un majeur entre le 2 janvier "
            "2004 et le 31 décembre 2013 reste valable 15 ans, même si la date "
            "imprimée indique 10 ans.",
        ),
        (
            "Une MRZ valide prouve-t-elle que la pièce est authentique ?",
            "Non. L'algorithme des chiffres de contrôle est public. Une MRZ "
            "valide prouve seulement sa cohérence interne ; elle doit aussi "
            "correspondre à la partie imprimée.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-an-id-card-or-passport",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-14",
    tools=["mrz-checker"],
    counterpart="verifier-une-carte-d-identite",
    title="How to Verify an ID Card or Passport Copy",
    description=(
        "An ID card or passport copy in an application: the MRZ and its "
        "check digits, consistency with the printed data, validity dates, "
        "edits to the file."
    ),
    heading="How to verify an ID card or passport",
    intro=(
        "In a rental application, an account opening or a sale, what you "
        "receive is almost always a copy of the ID, as a photo or a PDF. A "
        "copy does not let you check the physical security features "
        "(hologram, inks, laser engraving). Three things remain to check: "
        "the MRZ, the consistency of the data and the origin of the file."
    ),
    key_points=[
        (
            "On a copy of an ID document, the most useful check is the MRZ: "
            "its check digits must be right and its data identical to what is "
            "printed on the document."
        ),
        (
            "The French ID card comes in two formats: the old one (1988-2021) "
            "has a 2-line MRZ of 36 characters, the new card-size one 3 lines "
            "of 30."
        ),
        (
            "Right check digits do not prove authenticity, since the "
            "algorithm is public; wrong check digits on a digital document "
            "are a strong signal."
        ),
        (
            "To protect your own ID, add a watermark with the French state's "
            "free FiligraneFacile service before sending it."
        ),
    ],
    sections=[
        Section(
            heading="Read and check the MRZ",
            paragraphs=[
                "The MRZ is the band of characters ending in chevrons "
                "(&lt;&lt;&lt;), at the bottom of a passport's photo page or "
                "on the back of an ID card. It repeats the document type, "
                "country, name, number, date of birth, sex and expiry date, "
                "and several fields are followed by a check digit (ICAO "
                "9303).",
                "Copy the lines into our <a href=\"/en/tools/mrz-checker\">"
                "MRZ checker</a>: it recognises the format (passport, new "
                "card, old French card) and checks every digit. On a photo, "
                "re-read the ambiguous characters: 0 and O, 8 and B, 1 and I.",
            ],
        ),
        Section(
            heading="Compare the MRZ with the printed data",
            paragraphs=[
                "This is the most telling check. A forger who changes the "
                "name or date of birth in the visible part often forgets to "
                "redo the MRZ, or redoes it without recomputing the check "
                "digits. Make sure these match:",
            ],
            bullets=[
                "surname and given names (without accents in the MRZ);",
                "the date of birth, written YYMMDD in the MRZ;",
                "the document number;",
                "the expiry date, except on the old French card, whose MRZ "
                "has none.",
            ],
        ),
        Section(
            heading="Check the validity dates",
            paragraphs=[
                "An adult passport is valid for 10 years, and so is the new "
                "French ID card. Beware of the old card: if it was issued "
                "to an adult between 2 January 2004 and 31 December 2013, "
                "it <a href=\"https://www.service-public.fr/particuliers/vosdroits/F35005?lang=en\">stays valid for 15 years</a>, even though the printed date "
                "says 10. A card \"expired\" for less than five years is "
                "therefore not necessarily fake.",
            ],
        ),
        Section(
            heading="Look at the file itself",
            paragraphs=[
                "When the copy is a PDF, its origin shows in its metadata "
                "and structure: a file run through an image or PDF editor, "
                "a pasted ID photo whose resolution differs from the rest, "
                "a font that changes on the name or the date, a revision "
                "added afterwards. The tells are covered in <a href=\"/en/"
                "guides/how-to-tell-if-a-pdf-was-modified\">our guide to "
                "modified PDFs</a>.",
            ],
        ),
        Section(
            heading="Protect your own ID",
            paragraphs=[
                "A copy sent for a rental can be reused for identity theft. "
                "The French state's free FiligraneFacile service "
                "(filigrane.beta.gouv.fr) adds a watermark naming who the "
                "document is for and why, for example \"For a rental "
                "application only\".",
            ],
        ),
        Section(
            heading="What TrustyFile does",
            paragraphs=[
                "On a digital ID document, TrustyFile reads the MRZ and "
                "checks its check digits. On a scan or a photo, where "
                "automatic reading introduces errors, it checks only the "
                "MRZ's structure, so as not to wrongly accuse a genuine "
                "document.",
            ],
        ),
    ],
    faq=[
        (
            "How do I verify an ID card from a copy?",
            "Check the MRZ check digits, compare the MRZ with the printed name, "
            "date of birth and number, check the validity date, then the "
            "file's origin if it is a PDF.",
        ),
        (
            "Is an expired French ID card necessarily invalid?",
            "Not always. A card issued to an adult between 2 January 2004 and "
            "31 December 2013 stays valid for 15 years, even though the printed "
            "date says 10.",
        ),
        (
            "Does a valid MRZ prove the ID is genuine?",
            "No. The check-digit algorithm is public. A valid MRZ only proves "
            "it is internally consistent; it must also match the printed data.",
        ),
    ],
)
