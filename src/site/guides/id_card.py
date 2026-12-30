"""The id card guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-une-carte-d-identite",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-30",
    document_type="identity",
    tools=["verifier-une-mrz"],
    related=[
        "reperer-un-faux-dossier-de-location",
        "verifier-un-justificatif-de-domicile",
        "verifier-un-avis-d-imposition",
        "faux-justificatif-de-virement",
    ],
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
                "champs sont suivis d'un chiffre de contrôle défini par la "
                "<a href=\"https://www.icao.int/publications/pages/publication.aspx?docnum=9303\">"
                "norme OACI Doc 9303</a>.",
                "Recopiez les lignes dans notre <a href=\"/outils/"
                "verifier-une-mrz\">vérificateur de MRZ</a> : il reconnaît "
                "le format (passeport, nouvelle carte, ancienne carte "
                "française) et contrôle chaque chiffre. Sur une photo, "
                "relisez les caractères ambigus : 0 et O, 8 et B, 1 et I.",
            ],
            table=(
                (
                    "Format MRZ",
                    "Lignes × caractères",
                    "Chiffres de contrôle vérifiés",
                ),
                [
                    (
                        "TD1 — Carte d'identité format carte bancaire (depuis 2021)",
                        "3 lignes × 30 caractères",
                        "Numéro du titre, date de naissance, date d'expiration et clé composite globale",
                    ),
                    (
                        "CNI française ancien modèle (1988-2021)",
                        "2 lignes × 36 caractères",
                        "Numéro du document, date de naissance et clé composite (sans date d'expiration en MRZ)",
                    ),
                    (
                        "TD3 — Passeport biométrique ou électronique",
                        "2 lignes × 44 caractères",
                        "Numéro de passeport, date de naissance, date d'expiration, zone optionnelle et clé composite",
                    ),
                ],
            ),
        ),
        Section(
            heading="Comparer la MRZ et la partie imprimée",
            paragraphs=[
                "C'est le contrôle le plus révélateur, à croiser ensuite "
                "avec les autres pièces d'un <a href=\"/guides/reperer-un-"
                "faux-dossier-de-location\">dossier de location</a>. Le "
                "faussaire qui change le nom ou la date de naissance dans "
                "la partie visible oublie souvent de refaire la MRZ, ou la "
                "refait sans recalculer les chiffres de contrôle. Vérifiez "
                "que correspondent :",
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
                "le 31 décembre 2013, elle <a href=\"https://www.service-public.fr/particuliers/vosdroits/F35005\">"
                "reste valable 15 ans</a>, même si la date imprimée n'en "
                "indique que 10. Une carte « périmée » de moins de cinq ans "
                "n'est donc pas forcément un faux.",
            ],
        ),
        Section(
            heading="Examiner le fichier lui-même",
            paragraphs=[
                "Quand la copie est un PDF, son origine se lit dans ses "
                "métadonnées et sa structure : un fichier passé par un "
                "éditeur d'image ou de PDF, une photo d'identité recollée "
                "dans un objet image superposé, une police qui change sur "
                "le nom ou la date, une révision ajoutée après coup. Les "
                "indices sont détaillés dans <a href=\"/guides/savoir-si-un-"
                "pdf-a-ete-modifie\">notre guide sur les PDF modifiés</a>.",
            ],
        ),
        Section(
            heading="Protéger votre propre pièce d'identité",
            paragraphs=[
                "Une copie envoyée pour une location peut resservir à une "
                "usurpation d'identité. Le service gratuit de l'État "
                "<a href=\"https://filigrane.beta.gouv.fr\">FiligraneFacile</a> "
                "ajoute sur le document un filigrane précisant son "
                "destinataire et son usage, par exemple « Document "
                "exclusivement destiné à la location immobilière ».",
            ],
        ),
        Section(
            heading="Ce que fait trustyfile",
            paragraphs=[
                "Sur une pièce d'identité au format numérique, trustyfile "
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
            "Contrôlez d'abord les chiffres de contrôle de la bande MRZ "
            "selon la norme OACI 9303, puis vérifiez que le nom, la date de "
            "naissance, le numéro du titre et la date d'expiration encodés "
            "correspondent exactement aux mentions imprimées. Examinez "
            "ensuite la cohérence des dates de validité et, sur un PDF, "
            "l'historique et les objets du fichier.",
        ),
        (
            "Une carte d'identité périmée est-elle forcément invalide ?",
            "Pas nécessairement en France. Une ancienne carte nationale "
            "d'identité délivrée à une personne majeure entre le 2 janvier "
            "2004 et le 31 décembre 2013 bénéficie d'une prolongation "
            "automatique de cinq ans, soit quinze ans de validité au total "
            "sur le territoire français, même si la date d'expiration "
            "imprimée au verso n'indique que dix ans.",
        ),
        (
            "Une MRZ valide prouve-t-elle que la pièce est authentique ?",
            "Non. La formule de calcul modulo 10 des chiffres de contrôle "
            "de la MRZ est publique et décrite dans la norme OACI 9303 : un "
            "faussaire soigneux peut donc générer une bande mathématiquement "
            "valide. En revanche, une clé erronée sur un fichier numérique "
            "ou un écart entre la MRZ et le recto constitue une alerte "
            "sérieuse.",
        ),
        (
            "Comment envoyer une copie de sa pièce d'identité sans risquer l'usurpation ?",
            "Avant tout envoi pour une location ou une démarche en ligne, "
            "apposez un filigrane traversant le document à l'aide du service "
            "gratuit de l'État FiligraneFacile. Mentionnez explicitement la "
            "date, le nom du destinataire et l'usage unique autorisé afin de "
            "rendre la copie inutilisable pour ouvrir un compte ou souscrire "
            "un crédit frauduleux.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-an-id-card-or-passport",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-30",
    document_type="identity",
    tools=["mrz-checker"],
    related=[
        "how-to-spot-a-fake-rental-application",
        "how-to-verify-a-proof-of-address",
        "how-to-verify-a-french-tax-notice",
        "how-to-spot-a-fake-payment-proof",
    ],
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
                "and several fields are followed by a check digit specified "
                "in <a href=\"https://www.icao.int/publications/pages/publication.aspx?docnum=9303\">"
                "ICAO Doc 9303</a>.",
                "Copy the lines into our <a href=\"/en/tools/mrz-checker\">"
                "MRZ checker</a>: it recognises the format (passport, new "
                "card, old French card) and checks every digit. On a photo, "
                "re-read the ambiguous characters: 0 and O, 8 and B, 1 and I.",
            ],
            table=(
                (
                    "MRZ format",
                    "Lines × characters",
                    "Check digits verified",
                ),
                [
                    (
                        "TD1 — New French ID card (since 2021, credit-card size)",
                        "3 lines × 30 characters",
                        "Document number, date of birth, expiry date and overall composite check digit",
                    ),
                    (
                        "Old French national ID card (1988-2021)",
                        "2 lines × 36 characters",
                        "Document number, date of birth and composite check digit (no expiry date in the MRZ)",
                    ),
                    (
                        "TD3 — Biometric or machine-readable passport",
                        "2 lines × 44 characters",
                        "Passport number, date of birth, expiry date, optional data field and composite digit",
                    ),
                ],
            ),
        ),
        Section(
            heading="Compare the MRZ with the printed data",
            paragraphs=[
                "This is the most telling check, and should then be "
                "cross-checked against the rest of a "
                "<a href=\"/en/guides/how-to-spot-a-fake-rental-application\">"
                "rental application</a>. A forger who changes the name or "
                "date of birth in the visible part often forgets to redo "
                "the MRZ, or redoes it without recomputing the check "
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
                "it <a href=\"https://www.service-public.fr/particuliers/vosdroits/F35005?lang=en\">"
                "stays valid for 15 years</a>, even though the printed date "
                "says 10. A card \"expired\" for less than five years is "
                "therefore not necessarily fake.",
            ],
        ),
        Section(
            heading="Look at the file itself",
            paragraphs=[
                "When the copy is a PDF, its origin shows in its metadata "
                "and structure: a file run through an image or PDF editor, "
                "a pasted ID photo stored as a separate overlaid image "
                "object, a font that changes on the name or the date, a "
                "revision added afterwards. The tells are covered in "
                "<a href=\"/en/guides/how-to-tell-if-a-pdf-was-modified\">"
                "our guide to modified PDFs</a>.",
            ],
        ),
        Section(
            heading="Protect your own ID",
            paragraphs=[
                "A copy sent for a rental can be reused for identity theft. "
                "The French state's free <a href=\"https://filigrane.beta.gouv.fr\">"
                "FiligraneFacile</a> service adds a watermark naming who "
                "the document is for and why, for example \"For a rental "
                "application only\".",
            ],
        ),
        Section(
            heading="What trustyfile does",
            paragraphs=[
                "On a digital ID document, trustyfile reads the MRZ and "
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
            "Start by validating every check digit in the Machine Readable "
            "Zone under ICAO Doc 9303, then confirm that the encoded "
            "surname, given names, birth date, document number and expiry "
            "date match the printed fields letter for letter. Check the "
            "legal validity period next, and inspect a PDF copy for added "
            "revisions or overlaid images.",
        ),
        (
            "Is an expired French ID card necessarily invalid?",
            "Not always within France. An older-format French national "
            "identity card issued to an adult aged eighteen or over between "
            "2 January 2004 and 31 December 2013 automatically gained five "
            "extra years of validity, bringing the total to fifteen years "
            "even though the expiry date printed on the back still shows "
            "ten years.",
        ),
        (
            "Does a valid MRZ prove the ID is genuine?",
            "No. The modulo-10 weighting formula used for MRZ check digits "
            "is publicly documented in ICAO Doc 9303, meaning a careful "
            "forger can compute valid digits for invented data. A valid MRZ "
            "only proves internal mathematical consistency, whereas a failed "
            "check digit on a clear file or a mismatch with the printed "
            "face is a strong warning.",
        ),
        (
            "How can I send a copy of my ID without risking identity theft?",
            "Before sending any ID scan or PDF for a rental file or "
            "contract, stamp a visible watermark across the document using "
            "the French government's free FiligraneFacile tool. State the "
            "recipient's name, the date and the sole purpose of the copy so "
            "it cannot easily be recycled to open a bank account or take "
            "out credit.",
        ),
    ],
)
