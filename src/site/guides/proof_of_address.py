"""The proof of address guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-justificatif-de-domicile",
    audience="individuals",
    modified="2026-12-14",
    counterpart="how-to-verify-a-proof-of-address",
    title="Vérifier un justificatif de domicile",
    description=(
        "Facture d'énergie, de téléphonie ou d'accès Internet fournie en "
        "justificatif de domicile : les contrôles techniques qui révèlent "
        "un document retouché."
    ),
    heading="Comment vérifier un justificatif de domicile",
    intro=(
        "Le justificatif de domicile est l'un des documents les plus "
        "falsifiés, parce qu'il est demandé partout et vérifié presque "
        "nulle part. Dans la majorité des cas, il s'agit d'une facture "
        "authentique appartenant à quelqu'un d'autre, dont on a remplacé "
        "le nom et l'adresse."
    ),
    key_points=[
        (
            "Un faux justificatif de domicile est le plus souvent la vraie facture "
            "d'un tiers dont on a remplacé le nom et l'adresse."
        ),
        (
            "Une facture d'énergie ou de télécom produite par un traitement de "
            "texte, un convertisseur en ligne ou une capture d'écran contredit le "
            "fournisseur qu'elle annonce."
        ),
        (
            "Un collage laisse des traces mesurables : rupture de résolution, blanc "
            "différent du fond, bruit ou compression concentrés sur un seul bloc."
        ),
        (
            "Un justificatif scanné ou photographié n'est pas vérifiable "
            "techniquement : demandez le PDF d'origine."
        ),
    ],
    sections=[
        Section(
            heading="Le scénario dominant : substitution de nom",
            paragraphs=[
                "Contrairement à la facture frauduleuse, le justificatif "
                "falsifié part rarement de zéro. Le fraudeur reprend une "
                "vraie facture — la sienne, ou une trouvée en ligne — et "
                "remplace les seuls champs qui l'intéressent : nom, prénom, "
                "adresse.",
                "Cette retouche très localisée est justement ce qui la rend "
                "détectable : le reste du document est authentique, donc "
                "toute incohérence se concentre sur la zone modifiée.",
            ],
        ),
        Section(
            heading="Comparer le logiciel émetteur au fournisseur annoncé",
            paragraphs=[
                "Les grands fournisseurs d'énergie et opérateurs télécoms "
                "génèrent leurs factures par des chaînes industrielles, avec "
                "des empreintes techniques très stables : même producteur "
                "PDF, mêmes polices embarquées, même structure interne d'un "
                "mois sur l'autre.",
                "Un document qui se présente comme émis par un grand "
                "fournisseur mais dont le producteur est un éditeur de "
                "bureautique, un convertisseur en ligne ou un outil de "
                "capture d'écran, contredit ce qu'il prétend être.",
            ],
        ),
        Section(
            heading="Chercher les traces d'un collage",
            paragraphs=[
                "Quand le nom est remplacé par une image plutôt que par du "
                "texte, le collage laisse des traces mesurables.",
            ],
            bullets=[
                "<strong>Rupture de résolution</strong> : un bloc à 96 dpi "
                "posé sur une page à 300 dpi.",
                "<strong>Blanc qui n'est pas le même blanc</strong> : le "
                "fond du document est rarement du blanc pur, celui d'un "
                "rectangle collé l'est souvent.",
                "<strong>Bruit local incohérent</strong> : un scan possède "
                "un bruit homogène sur toute la page ; une zone recollée est "
                "anormalement lisse ou anormalement bruitée.",
                "<strong>Artefacts de compression JPEG</strong> concentrés "
                "autour d'un seul bloc de texte.",
            ],
        ),
        Section(
            heading="Le cas du document scanné : savoir dire \"je ne sais pas\"",
            paragraphs=[
                "Un justificatif scanné puis aplati en image ne contient "
                "plus ni couche texte, ni polices, ni historique de "
                "révisions. La quasi-totalité des contrôles décrits ici "
                "deviennent inapplicables.",
                "C'est un point de méthode important : dans ce cas, "
                "l'absence d'anomalie ne veut rien dire, puisqu'il n'y avait "
                "rien à examiner. TrustyFile classe alors le document comme "
                "<strong>non vérifiable</strong> plutôt que de lui attribuer "
                "un bon score par défaut. Beaucoup d'outils font l'inverse, "
                "ce qui est trompeur.",
                "Demander l'original numérique, plutôt qu'un scan ou une "
                "photo, transforme une vérification impossible en "
                "vérification possible. C'est la meilleure chose à faire "
                "quand on est en position de l'exiger.",
            ],
        ),
        Section(
            heading="Contrôles de cohérence non techniques",
            paragraphs=[
                "Pour une demande de carte d'identité ou de passeport, un "
                "justificatif sécurisé par un code 2D-Doc ne peut pas être "
                "refusé : voir la fiche "
                "<a href=\"https://www.service-public.fr/particuliers/vosdroits/F14807\">service-public.fr</a>.",
            ],
            bullets=[
                "La date de facture est-elle bien dans la fenêtre exigée "
                "(souvent trois mois) ?",
                "La période de consommation est-elle antérieure à la date "
                "d'émission ? Une facture qui facture le futur est une "
                "anomalie.",
                "Le numéro de client suit-il le format du fournisseur ?",
                "Le montant est-il plausible pour le logement et la saison ?",
            ],
        ),
    ],
    faq=[
        (
            "Comment savoir si un justificatif de domicile est faux ?",
            "Comparez le logiciel qui a produit le PDF au fournisseur annoncé, "
            "cherchez les traces de collage autour du nom et de l'adresse, et "
            "contrôlez la cohérence : date dans la fenêtre exigée, période de "
            "consommation antérieure à l'émission, numéro client au format du "
            "fournisseur.",
        ),
        (
            "Un justificatif de domicile scanné peut-il être vérifié ?",
            "Pas techniquement. Un scan aplati ne contient plus ni texte, ni "
            "polices, ni historique : l'absence d'anomalie ne veut alors rien "
            "dire. TrustyFile le classe non vérifiable plutôt que de lui donner "
            "un bon score.",
        ),
        (
            "Que demander pour pouvoir vérifier un justificatif de domicile ?",
            "Le PDF original, téléchargé depuis l'espace client du fournisseur, "
            "plutôt qu'un scan ou une photo.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-proof-of-address",
    audience="individuals",
    modified="2026-12-14",
    counterpart="verifier-un-justificatif-de-domicile",
    title="How to verify a proof of address",
    description=(
        "Utility, telecom and internet bills used as proof of address: the "
        "technical checks that reveal an edited document, and when the "
        "checks simply cannot apply."
    ),
    heading="How to verify a proof of address",
    intro=(
        "Proof of address is among the most forged documents, because it "
        "is requested everywhere and verified almost nowhere. In most "
        "cases it is a genuine bill belonging to somebody else, with the "
        "name and address swapped."
    ),
    key_points=[
        (
            "A fake proof of address is usually someone else's genuine bill with "
            "the name and address replaced."
        ),
        (
            "A utility or telecom bill produced by a word processor, an online "
            "converter or a screenshot tool contradicts the provider it claims to "
            "come from."
        ),
        (
            "Pasting leaves measurable traces: a resolution break, a white that "
            "differs from the background, noise or compression concentrated on one "
            "block."
        ),
        (
            "A scanned or photographed proof of address cannot be verified "
            "technically: ask for the original PDF."
        ),
    ],
    sections=[
        Section(
            heading="The dominant scenario: name substitution",
            paragraphs=[
                "Unlike a fraudulent invoice, a forged proof of address "
                "rarely starts from scratch. The forger takes a real bill — "
                "their own, or one found online — and replaces only the "
                "fields they care about: name and address.",
                "That very localised edit is what makes it detectable: the "
                "rest of the document is genuine, so every inconsistency "
                "concentrates on the edited area.",
            ],
        ),
        Section(
            heading="Compare the producing software with the claimed issuer",
            paragraphs=[
                "Large utilities and telecom operators generate bills "
                "through industrial pipelines with very stable technical "
                "fingerprints: same PDF producer, same embedded fonts, same "
                "internal structure month after month.",
                "A document claiming to come from a major supplier whose "
                "producer is an office suite, an online converter or a "
                "screenshot tool contradicts what it claims to be.",
            ],
        ),
        Section(
            heading="Look for paste artifacts",
            paragraphs=[
                "When the name is replaced with an image rather than text, "
                "the paste leaves measurable traces.",
            ],
            bullets=[
                "<strong>Resolution break</strong>: a 96 dpi block sitting on "
                "a 300 dpi page.",
                "<strong>White that is not the same white</strong>: a "
                "document background is rarely pure white, a pasted "
                "rectangle often is.",
                "<strong>Inconsistent local noise</strong>: a scan has "
                "uniform noise across the page; a re-pasted region is "
                "abnormally smooth or abnormally noisy.",
                "<strong>JPEG compression artifacts</strong> concentrated "
                "around one block of text.",
            ],
        ),
        Section(
            heading="The scanned document: knowing when to say \"I don't know\"",
            paragraphs=[
                "A document scanned and flattened into an image has no text "
                "layer, no fonts and no revision history left. Nearly every "
                "check described here becomes inapplicable.",
                "This matters methodologically: the absence of anomalies "
                "means nothing when there was nothing to examine. TrustyFile "
                "therefore reports such documents as "
                "<strong>unverifiable</strong> rather than giving them a good "
                "score by default. Many tools do the opposite, which is "
                "misleading.",
                "Asking for the digital original instead of a scan or a "
                "photo turns an impossible verification into a possible one. "
                "It is the single best move when you are in a position to "
                "insist.",
            ],
        ),
        Section(
            heading="Non-technical consistency checks",
            paragraphs=[
                "For an ID card or passport application, a proof of address "
                "secured by a 2D-Doc code cannot be refused: see the "
                "<a href=\"https://www.service-public.fr/particuliers/vosdroits/F14807?lang=en\">service-public.fr</a> page.",
            ],
            bullets=[
                "Is the bill date inside the required window, often three "
                "months?",
                "Is the consumption period earlier than the issue date? A "
                "bill charging for the future is an anomaly.",
                "Does the customer number match the supplier's format?",
                "Is the amount plausible for the property and the season?",
            ],
        ),
    ],
    faq=[
        (
            "How can I tell if a proof of address is fake?",
            "Compare the software that produced the PDF with the claimed "
            "provider, look for paste artifacts around the name and address, "
            "and check consistency: issue date within the required window, "
            "billing period before the issue date, customer number in the "
            "provider's format.",
        ),
        (
            "Can a scanned proof of address be verified?",
            "Not technically. A flattened scan has no text layer, no fonts and "
            "no history left, so finding no anomaly means nothing. TrustyFile "
            "marks it unverifiable rather than giving it a good score.",
        ),
        (
            "What should I ask for to be able to verify a proof of address?",
            "The original PDF, downloaded from the provider's customer account, "
            "rather than a scan or a photo.",
        ),
    ],
)
