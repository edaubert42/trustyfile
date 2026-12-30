"""The proof of address guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-justificatif-de-domicile",
    audience="individuals",
    modified="2026-12-30",
    document_type="attestation",
    related=[
        "reperer-un-faux-dossier-de-location",
        "verifier-un-avis-d-imposition",
        "verifier-un-bulletin-de-salaire",
        "verifier-une-carte-d-identite",
    ],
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
            "Un collage laisse des traces mesurables : rectangle image posé sur le "
            "texte, blanc différent du fond, bruit ou compression concentrés sur un "
            "seul bloc."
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
                "Contrairement à une <a href=\"/guides/verifier-une-facture-"
                "falsifiee\">facture commerciale falsifiée</a>, le "
                "justificatif retouché part rarement de zéro. Le fraudeur "
                "reprend une vraie facture — la sienne, ou une trouvée en "
                "ligne — et remplace les seuls champs qui l'intéressent : "
                "nom, prénom, adresse.",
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
                "capture d'écran contredit ce qu'il prétend être. Les "
                "contrôles de structure et de révisions sont détaillés dans "
                "<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">notre "
                "guide sur les PDF modifiés</a>.",
            ],
        ),
        Section(
            heading="Chercher les traces d'un collage",
            paragraphs=[
                "Quand le nom est remplacé par une image plutôt que par du "
                "texte, le collage laisse des traces mesurables.",
            ],
            bullets=[
                "<strong>Bloc image superposé</strong> : un rectangle bitmap "
                "posé par-dessus une page vectorielle pour masquer l'ancien "
                "titulaire.",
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
                "rien à examiner. trustyfile classe alors le document comme "
                "<strong>non vérifiable</strong> plutôt que de lui attribuer "
                "un bon score par défaut. Beaucoup d'outils font l'inverse, "
                "ce qui est trompeur.",
                "Demander l'original numérique, plutôt qu'un scan ou une "
                "photo, transforme une vérification impossible en "
                "vérification possible. C'est la meilleure chose à faire "
                "quand on est en position de l'exiger.",
            ],
            table=(
                (
                    "Format reçu",
                    "Ce qui est vérifiable",
                    "Limite principale",
                ),
                [
                    (
                        "PDF natif avec code 2D-Doc",
                        "Signature cryptographique du nom, de l'adresse et de la date d'émission, plus structure PDF",
                        "Tous les fournisseurs n'apposent pas encore de code 2D-Doc",
                    ),
                    (
                        "PDF natif sans code 2D-Doc",
                        "Logiciel producteur, polices embarquées, historique de révisions, textes couverts et collages",
                        "Ne prouve pas l'existence effective du contrat chez le fournisseur",
                    ),
                    (
                        "Scan ou photo aplatie",
                        "Cohérence visuelle des dates, du montant, de l'adresse et du numéro client",
                        "Aucune couche texte ni métadonnée d'origine : document techniquement non vérifiable",
                    ),
                ],
            ),
        ),
        Section(
            heading="Contrôles de cohérence non techniques",
            paragraphs=[
                "De nombreux grands fournisseurs d'énergie et opérateurs "
                "apposent désormais un cachet conforme au standard officiel "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">2D-Doc "
                "de l'ANTS</a> (<a href=\"/guides/2d-doc-verifier-un-"
                "document-officiel\">comment le lire</a>). Pour une demande "
                "de titre d'identité, un justificatif sécurisé par 2D-Doc ne "
                "peut d'ailleurs pas être refusé selon la fiche "
                "<a href=\"https://www.service-public.fr/particuliers/vosdroits/F14807\">"
                "service-public.fr</a>, et dans un "
                "<a href=\"/guides/reperer-un-faux-dossier-de-location\">"
                "dossier de location</a> les pièces recevables sont encadrées "
                "par le <a href=\"https://www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">"
                "décret n° 2015-1437</a>.",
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
            "Vérifiez d'abord le code 2D-Doc signé s'il est présent sur la "
            "facture. Sur le PDF d'origine, comparez le logiciel producteur "
            "et les polices au fournisseur annoncé, puis cherchez les traces "
            "de retouche autour du nom et de l'adresse. Contrôlez enfin la "
            "date d'émission, l'antériorité de la période facturée et le "
            "format du numéro client.",
        ),
        (
            "Un justificatif de domicile scanné peut-il être vérifié ?",
            "Pas sur le plan technique. Un justificatif imprimé puis scanné "
            "ou photographié perd sa couche texte, ses polices embarquées, "
            "ses métadonnées et son historique de révisions. L'absence "
            "d'anomalie visible ne prouve alors rien, puisqu'il ne reste "
            "aucun signal interne à analyser : trustyfile classe donc ces "
            "copies aplaties comme non vérifiables.",
        ),
        (
            "Que demander pour pouvoir vérifier un justificatif de domicile ?",
            "Exigez le fichier PDF original tel qu'il est téléchargé depuis "
            "l'espace client du fournisseur d'énergie, d'eau, de téléphonie "
            "ou d'accès Internet, sans réimpression ni capture d'écran. Ce "
            "fichier natif conserve l'empreinte technique de la chaîne de "
            "facturation et, chez de nombreux grands opérateurs français, un "
            "code 2D-Doc signé vérifiable hors ligne.",
        ),
        (
            "Quels documents valent justificatif de domicile pour une location ?",
            "Dans un dossier de location régi par le décret n° 2015-1437, le "
            "bailleur peut demander les trois dernières quittances de loyer, "
            "une attestation sur l'honneur d'hébergement, le dernier avis de "
            "taxe foncière ou un titre de propriété. En pratique "
            "administrative courante, une facture d'énergie ou de télécom de "
            "moins de trois mois est également acceptée.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-proof-of-address",
    audience="individuals",
    modified="2026-12-30",
    document_type="attestation",
    related=[
        "how-to-spot-a-fake-rental-application",
        "how-to-verify-a-french-tax-notice",
        "how-to-verify-a-pay-slip",
        "how-to-verify-an-id-card-or-passport",
    ],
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
            "Pasting leaves measurable traces: an image patch laid over the text, "
            "a white that differs from the background, noise or compression "
            "concentrated on one block."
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
                "Unlike a <a href=\"/en/guides/how-to-spot-a-tampered-"
                "invoice\">tampered commercial invoice</a>, a forged proof "
                "of address rarely starts from scratch. The forger takes a "
                "real bill — their own, or one found online — and replaces "
                "only the fields they care about: name and address.",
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
                "screenshot tool contradicts what it claims to be. How to "
                "read producer tags and revisions is covered in "
                "<a href=\"/en/guides/how-to-tell-if-a-pdf-was-modified\">"
                "our guide to modified PDFs</a>.",
            ],
        ),
        Section(
            heading="Look for paste artifacts",
            paragraphs=[
                "When the name is replaced with an image rather than text, "
                "the paste leaves measurable traces.",
            ],
            bullets=[
                "<strong>Overlaid image block</strong>: a bitmap rectangle "
                "laid over a vector page to mask the previous account holder.",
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
                "means nothing when there was nothing to examine. trustyfile "
                "therefore reports such documents as "
                "<strong>unverifiable</strong> rather than giving them a good "
                "score by default. Many tools do the opposite, which is "
                "misleading.",
                "Asking for the digital original instead of a scan or a "
                "photo turns an impossible verification into a possible one. "
                "It is the single best move when you are in a position to "
                "insist.",
            ],
            table=(
                (
                    "Format received",
                    "What can be checked",
                    "Main limitation",
                ),
                [
                    (
                        "Born-digital PDF with 2D-Doc",
                        "Cryptographic signature on holder name, address and issue date, plus PDF internals",
                        "Not every utility or telecom provider prints a 2D-Doc barcode yet",
                    ),
                    (
                        "Born-digital PDF without 2D-Doc",
                        "Producing software, embedded fonts, incremental revisions, covered text and pasted blocks",
                        "Does not independently confirm the contract with the provider",
                    ),
                    (
                        "Flattened scan or smartphone photo",
                        "Visual plausibility of dates, billed amount, address and customer reference",
                        "No text layer or original metadata left: technically unverifiable",
                    ),
                ],
            ),
        ),
        Section(
            heading="Non-technical consistency checks",
            paragraphs=[
                "Many major French energy and telecom suppliers stamp bills "
                "with a barcode under the official "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">ANTS "
                "2D-Doc standard</a> (<a href=\"/en/guides/2d-doc-verifying-"
                "official-documents\">how 2D-Doc works</a>). For an ID card "
                "or passport application, a proof of address secured by a "
                "2D-Doc code cannot be refused under the "
                "<a href=\"https://www.service-public.fr/particuliers/vosdroits/F14807?lang=en\">"
                "service-public.fr rules</a>, while in a "
                "<a href=\"/en/guides/how-to-spot-a-fake-rental-application\">"
                "French rental application</a> acceptable address documents "
                "are governed by <a href=\"https://www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">"
                "decree no. 2015-1437</a>.",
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
            "Check the signed 2D-Doc barcode first when the bill carries "
            "one. On an original PDF, compare the producing software and "
            "embedded fonts against the claimed utility or telecom provider, "
            "and inspect the name and address block for overlaid patches or "
            "covered text. Finally, verify that the billing period precedes "
            "the issue date and fits the required recency window.",
        ),
        (
            "Can a scanned proof of address be verified?",
            "Not technically. Once a bill is printed and scanned or "
            "photographed, it loses its text layer, embedded fonts, producer "
            "metadata and revision history. Finding no technical anomaly on "
            "a flat image proves nothing because the underlying evidence is "
            "gone, which is why trustyfile marks flattened scans as "
            "unverifiable rather than scoring them clean.",
        ),
        (
            "What should I ask for to be able to verify a proof of address?",
            "Ask for the original born-digital PDF downloaded straight from "
            "the electricity, gas, water, phone or internet provider's "
            "customer portal, without re-saving or printing to PDF. That "
            "untouched file preserves the billing pipeline's technical "
            "fingerprint and, for many major French providers, carries a "
            "cryptographically signed 2D-Doc barcode that vouches for the "
            "holder's name and address.",
        ),
        (
            "Which documents count as proof of address for a French rental?",
            "Under French decree no. 2015-1437, a landlord may ask for the "
            "last three rent receipts, a sworn hosting certificate from the "
            "person housing the applicant, the latest property-tax notice or "
            "a title deed. For public services and everyday checks, a "
            "utility, telecom or internet bill dated within the past three "
            "months is the standard choice.",
        ),
    ],
)
