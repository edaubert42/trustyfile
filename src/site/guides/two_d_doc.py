"""The two d doc guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="2d-doc-verifier-un-document-officiel",
    audience="method",
    modified="2026-12-30",
    counterpart="2d-doc-verifying-official-documents",
    title="Lecteur 2D-Doc : lire et vérifier un code 2D-Doc en ligne",
    description=(
        "Lisez et vérifiez gratuitement le 2D-Doc d'un avis d'imposition, "
        "d'un bulletin de salaire ou d'une attestation, depuis le PDF ou une "
        "photo, sans application."
    ),
    heading="Code 2D-Doc : le lire, et vérifier qu'il est authentique",
    intro=(
        "Pour lire un code 2D-Doc, inutile d'installer une application : "
        "déposez le PDF, ou une photo du code, et trustyfile le décode puis "
        "vérifie sa signature. "
        "Tous les contrôles décrits dans les autres guides sont des "
        "faisceaux d'indices : ils rendent une fraude probable ou "
        "improbable, jamais certaine. Le 2D-Doc est différent — il repose "
        "sur de la cryptographie, et permet une réponse tranchée. Pour "
        "contrôler un document immédiatement, vous pouvez "
        '<a href="/">déposer un PDF ou scanner un 2D-Doc avec la caméra</a>.'
    ),
    key_points=[
        (
            "Le 2D-Doc est un code DataMatrix défini par l'ANTS, imprimé sur les "
            "avis d'imposition, justificatifs de domicile, bulletins de paie, "
            "cartes d'identité CNIe et attestations."
        ),
        (
            "Si les données du code diffèrent du texte imprimé, le visuel du "
            "document a été retouché."
        ),
        (
            "Une signature ECDSA valide prouve que les données du code ont été "
            "émises par l'organisme signataire et n'ont pas été modifiées ; elle "
            "ne couvre pas le reste de la page."
        ),
        (
            "trustyfile décode le 2D-Doc depuis un PDF ou la caméra et vérifie sa "
            "signature hors ligne avec les certificats publiés par l'ANTS."
        ),
    ],
    sections=[
        Section(
            heading="Ce qu'est un 2D-Doc et quels documents en portent",
            paragraphs=[
                "Le 2D-Doc est un code-barres bidimensionnel, au format "
                "DataMatrix, <a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">spécifié par l'ANTS</a> (Agence nationale des titres "
                "sécurisés). Il contient deux éléments : les données clés du "
                "document en clair (nom, montant, date, référence), et une "
                "<strong>signature cryptographique ECDSA</strong> de ces "
                "données, produite avec la clé privée de l'émetteur.",
                "La spécification technique de l'ANTS couvre aujourd'hui les "
                "principales familles de justificatifs français :",
            ],
            bullets=[
                "<strong>Avis d'impôt</strong> (impôt sur le revenu, ASDIR, "
                "taxe foncière) : numéro fiscal, référence de l'avis, revenu "
                "fiscal de référence et nombre de parts — voir comment "
                '<a href="/guides/verifier-un-avis-d-imposition">vérifier un avis d\'imposition</a>.',
                "<strong>Justificatifs de domicile</strong> (factures et "
                "attestations de contrat d'électricité, de gaz, d'eau ou de "
                "télécoms) : nom du titulaire, adresse du point de livraison "
                "et date d'émission — voir comment "
                '<a href="/guides/verifier-un-justificatif-de-domicile">vérifier un justificatif de domicile</a>.',
                "<strong>Bulletins de paie</strong> et relevés de prestations "
                "sociales : identité du salarié, employeur, période et net "
                "fiscal ou net à payer — voir comment "
                '<a href="/guides/verifier-un-bulletin-de-salaire">vérifier un bulletin de salaire</a>.',
                "<strong>Cartes nationales d'identité électroniques "
                "(CNIe)</strong>, titres de séjour et récépissés : état "
                "civil, numéro de titre et date de délivrance imprimés au "
                "verso en complément de la bande MRZ — voir comment "
                '<a href="/guides/verifier-une-carte-d-identite">vérifier une carte d\'identité</a>.',
                "<strong>Attestations administratives et professionnelles</strong> : "
                "attestations de droits Assurance Maladie ou France Travail, "
                "cartes professionnelles, relevés de points et certificats "
                "d'immatriculation.",
            ],
        ),
        Section(
            heading="Pourquoi c'est plus fort que tout le reste",
            paragraphs=[
                "Les métadonnées se réécrivent, les polices se réimitent, un "
                "scan efface les traces. Une signature cryptographique, non : "
                "sans la clé privée de l'émetteur, on ne peut pas produire "
                "une signature valide pour des données modifiées.",
                "Cela donne deux contrôles distincts, et il faut les "
                "distinguer :",
            ],
            bullets=[
                "<strong>Le code est-il lisible et cohérent ?</strong> Les "
                "données encodées correspondent-elles au texte imprimé sur le "
                "document ? Si le PDF affiche un montant et que le code en "
                "contient un autre, quelqu'un a retouché le visuel sans "
                "pouvoir toucher au code.",
                "<strong>La signature est-elle valide ?</strong> Cela demande "
                "le certificat de l'émetteur et une vérification ECDSA. "
                "C'est le contrôle qui permet d'affirmer que les données "
                "signées sont authentiques, et non simplement \"sans anomalie "
                "détectée\".",
            ],
        ),
        Section(
            heading="2D-Doc, QR code classique ou portail émetteur",
            paragraphs=[
                "On confond souvent le DataMatrix 2D-Doc avec un QR code "
                "ordinaire, ou avec la vérification sur le portail web de "
                "l'administration. Ces trois mécanismes n'offrent pas du tout "
                "la même garantie :",
            ],
            table=(
                ("Mécanisme", "Ce qu'il prouve", "Fonctionne hors ligne", "Limite principale"),
                [
                    (
                        "<strong>2D-Doc (ANTS DataMatrix signé ECDSA)</strong>",
                        "Authenticité et intégrité cryptographique des champs encodés (nom, montant, date, référence)",
                        "Oui, avec la liste de certificats publics ANTS",
                        "Ne couvre pas le reste de la mise en page ni l'identité de la personne qui remet le fichier",
                    ),
                    (
                        "<strong>QR code classique</strong>",
                        "Simple texte ou lien URL encodé sans signature standardisée",
                        "Lecture oui, aucune preuve d'origine",
                        "N'importe qui peut générer un QR code renvoyant vers un domaine sosie frauduleux",
                    ),
                    (
                        "<strong>Portail émetteur (SVAIR / Urssaf)</strong>",
                        "Existence et validité actuelle de l'acte dans la base officielle de l'organisme",
                        "Non, interrogation en direct du guichet officiel",
                        "Disponible uniquement pour les organismes qui proposent un service public de contrôle",
                    ),
                ],
            ),
        ),
        Section(
            heading="Où en est trustyfile",
            paragraphs=[
                "trustyfile fait les deux contrôles, sur un PDF déposé comme "
                "via la caméra. Il décode le 2D-Doc et compare les données "
                "encodées au texte visible, ce qui attrape les retouches "
                "visuelles. Il vérifie ensuite la signature ECDSA, hors "
                "ligne, avec les certificats publiés par l'ANTS.",
                "Une signature valide prouve une chose précise : les données "
                "contenues dans le code ont bien été émises par l'organisme "
                "signataire et n'ont pas été modifiées. Elle ne dit rien des "
                "parties de la page que le code ne reprend pas, ni de "
                "l'identité de la personne qui vous transmet le document. "
                "Et quand le certificat de l'émetteur est introuvable, ou le "
                "code illisible, trustyfile le dit plutôt que de conclure.",
            ],
        ),
        Section(
            heading="Le contrôle officiel en parallèle",
            paragraphs=[
                "Pour un avis d'imposition, l'administration fiscale propose "
                "le service <a href=\"https://cfsmsp.impots.gouv.fr/secavis/\">SVAIR</a> "
                "où saisir le numéro fiscal et la référence de l'avis ; pour "
                "un sous-traitant, l'Urssaf propose la <a href=\"https://www.urssaf.fr/accueil/outils-documentation/outils/verification-attestation.html\">vérification d'attestation en ligne</a>. "
                "La réponse vient de la source elle-même, ce qui complète "
                "idéalement la preuve cryptographique.",
                "Règle générale : quand l'émetteur offre un moyen de "
                "vérifier directement auprès de lui, croisez toujours le "
                "2D-Doc avec ce guichet officiel.",
            ],
        ),
    ],
    faq=[
        (
            "Comment vérifier un code 2D-Doc ?",
            "Il faut décoder le code DataMatrix, comparer chaque champ "
            "extrait avec le texte imprimé sur la page, puis contrôler la "
            "signature cryptographique ECDSA à l'aide du certificat public de "
            "l'émetteur référencé par l'ANTS. trustyfile effectue ces trois "
            "étapes gratuitement sur un PDF déposé ou par lecture caméra.",
        ),
        (
            "Un 2D-Doc est-il un QR code ?",
            "Non, un 2D-Doc n'est pas un QR code mais un code-barres "
            "DataMatrix obéissant au standard français de l'ANTS. Une "
            "application générique affiche parfois une chaîne brute de "
            "caractères, mais elle ne vérifie pas la signature ECDSA de "
            "l'organisme émetteur et ne compare pas ces champs au document.",
        ),
        (
            "Un 2D-Doc valide prouve-t-il que le document est authentique ?",
            "Une signature 2D-Doc valide prouve avec certitude mathématique "
            "que les données inscrites dans le code ont été signées par "
            "l'émetteur officiel sans modification ultérieure. En revanche, "
            "elle ne garantit pas les zones de la page absentes du code, ni "
            "que la personne qui présente le justificatif en est le titulaire.",
        ),
        (
            "Que conclure si un document n'a pas de 2D-Doc ?",
            "L'absence de code 2D-Doc ne rend pas un document suspect en soi, "
            "car beaucoup d'entreprises, de banques et d'employeurs n'en "
            "apposent pas encore sur leurs PDF. Il faut alors analyser la "
            "structure technique du fichier PDF et vérifier la pièce "
            "directement auprès de l'organisme supposé l'avoir émise.",
        ),
    ],
)

EN = Guide(
    slug="2d-doc-verifying-official-documents",
    audience="method",
    modified="2026-12-30",
    counterpart="2d-doc-verifier-un-document-officiel",
    title="2D-Doc Reader: Read and Verify a French 2D-Doc Code Online",
    description=(
        "Read and verify the 2D-Doc barcode on French tax notices, pay slips "
        "and certificates for free, from the PDF or a photo of the code. No "
        "app to install."
    ),
    heading="2D-Doc: read the code, and check it is genuine",
    intro=(
        "No app is needed to read a 2D-Doc: upload the PDF, or a photo of the "
        "code, and trustyfile decodes it and verifies its signature. "
        "Every check described in the other guides is circumstantial — it "
        "makes fraud more or less likely, never certain. 2D-Doc is "
        "different: it rests on cryptography, and allows a clear-cut "
        "answer. To check a document right now, you can "
        '<a href="/en">upload a PDF or scan a 2D-Doc live with your camera</a>.'
    ),
    key_points=[
        (
            "2D-Doc is a DataMatrix barcode defined by the French ANTS, printed on "
            "tax notices, proofs of address, pay slips, CNIe identity cards and "
            "official certificates."
        ),
        (
            "If the data in the code differs from the printed text, the visible "
            "document has been edited."
        ),
        (
            "A valid ECDSA signature proves the data in the code was issued by the "
            "signing organisation and has not been altered; it does not cover the "
            "rest of the page."
        ),
        (
            "trustyfile decodes the 2D-Doc from a PDF or your camera and verifies "
            "its signature offline against the certificates published by ANTS."
        ),
    ],
    sections=[
        Section(
            heading="What a 2D-Doc is and which documents carry one",
            paragraphs=[
                "2D-Doc is a two-dimensional DataMatrix barcode specified by "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">the French ANTS</a> (national agency for secure documents). It "
                "holds two things: the document's key data in clear text "
                "(name, amount, date, reference), and an "
                "<strong>ECDSA cryptographic signature</strong> over that "
                "data, produced with the issuer's private key.",
                "The ANTS specification covers the main families of French "
                "official and everyday supporting documents:",
            ],
            bullets=[
                "<strong>French tax notices</strong> (<em>avis d'impôt</em>, "
                "ASDIR, property tax): tax number, notice reference, "
                "reference tax income and household shares — see "
                '<a href="/en/guides/how-to-verify-a-french-tax-notice">how to verify a French tax notice</a>.',
                "<strong>Proofs of address</strong> (electricity, gas, water "
                "and telecom bills or contract certificates): account holder, "
                "service address and issue date — see "
                '<a href="/en/guides/how-to-verify-a-proof-of-address">how to verify a proof of address</a>.',
                "<strong>Pay slips</strong> and social-benefit statements: "
                "employee name, employer, pay period and net or taxable pay "
                "— see "
                '<a href="/en/guides/how-to-verify-a-pay-slip">how to verify a pay slip</a>.',
                "<strong>Electronic national identity cards (CNIe)</strong>, "
                "residence permits and receipts: civil-status fields, card "
                "number and issue date printed on the back alongside the MRZ "
                "— see "
                '<a href="/en/guides/how-to-verify-an-id-card-or-passport">how to verify an ID card or passport</a>.',
                "<strong>Official and professional certificates</strong>: "
                "health-insurance and France Travail entitlement "
                "attestations, professional cards, driving-licence point "
                "statements and vehicle registration certificates.",
            ],
        ),
        Section(
            heading="Why it beats everything else",
            paragraphs=[
                "Metadata can be rewritten, fonts can be imitated, a scan "
                "erases the traces. A cryptographic signature cannot: "
                "without the issuer's private key you cannot produce a valid "
                "signature over modified data.",
                "That yields two distinct checks, and the difference between "
                "them matters:",
            ],
            bullets=[
                "<strong>Is the code readable and consistent?</strong> Does "
                "the encoded data match the text printed on the document? If "
                "the PDF shows one amount and the code holds another, "
                "somebody edited the visual without being able to touch the "
                "code.",
                "<strong>Is the signature valid?</strong> This requires the "
                "issuer's certificate and an ECDSA verification. It is the "
                "check that can assert the signed fields are genuine, rather "
                "than merely \"no anomaly detected\".",
            ],
        ),
        Section(
            heading="2D-Doc vs standard QR code vs issuer portal",
            paragraphs=[
                "A 2D-Doc DataMatrix is often confused with an ordinary QR "
                "code or with checking a reference number on an agency's "
                "website. Those three mechanisms give very different "
                "guarantees:",
            ],
            table=(
                ("Mechanism", "What it proves", "Works offline", "Main limitation"),
                [
                    (
                        "<strong>2D-Doc (ANTS ECDSA-signed DataMatrix)</strong>",
                        "Cryptographic origin and integrity of the encoded fields (name, amount, date, reference)",
                        "Yes, using bundled public ANTS certificates",
                        "Does not cover page areas outside the barcode or confirm who is handing over the file",
                    ),
                    (
                        "<strong>Standard QR code</strong>",
                        "Plain text or web URL encoded with no standardised digital signature",
                        "Readable offline, zero proof of origin",
                        "Anyone can generate a QR code pointing to a look-alike phishing site",
                    ),
                    (
                        "<strong>Issuer portal (SVAIR / URSSAF)</strong>",
                        "Live existence and current status of the record inside the authority's database",
                        "No, requires querying the official portal online",
                        "Only exists where the issuing authority operates a public verification service",
                    ),
                ],
            ),
        ),
        Section(
            heading="Where trustyfile stands",
            paragraphs=[
                "trustyfile runs both checks on an uploaded PDF or a live "
                "camera scan. It decodes the 2D-Doc and compares the encoded "
                "data against the visible text, which catches visual edits. "
                "It then verifies the ECDSA signature, offline, with the "
                "certificates published by ANTS.",
                "A valid signature proves one precise thing: the data held "
                "in the code was issued by the signing organisation and has "
                "not been altered. It says nothing about the parts of the "
                "page the code does not carry, nor about who is sending you "
                "the document. And when the issuer's certificate cannot be "
                "found, or the code cannot be read, trustyfile says so "
                "rather than conclude.",
            ],
        ),
        Section(
            heading="Check with the issuer in parallel",
            paragraphs=[
                "For a French tax notice, the tax administration runs the "
                "<a href=\"https://cfsmsp.impots.gouv.fr/secavis/\">SVAIR portal</a> "
                "where you enter the tax number and notice reference; for a "
                "subcontractor, URSSAF provides its online "
                "<a href=\"https://www.urssaf.fr/accueil/outils-documentation/outils/verification-attestation.html\">certificate verification tool</a>. "
                "The answer comes straight from the source database, which "
                "complements offline cryptography.",
                "General rule: when the issuer offers a way to verify "
                "directly with them, pair the 2D-Doc check with that "
                "official portal.",
            ],
        ),
    ],
    faq=[
        (
            "How do I verify a 2D-Doc barcode?",
            "Decode the DataMatrix barcode, compare every extracted field "
            "against the text printed on the page, and verify its ECDSA "
            "cryptographic signature against the issuer's public certificate "
            "published by ANTS. trustyfile performs all three steps "
            "automatically for free from an uploaded PDF, an image, or your "
            "camera.",
        ),
        (
            "Is a 2D-Doc a QR code?",
            "No, a 2D-Doc is a DataMatrix barcode governed by the French ANTS "
            "specification rather than an ordinary QR code. Generic barcode "
            "apps may display a raw string of characters, but they neither "
            "verify the issuer's ECDSA digital signature nor compare the "
            "decoded values against the document.",
        ),
        (
            "Does a valid 2D-Doc prove the document is genuine?",
            "A valid 2D-Doc signature mathematically proves that the specific "
            "fields encoded inside the barcode were signed by the authorised "
            "issuer and have not been altered since. However, it does not "
            "cover surrounding figures omitted from the barcode, nor does it "
            "confirm the identity of the person submitting it.",
        ),
        (
            "What if a document has no 2D-Doc?",
            "The absence of a 2D-Doc barcode is not suspicious on its own, "
            "because many private employers, banks and commercial suppliers "
            "do not print one on their PDFs. When no barcode is present, "
            "rely on structural PDF analysis and verify key identifiers "
            "directly with the issuing organisation.",
        ),
    ],
)
