"""The two d doc guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="2d-doc-verifier-un-document-officiel",
    audience="method",
    modified="2026-12-14",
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
        "déposez le PDF, ou une photo du code, et TrustyFile le décode puis "
        "vérifie sa signature. "
        "Tous les contrôles décrits dans les autres guides sont des "
        "faisceaux d'indices : ils rendent une fraude probable ou "
        "improbable, jamais certaine. Le 2D-Doc est différent — il repose "
        "sur de la cryptographie, et permet une réponse tranchée."
    ),
    key_points=[
        (
            "Le 2D-Doc est un code DataMatrix défini par l'ANTS, imprimé sur les "
            "avis d'imposition, bulletins de salaire et attestations, qui contient "
            "les données clés du document et leur signature."
        ),
        (
            "Si les données du code diffèrent du texte imprimé, le visuel du "
            "document a été retouché."
        ),
        (
            "Une signature valide prouve que les données du code ont été émises par "
            "l'organisme signataire et n'ont pas été modifiées ; elle ne couvre "
            "pas le reste de la page."
        ),
        (
            "TrustyFile décode le 2D-Doc et vérifie sa signature hors ligne, avec "
            "les certificats publiés par l'ANTS."
        ),
    ],
    sections=[
        Section(
            heading="Ce qu'est un 2D-Doc",
            paragraphs=[
                "Le 2D-Doc est un code-barres bidimensionnel, au format "
                "DataMatrix, <a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">défini par l'ANTS</a> (Agence nationale des titres "
                "sécurisés). On le trouve sur les avis d'imposition, les "
                "bulletins de salaire, les attestations de la Sécurité "
                "sociale, les justificatifs de domicile de certains "
                "fournisseurs, et divers documents administratifs.",
                "Il contient deux choses : les données clés du document en "
                "clair (nom, montant, date, référence), et une "
                "<strong>signature cryptographique</strong> de ces données, "
                "produite par la clé privée de l'émetteur.",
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
                "C'est le seul contrôle qui permet d'affirmer qu'un document "
                "est authentique, et non simplement \"sans anomalie "
                "détectée\".",
            ],
        ),
        Section(
            heading="Où en est TrustyFile",
            paragraphs=[
                "TrustyFile fait les deux contrôles. Il décode le 2D-Doc et "
                "compare les données encodées au texte visible, ce qui "
                "attrape les retouches visuelles. Il vérifie ensuite la "
                "signature ECDSA, hors ligne, avec les certificats publiés "
                "par l'ANTS.",
                "Une signature valide prouve une chose précise : les données "
                "contenues dans le code ont bien été émises par l'organisme "
                "signataire et n'ont pas été modifiées. Elle ne dit rien des "
                "parties de la page que le code ne reprend pas, ni de "
                "l'identité de la personne qui vous transmet le document. "
                "Et quand le certificat de l'émetteur est introuvable, ou le "
                "code illisible, TrustyFile le dit plutôt que de conclure.",
            ],
        ),
        Section(
            heading="Le contrôle officiel en parallèle",
            paragraphs=[
                "Pour un avis d'imposition, l'administration fiscale propose "
                "un service de vérification en ligne (SVAIR) où saisir le "
                "numéro fiscal et la référence de l'avis. La réponse vient "
                "de la source elle-même, ce qui est plus fort que n'importe "
                "quelle analyse de fichier.",
                "Règle générale : quand l'émetteur offre un moyen de "
                "vérifier directement auprès de lui, c'est toujours ce "
                "moyen-là qu'il faut privilégier.",
            ],
        ),
    ],
    faq=[
        (
            "Comment vérifier un code 2D-Doc ?",
            "Décodez-le, comparez ses données au texte imprimé, puis vérifiez "
            "sa signature avec le certificat de l'émetteur. TrustyFile fait ces "
            "trois étapes sur un PDF déposé ou sur une photo du code.",
        ),
        (
            "Un 2D-Doc est-il un QR code ?",
            "Non : c'est un DataMatrix, un autre code-barres carré. Certains "
            "lecteurs de codes-barres l'affichent, mais comme une simple suite "
            "de caractères, sans vérifier la signature ni comparer les données "
            "au document.",
        ),
        (
            "Un 2D-Doc valide prouve-t-il que le document est authentique ?",
            "Il prouve que les données contenues dans le code sont "
            "authentiques. Il ne dit rien des informations que le code ne "
            "reprend pas, ni de l'identité de la personne qui présente le "
            "document.",
        ),
        (
            "Que conclure si un document n'a pas de 2D-Doc ?",
            "Rien. Beaucoup d'émetteurs n'en impriment pas. Les autres "
            "contrôles du fichier, et la vérification auprès de l'émetteur, "
            "restent alors la référence.",
        ),
    ],
)

EN = Guide(
    slug="2d-doc-verifying-official-documents",
    audience="method",
    modified="2026-12-14",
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
        "code, and TrustyFile decodes it and verifies its signature. "
        "Every check described in the other guides is circumstantial — it "
        "makes fraud more or less likely, never certain. 2D-Doc is "
        "different: it rests on cryptography, and allows a clear-cut "
        "answer."
    ),
    key_points=[
        (
            "2D-Doc is a DataMatrix barcode defined by the French ANTS, printed on "
            "tax notices, pay slips and official certificates, that carries the "
            "document's key data and their signature."
        ),
        (
            "If the data in the code differs from the printed text, the visible "
            "document has been edited."
        ),
        (
            "A valid signature proves the data in the code was issued by the "
            "signing organisation and has not been altered; it does not cover the "
            "rest of the page."
        ),
        (
            "TrustyFile decodes the 2D-Doc and verifies its signature offline, with "
            "the certificates published by ANTS."
        ),
    ],
    sections=[
        Section(
            heading="What a 2D-Doc is",
            paragraphs=[
                "2D-Doc is a two-dimensional DataMatrix barcode specified by "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">the French ANTS</a> (national agency for secure documents). It "
                "appears on tax notices, pay slips, social security "
                "certificates, proof-of-address bills from some suppliers, "
                "and assorted administrative documents.",
                "It holds two things: the document's key data in clear text "
                "(name, amount, date, reference), and a "
                "<strong>cryptographic signature</strong> of that data, "
                "produced with the issuer's private key.",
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
                "only check that can assert a document is genuine, rather "
                "than merely \"no anomaly detected\".",
            ],
        ),
        Section(
            heading="Where TrustyFile stands",
            paragraphs=[
                "TrustyFile runs both checks. It decodes the 2D-Doc and "
                "compares the encoded data against the visible text, which "
                "catches visual edits. It then verifies the ECDSA "
                "signature, offline, with the certificates published by "
                "ANTS.",
                "A valid signature proves one precise thing: the data held "
                "in the code was issued by the signing organisation and has "
                "not been altered. It says nothing about the parts of the "
                "page the code does not carry, nor about who is sending you "
                "the document. And when the issuer's certificate cannot be "
                "found, or the code cannot be read, TrustyFile says so "
                "rather than conclude.",
            ],
        ),
        Section(
            heading="Check with the issuer in parallel",
            paragraphs=[
                "For a French tax notice, the tax administration runs an "
                "online verification service (SVAIR) where you enter the tax "
                "number and the notice reference. The answer comes from the "
                "source itself, which beats any file analysis.",
                "General rule: when the issuer offers a way to verify "
                "directly with them, that is always the route to take "
                "first.",
            ],
        ),
    ],
    faq=[
        (
            "How do I verify a 2D-Doc barcode?",
            "Decode it, compare its data with the printed text, then verify its "
            "signature against the issuer's certificate. TrustyFile runs all "
            "three steps on an uploaded PDF or on a photo of the code.",
        ),
        (
            "Is a 2D-Doc a QR code?",
            "No: it is a DataMatrix, another square barcode. Some barcode "
            "scanners display it, but only as a string of characters, without "
            "verifying the signature or comparing the data with the document.",
        ),
        (
            "Does a valid 2D-Doc prove the document is genuine?",
            "It proves the data held in the code is genuine. It says nothing "
            "about information the code does not carry, nor about who is "
            "presenting the document.",
        ),
        (
            "What if a document has no 2D-Doc?",
            "Nothing can be concluded. Many issuers do not print one. The other "
            "checks on the file, and checking with the issuer, remain the "
            "reference.",
        ),
    ],
)
