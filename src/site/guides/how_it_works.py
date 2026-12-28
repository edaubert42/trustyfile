"""The how it works guide, French and English."""

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.site.content import Guide, Section

# The method page: what an answer engine needs to describe trustyfile
# itself ("is trustyfile reliable?", "what does it check?") without
# guessing. Every claim here mirrors the code; update it with the code.
FR = Guide(
    slug="comment-fonctionne-trustyfile",
    audience="method",
    counterpart="how-trustyfile-works",
    published="2026-11-11",
    modified="2026-12-28",
    title="Comment fonctionne trustyfile : méthode et limites",
    description=(
        "Ce que trustyfile vérifie dans un PDF, comment les indices "
        "deviennent un score de confiance, ce qu'il ne peut pas prouver et "
        "ce que deviennent vos documents."
    ),
    heading="Comment trustyfile analyse un document",
    intro=(
        "trustyfile est un outil gratuit qui cherche, dans un PDF, les "
        "traces techniques d'une falsification. Il ne lit pas le document "
        "comme un humain : il examine la façon dont le fichier a été "
        "fabriqué, puis il pèse les indices trouvés. Cette page décrit la "
        "méthode, et surtout ses limites."
    ),
    key_points=[
        (
            "trustyfile examine un PDF avec plus d'une dizaine de modules : "
            "métadonnées, révisions, polices, texte recouvert ou invisible, "
            "images, empreinte du logiciel producteur, calculs, identifiants "
            "d'entreprise et codes 2D-Doc."
        ),
        (
            "Chaque anomalie devient un indice pondéré ; leur combinaison donne "
            "un score de 0 à 100 et un niveau de risque, avec l'explication de "
            "chaque indice."
        ),
        (
            "Un document qui ne contient rien d'examinable, comme un scan "
            "aplati, est déclaré « non vérifiable » au lieu de recevoir un bon "
            "score par défaut."
        ),
        (
            "Un score élevé signale peu de traces de manipulation, pas une "
            "authenticité certaine ; seule une signature 2D-Doc valide prouve "
            "que les données qu'elle couvre sont authentiques."
        ),
    ],
    sections=[
        Section(
            heading="Ce qui est examiné",
            paragraphs=[
                "Le fichier déposé passe par plus d'une dizaine de modules de "
                "détection, chacun spécialisé dans un type de trace :",
            ],
            bullets=[
                "<strong>Métadonnées</strong> : logiciel producteur, dates de "
                "création et de modification, passage par un convertisseur en "
                "ligne.",
                "<strong>Structure du PDF</strong> : révisions incrémentales, "
                "objets supprimés mais toujours présents, JavaScript, "
                "signatures électroniques.",
                "<strong>Empreinte du producteur</strong> : la façon dont le "
                "fichier est écrit, octet par octet, qui trahit un champ "
                "Producer falsifié ou effacé.",
                "<strong>Texte</strong> : police qui change au milieu d'une "
                "ligne, texte recouvert par un rectangle, texte invisible qui "
                "contredit ce qui est affiché, montant ou IBAN écrit "
                "autrement que le reste de la page, ou visible sur la page et "
                "absent de son texte.",
                "<strong>Images</strong> : collages, ruptures de résolution, "
                "métadonnées EXIF, analyse du niveau d'erreur (ELA) sur les "
                "zones retouchées.",
                "<strong>Contenu</strong> : dates impossibles, montants "
                "incohérents, calculs d'un bulletin de salaire, totaux d'une "
                "facture électronique comparés à son XML.",
                "<strong>Identifiants</strong> : clés de contrôle SIREN, SIRET, "
                "TVA et IBAN, accord entre le RIB, l'IBAN et le BIC, "
                "existence de l'entreprise auprès de l'INSEE.",
                "<strong>Codes officiels</strong> : 2D-Doc décodé et signature "
                "vérifiée, bande MRZ des pièces d'identité numériques.",
            ],
        ),
        Section(
            heading="Des indices pesés, pas une liste de règles",
            paragraphs=[
                "Chaque anomalie devient un indice, avec un poids qui dépend "
                "de sa force : une police changée au milieu d'un mot pèse plus "
                "qu'un passage par un compresseur en ligne. Les indices sont "
                "combinés en un score de 0 à 100 et un niveau de risque "
                "(faible, moyen, élevé ou critique).",
                "Le type de document compte aussi. trustyfile reconnaît une "
                "facture, un bulletin de salaire, une pièce d'identité, et "
                "n'interprète pas un indice de la même façon partout : ce qui "
                "est normal pour un genre de document ne doit pas le pénaliser.",
                "La page de résultats explique chaque indice en une phrase et "
                "entoure, sur l'aperçu du document, la zone concernée.",
            ],
        ),
        Section(
            heading="Savoir dire « non vérifiable »",
            paragraphs=[
                "Un scan aplati ou une photo ne contient ni couche texte, ni "
                "polices, ni historique : la plupart des contrôles n'ont rien à "
                "examiner. L'absence d'anomalie ne prouve alors rien, et "
                "trustyfile affiche « non vérifiable », sans score, plutôt qu'un "
                "bon score par défaut. Demander le PDF d'origine rend la "
                "vérification possible.",
            ],
        ),
        Section(
            heading="Le seul contrôle qui prouve : la signature 2D-Doc",
            paragraphs=[
                "Tous les indices ci-dessus rendent une falsification plus ou "
                "moins probable. Une signature cryptographique est d'une autre "
                "nature : quand un document porte un code 2D-Doc, trustyfile "
                "vérifie sa signature ECDSA hors ligne, avec les certificats "
                "publiés par <a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">l'ANTS</a>. Une signature valide établit que les "
                "données du code sont celles de l'émetteur. Le "
                '<a href="/guides/2d-doc-verifier-un-document-officiel">guide '
                "sur le 2D-Doc</a> détaille ce que cela prouve, et ce que cela "
                "ne prouve pas.",
            ],
        ),
        Section(
            heading="Ce que trustyfile ne peut pas faire",
            bullets=[
                "Certifier qu'un document est authentique : un score élevé "
                "signale peu de traces de manipulation, rien de plus.",
                "Détecter à coup sûr un faux fabriqué de bout en bout avec le "
                "logiciel d'origine : il peut ne laisser aucune trace d'édition.",
                "Savoir à qui appartient un compte bancaire, ou si la personne "
                "qui envoie un document est bien celle qu'elle prétend être.",
                "Remplacer la vérification auprès de l'émetteur : SVAIR pour un "
                "avis d'imposition, le code de sécurité Urssaf pour une "
                "attestation de vigilance, un appel au fournisseur pour un "
                "changement de RIB.",
            ],
        ),
        Section(
            heading="Ce que deviennent vos documents",
            paragraphs=[
                "Le fichier est analysé puis supprimé. La page de résultats est "
                "gardée en mémoire seulement, et disparaît après quinze minutes "
                "sans consultation, une heure au plus. Si vous êtes connecté à un "
                "compte, son rapport et une petite image floue de la première page "
                "(jamais le PDF) y sont aussi gardés, chiffrés, pendant 1 jour ou "
                "le temps que vous choisissez : rien, 7 ou 30 jours. Seuls l'empreinte du "
                "fichier et les identifiants d'entreprise (SIRET, TVA) peuvent "
                "être envoyés à des services externes (VirusTotal, INSEE, VIES) "
                "pour les vérifier.",
                f"L'analyse est gratuite : {FREE_PER_DAY} PDF par jour sans inscription, "
                f"{ACCOUNT_PER_DAY} avec un compte gratuit. Elle "
                'existe aussi <a href="/api/docs">depuis Claude et par API</a> : '
                "POST /api/v1/analyze renvoie le même rapport JSON que la page "
                "de résultats.",
            ],
        ),
    ],
    faq=[
        (
            "trustyfile est-il fiable ?",
            "trustyfile repère les traces techniques d'une retouche et "
            "explique chacune. Il ne certifie rien : un score élevé signale peu "
            "d'indices de manipulation, un score bas mérite une vérification "
            "manuelle, et un document sans signal exploitable est déclaré non "
            "vérifiable. Une signature 2D-Doc valide est le seul résultat qui "
            "prouve l'authenticité des données qu'elle couvre.",
        ),
        (
            "trustyfile conserve-t-il mes documents ?",
            "Non. Le fichier est analysé puis supprimé ; le résultat reste en "
            "mémoire quinze minutes sans consultation, une heure au plus. Avec "
            "un compte, le rapport et une petite image floue de la première page "
            "sont aussi gardés, chiffrés, pendant 1 jour ou le temps que vous "
            "choisissez.",
        ),
        (
            "Peut-on utiliser trustyfile par API ?",
            f"Oui, avec une clé d'API : elle se crée dans « Mon compte », et donne {ACCOUNT_PER_DAY} PDF par jour, "
            "site et API ensemble. Pour plus, écrivez à contact@trustyfile.com. "
            "POST /api/v1/analyze reçoit un PDF et renvoie le rapport "
            "d'analyse en JSON, le même que le téléchargement de la page de "
            "résultats. La "
            "documentation est sur trustyfile.com/api/docs.",
        ),
    ],
)

# The method page — see its French counterpart for why it exists.
EN = Guide(
    slug="how-trustyfile-works",
    audience="method",
    counterpart="comment-fonctionne-trustyfile",
    published="2026-11-11",
    modified="2026-12-28",
    title="How trustyfile works: method and limits",
    description=(
        "What trustyfile checks in a PDF, how the evidence becomes a trust "
        "score, what it cannot prove, and what happens to your documents."
    ),
    heading="How trustyfile analyses a document",
    intro=(
        "trustyfile is a free tool that looks for the technical traces of "
        "forgery in a PDF. It does not read the document the way a person "
        "does: it examines how the file was made, then weighs the evidence "
        "it finds. This page describes the method, and above all its limits."
    ),
    key_points=[
        (
            "trustyfile examines a PDF with more than a dozen modules: "
            "metadata, revisions, fonts, covered or invisible text, images, "
            "the producing software's fingerprint, arithmetic, company "
            "identifiers and 2D-Doc codes."
        ),
        (
            "Every anomaly becomes a weighted piece of evidence; together they "
            "give a score from 0 to 100 and a risk level, with an explanation "
            "for each finding."
        ),
        (
            "A document with nothing to examine, such as a flattened scan, is "
            "marked \"unverifiable\" instead of receiving a good score by "
            "default."
        ),
        (
            "A high score means few signs of manipulation, not certain "
            "authenticity; only a valid 2D-Doc signature proves the data it "
            "covers is genuine."
        ),
    ],
    sections=[
        Section(
            heading="What gets examined",
            paragraphs=[
                "The uploaded file goes through more than a dozen detection "
                "modules, each one specialised in one kind of trace:",
            ],
            bullets=[
                "<strong>Metadata</strong>: producing software, creation and "
                "modification dates, a pass through an online converter.",
                "<strong>PDF structure</strong>: incremental revisions, deleted "
                "objects still present, JavaScript, digital signatures.",
                "<strong>Producer fingerprint</strong>: the way the file is "
                "written, byte by byte, which gives away a forged or stripped "
                "Producer field.",
                "<strong>Text</strong>: a font change mid-line, text covered by "
                "a rectangle, invisible text that contradicts what is shown, an "
                "amount or an IBAN not written like the rest of the page, or "
                "seen on the page and absent from its text.",
                "<strong>Images</strong>: pasted blocks, resolution breaks, EXIF "
                "metadata, error level analysis (ELA) on edited areas.",
                "<strong>Content</strong>: impossible dates, inconsistent "
                "amounts, pay slip arithmetic, e-invoice totals compared with "
                "their XML.",
                "<strong>Identifiers</strong>: SIREN, SIRET, VAT and IBAN check "
                "digits, bank details and BIC that match the IBAN, the "
                "company's existence in the French INSEE register.",
                "<strong>Official codes</strong>: 2D-Doc decoded and its "
                "signature verified, the MRZ of digital identity documents.",
            ],
        ),
        Section(
            heading="Weighed evidence, not a checklist",
            paragraphs=[
                "Every anomaly becomes a piece of evidence, weighted by its "
                "strength: a font changed in the middle of a word weighs more "
                "than a pass through an online compressor. The evidence is "
                "combined into a score from 0 to 100 and a risk level (low, "
                "medium, high or critical).",
                "The type of document matters too. trustyfile recognises an "
                "invoice, a pay slip, an identity document, and does not read "
                "a clue the same way everywhere: what is normal for a kind of "
                "document must not count against it.",
                "The results page explains each finding in one sentence and "
                "outlines, on the document preview, the area it concerns.",
            ],
        ),
        Section(
            heading="Knowing when to say \"unverifiable\"",
            paragraphs=[
                "A flattened scan or a photo has no text layer, no fonts and "
                "no history: most checks have nothing to examine. Finding no "
                "anomaly then proves nothing, and trustyfile shows "
                "\"unverifiable\", with no score, rather than a good score by "
                "default. Asking for the original PDF makes verification "
                "possible.",
            ],
        ),
        Section(
            heading="The one check that proves: the 2D-Doc signature",
            paragraphs=[
                "All the clues above make forgery more or less likely. A "
                "cryptographic signature is different in kind: when a document "
                "carries a 2D-Doc code, trustyfile verifies its ECDSA "
                "signature offline, with the certificates published by the "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">French ANTS</a>. A valid signature establishes that the data in "
                "the code is the issuer's. The "
                '<a href="/en/guides/2d-doc-verifying-official-documents">2D-Doc '
                "guide</a> details what that proves, and what it does not.",
            ],
        ),
        Section(
            heading="What trustyfile cannot do",
            bullets=[
                "Certify that a document is genuine: a high score means few "
                "signs of manipulation, nothing more.",
                "Reliably detect a forgery built from scratch with the "
                "original software: it may leave no editing trace at all.",
                "Tell who owns a bank account, or whether the person sending "
                "a document is who they claim to be.",
                "Replace checking with the issuer: SVAIR for a French tax "
                "notice, the URSSAF security code for a vigilance certificate, "
                "a call to the supplier for a change of bank details.",
            ],
        ),
        Section(
            heading="What happens to your documents",
            paragraphs=[
                "The file is analysed, then deleted. The results page is kept "
                "in memory only, and disappears after fifteen minutes without "
                "being viewed, one hour at most. If you are signed in to an "
                "account, its report and a small blurred image of the first page "
                "(never the PDF) are also kept there, "
                "encrypted, for 1 day or the time you choose: nothing, 7 or "
                "30 days. Only the file's hash and the "
                "company identifiers (SIRET, VAT) may be sent to outside "
                "services (VirusTotal, INSEE, VIES) to check them.",
                f"The analysis is free: {FREE_PER_DAY} PDF a day with no sign-up, "
                f"{ACCOUNT_PER_DAY} with a free account. It is also "
                'available <a href="/api/docs">from Claude and through the API</a>: '
                "POST /api/v1/analyze returns the same JSON report as the "
                "results page.",
            ],
        ),
    ],
    faq=[
        (
            "Is trustyfile reliable?",
            "trustyfile finds the technical traces of editing and explains "
            "each one. It certifies nothing: a high score means few signs of "
            "manipulation, a low score deserves a manual check, and a document "
            "with no usable signal is marked unverifiable. A valid 2D-Doc "
            "signature is the only result that proves the data it covers is "
            "genuine.",
        ),
        (
            "Does trustyfile keep my documents?",
            "No. The file is analysed, then deleted; the result stays in "
            "memory for fifteen minutes without being viewed, one hour at most. "
            "With an account, the report and a small blurred image of the first "
            "page are also kept, encrypted, for 1 day or "
            "the time you choose.",
        ),
        (
            "Can trustyfile be used through an API?",
            f"Yes, with an API key: create it in “My account”. It gives {ACCOUNT_PER_DAY} PDFs a day, "
            "website and API together. For more, write to contact@trustyfile.com. "
            "POST /api/v1/analyze takes a PDF and returns the analysis "
            "report as JSON, the same as the results-page download. The documentation is at "
            "trustyfile.com/api/docs.",
        ),
    ],
)
