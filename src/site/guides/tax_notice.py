"""The tax notice guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-avis-d-imposition",
    audience="individuals",
    counterpart="how-to-verify-a-french-tax-notice",
    published="2026-09-03",
    modified="2026-12-30",
    document_type="tax_document",
    related=[
        "reperer-un-faux-dossier-de-location",
        "verifier-un-bulletin-de-salaire",
        "verifier-un-justificatif-de-domicile",
        "verifier-une-carte-d-identite",
    ],
    title="Vérifier un avis d'imposition : SVAIR, 2D-Doc et cohérence",
    description=(
        "Propriétaire ou agence : vérifier l'avis d'imposition d'un candidat "
        "avec le service officiel (SVAIR), le code 2D-Doc signé et les autres "
        "pièces du dossier."
    ),
    heading="Comment vérifier un avis d'imposition",
    intro=(
        "L'avis d'impôt sur le revenu est la pièce maîtresse d'un dossier de "
        "location et de nombreuses demandes d'aide ou de crédit : il fixe le "
        "revenu fiscal de référence du foyer. C'est aussi le justificatif le "
        "plus retouché des dossiers locatifs, parce qu'un revenu gonflé ouvre "
        "des portes que le vrai revenu ferme. Il se vérifie pourtant mieux que "
        "presque tout autre document : l'administration fiscale met à "
        "disposition un service de contrôle en ligne, et l'avis porte un code "
        "2D-Doc signé."
    ),
    key_points=[
        (
            "Un avis d'imposition se vérifie sur le service officiel SVAIR "
            "(impots.gouv.fr) avec le numéro fiscal et la référence de l'avis."
        ),
        (
            "SVAIR confirme que l'avis existe et qu'il est le dernier émis, mais "
            "n'affiche aucun montant : un revenu gonflé sur un avis authentique "
            "passe ce contrôle."
        ),
        (
            "Le code 2D-Doc signé de l'avis contient le revenu fiscal de référence "
            ": s'il diffère du montant imprimé, l'avis a été retouché."
        ),
        (
            "Recoupez l'avis avec les bulletins de salaire, le justificatif de "
            "domicile et la situation de famille annoncée."
        ),
    ],
    sections=[
        Section(
            heading="Ce que dit un avis, et ce qui se falsifie",
            paragraphs=[
                "L'avis indique le numéro fiscal du déclarant (13 chiffres), la "
                "référence de l'avis (13 chiffres), le revenu fiscal de "
                "référence, le nombre de parts, le montant de l'impôt, "
                "l'adresse et la situation de famille. Il porte deux années : "
                "celle des revenus déclarés et celle de l'émission, qui la suit. "
                "Juste après la déclaration, l'« avis de situation déclarative » "
                "(ASDIR) en tient lieu, avec les mêmes identifiants.",
                "Les fraudes suivent quatre schémas : un revenu fiscal de "
                "référence gonflé sur un avis authentique ; un vieil avis dont on "
                "a changé l'année ; l'avis d'une autre personne dont on a "
                "remplacé le nom et l'adresse ; un document entièrement fabriqué "
                "à partir d'un modèle. Les deux premiers sont les plus courants, "
                "et les deux contrôles ci-dessous, pris ensemble, les attrapent "
                "tous : le premier établit que l'avis existe et qu'il est le "
                "dernier émis, le second que ses chiffres n'ont pas été touchés.",
            ],
            table=(
                (
                    "Canal de contrôle",
                    "Ce qu'il vérifie",
                    "Limite",
                ),
                [
                    (
                        "Service officiel SVAIR (impots.gouv.fr)",
                        "Existence du couple numéro fiscal / référence d'avis et fait qu'il s'agit du dernier avis émis",
                        "N'affiche aucun montant : un revenu gonflé sur un vrai avis reste marqué « conforme »",
                    ),
                    (
                        "Code 2D-Doc signé",
                        "Revenu fiscal de référence, nombre de parts, identifiants, nom et année signés par la DGFiP",
                        "Souvent illisible sur une photo floue ou un scan trop compressé",
                    ),
                    (
                        "Analyse technique du PDF",
                        "Logiciel producteur, révisions ajoutées, polices remplacées et anciens chiffres masqués",
                        "Exige le PDF natif téléchargé depuis impots.gouv.fr, non une copie scannée",
                    ),
                ],
            ),
        ),
        Section(
            heading="Le service de vérification des avis (SVAIR)",
            paragraphs=[
                "La Direction générale des Finances publiques propose un "
                "<a href=\"https://www.impots.gouv.fr/verifavis2-api/front\">"
                "service de vérification des avis</a> (SVAIR), accessible sans "
                "compte depuis impots.gouv.fr, rubrique « Vérifier un avis "
                "d'impôt », et destiné précisément aux tiers à qui l'avis est "
                "présenté : bailleurs, agences, administrations. Saisissez les "
                "deux identifiants imprimés sur le document — le numéro fiscal "
                "(13 chiffres) et la référence de l'avis (13 chiffres) — et le "
                "service répond d'un mot : <em>conforme</em> si ce couple "
                "correspond au dernier avis connu de l'administration pour cet "
                "usager, <em>non conforme</em> sinon. Il n'affiche aucun "
                "montant : la confidentialité des données fiscales l'interdit.",
                "Lisez ce verdict pour ce qu'il est. « Non conforme » signifie "
                "que le couple est inconnu — document fabriqué, identifiant "
                "retouché ou mal saisi — ou qu'un avis plus récent a été émis "
                "depuis : le candidat montre un ancien avis, peut-être remplacé "
                "par une déclaration rectificative. « Conforme » prouve qu'un "
                "avis authentique porte bien ces identifiants et qu'il est le "
                "dernier en date ; il ne prouve pas que les chiffres imprimés "
                "sont ceux d'origine, puisque le service ne les compare pas. Un "
                "revenu gonflé sur un avis authentique et à jour passe ce "
                "contrôle : c'est le code 2D-Doc qui l'attrape.",
            ],
        ),
        Section(
            heading="Le code 2D-Doc",
            paragraphs=[
                "Les avis portent un code conforme au standard "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">2D-Doc "
                "de l'ANTS</a> : un DataMatrix signé électroniquement par "
                "l'administration fiscale, qui reprend les données clés du "
                "document (revenu fiscal de référence, nombre de parts, "
                "référence de l'avis, numéro fiscal, année). Un lecteur "
                "2D-Doc le décode et vérifie la signature ; trustyfile le fait "
                "pour tout PDF déposé, hors ligne, avec les certificats publiés "
                "par l'autorité.",
                "Si les données décodées diffèrent de celles imprimées, le "
                "texte visible a été retouché et le code, lui, dit la vérité. Si "
                "la signature est invalide, le code a été recomposé — ce qu'un "
                "faussaire ne peut pas faire correctement sans la clé privée de "
                "l'administration. Un code illisible (scan flou, photo) n'est en "
                "revanche pas une preuve : il vous laisse avec le contrôle SVAIR "
                "— qui atteste l'existence de l'avis, pas ses chiffres — et les "
                "recoupements ci-dessous. Le guide <a href=\"/guides/2d-doc-verifier-un-"
                "document-officiel\">sur le 2D-Doc</a> détaille le mécanisme.",
            ],
        ),
        Section(
            heading="Les recoupements avec le reste du dossier",
            paragraphs=[
                "Un avis cohérent avec lui-même peut ne pas l'être avec le "
                "dossier :",
            ],
            bullets=[
                "<strong>Bulletins de salaire</strong> : pour un salarié sans "
                "autre revenu, le revenu fiscal de référence est proche du cumul "
                "annuel « net imposable » des bulletins, diminué de l'abattement "
                "de 10 % pour frais professionnels ; certains revenus exonérés y "
                "sont réintégrés et peuvent creuser l'écart. Un écart de "
                "plusieurs milliers d'euros "
                "demande une explication (autres revenus, changement de "
                "situation). Voir le guide <a href=\"/guides/verifier-un-"
                "bulletin-de-salaire\">sur les bulletins de salaire</a>.",
                "<strong>Adresse</strong> : celle de l'avis doit correspondre au "
                "<a href=\"/guides/verifier-un-justificatif-de-domicile\">"
                "justificatif de domicile</a> et à l'historique déclaré.",
                "<strong>Nombre de parts</strong> : cohérent avec la situation "
                "de famille annoncée (une part pour une personne seule, deux pour "
                "un couple, puis les demi-parts pour les enfants à charge).",
                "<strong>Années</strong> : un avis émis l'année N porte sur les "
                "revenus de N-1 ; un « dernier avis » de deux ans n'est pas le "
                "dernier.",
                "<strong>Orthographe des noms</strong> et civilité identiques sur "
                "toutes les pièces.",
            ],
        ),
        Section(
            heading="Les indices dans le fichier PDF",
            paragraphs=[
                "Un avis téléchargé depuis l'espace particulier d'impots.gouv.fr "
                "est un PDF numérique natif, produit d'un bloc par la chaîne de "
                "l'administration. Un avis modifié dans un éditeur PDF garde des "
                "traces : une révision ajoutée après la création, une police "
                "légèrement différente sur le montant retouché, l'ancien chiffre "
                "encore présent sous un rectangle blanc, des métadonnées "
                "d'éditeur ou de convertisseur en ligne. Le guide "
                "<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">sur les PDF "
                "modifiés</a> passe ces indices en revue.",
                "Un avis scanné ou photographié perd tout cela : ni structure "
                "PDF exploitable, ni code 2D-Doc souvent lisible. Ce n'est pas "
                "un signe de fraude — beaucoup de gens n'ont qu'une version "
                "papier — mais c'est un document non vérifiable par lui-même. "
                "Demandez le PDF d'origine : lui seul permet de lire le code "
                "2D-Doc et de contrôler les montants.",
            ],
        ),
        Section(
            heading="Cadre légal et bons réflexes",
            paragraphs=[
                "Un bailleur peut demander à un candidat son dernier ou "
                "avant-dernier avis d'imposition ou de non-imposition : la "
                "pièce figure dans la liste limitative fixée par le "
                "<a href=\"https://www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">"
                "décret n° 2015-1437 du 5 novembre 2015</a>, qui interdit "
                "d'exiger d'autres documents que ceux qu'il énumère. Présenter "
                "un avis falsifié relève du faux et de l'usage de faux "
                "(article 441-1 du code pénal, jusqu'à trois ans "
                "d'emprisonnement et 45 000 euros d'amende).",
                "Face à un avis douteux : ne concluez pas, conservez le document "
                "et les échanges, et gardez à l'esprit que les pièces d'un "
                "candidat non retenu ne doivent pas être conservées au-delà du "
                "nécessaire. trustyfile n'archive rien : le fichier est analysé, "
                "puis supprimé.",
            ],
        ),
    ],
    faq=[
        (
            "Comment vérifier l'avis d'imposition d'un locataire ?",
            "Combinez deux contrôles complémentaires : saisissez d'abord les "
            "treize chiffres du numéro fiscal et de la référence de l'avis "
            "sur le service officiel SVAIR d'impots.gouv.fr pour confirmer "
            "que l'avis existe et qu'il est le dernier émis, puis vérifiez le "
            "code 2D-Doc signé sur le PDF d'origine afin de certifier le "
            "revenu fiscal de référence.",
        ),
        (
            "Que signifie « non conforme » sur SVAIR ?",
            "La mention « non conforme » indique soit que le couple numéro "
            "fiscal et référence de l'avis n'existe pas dans les bases de la "
            "DGFiP — faute de frappe, identifiant retouché ou faux document — "
            "soit qu'un avis plus récent, par exemple rectificatif, a "
            "remplacé celui que le candidat vous présente comme son dernier "
            "avis.",
        ),
        (
            "Un avis « conforme » sur SVAIR peut-il être falsifié ?",
            "Oui. Par respect du secret fiscal, le service SVAIR confirme "
            "uniquement que les identifiants correspondent au dernier avis "
            "connu de l'administration, sans afficher aucun chiffre. Un "
            "candidat qui gonfle son revenu fiscal de référence sur son vrai "
            "PDF obtient donc un verdict « conforme » : seule la lecture du "
            "code 2D-Doc signé révèle l'écart.",
        ),
        (
            "L'avis de situation déclarative (ASDIR) se vérifie-t-il comme un avis d'imposition ?",
            "Oui. Délivré immédiatement après la déclaration en ligne au "
            "printemps en attendant l'avis définitif d'été, l'ASDIR comporte "
            "lui aussi un numéro fiscal à treize chiffres, une référence "
            "d'avis à treize chiffres et un code 2D-Doc signé par "
            "l'administration fiscale. Il se contrôle donc exactement de la "
            "même manière sur SVAIR et par lecture du 2D-Doc.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-french-tax-notice",
    audience="individuals",
    counterpart="verifier-un-avis-d-imposition",
    published="2026-09-03",
    modified="2026-12-30",
    document_type="tax_document",
    related=[
        "how-to-spot-a-fake-rental-application",
        "how-to-verify-a-pay-slip",
        "how-to-verify-a-proof-of-address",
        "how-to-verify-an-id-card-or-passport",
    ],
    title="How to verify a French tax notice (avis d'imposition)",
    description=(
        "Landlord or agency: verify a tenant's French income-tax notice with "
        "the tax office's online service (SVAIR), the signed 2D-Doc code and "
        "the rest of the file."
    ),
    heading="How to verify a French tax notice",
    intro=(
        "The income-tax notice (<em>avis d'imposition</em>) is the "
        "cornerstone of a French rental application and of many credit or "
        "benefit requests: it sets the household's reference taxable income "
        "(<em>revenu fiscal de référence</em>). It is also the most tampered "
        "document in rental files, because an inflated income opens doors the "
        "real one keeps shut. Yet it is easier to verify than almost any "
        "other document: the tax administration offers an online check, and "
        "the notice carries a signed 2D-Doc code."
    ),
    key_points=[
        (
            "A French tax notice is verified on the official SVAIR service "
            "(impots.gouv.fr) with the tax number and the notice reference."
        ),
        (
            "SVAIR confirms the notice exists and is the latest one issued, but "
            "shows no amounts: an inflated income on a genuine notice passes this "
            "check."
        ),
        (
            "The notice's signed 2D-Doc code carries the reference taxable income: "
            "if it differs from the printed amount, the notice has been edited."
        ),
        (
            "Cross-check the notice with the pay slips, the proof of address and "
            "the declared household situation."
        ),
    ],
    sections=[
        Section(
            heading="What a notice says, and what gets forged",
            paragraphs=[
                "The notice shows the taxpayer's tax number (13 digits), the "
                "notice reference (13 digits), the reference taxable "
                "income, the number of household shares (<em>parts</em>), the "
                "tax due, the address and the family situation. It carries two "
                "years: the year of the income declared and the following year, "
                "when it is issued. Right after filing, the declarative status "
                "notice (ASDIR) stands in for it, with the same identifiers.",
                "Forgeries follow four patterns: an inflated reference income "
                "on a genuine notice; an old notice with the year changed; "
                "someone else's notice with the name and address replaced; a "
                "document built from scratch on a template. The first two are "
                "the most common, and the two checks below, taken together, "
                "catch all four: the first establishes that the notice exists "
                "and is the latest issued, the second that its figures were not "
                "touched.",
            ],
            table=(
                (
                    "Verification channel",
                    "What it checks",
                    "Limitation",
                ),
                [
                    (
                        "Official SVAIR portal (impots.gouv.fr)",
                        "Confirms the tax-number / notice-reference pair exists and is the latest notice on record",
                        "Displays no euro figures: an inflated income on a real notice still returns \"conforme\"",
                    ),
                    (
                        "Signed 2D-Doc barcode",
                        "Reference taxable income, household shares, identifiers, name and year signed by the tax office",
                        "Often unreadable on a blurry smartphone photo or degraded paper scan",
                    ),
                    (
                        "Technical PDF inspection",
                        "Producing software, incremental revisions, substituted fonts and masked original figures",
                        "Requires the born-digital PDF downloaded from impots.gouv.fr rather than a scan",
                    ),
                ],
            ),
        ),
        Section(
            heading="The tax office's verification service (SVAIR)",
            paragraphs=[
                "The French tax administration runs a "
                "<a href=\"https://www.impots.gouv.fr/verifavis2-api/front\">"
                "notice verification service</a> (SVAIR), open without an "
                "account from impots.gouv.fr under \"Vérifier un avis d'impôt\" "
                "and meant precisely for the third parties a notice is shown to: "
                "landlords, agencies, public bodies. Enter the two identifiers "
                "printed on the document — the tax number (13 digits) and the "
                "notice reference (13 digits) — and the service answers with one "
                "word: <em>conforme</em> if that pair matches the latest notice "
                "the administration holds for that taxpayer, <em>non "
                "conforme</em> otherwise. It displays no amounts: tax "
                "confidentiality forbids it.",
                "Read that verdict for what it is. \"Non conforme\" means the "
                "pair is unknown — a fabricated document, an altered or mistyped "
                "identifier — or that a more recent notice has since been "
                "issued: the applicant is showing you an old notice, perhaps "
                "superseded by a corrective return. \"Conforme\" proves that a "
                "genuine notice carries these identifiers and that it is the "
                "latest one; it does not prove that the printed figures are the "
                "original ones, since the service does not compare them. An "
                "inflated income on a genuine, current notice passes this check: "
                "the 2D-Doc code is what catches it.",
            ],
        ),
        Section(
            heading="The 2D-Doc code",
            paragraphs=[
                "Notices carry a barcode under the official "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">ANTS "
                "2D-Doc standard</a>: a DataMatrix electronically signed "
                "by the tax administration that repeats the document's key data "
                "(reference income, number of shares, notice reference, tax "
                "number, year). A 2D-Doc reader decodes it and verifies the "
                "signature; trustyfile does so for every uploaded PDF, offline, "
                "with the certificates the authority publishes.",
                "If the decoded data differs from what is printed, the visible "
                "text was edited and the code tells the truth. If the signature "
                "is invalid, the code was recomposed — something a forger cannot "
                "do correctly without the administration's private key. An "
                "unreadable code (blurry scan, photo) is not proof of anything, "
                "though: it leaves you with the SVAIR check — which attests that "
                "the notice exists, not its figures — and the cross-checks "
                "below. The guide "
                "<a href=\"/en/guides/2d-doc-verifying-official-documents\">on "
                "2D-Doc</a> explains the mechanism.",
            ],
        ),
        Section(
            heading="Cross-checks with the rest of the file",
            paragraphs=[
                "A notice consistent with itself may not be consistent with the "
                "file:",
            ],
            bullets=[
                "<strong>Pay slips</strong>: for an employee with no other "
                "income, the reference taxable income is close to the annual "
                "cumulative \"net imposable\" on the pay slips, less the 10% flat "
                "deduction for professional expenses; some tax-exempt income is "
                "added back and can widen the gap. A gap of several thousand "
                "euros needs an "
                "explanation (other income, a change of situation). See the "
                "guide <a href=\"/en/guides/how-to-verify-a-pay-slip\">on pay "
                "slips</a>.",
                "<strong>Address</strong>: the one on the notice must match the "
                "<a href=\"/en/guides/how-to-verify-a-proof-of-address\">proof "
                "of address</a> and the declared history.",
                "<strong>Number of shares</strong>: consistent with the stated "
                "family situation (one share for a single person, two for a "
                "couple, then half-shares for dependent children).",
                "<strong>Years</strong>: a notice issued in year N covers income "
                "of N-1; a two-year-old \"latest notice\" is not the latest.",
                "<strong>Spelling of names</strong> and title identical across "
                "every document.",
            ],
        ),
        Section(
            heading="Signs inside the PDF file",
            paragraphs=[
                "A notice downloaded from the taxpayer's personal space on "
                "impots.gouv.fr is a born-digital PDF, produced in one go by the "
                "administration's system. A notice altered in a PDF editor keeps "
                "traces: a revision added after creation, a slightly different "
                "font on the edited amount, the old figure still present under a "
                "white rectangle, editor or online-converter metadata. The guide "
                "<a href=\"/en/guides/how-to-tell-if-a-pdf-was-modified\">on "
                "modified PDFs</a> reviews these signals.",
                "A scanned or photographed notice loses all of this: no usable "
                "PDF structure, and often no readable 2D-Doc. That is not a sign "
                "of fraud — many people only have a paper copy — but it is a "
                "document that cannot be verified on its own. Ask for the "
                "original PDF: it alone lets you read the 2D-Doc code and check "
                "the amounts.",
            ],
        ),
        Section(
            heading="Legal framework and good habits",
            paragraphs=[
                "A landlord may ask an applicant for their latest or "
                "previous-year tax notice: it is on the exhaustive list of "
                "documents set by <a href=\"https://www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">"
                "decree no. 2015-1437 of 5 November 2015</a>, which forbids "
                "demanding anything not listed. Presenting a forged notice is "
                "forgery and use of forged documents (article 441-1 of the "
                "French criminal code, up to three years' imprisonment and a "
                "€45,000 fine).",
                "Faced with a doubtful notice: do not sign, keep the document "
                "and the exchanges, and remember that an unsuccessful "
                "applicant's documents must not be kept longer than necessary. "
                "trustyfile archives nothing: the file is analysed, then "
                "deleted.",
            ],
        ),
    ],
    faq=[
        (
            "How do I verify a tenant's French tax notice?",
            "Combine two complementary checks: first enter the "
            "thirteen-digit tax number and thirteen-digit notice reference "
            "into the official SVAIR portal on impots.gouv.fr to confirm the "
            "notice exists and is the latest issued, then verify the signed "
            "2D-Doc barcode on the original PDF to confirm the printed "
            "reference taxable income and household shares.",
        ),
        (
            "What does \"non conforme\" mean on SVAIR?",
            "A \"non conforme\" answer means either that the tax number and "
            "notice reference pair does not exist in the tax "
            "administration's records — because of a typo, an altered "
            "identifier or a fabricated document — or that a newer notice, "
            "such as a corrective assessment, has superseded the document "
            "being shown to you.",
        ),
        (
            "Can a notice marked \"conforme\" on SVAIR still be forged?",
            "Yes. Because of French tax-secrecy rules, SVAIR only confirms "
            "that the two thirteen-digit identifiers match the taxpayer's "
            "latest notice on record and never displays any euro amounts. "
            "If someone inflates the reference taxable income on their own "
            "genuine PDF, SVAIR still answers \"conforme\" — decoding the "
            "signed 2D-Doc barcode is what exposes the edit.",
        ),
        (
            "Can a declarative tax status notice (ASDIR) be verified the same way?",
            "Yes. Issued right after online filing in spring while taxpayers "
            "wait for the final summer assessment, the ASDIR carries the "
            "same thirteen-digit tax number, thirteen-digit notice reference "
            "and tax-authority-signed 2D-Doc barcode. You can therefore "
            "verify an ASDIR both on the official SVAIR portal and by "
            "checking its signed 2D-Doc payload on the original PDF.",
        ),
    ],
)
