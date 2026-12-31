"""The modified pdf guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="savoir-si-un-pdf-a-ete-modifie",
    audience="method",
    modified="2026-12-30",
    counterpart="how-to-tell-if-a-pdf-was-modified",
    title="Comment savoir si un PDF a été modifié : les traces à lire",
    description=(
        "Révisions, dates, logiciel, objets fantômes : les "
        "traces qu'un PDF retouché garde dans le fichier, comment les lire "
        "vous-même et les vérifier gratuitement."
    ),
    heading="Comment savoir si un PDF a été modifié",
    intro=(
        "Un PDF n'est pas une image figée : c'est un format documenté, qui "
        "conserve beaucoup plus d'informations sur son propre passé que ce "
        "que la page affiche. Voici ce qu'il garde, et ce qu'on peut en "
        "déduire."
    ),
    key_points=[
        (
            "Un PDF garde la trace de ses enregistrements successifs : chaque mise "
            "à jour incrémentale ajoute une révision au fichier, et l'état "
            "précédent reste lisible."
        ),
        (
            "Un élément supprimé dans un éditeur PDF peut rester dans le fichier "
            "sous forme d'objet orphelin."
        ),
        (
            "Les métadonnées Info et XMP divergent souvent quand un outil a "
            "retouché le fichier, mais elles s'éditent librement et ne prouvent "
            "rien à elles seules."
        ),
        (
            "Un PDF modifié n'est pas forcément frauduleux : compression, signature "
            "ou fusion le modifient aussi. C'est la convergence de plusieurs "
            "indices sur une même zone qui compte."
        ),
    ],
    sections=[
        Section(
            heading="Les révisions incrémentales",
            paragraphs=[
                "Quand un logiciel enregistre une modification, il peut "
                "réécrire tout le fichier, ou bien ajouter les objets "
                "modifiés à la fin en laissant intact ce qui précède. Le "
                "second mode — <a href=\"https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml\">la mise à jour incrémentale</a> — est le mode par "
                "défaut de plusieurs éditeurs, et c'est une aubaine pour "
                "l'analyse : chaque révision est un instantané conservé.",
                "Un fichier à trois révisions a donc été enregistré trois "
                "fois. On peut le tronquer à la fin de la première pour "
                "obtenir l'état d'origine, puis comparer.",
            ],
            bullets=[
                "Une révision unique : le fichier n'a été écrit qu'une fois.",
                "Plusieurs révisions <strong>avec</strong> signature "
                "électronique qualifiée (<a href=\"https://eidas.ec.europa.eu/efda/tl-browser/\">listes de confiance eIDAS</a>) : "
                "normal, la signature en ajoute une.",
                "Plusieurs révisions <strong>sans</strong> signature sur un "
                "document censé sortir d'une chaîne automatisée : anormal.",
            ],
        ),
        Section(
            heading="Les objets fantômes",
            paragraphs=[
                "Supprimer un élément dans un éditeur PDF le retire de "
                "l'affichage, pas nécessairement du fichier. L'objet devient "
                "orphelin : plus référencé, toujours présent. Retrouver dans "
                "les octets un ancien montant, une ancienne adresse ou un "
                "logo qui n'apparaît plus est un indice fort, fréquent sur "
                '<a href="/guides/verifier-une-facture-falsifiee">une facture falsifiée</a>.',
            ],
        ),
        Section(
            heading="Les deux jeux de métadonnées",
            paragraphs=[
                "Un PDF peut porter ses métadonnées à deux endroits : le "
                "dictionnaire <em>Info</em>, historique, et un flux "
                "<em>XMP</em> en XML. Beaucoup d'outils mettent à jour l'un "
                "et oublient l'autre.",
                "Une divergence entre les deux — dates différentes, "
                "producteurs différents — révèle un traitement par un outil "
                "qui n'a pas nettoyé derrière lui. XMP conserve parfois un "
                "<em>DocumentID</em> et un historique de versions plus "
                "bavards que le champ Producer.",
            ],
        ),
        Section(
            heading="Ce que les métadonnées ne prouvent pas",
            paragraphs=[
                "Les champs de métadonnées sont du texte libre : n'importe "
                "qui peut écrire le producteur de son choix. Un fraudeur "
                "averti remet la bonne valeur après modification.",
                "C'est pourquoi les indices <em>structurels</em> définis par "
                "la <a href=\"https://www.iso.org/standard/75839.html\">norme ISO 32000-2 (PDF 2.0)</a> "
                "comptent davantage : l'ordre des objets, le style de "
                "compression, la façon dont la table de références croisées "
                "est écrite. Ces détails-là sont produits par le code de la "
                "bibliothèque qui a écrit le fichier, et un fraudeur ne les "
                "reproduit pas en changeant une chaîne de caractères. La page "
                '<a href="/guides/comment-fonctionne-trustyfile">comment fonctionne trustyfile</a> '
                "détaille comment cette empreinte binaire est comparée au "
                "producteur déclaré.",
            ],
        ),
        Section(
            heading="Une modification n'est pas une fraude",
            paragraphs=[
                "Il faut le dire clairement : la plupart des PDF modifiés le "
                "sont pour des raisons parfaitement banales — compression "
                "avant envoi, ajout d'une signature, fusion de plusieurs "
                "documents, aplatissement d'un formulaire, passage par un "
                "outil d'archivage.",
                "Détecter une modification ne fait donc que déplacer la "
                "question : <em>qu'est-ce qui</em> a été modifié, et est-ce "
                "que cela porte sur une donnée qui compte ? Quand le document "
                "porte <a href=\"/guides/2d-doc-verifier-un-document-officiel\">un code 2D-Doc signé</a>, "
                "la cryptographie tranche pour les seuls champs encodés dans le "
                "code ; pour le reste, c'est la conjonction de plusieurs "
                "signaux sur la même zone qui fait un dossier.",
            ],
            table=(
                ("Trace dans le PDF", "Explication bénigne fréquente", "Indice de falsification"),
                [
                    (
                        "Plusieurs révisions incrémentales",
                        "Signature électronique PAdES ou remplissage d'un formulaire officiel",
                        "Montant, nom ou IBAN qui change entre la première et la dernière révision",
                    ),
                    (
                        "Divergence entre <code>Info</code> et <code>XMP</code>",
                        "Outil d'archivage ou de fusion n'ayant mis à jour qu'un seul bloc",
                        "Champ <code>Producer</code> remis au nom d'un ERP alors que XMP cite un éditeur",
                    ),
                    (
                        "Objets orphelins non référencés",
                        "Nettoyage partiel par un logiciel de mise en page bureautique",
                        "Ancien montant, ancien logo ou ancienne adresse encore présents dans les octets",
                    ),
                    (
                        "Réécriture complète par un convertisseur en ligne",
                        "Compression d'une pièce jointe lourde avant envoi par e-mail",
                        "Historique effacé combiné à une police substituée sur une ligne sensible",
                    ),
                ],
            ),
        ),
    ],
    faq=[
        (
            "Comment voir si un PDF a été modifié ?",
            "Comptez ses révisions incrémentales, comparez les dates de "
            "création et de modification, confrontez le dictionnaire Info au "
            "flux XMP et cherchez d'éventuels objets orphelins ou du texte "
            "recouvert. trustyfile réalise ces vérifications gratuitement en "
            "quelques secondes et affiche précisément les zones modifiées "
            "entre deux révisions du document.",
        ),
        (
            "Peut-on retrouver la version d'origine d'un PDF modifié ?",
            "Oui, lorsque l'éditeur a enregistré ses changements par mise à "
            "jour incrémentale plutôt qu'en réécrivant tout le fichier. "
            "Chaque enregistrement ajoute une couche à la fin du PDF sans "
            "effacer la précédente : tronquer le fichier à la fin de la "
            "première révision restitue la page d'origine.",
        ),
        (
            "Une signature électronique rend-elle un PDF suspect ?",
            "Non, une signature électronique PAdES ajoute légitimement une "
            "révision incrémentale à la fin du PDF pour sceller le document "
            "sans invalider son contenu. Ce qui mérite un examen approfondi, "
            "c'est la présence de plusieurs révisions sans aucune signature "
            "sur une facture ou une attestation censée être automatisée.",
        ),
    ],
)

EN = Guide(
    slug="how-to-tell-if-a-pdf-was-modified",
    audience="method",
    modified="2026-12-30",
    counterpart="savoir-si-un-pdf-a-ete-modifie",
    title="How to Tell If a PDF Has Been Edited (Free Check)",
    description=(
        "Incremental revisions, dates, software, ghost objects: the traces "
        "an edited PDF keeps inside the file, how to read them yourself, "
        "and how to check one for free."
    ),
    heading="How to tell whether a PDF has been modified",
    intro=(
        "A PDF is not a flat image: it is a documented format that retains "
        "far more about its own history than the visible page suggests. "
        "Here is what it keeps, and what can be inferred from it."
    ),
    key_points=[
        (
            "A PDF keeps a record of its successive saves: every incremental update "
            "adds a revision to the file, and the previous state stays readable."
        ),
        (
            "An element deleted in a PDF editor can remain in the file as an "
            "orphaned object."
        ),
        (
            "The Info and XMP metadata often disagree when a tool has edited the "
            "file, but both are freely editable and prove nothing on their own."
        ),
        (
            "A modified PDF is not necessarily fraudulent: compression, signing or "
            "merging also modify it. What counts is several clues converging on the "
            "same area."
        ),
    ],
    sections=[
        Section(
            heading="Incremental revisions",
            paragraphs=[
                "When software saves a change it can rewrite the whole file, "
                "or append the changed objects to the end and leave "
                "everything before untouched. The second mode — the "
                "<a href=\"https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml\">incremental update</a> — is the default in several editors, and "
                "it is a gift for analysis: every revision is a preserved "
                "snapshot.",
                "A file with three revisions was saved three times. Truncate "
                "it at the end of the first to recover the original state, "
                "then compare.",
            ],
            bullets=[
                "A single revision: the file was written once.",
                "Several revisions <strong>with</strong> a qualified "
                "electronic signature (<a href=\"https://eidas.ec.europa.eu/efda/tl-browser/\">EU Trusted Lists</a>): "
                "normal, signing adds one.",
                "Several revisions <strong>without</strong> a signature on a "
                "document supposedly produced by an automated pipeline: not "
                "normal.",
            ],
        ),
        Section(
            heading="Ghost objects",
            paragraphs=[
                "Deleting an element in a PDF editor removes it from the "
                "display, not necessarily from the file. The object becomes "
                "orphaned: no longer referenced, still present. Finding an "
                "old amount, an old address or a logo that no longer appears "
                "is strong evidence, often seen on "
                '<a href="/en/guides/how-to-spot-a-tampered-invoice">a tampered invoice</a>.',
            ],
        ),
        Section(
            heading="The two sets of metadata",
            paragraphs=[
                "A PDF can carry metadata in two places: the legacy "
                "<em>Info</em> dictionary, and an <em>XMP</em> stream in "
                "XML. Many tools update one and forget the other.",
                "A divergence between them — different dates, different "
                "producers — reveals processing by a tool that did not clean "
                "up after itself. XMP sometimes keeps a <em>DocumentID</em> "
                "and a version history more talkative than the Producer "
                "field.",
            ],
        ),
        Section(
            heading="What metadata does not prove",
            paragraphs=[
                "Metadata fields are free text: anyone can write whatever "
                "producer they like. A well-informed forger restores the "
                "expected value after editing.",
                "This is why <em>structural</em> evidence defined in "
                "<a href=\"https://www.iso.org/standard/75839.html\">ISO 32000-2 (PDF 2.0)</a> "
                "matters more: object ordering, compression style, how the "
                "cross-reference table is written. Those details are emitted "
                "by the library that wrote the file, and a forger does not "
                "reproduce them by editing a string. Our page on "
                '<a href="/en/guides/how-trustyfile-works">how trustyfile works</a> '
                "explains how that binary fingerprint is checked against the "
                "declared producer.",
            ],
        ),
        Section(
            heading="Modified is not the same as fraudulent",
            paragraphs=[
                "This deserves saying plainly: most modified PDFs were "
                "modified for entirely mundane reasons — compression before "
                "sending, adding a signature, merging documents, flattening "
                "a form, passing through an archiving tool.",
                "Detecting a modification therefore only moves the question "
                "along: <em>what</em> was modified, and does it touch data "
                "that matters? When a document carries "
                '<a href="/en/guides/2d-doc-verifying-official-documents">a signed 2D-Doc barcode</a>, '
                "cryptography settles the question for the fields encoded in "
                "the code only; for everything else, several signals "
                "converging on the same region make a case.",
            ],
            table=(
                ("Trace inside the PDF", "Common benign explanation", "Sign of tampering"),
                [
                    (
                        "Multiple incremental revisions",
                        "PAdES digital signature or interactive form save",
                        "Amount, name or IBAN altered between the first and final revision",
                    ),
                    (
                        "Mismatch between <code>Info</code> and <code>XMP</code>",
                        "Archiving or merging tool updating only one metadata block",
                        "<code>Producer</code> reset to an ERP name while XMP still names an editor",
                    ),
                    (
                        "Unreferenced orphaned objects",
                        "Incomplete cleanup by desktop layout software",
                        "Previous amount, old logo or former address still sitting in the bytes",
                    ),
                    (
                        "Full rewrite by an online converter",
                        "Compressing an oversized email attachment before sending",
                        "Erased revision history combined with a substituted font on a key figure",
                    ),
                ],
            ),
        ),
    ],
    faq=[
        (
            "How do I check if a PDF has been modified?",
            "Count its incremental revisions, compare the creation and "
            "modification timestamps, check the legacy Info dictionary "
            "against the XMP metadata stream, and inspect the file for "
            "orphaned objects or covered text. trustyfile performs all of "
            "these structural checks automatically for free and shows what "
            "changed between revisions.",
        ),
        (
            "Can the original version of a modified PDF be recovered?",
            "Yes, whenever the modification was saved as an incremental "
            "update rather than a full file rewrite. Because each incremental "
            "save appends new objects at the end of the PDF without erasing "
            "earlier bytes, truncating the file at the first revision marker "
            "restores the original snapshot.",
        ),
        (
            "Does a digital signature make a PDF suspicious?",
            "No, a cryptographic PAdES digital signature legitimately appends "
            "an incremental revision at the end of a PDF so the original "
            "signed bytes remain intact. What deserves closer scrutiny is "
            "finding multiple unsigned revisions on an invoice, statement or "
            "certificate supposed to come straight from an automated pipeline.",
        ),
    ],
)
