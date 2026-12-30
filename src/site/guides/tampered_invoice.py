"""The tampered invoice guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-une-facture-falsifiee",
    audience="business",
    document_type="invoice",
    modified="2026-12-30",
    counterpart="how-to-spot-a-tampered-invoice",
    tools=["verifier-un-siret", "verifier-un-numero-de-tva", "verifier-un-siren"],
    title="Vérifier si une facture a été falsifiée",
    description=(
        "Montant retouché, date modifiée, IBAN remplacé : les indices "
        "techniques qui trahissent une facture falsifiée dans un PDF, et "
        "comment les contrôler."
    ),
    heading="Comment vérifier qu'une facture n'est pas falsifiée",
    intro=(
        "La fraude à la facture ne demande plus de compétences "
        "particulières : un éditeur PDF gratuit suffit pour changer un "
        "montant ou un IBAN. En revanche, ces modifications laissent "
        "presque toujours des traces dans le fichier — à condition de "
        "savoir où regarder."
    ),
    key_points=[
        (
            "Une facture retouchée garde presque toujours des traces dans le PDF : "
            "logiciel producteur, révisions, polices, texte recouvert."
        ),
        (
            "Un champ Producer qui nomme un éditeur PDF ou un convertisseur en "
            "ligne (iLovePDF, Smallpdf...) signifie que la facture a été "
            "réenregistrée après émission : c'est un signal, pas une preuve."
        ),
        (
            "Un montant ou un IBAN qui change entre deux révisions du PDF est l'un "
            "des rares indices proches de la preuve."
        ),
        (
            "Le SIRET, le numéro de TVA et la clé de l'IBAN se vérifient hors du "
            "fichier ; en cas de doute sur un RIB, appelez le fournisseur sur un "
            "numéro que vous connaissez déjà."
        ),
    ],
    sections=[
        Section(
            heading="1. Regarder qui a produit le fichier",
            paragraphs=[
                "Un PDF conserve le nom du logiciel qui l'a écrit, dans un "
                "champ appelé <em>Producer</em>, et celui de l'application "
                "d'origine dans <em>Creator</em>. Une facture émise par un "
                "logiciel de comptabilité porte la signature de ce logiciel. "
                "Si elle porte celle d'un éditeur PDF grand public ou d'un "
                "convertisseur en ligne, le fichier a été rouvert et "
                "réenregistré après émission.",
                "Ce n'est pas une preuve de fraude en soi : beaucoup de gens "
                "compressent une pièce jointe trop lourde avant de "
                "l'envoyer. C'est un signal à croiser avec les autres.",
            ],
            bullets=[
                "<strong>Convertisseurs en ligne</strong> : iLovePDF, "
                "Smallpdf, Sejda, PDF24, Canva, Nitro. Ils réécrivent "
                "entièrement le fichier et effacent au passage l'historique "
                "d'origine.",
                "<strong>ModDate très postérieure à CreationDate</strong> : "
                "le document a été modifié longtemps après sa création.",
                "<strong>Métadonnées vides</strong> sur un document "
                "prétendument émis par une grande entreprise : les chaînes "
                "de facturation industrielles remplissent ces champs.",
            ],
        ),
        Section(
            heading="2. Compter les révisions du PDF",
            paragraphs=[
                "Le format PDF permet d'enregistrer une modification "
                "<em>en ajoutant</em> des données à la fin du fichier plutôt "
                "qu'en le réécrivant : c'est <a href=\"https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml\">la mise à jour incrémentale</a>. "
                "L'état précédent reste physiquement présent dans le "
                "fichier, comme l'explique le guide pour "
                '<a href="/guides/savoir-si-un-pdf-a-ete-modifie">savoir si un PDF a été modifié</a>.',
                "Conséquence directe : sur un document à plusieurs "
                "révisions, on peut souvent afficher la version antérieure "
                "et comparer. Un montant qui change entre deux révisions "
                "est l'un des rares indices proches de la preuve.",
                "Attention aux faux positifs : une signature électronique "
                "ajoute légitimement une révision, et certains formulaires "
                "administratifs en ajoutent une à chaque remplissage.",
            ],
        ),
        Section(
            heading="3. Examiner les polices ligne par ligne",
            paragraphs=[
                "Un document généré par un logiciel utilise un jeu de "
                "polices cohérent et embarque ces polices dans le fichier. "
                "Quand quelqu'un retouche un montant avec un éditeur, "
                "l'éditeur ne dispose pas toujours de la police d'origine et "
                "substitue une police système : Arial, Calibri, Helvetica.",
            ],
            bullets=[
                "Un changement de police <strong>au milieu d'une ligne</strong> "
                "ou d'un mot est très difficile à produire accidentellement.",
                "Une police non embarquée au milieu de polices embarquées "
                "signale un ajout tardif.",
                "Une diversité anormale de polices sur une seule page "
                "(au-delà de cinq ou six sur une facture) mérite un examen.",
            ],
        ),
        Section(
            heading="4. Chercher le texte recouvert",
            paragraphs=[
                "La retouche la plus courante ne supprime rien : elle "
                "recouvre. Un rectangle blanc posé sur l'ancien montant, le "
                "nouveau montant écrit par-dessus. Visuellement, c'est "
                "parfait. Dans le fichier, l'ancien texte est toujours là, "
                "sous le rectangle.",
                "Copier-coller le texte du PDF dans un éditeur de texte "
                "suffit parfois à faire réapparaître la valeur d'origine. "
                "Variante : du texte rendu invisible (mode de rendu "
                "\"invisible\", ou couleur de texte identique au fond) qui "
                "contredit ce qui est affiché.",
            ],
        ),
        Section(
            heading="5. Vérifier ce qui est vérifiable de l'extérieur",
            paragraphs=[
                "Certaines données d'une facture se contrôlent hors du "
                "fichier, et c'est ce qui rend cette étape utile : elle ne "
                "dépend pas de la bonne foi de l'émetteur.",
            ],
            bullets=[
                "<strong>SIREN / SIRET</strong> : l'<a href=\"https://annuaire-entreprises.data.gouv.fr\">Annuaire des entreprises</a> "
                "expose gratuitement les données publiques de l'INSEE. Un numéro "
                "inexistant, radié ou rattaché à une entreprise sans rapport "
                "est décisif.",
                "<strong>Numéro de TVA intracommunautaire</strong> : il "
                "possède une clé de contrôle calculable, et se vérifie "
                "auprès du portail européen <a href=\"https://ec.europa.eu/taxation_customs/vies/\">VIES</a>.",
                "<strong>IBAN</strong> : sa clé de contrôle modulo 97 (<a href=\"https://www.iso.org/standard/81090.html\">norme ISO 13616</a>) se "
                'contrôle sans réseau avec le <a href="/outils/verifier-un-iban">vérificateur d\'IBAN</a>. '
                "Un IBAN retouché à la main échoue presque toujours ce test.",
                "<strong>Cohérence arithmétique</strong> : total HT + TVA = "
                "total TTC. Une retouche partielle casse l'addition.",
            ],
        ),
        Section(
            heading="Synthèse : signal faible ou indice fort ?",
            paragraphs=[
                "Tous les indices n'ont pas le même poids. Un signal isolé "
                "invite à vérifier ; la convergence de plusieurs signaux sur "
                "le montant ou le RIB commande de bloquer le paiement.",
            ],
            table=(
                ("Indice observé", "Portée technique", "Conduite à tenir"),
                [
                    (
                        "Éditeur ou compresseur dans <code>Producer</code> (iLovePDF, Canva…)",
                        "Signal faible : fichier réenregistré après émission, parfois pour réduire sa taille",
                        "Croiser avec les polices, les révisions et l'addition HT + TVA",
                    ),
                    (
                        "Changement de police au milieu d'une ligne ou d'un montant",
                        "Indice fort : police système substituée lors d'une retouche localisée",
                        "Exiger le PDF natif exporté directement du logiciel de facturation",
                    ),
                    (
                        "Texte caché sous un rectangle blanc ou montant modifié entre deux révisions",
                        "Quasi-preuve : l'ancienne valeur coexiste encore dans les octets du PDF",
                        "Suspendre le règlement et contacter l'émetteur par un canal déjà connu",
                    ),
                    (
                        "SIRET radié, clé TVA ou IBAN invalide, total HT + TVA différent du TTC",
                        "Anomalie objective vérifiable hors du fichier PDF",
                        "Refuser la pièce et appeler le fournisseur sur son numéro habituel",
                    ),
                ],
            ),
        ),
        Section(
            heading="Le réflexe qui prime sur tous les autres",
            paragraphs=[
                "En cas de doute sur un RIB, aucune analyse de fichier ne "
                "remplace un appel au fournisseur, sur un numéro que vous "
                "connaissez déjà — jamais celui inscrit sur la facture "
                "suspecte. La <a href=\"/guides/detecter-un-faux-rib\">fraude au faux RIB</a> "
                "et la <a href=\"/guides/fraude-au-faux-fournisseur-changement-de-rib\">fraude au faux fournisseur</a> "
                "fonctionnent parce que la victime vérifie l'information "
                "avec l'information elle-même.",
            ],
        ),
    ],
    faq=[
        (
            "Comment savoir si une facture PDF a été modifiée ?",
            "Examinez le logiciel indiqué dans le champ Producer, comptez les "
            "révisions incrémentales du fichier, repérez les changements de "
            "police au milieu d'une ligne et cherchez un ancien montant caché "
            "sous un rectangle blanc. trustyfile exécute ces contrôles "
            "techniques automatiquement sur le PDF déposé et entoure les "
            "zones suspectes.",
        ),
        (
            "Une facture passée par iLovePDF ou Smallpdf est-elle forcément "
            "fausse ?",
            "Non, le passage par iLovePDF ou Smallpdf ne prouve pas une "
            "fraude à lui seul, car de nombreux fournisseurs compressent ou "
            "fusionnent leurs pièces jointes avant envoi. C'est un signal "
            "d'alerte qu'il faut croiser avec les polices, les révisions du "
            "PDF, la cohérence des totaux et les coordonnées bancaires.",
        ),
        (
            "Peut-on retrouver le montant d'origine d'une facture retouchée ?",
            "On retrouve souvent le montant d'origine d'une facture PDF mal "
            "retouchée. Si l'éditeur a enregistré une mise à jour "
            "incrémentale, l'état initial reste stocké dans le fichier. Si le "
            "fraudeur a simplement posé un rectangle blanc sur le total, le "
            "chiffre initial demeure dans la couche texte sous le cache.",
        ),
    ],
)

EN = Guide(
    slug="how-to-spot-a-tampered-invoice",
    audience="business",
    document_type="invoice",
    modified="2026-12-30",
    counterpart="verifier-une-facture-falsifiee",
    tools=["siret-checker", "vat-number-checker", "siren-checker"],
    title="How to spot a tampered invoice",
    description=(
        "Edited amounts, altered dates, swapped bank details: the "
        "technical evidence that gives away a tampered invoice PDF, and "
        "how to check for it."
    ),
    heading="How to check whether an invoice has been tampered with",
    intro=(
        "Invoice fraud no longer takes any special skill — a free PDF "
        "editor is enough to change an amount or a bank account number. "
        "The good news is that those edits almost always leave traces in "
        "the file, if you know where to look."
    ),
    key_points=[
        (
            "A tampered invoice almost always leaves traces in the PDF: the "
            "producing software, revisions, fonts, covered-up text."
        ),
        (
            "A Producer field naming a PDF editor or an online converter (iLovePDF, "
            "Smallpdf...) means the invoice was re-saved after it was issued: a "
            "signal, not proof."
        ),
        (
            "An amount or IBAN that changes between two revisions of the PDF is one "
            "of the few clues that comes close to proof."
        ),
        (
            "The company number, VAT number and IBAN checksum can be checked "
            "outside the file; if a bank detail looks wrong, call the supplier on a "
            "number you already have."
        ),
    ],
    sections=[
        Section(
            heading="1. Look at what produced the file",
            paragraphs=[
                "A PDF records the software that wrote it in a field called "
                "<em>Producer</em>, and the originating application in "
                "<em>Creator</em>. An invoice issued by accounting software "
                "carries that software's signature. If it carries a consumer "
                "PDF editor's instead, the file was reopened and re-saved "
                "after it was issued.",
                "That is not proof of fraud on its own — plenty of people "
                "compress an oversized attachment before emailing it. It is "
                "a signal to combine with the others.",
            ],
            bullets=[
                "<strong>Online converters</strong>: iLovePDF, Smallpdf, "
                "Sejda, PDF24, Canva, Nitro. They rewrite the file entirely "
                "and erase the original history along the way.",
                "<strong>ModDate far later than CreationDate</strong>: the "
                "document was changed long after it was created.",
                "<strong>Empty metadata</strong> on a document supposedly "
                "issued by a large company: industrial billing pipelines "
                "fill those fields in.",
            ],
        ),
        Section(
            heading="2. Count the PDF revisions",
            paragraphs=[
                "The PDF format lets a program save a change by "
                "<em>appending</em> data to the end of the file instead of "
                "rewriting it. This is <a href=\"https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml\">an incremental update</a>, and the "
                "previous state stays physically present in the file, as "
                "explained in our guide on "
                '<a href="/en/guides/how-to-tell-if-a-pdf-was-modified">how to tell if a PDF was modified</a>.',
                "The practical consequence: on a multi-revision document you "
                "can often render the earlier version and compare. An amount "
                "that changes between two revisions is one of the few pieces "
                "of evidence that comes close to proof.",
                "Watch for false positives: an electronic signature "
                "legitimately adds a revision, and some administrative forms "
                "add one every time they are filled in.",
            ],
        ),
        Section(
            heading="3. Examine the fonts line by line",
            paragraphs=[
                "Software-generated documents use a consistent set of fonts "
                "and embed them in the file. When someone edits an amount, "
                "the editor may not have the original font available and "
                "substitutes a system one: Arial, Calibri, Helvetica.",
            ],
            bullets=[
                "A font change <strong>mid-line</strong> or mid-word is very "
                "hard to produce by accident.",
                "A non-embedded font among embedded ones points to a late "
                "addition.",
                "Unusual font diversity on a single page — beyond five or "
                "six on an invoice — is worth a look.",
            ],
        ),
        Section(
            heading="4. Look for covered-up text",
            paragraphs=[
                "The most common edit deletes nothing: it covers. A white "
                "rectangle over the old amount, the new amount typed on top. "
                "Visually flawless. In the file, the old text is still "
                "there, underneath.",
                "Copying the PDF's text into a plain text editor is "
                "sometimes enough to make the original value reappear. A "
                "variant is text made invisible — invisible render mode, or "
                "text coloured the same as the background — that contradicts "
                "what is displayed.",
            ],
        ),
        Section(
            heading="5. Check what can be checked from outside",
            paragraphs=[
                "Some invoice data can be verified outside the file, which "
                "is exactly what makes this step valuable: it does not "
                "depend on the issuer's good faith.",
            ],
            bullets=[
                "<strong>Company registration number</strong> (SIREN/SIRET "
                "in France): the public <a href=\"https://annuaire-entreprises.data.gouv.fr\">Annuaire des entreprises</a> answers directly. A number "
                "that does not exist, is struck off, or belongs to an "
                "unrelated company is decisive.",
                "<strong>EU VAT number</strong>: it has a computable check "
                "digit and can be validated against the European Commission's "
                "<a href=\"https://ec.europa.eu/taxation_customs/vies/\">VIES portal</a>.",
                "<strong>IBAN</strong>: its modulo-97 checksum (<a href=\"https://www.iso.org/standard/81090.html\">ISO 13616</a>) can be verified "
                'offline with the <a href="/en/tools/iban-checker">IBAN checker</a>. '
                "A hand-edited IBAN almost always fails it.",
                "<strong>Arithmetic consistency</strong>: net + tax = gross. "
                "A partial edit breaks the sum.",
            ],
        ),
        Section(
            heading="Summary: weak signal or strong evidence?",
            paragraphs=[
                "Not every anomaly carries the same weight. A single weak "
                "signal warrants a closer look; multiple clues converging on "
                "the total or bank account call for freezing the payment.",
            ],
            table=(
                ("Observed clue", "Technical meaning", "Recommended action"),
                [
                    (
                        "Editor or compressor in <code>Producer</code> (iLovePDF, Canva…)",
                        "Weak signal: file re-saved after issue, often just to shrink an attachment",
                        "Cross-check against fonts, revisions and net + tax arithmetic",
                    ),
                    (
                        "Mid-line or mid-amount font substitution",
                        "Strong clue: system fallback font inserted during a localised edit",
                        "Ask for the native PDF exported straight from billing software",
                    ),
                    (
                        "Text hidden under a white rectangle or amount altered across revisions",
                        "Near-proof: the earlier value still sits inside the PDF bytes",
                        "Hold payment and reach the issuer through an established channel",
                    ),
                    (
                        "Inactive company number, invalid VAT or IBAN checksum, net + tax ≠ gross",
                        "Objective mismatch verifiable outside the PDF file",
                        "Reject the invoice and call the supplier on a known number",
                    ),
                ],
            ),
        ),
        Section(
            heading="The habit that beats every technical check",
            paragraphs=[
                "If you have any doubt about bank details, no file analysis "
                "replaces phoning the supplier on a number you already have "
                "— never the one printed on the suspicious invoice. Both "
                '<a href="/en/guides/how-to-spot-a-fake-iban">fake IBAN fraud</a> '
                "and "
                '<a href="/en/guides/supplier-bank-detail-change-fraud">supplier bank-detail change fraud</a> '
                "work precisely because the victim verifies the information "
                "using the information itself.",
            ],
        ),
    ],
    faq=[
        (
            "How can I tell if an invoice PDF has been edited?",
            "Inspect the software named in the Producer metadata field, count "
            "the file's incremental revisions, look for font substitutions in "
            "the middle of an amount line, and check for old text hidden "
            "under a white rectangle. trustyfile runs all of these technical "
            "checks automatically on an uploaded invoice PDF and highlights "
            "affected areas.",
        ),
        (
            "Is an invoice that went through iLovePDF or Smallpdf necessarily "
            "fake?",
            "No, passing through iLovePDF or Smallpdf does not prove an "
            "invoice is fake, because legitimate suppliers routinely compress "
            "or merge PDF attachments before emailing them. Treat converter "
            "metadata as an initial warning sign and weigh it against font "
            "consistency, incremental revisions, VAT and company registration "
            "numbers, and arithmetic totals.",
        ),
        (
            "Can the original amount of an edited invoice be recovered?",
            "The original amount of a crudely edited invoice PDF can often be "
            "recovered directly from the file. When an editor saves an "
            "incremental update, the earlier revision remains embedded in the "
            "bytes, and when a white rectangle masks the previous total, "
            "copying the underlying text layer frequently reveals it.",
        ),
    ],
)
