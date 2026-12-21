"""The tampered invoice guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-une-facture-falsifiee",
    audience="business",
    modified="2026-12-14",
    counterpart="how-to-spot-a-tampered-invoice",
    tools=["verifier-un-siret", "verifier-un-numero-de-tva", "verifier-un-siren"],
    title="Vérifier si une facture a été falsifiée",
    description=(
        "Montant retouché, date modifiée, IBAN remplacé : les indices "
        "techniques qui trahissent une facture falsifiée dans un PDF, et "
        "comment les contrôler."
    ),
    heading="Comment vérifier qu'une facture n'a pas été falsifiée",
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
                "fichier.",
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
                "<strong>SIREN / SIRET</strong> : l'INSEE expose un annuaire "
                "public. Un numéro inexistant, ou rattaché à une entreprise "
                "sans rapport, est décisif.",
                "<strong>Numéro de TVA intracommunautaire</strong> : il "
                "possède une clé de contrôle calculable, et se vérifie "
                "auprès de VIES.",
                "<strong>IBAN</strong> : sa clé de contrôle (modulo 97) se "
                "vérifie sans réseau. Un IBAN retouché à la main échoue "
                "presque toujours ce test.",
                "<strong>Cohérence arithmétique</strong> : total HT + TVA = "
                "total TTC. Une retouche partielle casse l'addition.",
            ],
        ),
        Section(
            heading="Le réflexe qui prime sur tous les autres",
            paragraphs=[
                "En cas de doute sur un RIB, aucune analyse de fichier ne "
                "remplace un appel au fournisseur, sur un numéro que vous "
                "connaissez déjà — jamais celui inscrit sur la facture "
                "suspecte. La fraude au faux RIB fonctionne parce que la "
                "victime vérifie l'information avec l'information "
                "elle-même.",
            ],
        ),
    ],
    faq=[
        (
            "Comment savoir si une facture PDF a été modifiée ?",
            "Regardez le logiciel qui a produit le fichier (champ Producer), le "
            "nombre de révisions, les changements de police sur une même ligne "
            "et le texte caché sous un rectangle blanc. TrustyFile fait ces "
            "contrôles automatiquement sur le PDF déposé.",
        ),
        (
            "Une facture passée par iLovePDF ou Smallpdf est-elle forcément "
            "fausse ?",
            "Non. Beaucoup de gens compressent une pièce jointe avant de "
            "l'envoyer. C'est un signal à croiser avec les autres : révisions, "
            "polices, texte recouvert, cohérence des montants.",
        ),
        (
            "Peut-on retrouver le montant d'origine d'une facture retouchée ?",
            "Souvent, oui. Si la retouche a été enregistrée en mise à jour "
            "incrémentale, la version précédente reste dans le fichier. Si "
            "l'ancien montant a été masqué par un rectangle blanc, il est "
            "toujours dessous et réapparaît parfois par un simple copier-coller "
            "du texte.",
        ),
    ],
)

EN = Guide(
    slug="how-to-spot-a-tampered-invoice",
    audience="business",
    modified="2026-12-14",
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
                "previous state stays physically present in the file.",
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
                "in France): the public registry answers directly. A number "
                "that does not exist, or belongs to an unrelated company, is "
                "decisive.",
                "<strong>EU VAT number</strong>: it has a computable check "
                "digit and can be validated against VIES.",
                "<strong>IBAN</strong>: its mod-97 checksum can be verified "
                "offline. A hand-edited IBAN almost always fails it.",
                "<strong>Arithmetic consistency</strong>: net + tax = gross. "
                "A partial edit breaks the sum.",
            ],
        ),
        Section(
            heading="The habit that beats every technical check",
            paragraphs=[
                "If you have any doubt about bank details, no file analysis "
                "replaces phoning the supplier on a number you already have "
                "— never the one printed on the suspicious invoice. Payment "
                "redirection fraud works precisely because the victim "
                "verifies the information using the information itself.",
            ],
        ),
    ],
    faq=[
        (
            "How can I tell if an invoice PDF has been edited?",
            "Look at the software that produced the file (the Producer field), "
            "the number of revisions, font changes within a line and text "
            "hidden under a white rectangle. TrustyFile runs these checks "
            "automatically on an uploaded PDF.",
        ),
        (
            "Is an invoice that went through iLovePDF or Smallpdf necessarily "
            "fake?",
            "No. Plenty of people compress an attachment before sending it. It "
            "is a signal to weigh against the others: revisions, fonts, covered "
            "text, consistent totals.",
        ),
        (
            "Can the original amount of an edited invoice be recovered?",
            "Often, yes. If the edit was saved as an incremental update, the "
            "previous version is still in the file. If the old amount was "
            "hidden under a white rectangle, it is still underneath and "
            "sometimes reappears with a simple copy-paste of the text.",
        ),
    ],
)
