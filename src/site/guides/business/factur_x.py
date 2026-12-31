"""The Factur-X e-invoice verification guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-une-facture-factur-x",
    audience="business",
    document_type="invoice",
    counterpart="how-to-verify-a-factur-x-einvoice",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["verifier-un-iban", "verifier-un-siret", "verifier-un-numero-de-tva"],
    title="Vérifier une facture Factur-X : PDF visible et XML",
    description=(
        "Factur-X et ZUGFeRD : comment vérifier une facture électronique "
        "hybride, comparer le PDF au XML embarqué et repérer un IBAN ou un "
        "montant retouché."
    ),
    heading="Comment vérifier une facture électronique Factur-X",
    intro=(
        "Une facture Factur-X est un fichier hybride : un PDF/A-3 lisible par "
        "un humain qui embarque un fichier XML structuré lisible par un "
        "logiciel comptable. Cette double représentation complique la vie des "
        "fraudeurs — mais crée aussi une faille classique lorsqu'un attaquant "
        "retouche le montant ou l'IBAN sur la page visible sans mettre à jour "
        "le XML, ou supprime le XML en laissant ses traces dans les "
        "métadonnées."
    ),
    key_points=[
        (
            "Une facture Factur-X (ou ZUGFeRD) stocke ses données deux "
            "fois : sur la page PDF visible et dans une pièce jointe XML "
            "conforme à la norme européenne EN 16931."
        ),
        (
            "Si un fraudeur modifie le total TTC ou l'IBAN dans un éditeur "
            "PDF, la page visible contredit le XML embarqué — et souvent "
            "aussi le QR code de paiement EPC069-12."
        ),
        (
            "Retirer ou remplacer le fichier XML laisse fréquemment des "
            "traces : nom du fichier encore annoncé dans les métadonnées "
            "XMP, ou empreinte /CheckSum et taille /Size qui ne correspondent "
            "plus."
        ),
        (
            "Un XML cohérent ne garantit pas l'identité du bénéficiaire : "
            "vérifiez toujours le SIRET, le numéro de TVA et la clé de "
            "l'IBAN, et contre-appelez le fournisseur pour tout changement de "
            "RIB."
        ),
    ],
    sections=[
        Section(
            heading="Ce qu'est une facture Factur-X ou ZUGFeRD",
            paragraphs=[
                "Le standard <a href=\"https://fnfe-mpe.org/factur-x/\">"
                "Factur-X</a> — développé conjointement par la France et "
                "l'Allemagne, où il s'appelle ZUGFeRD — repose sur la norme "
                "européenne EN 16931. Il encapsule dans un même fichier "
                "PDF/A-3 la facture lisible à l'écran et un fichier XML "
                "structuré en syntaxe UN/CEFACT CII (généralement nommé "
                "<code>factur-x.xml</code> ou <code>zugferd-invoice.xml</code>"
                "). En Europe, l'autre syntaxe EN 16931 largement déployée est "
                "OASIS UBL, utilisée notamment sur le réseau Peppol. Une "
                "facture Peppol UBL n'est pas un fichier hybride : c'est un "
                "fichier XML seul, sans page PDF à comparer.",
                "Dans le cadre de la <a href=\"https://www.impots.gouv.fr/"
                "professionnel/la-facturation-electronique\">réforme française "
                "de la facturation électronique</a>, Factur-X fait partie des "
                "formats socles échangés entre entreprises assujetties à la "
                "TVA. En pratique, la pièce jointe XML porte les mêmes "
                "montants, taxes, dates, identifiants d'entreprise et "
                "coordonnées bancaires que la page imprimée.",
            ],
        ),
        Section(
            heading="Pourquoi la double couche PDF + XML trahit les retouches",
            paragraphs=[
                "Pour détourner un virement ou gonfler une facture, un "
                "attaquant ouvre presque toujours le PDF dans un éditeur "
                "visuel. Il change le total TTC ou remplace l'IBAN à l'écran "
                "et réenregistre le fichier. L'éditeur modifie le flux "
                "graphique de la page, mais laisse intact le XML embarqué — "
                "deux versions de la même facture coexistent alors dans un "
                "seul fichier.",
                "Un fraudeur plus averti tente de contourner cette "
                "contradiction en supprimant la pièce jointe XML ou en la "
                "remplaçant par un XML réécrit. Là encore, la structure PDF "
                "trahit souvent la manœuvre : les métadonnées XMP du document "
                "continuent d'annoncer le fichier via la propriété "
                "<code>DocumentFileName</code> alors qu'aucun XML de facture "
                "n'est plus attaché, ou bien les paramètres de la pièce jointe "
                "(<code>/CheckSum</code> MD5 ou <code>/Size</code>) "
                "conservent les valeurs du fichier d'origine.",
                "Comme pour tout indice technique, ces signaux demandent du "
                "discernement : certains outils de compression PDF suppriment "
                "les pièces jointes sans intention malveillante, ou réécrivent "
                "un flux sans recalculer son <code>/CheckSum</code>. Ils "
                "doivent déclencher une vérification, jamais une accusation "
                "automatique.",
            ],
        ),
        Section(
            heading="Les contradictions à chercher entre le PDF et le XML",
            paragraphs=[
                "Comparer systématiquement la couche visuelle, le XML "
                "structuré et les métadonnées de la pièce jointe révèle les "
                "principales manipulations rencontrées sur une facture "
                "hybride.",
            ],
            table=(
                ("Contradiction détectée", "Ce que montre le PDF visible", "Ce que dit la structure interne / XML", "Risque principal"),
                [
                    (
                        "Écart sur le montant total",
                        "Total TTC ou net à payer affiché sur la page",
                        "<code>GrandTotalAmount</code>, <code>DuePayableAmount</code> ou <code>TaxBasisTotalAmount</code> différent dans le XML",
                        "Montant gonflé ou modifié visuellement sans mise à jour du XML",
                    ),
                    (
                        "Arithmétique interne du XML cassée",
                        "Totaux apparemment cohérents à l'écran",
                        "Dans le XML, base HT + TVA ne correspond pas au <code>GrandTotalAmount</code>",
                        "XML bricolé à la main sur un seul champ sans recalculer la somme",
                    ),
                    (
                        "IBAN différent entre page, XML et QR",
                        "Nouveau RIB affiché en pied de facture",
                        "IBAN du XML ou du QR code EPC069-12 absent de la page visible",
                        "Détournement de virement (<a href=\"/guides/fraude-au-faux-fournisseur-changement-de-rib\">fraude au changement de RIB</a>)",
                    ),
                    (
                        "XML annoncé mais absent",
                        "Facture d'apparence normale",
                        "Les métadonnées XMP déclarent <code>DocumentFileName</code> mais aucun XML de facture n'est attaché",
                        "Suppression du XML pour masquer une retouche visuelle, ou recompression destructrice",
                    ),
                    (
                        "Pièce jointe remplacée",
                        "XML bien présent dans le PDF",
                        "La taille <code>/Size</code> ou l'empreinte <code>/CheckSum</code> ne correspond plus au flux attaché",
                        "Substitution du XML d'origine par un fichier modifié",
                    ),
                ],
            ),
        ),
        Section(
            heading="Contrôler les calculs, l'IBAN, le QR code et les identifiants",
            paragraphs=[
                "Même lorsque le XML est absent ou cohérent, les contrôles "
                "classiques d'une facture restent indispensables. Ils portent "
                "sur des relations mathématiques et sur des registres externes "
                "que le fraudeur ne contrôle pas :",
            ],
            bullets=[
                "<strong>HT + TVA = TTC</strong> : vérifiez la somme des "
                "lignes, le calcul de la TVA et le total TTC, sur la page "
                "comme dans le XML (avec une tolérance de quelques centimes "
                "pour les arrondis par ligne).",
                "<strong>IBAN et clé modulo 97</strong> : contrôlez le format "
                "et la clé avec notre outil pour <a href=\"/outils/verifier-"
                "un-iban\">vérifier un IBAN</a>, puis assurez-vous que l'IBAN "
                "affiché concorde avec celui du XML et avec celui connu pour "
                "ce fournisseur (<a href=\"/guides/detecter-un-faux-rib\">"
                "détecter un faux RIB</a>).",
                "<strong>QR code de paiement EPC069-12 (« Girocode »)</strong> "
                ": beaucoup de factures européennes impriment un QR code "
                "SEPA contenant en texte clair le bénéficiaire, l'IBAN et le "
                "montant. Un fraudeur qui retouche le PDF oublie presque "
                "toujours de régénérer le QR code : l'IBAN ou le montant du "
                "QR code trahit alors la modification.",
                "<strong>SIRET et numéro de TVA</strong> : vérifiez les clés "
                "de contrôle et l'existence réelle de l'émetteur au registre "
                "public afin de recouper l'identité inscrite dans le XML et "
                "sur la page.",
            ],
        ),
        Section(
            heading="Vérifier le fichier avec trustyfile et confirmer hors ligne",
            paragraphs=[
                "Déposer le PDF d'une facture Factur-X ou ZUGFeRD sur "
                "trustyfile (qui n'accepte pas un fichier XML seul) permet "
                "d'exécuter automatiquement ces contrôles en une passe : "
                "lecture sécurisée du XML embarqué, cohérence "
                "arithmétique interne et croisée avec le total visible, "
                "vérification de l'IBAN et du QR code EPC069-12, détection "
                "d'un XML retiré ou remplacé, ainsi que l'ensemble des "
                "contrôles décrits dans notre guide pour <a href=\"/guides/"
                "verifier-une-facture-falsifiee\">vérifier une facture "
                "falsifiée</a>.",
                "Si la facture introduit de nouvelles coordonnées bancaires, "
                "aucune conformité Factur-X ne remplace un contre-appel au "
                "fournisseur sur un numéro déjà présent dans votre "
                "référentiel — jamais celui figurant sur la facture reçue.",
            ],
        ),
    ],
    faq=[
        (
            "Qu'est-ce qu'une facture Factur-X ?",
            "Une facture Factur-X est un fichier PDF/A-3 hybride qui combine "
            "une facture visuelle lisible par un humain et une pièce jointe "
            "XML structurée conforme à la norme européenne EN 16931. Elle "
            "repose sur la syntaxe UN/CEFACT CII, partagée avec le standard "
            "allemand ZUGFeRD, et fait partie des formats socles de la "
            "réforme française.",
        ),
        (
            "Une facture Factur-X peut-elle être falsifiée ?",
            "Oui. Un fraudeur peut modifier le montant ou l'IBAN sur la page "
            "PDF visible sans mettre à jour le XML embarqué, ou supprimer le "
            "XML pour éviter une contradiction. Ces manipulations laissent "
            "toutefois des écarts entre le PDF, le XML, les métadonnées XMP "
            "et les empreintes de pièce jointe.",
        ),
        (
            "Comment savoir si le XML d'une facture Factur-X a été supprimé ou remplacé ?",
            "Plusieurs traces internes le signalent : les métadonnées XMP "
            "continuent parfois d'annoncer le nom du fichier XML alors "
            "qu'aucun XML de facture n'est plus attaché, ou les paramètres "
            "/CheckSum et /Size de la pièce jointe ne correspondent plus au "
            "contenu réel. Une simple compression PDF peut aussi provoquer "
            "ce retrait.",
        ),
        (
            "À quoi sert le QR code EPC069-12 dans la vérification d'une facture ?",
            "Le QR code SEPA au format EPC069-12 contient en texte clair "
            "l'IBAN du bénéficiaire et souvent le montant à payer. Lorsqu'un "
            "fraudeur modifie le RIB ou le total sur la page PDF, il pense "
            "rarement à régénérer le QR code : comparer les deux révèle "
            "immédiatement la contradiction.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-factur-x-einvoice",
    audience="business",
    document_type="invoice",
    counterpart="verifier-une-facture-factur-x",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["iban-checker", "siret-checker", "vat-number-checker"],
    title="How to Verify a Factur-X E-Invoice (PDF and XML)",
    description=(
        "Factur-X and ZUGFeRD: how to verify a hybrid e-invoice, compare "
        "visible PDF figures against the embedded XML and catch tampered "
        "IBANs or totals."
    ),
    heading="How to verify a Factur-X hybrid e-invoice",
    intro=(
        "A Factur-X invoice is a hybrid file: a human-readable PDF/A-3 "
        "carrying an embedded XML file for accounting software. That dual "
        "representation makes tampering harder to hide — yet it creates a "
        "classic fraud vector when an attacker edits the visible total or "
        "IBAN without updating the XML, or strips the XML while leaving its "
        "footprint in the metadata."
    ),
    key_points=[
        (
            "A Factur-X (or ZUGFeRD) invoice stores its figures "
            "twice: on the visible PDF page and inside an embedded XML file "
            "following the European EN 16931 standard."
        ),
        (
            "When someone edits the visible total or IBAN in a PDF editor, "
            "the rendered page contradicts the embedded XML — and often the "
            "EPC069-12 payment QR code too."
        ),
        (
            "Stripping or swapping the XML attachment often leaves internal "
            "traces: XMP metadata still announcing DocumentFileName, or "
            "attachment /CheckSum and /Size values that no longer match."
        ),
        (
            "A matching XML does not guarantee the payee is genuine: always "
            "check the SIRET, VAT number and IBAN checksum, and call the "
            "supplier on a known number before changing bank details."
        ),
    ],
    sections=[
        Section(
            heading="What Factur-X and ZUGFeRD invoices are",
            paragraphs=[
                "The <a href=\"https://fnfe-mpe.org/factur-x/\">Factur-X</a> "
                "specification — developed jointly by France and Germany, "
                "where it is known as ZUGFeRD — implements the European "
                "EN 16931 e-invoicing standard. One PDF/A-3 file holds both "
                "the visual invoice and a structured UN/CEFACT CII XML "
                "attachment (typically named <code>factur-x.xml</code> or "
                "<code>zugferd-invoice.xml</code>). Across Europe, the other "
                "EN 16931 syntax is OASIS UBL, widely used over Peppol. A "
                "Peppol UBL invoice is not a hybrid file: it is an XML file "
                "on its own, with no PDF page to compare.",
                "Under <a href=\"https://www.impots.gouv.fr/professionnel/la-"
                "facturation-electronique\">France's e-invoicing reform</a>, "
                "Factur-X is one of the core formats exchanged between "
                "VAT-registered businesses. Because the XML carries the "
                "invoice's totals, tax breakdown, dates, supplier identifiers "
                "and payment IBAN, it acts as a second witness inside the "
                "file.",
            ],
        ),
        Section(
            heading="How the PDF + XML split exposes tampering",
            paragraphs=[
                "To divert a payment or inflate an invoice, an attacker "
                "almost always opens the file in a visual PDF editor, alters "
                "the grand total or swaps the IBAN on screen, and saves. The "
                "editor rewrites the page graphics but leaves the embedded "
                "XML untouched, leaving two conflicting versions of the "
                "invoice inside one file.",
                "A more careful forger may try to hide that mismatch by "
                "deleting the XML attachment or replacing it with a rewritten "
                "one. That move frequently leaves structural clues: the PDF's "
                "XMP metadata still declares the XML file via "
                "<code>DocumentFileName</code> even though no invoice XML is "
                "attached, or the attachment's stored <code>/CheckSum</code> "
                "(MD5) or <code>/Size</code> still reflects the original "
                "file.",
                "Treat those clues with judgement: some PDF compressors "
                "strip attachments unintentionally or rewrite an attachment "
                "stream without updating its checksum. They are triggers for "
                "a closer check, not standalone proof of fraud.",
            ],
        ),
        Section(
            heading="Discrepancies to look for between PDF and XML",
            paragraphs=[
                "Comparing the visible page, the embedded XML and the "
                "attachment parameters catches the main ways hybrid invoices "
                "are altered.",
            ],
            table=(
                ("Discrepancy", "Visible PDF page", "Embedded XML / PDF structure", "Main risk"),
                [
                    (
                        "Total mismatch",
                        "Printed gross total or amount due",
                        "XML <code>GrandTotalAmount</code>, <code>DuePayableAmount</code> or <code>TaxBasisTotalAmount</code> disagrees",
                        "Visible total inflated or edited without updating the XML",
                    ),
                    (
                        "Broken XML internal sum",
                        "Totals look consistent on screen",
                        "XML tax basis plus tax does not equal <code>GrandTotalAmount</code>",
                        "One XML figure edited by hand without recalculating the total",
                    ),
                    (
                        "IBAN mismatch across layers",
                        "New IBAN printed in the payment footer",
                        "XML IBAN or EPC069-12 QR code IBAN appears nowhere on the visible page",
                        "Payment redirection (<a href=\"/en/guides/supplier-bank-detail-change-fraud\">supplier bank detail fraud</a>)",
                    ),
                    (
                        "Announced XML missing",
                        "Invoice looks visually intact",
                        "XMP metadata declares <code>DocumentFileName</code>, but no invoice XML is attached",
                        "XML stripped to conceal a visual edit, or lost during PDF recompression",
                    ),
                    (
                        "Attachment replaced",
                        "XML attachment is still present",
                        "Attachment <code>/Size</code> or <code>/CheckSum</code> does not match the actual XML bytes",
                        "Original XML swapped for an altered file",
                    ),
                ],
            ),
        ),
        Section(
            heading="Checking arithmetic, IBAN, payment QR and company IDs",
            paragraphs=[
                "Even when the XML agrees with the page — or has been "
                "removed — standard invoice checks remain essential because "
                "they test arithmetic rules and external registries an "
                "attacker cannot rewrite:",
            ],
            bullets=[
                "<strong>Net + VAT = Gross</strong>: verify line sums, VAT "
                "calculation and grand total both on the page and inside the "
                "XML (allowing a couple of cents for per-line rounding).",
                "<strong>IBAN mod-97 check</strong>: test the bank account "
                "number with our <a href=\"/en/tools/iban-checker\">IBAN "
                "checker</a>, verify it matches the XML and compare it "
                "against your existing vendor master data (<a href=\"/en/"
                "guides/how-to-spot-a-fake-iban\">spotting a fake IBAN</a>).",
                "<strong>EPC069-12 payment QR code (\"Girocode\")</strong>: "
                "many European invoices print a SEPA transfer QR code "
                "encoding the beneficiary, IBAN and amount in plain text. "
                "Someone editing the PDF page rarely regenerates the QR "
                "code, so any mismatch between QR and page is a strong "
                "warning.",
                "<strong>SIRET and VAT number</strong>: verify check digits "
                "and look up the supplier in public business registries to "
                "confirm the legal entity matches both the PDF and the XML.",
            ],
        ),
        Section(
            heading="Running the check and confirming bank changes out of band",
            paragraphs=[
                "Uploading the PDF of a Factur-X or ZUGFeRD invoice to "
                "trustyfile (which does not accept an XML file on its own) "
                "runs these checks in one pass: safe parsing of "
                "the embedded XML, internal and cross-layer total checks, "
                "IBAN and EPC069-12 QR comparison, missing or replaced XML "
                "detection, plus the PDF forensic checks detailed in our "
                "<a href=\"/en/guides/how-to-spot-a-tampered-invoice\">"
                "tampered invoice guide</a>.",
                "Whenever an invoice introduces new bank details, no Factur-X "
                "consistency check replaces phoning the supplier on a number "
                "you already hold — never the phone number printed on the "
                "invoice itself.",
            ],
        ),
    ],
    faq=[
        (
            "What is a Factur-X e-invoice?",
            "Factur-X is a hybrid PDF/A-3 invoice format combining a "
            "human-readable PDF page with an embedded structured XML file "
            "compliant with the European EN 16931 standard. It uses the "
            "UN/CEFACT CII syntax shared with Germany's ZUGFeRD standard and "
            "is one of the core formats in France's e-invoicing reform.",
        ),
        (
            "Can a Factur-X invoice still be forged or tampered with?",
            "Yes. An attacker can edit the visible total or IBAN in a PDF "
            "editor without updating the embedded XML, or delete the XML "
            "entirely to avoid a mismatch. Both moves usually leave clues "
            "across the visible text, the XML figures, XMP metadata and "
            "attachment checksums.",
        ),
        (
            "How can I tell if the XML attachment of a Factur-X invoice was stripped or replaced?",
            "Look at the PDF's internal metadata and attachment parameters. "
            "The XMP block often still declares DocumentFileName when no "
            "invoice XML remains attached, or a replaced attachment no longer "
            "matches its recorded /CheckSum or /Size. Note that ordinary PDF "
            "compression tools can also strip attachments innocently.",
        ),
        (
            "Why check the EPC069-12 payment QR code on a hybrid invoice?",
            "An EPC069-12 SEPA QR code stores the payee IBAN and often the "
            "exact euro amount in plain text so banking apps can pre-fill the "
            "transfer. Forgers who edit the printed IBAN or total rarely "
            "regenerate the QR code, making any mismatch between QR and page "
            "immediately visible.",
        ),
    ],
)
