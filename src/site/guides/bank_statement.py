"""The bank statement guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-releve-bancaire",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-30",
    document_type="bank_statement",
    tools=["verifier-un-iban"],
    related=[
        "faux-justificatif-de-virement",
        "verifier-un-bulletin-de-salaire",
        "verifier-un-avis-d-imposition",
        "reperer-un-faux-dossier-de-location",
    ],
    counterpart="how-to-verify-a-bank-statement",
    title="Vérifier un relevé bancaire : repérer un faux",
    description=(
        "Faux relevé de compte dans un dossier de crédit ou de vente : soldes, "
        "logiciel d'origine, IBAN, virements de salaire — les contrôles qui "
        "trahissent la retouche."
    ),
    heading="Comment vérifier un relevé bancaire",
    intro=(
        "Un relevé de compte retouché sert à gonfler des revenus, à "
        "masquer un découvert ou à prouver un paiement qui n'a jamais eu "
        "lieu. C'est un document facile à imiter visuellement, mais "
        "difficile à falsifier proprement : il est fait de chiffres qui "
        "doivent tous tomber juste les uns par rapport aux autres."
    ),
    key_points=[
        (
            "Refaites le calcul du relevé : solde précédent, plus les crédits, "
            "moins les débits, doit donner exactement le nouveau solde."
        ),
        (
            "Un relevé téléchargé depuis l'espace client est produit par le "
            "système de la banque ; un PDF issu de Word, Canva ou d'un "
            "convertisseur en ligne contredit ce qu'il prétend être."
        ),
        (
            "Le code banque (les 5 chiffres après la clé de l'IBAN français) "
            "désigne un établissement précis : il doit correspondre au nom de "
            "la banque affiché sur le relevé."
        ),
        (
            "En France, un bailleur n'a pas le droit de demander un relevé "
            "bancaire à un candidat locataire ou à sa caution (loi du 6 juillet "
            "1989, article 22-2)."
        ),
    ],
    sections=[
        Section(
            heading="Qui peut demander un relevé bancaire ?",
            paragraphs=[
                "Les relevés de compte circulent surtout dans les demandes "
                "de crédit, chez les courtiers, entre professionnels qui "
                "vérifient une capacité de paiement, et dans les ventes "
                "entre particuliers où l'acheteur « prouve » un virement.",
                "Pour une location, c'est différent : le relevé de compte "
                "et l'attestation de bonne tenue de compte sont absents de "
                "la liste fermée du <a href=\"https://www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">"
                "décret n° 2015-1437</a> et figurent parmi les pièces qu'un "
                "bailleur ne peut pas exiger d'un candidat ni de sa caution, "
                "comme le rappelle la <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">"
                "CNIL</a> (loi du 6 juillet 1989, article 22-2). Pour "
                "vérifier les revenus d'un locataire, ce sont les "
                "<a href=\"/guides/verifier-un-bulletin-de-salaire\">"
                "bulletins de salaire</a> et l'<a href=\"/guides/verifier-"
                "un-avis-d-imposition\">avis d'imposition</a> qui comptent.",
            ],
        ),
        Section(
            heading="Refaire les comptes",
            paragraphs=[
                "Un relevé est une suite d'additions. Le faussaire qui "
                "modifie un montant oublie souvent de corriger tout ce qui "
                "en dépend :",
            ],
            table=(
                (
                    "Contrôle sur le relevé",
                    "Ce qu'une retouche rapide oublie",
                    "Comment le vérifier",
                ),
                [
                    (
                        "Équation du solde mensuel",
                        "Un virement ajouté ou un découvert effacé sans ajuster le nouveau solde au centime",
                        "Solde précédent + total crédits − total débits = nouveau solde",
                    ),
                    (
                        "Enchaînement sur trois mois",
                        "Le solde final d'un mois ne correspond plus au solde initial du mois suivant",
                        "Exiger deux ou trois relevés mensuels consécutifs",
                    ),
                    (
                        "Empreinte PDF de la banque",
                        "Métadonnées de bureautique, police remplacée sur une ligne ou révision ajoutée",
                        "Analyser le PDF natif téléchargé depuis l'espace client",
                    ),
                    (
                        "IBAN et code établissement",
                        "Clé modulo 97 erronée ou code banque à 5 chiffres appartenant à un autre réseau",
                        "Vérifier la clé de l'IBAN et la concordance du code banque avec le logo",
                    ),
                ],
            ),
            bullets=[
                "<strong>Solde précédent + crédits − débits = nouveau "
                "solde</strong> : la règle de base, à vérifier au centime.",
                "<strong>Les totaux de colonnes</strong> : le total des "
                "débits et celui des crédits, en bas de page, doivent "
                "correspondre à la somme des lignes.",
                "<strong>Le solde d'un relevé à l'autre</strong> : le solde "
                "final d'un mois est le solde initial du suivant. Demander "
                "deux ou trois relevés consécutifs rend la retouche "
                "beaucoup plus difficile.",
                "<strong>Le solde courant ligne par ligne</strong>, quand la "
                "banque l'affiche : une seule ligne modifiée décale toutes "
                "les suivantes.",
            ],
        ),
        Section(
            heading="Identifier le logiciel qui a produit le PDF",
            paragraphs=[
                "Un relevé téléchargé depuis l'espace client sort du "
                "système documentaire de la banque : même producteur PDF, "
                "mêmes polices, même structure d'un mois sur l'autre. Des "
                "métadonnées qui annoncent un traitement de texte, un "
                "éditeur de PDF ou un convertisseur en ligne contredisent "
                "cette origine.",
                "Méfiance aussi envers les modèles de relevés vendus en "
                "ligne : ils imitent la mise en page d'une banque, pas son "
                "empreinte technique. Les indices sont détaillés dans "
                "<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">notre "
                "guide sur les PDF modifiés</a>.",
            ],
        ),
        Section(
            heading="Examiner les zones sensibles",
            paragraphs=[
                "La fraude courante ne fabrique pas un relevé entier : elle "
                "retouche un relevé authentique. Les indices se concentrent "
                "sur le nom du titulaire, l'adresse, la ligne du salaire et "
                "les soldes : police différente au milieu d'une colonne, "
                "chiffres mal alignés, rectangle blanc posé sur l'ancienne "
                "valeur, révision ajoutée au fichier après sa création.",
            ],
        ),
        Section(
            heading="Croiser avec les autres pièces",
            bullets=[
                "<strong>L'IBAN</strong> : sa structure suit les règles "
                "rappelées par la <a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement\">"
                "Banque de France</a> ; sa clé doit être valide et le code "
                "banque doit désigner l'établissement dont le logo figure "
                "sur le relevé (<a href=\"/outils/verifier-un-iban\">"
                "vérifier un IBAN</a>).",
                "<strong>Le virement de salaire</strong> : son montant doit "
                "correspondre au net à payer du bulletin du même mois, et "
                "le libellé à l'employeur qui y figure.",
                "<strong>Le titulaire et l'adresse</strong> : identiques à "
                "ceux des autres pièces du dossier.",
            ],
        ),
        Section(
            heading="Scan et capture d'écran : non vérifiables",
            paragraphs=[
                "Un relevé scanné, photographié ou capturé à l'écran ne "
                "conserve ni métadonnées, ni polices, ni historique de "
                "révisions. Seul le calcul des soldes reste possible, et "
                "l'absence d'anomalie ne prouve alors rien.",
                "Quand l'enjeu est réel, préférez le PDF téléchargé depuis "
                "l'espace client, ou une solution d'accès aux comptes "
                "agréée (DSP2), où les données viennent directement de la "
                "banque, sans document intermédiaire à falsifier.",
            ],
        ),
    ],
    faq=[
        (
            "Comment savoir si un relevé bancaire est faux ?",
            "Vérifiez au centime près que le solde initial augmenté des "
            "crédits et diminué des débits donne le nouveau solde, et que "
            "les soldes s'enchaînent d'un mois sur l'autre. Inspectez "
            "ensuite le logiciel producteur du PDF, les révisions du "
            "fichier, la clé de l'IBAN, le code banque et la concordance "
            "avec les bulletins de paie.",
        ),
        (
            "Un propriétaire peut-il demander des relevés bancaires ?",
            "Non. En France, l'article 22-2 de la loi du 6 juillet 1989 et "
            "le décret n° 2015-1437 interdisent au bailleur d'exiger un "
            "relevé de compte bancaire ou une attestation de bonne tenue de "
            "compte, tant au candidat qu'à sa caution. La solvabilité "
            "locative se vérifie avec les bulletins de salaire et l'avis "
            "d'imposition.",
        ),
        (
            "Peut-on vérifier une capture d'écran de relevé ou de virement ?",
            "Très partiellement. Une capture d'écran ou une photo ne "
            "conserve ni métadonnées bancaires, ni polices embarquées, ni "
            "historique de modifications PDF : seule l'addition des chiffres "
            "visibles reste vérifiable. Pour un contrôle technique sérieux, "
            "demandez les relevés PDF natifs téléchargés depuis l'espace "
            "client ou passez par un service d'agrégation agréé DSP2.",
        ),
        (
            "Comment vérifier que l'IBAN d'un relevé correspond bien à la banque affichée ?",
            "Contrôlez d'abord la clé modulo 97 des vingt-sept caractères "
            "de l'IBAN français, puis isolez les cinq chiffres situés juste "
            "après le préfixe FR et ses deux chiffres de contrôle. Ce code "
            "établissement identifie une banque précise au registre "
            "bancaire : s'il désigne un autre réseau que le logo du relevé, "
            "le document est incohérent.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-bank-statement",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-30",
    document_type="bank_statement",
    tools=["iban-checker"],
    related=[
        "how-to-spot-a-fake-payment-proof",
        "how-to-verify-a-pay-slip",
        "how-to-verify-a-french-tax-notice",
        "how-to-spot-a-fake-rental-application",
    ],
    counterpart="verifier-un-releve-bancaire",
    title="How to Verify a Bank Statement and Spot a Fake",
    description=(
        "Fake bank statements in loan files and private sales: balances, the "
        "software that made the PDF, the IBAN, salary credits — the checks "
        "that expose an edit."
    ),
    heading="How to verify a bank statement",
    intro=(
        "An edited bank statement inflates income, hides an overdraft or "
        "proves a payment that never happened. It is easy to imitate "
        "visually and hard to forge cleanly: it is made of figures that "
        "all have to add up against each other."
    ),
    key_points=[
        (
            "Redo the statement's arithmetic: the opening balance, plus "
            "credits, minus debits, must give the closing balance exactly."
        ),
        (
            "A statement downloaded from online banking is produced by the "
            "bank's own system; a PDF made in Word, Canva or an online "
            "converter contradicts what it claims to be."
        ),
        (
            "In a French IBAN, the bank code (the 5 digits after the check "
            "digits) identifies one specific bank: it must match the bank "
            "named on the statement."
        ),
        (
            "In France, a landlord may not ask a prospective tenant or their "
            "guarantor for bank statements (law of 6 July 1989, article 22-2)."
        ),
    ],
    sections=[
        Section(
            heading="Who asks for bank statements?",
            paragraphs=[
                "Bank statements mostly change hands in loan "
                "applications, at mortgage brokers, between businesses "
                "checking a customer's ability to pay, and in private "
                "sales where the buyer \"proves\" a transfer.",
                "Renting in France is different: bank statements and "
                "certificates of good account standing are excluded from "
                "the closed list of <a href=\"https://www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">"
                "decree no. 2015-1437</a> and may not be required from an "
                "applicant or their guarantor, as the "
                "<a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">"
                "CNIL</a> reminds landlords (law of 6 July 1989, article "
                "22-2). To check a tenant's income, use the "
                "<a href=\"/en/guides/how-to-verify-a-pay-slip\">pay "
                "slips</a> and the <a href=\"/en/guides/how-to-verify-a-"
                "french-tax-notice\">tax notice</a>.",
            ],
        ),
        Section(
            heading="Redo the arithmetic",
            paragraphs=[
                "A statement is a chain of additions. Whoever changes one "
                "amount usually forgets to fix everything that depends on "
                "it:",
            ],
            table=(
                (
                    "Check on the statement",
                    "What a quick edit misses",
                    "How to verify it",
                ),
                [
                    (
                        "Monthly balance equation",
                        "An added credit or deleted overdraft fee without updating the closing balance to the cent",
                        "Opening balance + total credits − total debits = closing balance",
                    ),
                    (
                        "Three-month balance chain",
                        "One month's closing balance no longer matches the next month's opening balance",
                        "Ask for two or three consecutive monthly statements",
                    ),
                    (
                        "Bank PDF fingerprint",
                        "Office-editor metadata, a substituted font on one line or an appended revision",
                        "Inspect the born-digital PDF downloaded from online banking",
                    ),
                    (
                        "IBAN and 5-digit bank code",
                        "Invalid modulo-97 check digits or a bank code belonging to a different institution",
                        "Validate the IBAN checksum and match the bank code to the logo",
                    ),
                ],
            ),
            bullets=[
                "<strong>Opening balance + credits − debits = closing "
                "balance</strong>: the basic rule, to the cent.",
                "<strong>Column totals</strong>: the debit and credit "
                "totals at the bottom of the page must equal the sum of "
                "the lines.",
                "<strong>From one statement to the next</strong>: one "
                "month's closing balance is the next month's opening "
                "balance. Asking for two or three consecutive statements "
                "makes an edit much harder.",
                "<strong>The running balance</strong>, when the bank "
                "prints one: a single edited line shifts every line after "
                "it.",
            ],
        ),
        Section(
            heading="Identify the software that made the PDF",
            paragraphs=[
                "A statement downloaded from online banking comes out of "
                "the bank's document system: same PDF producer, same "
                "fonts, same structure month after month. Metadata naming "
                "a word processor, a PDF editor or an online converter "
                "contradicts that origin.",
                "Be wary of statement templates sold online too: they "
                "copy a bank's layout, not its technical fingerprint. The "
                "tells are covered in <a href=\"/en/guides/how-to-tell-if-"
                "a-pdf-was-modified\">our guide to modified PDFs</a>.",
            ],
        ),
        Section(
            heading="Look at the sensitive areas",
            paragraphs=[
                "Most fraud does not build a whole statement: it edits a "
                "genuine one. The tells cluster around the account "
                "holder's name, the address, the salary line and the "
                "balances: a different font in the middle of a column, "
                "misaligned figures, a white box laid over the old value, "
                "a revision added to the file after it was created.",
            ],
        ),
        Section(
            heading="Cross-check against the other documents",
            bullets=[
                "<strong>The IBAN</strong>: its structure follows the "
                "payment identifiers documented by the "
                "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement\">"
                "Banque de France</a>; its check digits must be valid and "
                "the bank code must match the bank whose logo is on the "
                "statement (<a href=\"/en/tools/iban-checker\">check an "
                "IBAN</a>).",
                "<strong>The salary credit</strong>: its amount must match "
                "the net pay on the same month's pay slip, and its label "
                "the employer named there.",
                "<strong>The account holder and address</strong>: the "
                "same as on the rest of the file.",
            ],
        ),
        Section(
            heading="Scans and screenshots: unverifiable",
            paragraphs=[
                "A scanned, photographed or screenshotted statement keeps "
                "no metadata, no fonts and no revision history. Only the "
                "balance arithmetic can still be checked, and finding "
                "nothing wrong then proves nothing.",
                "When the stakes are real, ask for the PDF downloaded "
                "from online banking, or use a licensed account-access "
                "service (PSD2), where the data comes straight from the "
                "bank with no document in between to forge.",
            ],
        ),
    ],
    faq=[
        (
            "How can I tell if a bank statement is fake?",
            "Check to the cent that the opening balance plus credits minus "
            "debits equals the closing balance, and verify that each month's "
            "closing balance matches the next month's opening figure. Then "
            "inspect the PDF's producing software, incremental revisions, "
            "font consistency, IBAN check digits, five-digit bank code and "
            "alignment with the matching pay slips.",
        ),
        (
            "Can a landlord in France ask for bank statements?",
            "No. Under article 22-2 of the French law of 6 July 1989 and "
            "decree no. 2015-1437, a landlord may not demand bank statements "
            "or a certificate of good account standing from either a "
            "prospective tenant or their guarantor. In rental files, income "
            "must be verified through pay slips and the official tax notice "
            "instead.",
        ),
        (
            "Can a screenshot of a statement or transfer be verified?",
            "Only at the surface level. A screenshot or smartphone photo "
            "strips out bank PDF metadata, embedded fonts and revision "
            "history, leaving nothing to check beyond the arithmetic of the "
            "visible numbers. Whenever real money or credit is at stake, "
            "require the original PDF statements from online banking or use "
            "a regulated PSD2 account-access check.",
        ),
        (
            "How do I check that the IBAN on a statement matches the named bank?",
            "First validate the modulo-97 check digits across the full "
            "27-character French IBAN, then read the five digits immediately "
            "following the FR country code and two check digits. That "
            "five-digit bank code identifies one specific institution in the "
            "French banking directory, so a mismatch with the bank logo "
            "printed on the statement exposes a forgery.",
        ),
    ],
)
