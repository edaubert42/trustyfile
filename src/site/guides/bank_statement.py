"""The bank statement guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-releve-bancaire",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-14",
    tools=["verifier-un-iban"],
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
                "et l'attestation de bonne tenue de compte figurent parmi "
                "les pièces qu'un bailleur ne peut pas exiger d'un candidat "
                "ni de sa caution (loi du 6 juillet 1989, article 22-2, et "
                "<a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">décret n° 2015-1437</a>). Pour vérifier les revenus d'un "
                "locataire, ce sont les <a href=\"/guides/verifier-un-bulletin-"
                "de-salaire\">bulletins de salaire</a> et l'<a href=\"/guides/"
                "verifier-un-avis-d-imposition\">avis d'imposition</a> qui "
                "comptent.",
            ],
        ),
        Section(
            heading="Refaire les comptes",
            paragraphs=[
                "Un relevé est une suite d'additions. Le faussaire qui "
                "modifie un montant oublie souvent de corriger tout ce qui "
                "en dépend :",
            ],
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
                "<strong>L'IBAN</strong> : sa clé doit être valide, et le "
                "code banque doit désigner la banque dont le logo figure "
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
            "Refaites le calcul des soldes, vérifiez le logiciel qui a produit le "
            "PDF, la clé de l'IBAN et la cohérence du code banque, puis cherchez "
            "les retouches sur le nom, le salaire et les soldes.",
        ),
        (
            "Un propriétaire peut-il demander des relevés bancaires ?",
            "Non. En France, le relevé de compte et l'attestation de bonne tenue "
            "de compte font partie des pièces qu'un bailleur ne peut pas exiger "
            "d'un candidat locataire ni de sa caution.",
        ),
        (
            "Peut-on vérifier une capture d'écran de relevé ou de virement ?",
            "Presque pas : une image ne garde ni métadonnées ni polices. Seule la "
            "cohérence des chiffres se contrôle. Demandez le PDF de l'espace "
            "client.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-bank-statement",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-14",
    tools=["iban-checker"],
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
                "certificates of good account standing are among the "
                "documents a landlord may not require from an applicant "
                "or their guarantor (law of 6 July 1989, article 22-2, "
                "and <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">decree no. 2015-1437</a>). To check a tenant's income, "
                "use the <a href=\"/en/guides/how-to-verify-a-pay-slip\">"
                "pay slips</a> and the <a href=\"/en/guides/how-to-verify-"
                "a-french-tax-notice\">tax notice</a>.",
            ],
        ),
        Section(
            heading="Redo the arithmetic",
            paragraphs=[
                "A statement is a chain of additions. Whoever changes one "
                "amount usually forgets to fix everything that depends on "
                "it:",
            ],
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
                "<strong>The IBAN</strong>: its check digits must be "
                "valid, and the bank code must match the bank whose logo "
                "is on the statement (<a href=\"/en/tools/iban-checker\">"
                "check an IBAN</a>).",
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
            "Redo the balance arithmetic, check which software produced the "
            "PDF, validate the IBAN and its bank code, then look for edits "
            "around the name, the salary line and the balances.",
        ),
        (
            "Can a landlord in France ask for bank statements?",
            "No. Bank statements and certificates of good account standing are "
            "among the documents a landlord may not require from a "
            "prospective tenant or their guarantor.",
        ),
        (
            "Can a screenshot of a statement or transfer be verified?",
            "Barely: an image keeps no metadata and no fonts. Only the "
            "consistency of the figures can be checked. Ask for the PDF from "
            "online banking.",
        ),
    ],
)
