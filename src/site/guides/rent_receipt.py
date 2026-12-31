"""The rent receipt (quittance de loyer) verification guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-une-quittance-de-loyer",
    audience="individuals",
    document_type="attestation",
    counterpart="how-to-verify-a-rent-receipt",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["verifier-un-siret", "verifier-un-iban"],
    title="Vérifier une quittance de loyer : mentions et faux",
    description=(
        "Mentions obligatoires (loi du 6 juillet 1989), différence avec un "
        "appel de loyer ou un reçu, contrôle du bailleur et indices d'une "
        "fausse quittance PDF."
    ),
    heading="Comment vérifier une quittance de loyer",
    intro=(
        "La quittance de loyer joue un double rôle dans un dossier de "
        "location : elle sert de justificatif de domicile et montre que le "
        "candidat payait régulièrement son logement précédent. Parce qu'un "
        "bailleur particulier peut la rédiger sur un simple traitement de "
        "texte, c'est aussi l'une des pièces les plus faciles à fabriquer — "
        "et pourtant plusieurs contrôles simples permettent d'en repérer les "
        "incohérences."
    ),
    key_points=[
        (
            "L'article 21 de la loi du 6 juillet 1989 impose à la quittance "
            "de loyer de détailler les sommes versées en distinguant le loyer "
            "nu et les charges, et d'être transmise gratuitement sur demande."
        ),
        (
            "Un appel de loyer (avis d'échéance) demande un paiement à venir "
            "et ne prouve pas que le locataire a payé ; un reçu constate "
            "seulement un règlement partiel."
        ),
        (
            "Vérifiez les calculs (loyer + charges = total), l'existence et "
            "le SIRET de l'agence immobilière sur l'Annuaire des Entreprises, "
            "et la concordance d'adresse avec l'avis d'imposition et les "
            "bulletins de salaire."
        ),
        (
            "Des montants recouverts par un rectangle blanc, un éditeur PDF "
            "grand public sur une quittance d'agence ou trois mois créés à "
            "la même minute sont des signaux d'alerte classiques."
        ),
    ],
    sections=[
        Section(
            heading="Ce que la loi du 6 juillet 1989 exige sur une quittance",
            paragraphs=[
                "En France, la quittance de loyer est encadrée par <a href=\""
                "https://www.legifrance.gouv.fr/loda/article_lc/"
                "LEGIARTI000028806696\">l'article 21 de la loi n° 89-462 du "
                "6 juillet 1989</a> et détaillée sur <a href=\"https://www."
                "service-public.fr/particuliers/vosdroits/F31699\">"
                "service-public.fr</a>. Dès que le locataire a payé "
                "l'intégralité de son loyer et de ses charges, le bailleur ou "
                "son mandataire doit lui remettre gratuitement une quittance "
                "s'il en fait la demande.",
                "La loi n'impose pas de modèle. L'article 21 exige que la "
                "quittance porte le détail des sommes versées, en distinguant "
                "le loyer et les charges. Les autres informations ci-dessous "
                "sont d'usage : leur absence justifie une question, mais ne "
                "suffit pas à conclure à un faux.",
            ],
            bullets=[
                "<strong>Exigé par la loi : la séparation entre loyer et "
                "charges</strong> : montant du loyer d'une part, provisions ou "
                "forfait de charges d'autre part.",
                "<strong>D'usage : l'identité du bailleur</strong> (nom et "
                "adresse du propriétaire, ou raison sociale, adresse et SIRET "
                "de l'agence immobilière gestionnaire).",
                "<strong>D'usage : l'identité du locataire</strong> et "
                "l'adresse complète du logement loué.",
                "<strong>D'usage : la période concernée</strong> (par exemple "
                "du 1er au 31 octobre), la date d'émission et le total réglé.",
            ],
        ),
        Section(
            heading="Quittance, appel de loyer ou reçu partiel : ne pas confondre",
            paragraphs=[
                "Dans les dossiers de location, beaucoup de candidats "
                "fournissent un avis d'échéance en pensant envoyer une "
                "quittance — ou un candidat en impayé transmet volontairement "
                "l'appel de loyer parce qu'il n'a pas obtenu la quittance "
                "correspondante. Les trois documents n'ont pas du tout la "
                "même portée juridique.",
            ],
            table=(
                ("Document", "Quand il est émis", "Ce qu'il prouve", "Valeur dans un dossier de location"),
                [
                    (
                        "Quittance de loyer",
                        "Après paiement intégral du loyer et des charges de la période",
                        "Le locataire s'est acquitté de la totalité des sommes dues pour le mois indiqué",
                        "Acceptée comme justificatif de domicile et preuve de paiement régulier",
                    ),
                    (
                        "Appel de loyer (avis d'échéance)",
                        "Avant la date de paiement, pour inviter le locataire à régler",
                        "Uniquement qu'un bail existe et qu'une somme est réclamée ; aucune preuve de paiement",
                        "Insuffisant pour attester l'absence d'impayés ; vérifier la quittance du mois précédent",
                    ),
                    (
                        "Reçu de paiement partiel",
                        "En cas de règlement incomplet du loyer ou des charges",
                        "Le montant partiel effectivement encaissé à une date donnée",
                        "Signale un reste à payer ou un retard : à éclaircir avant toute décision",
                    ),
                ],
            ),
        ),
        Section(
            heading="Vérifier l'émetteur : agence immobilière ou particulier",
            paragraphs=[
                "Si la quittance provient d'une agence immobilière ou d'un "
                "bailleur social, contrôlez son numéro SIRET avec notre outil "
                "pour <a href=\"/outils/verifier-un-siret\">vérifier un SIRET"
                "</a> puis vérifiez son activité et son adresse sur <a href=\""
                "https://annuaire-entreprises.data.gouv.fr\">l'Annuaire des "
                "Entreprises</a>. Une agence réelle dispose d'une activité "
                "d'administration d'immeubles ou d'agence immobilière (codes "
                "NAF 68.31Z ou 68.32A) et mentionne sa carte professionnelle "
                "sur ses documents.",
                "Si le bailleur est un particulier, aucun SIRET n'est attendu. "
                "La vérification passe alors par la cohérence interne du "
                "dossier : même adresse de logement que sur l'avis "
                "d'imposition et les bulletins de salaire, cohérence du loyer "
                "avec le marché local et la typologie du bien, et éventuelle "
                "prise de contact avec le bailleur si le candidat a donné son "
                "accord.",
            ],
        ),
        Section(
            heading="Les indices d'une fausse quittance dans le PDF",
            paragraphs=[
                "Qu'elle vienne d'un modèle retouché ou d'une vraie quittance "
                "d'agence modifiée au nom du candidat, une falsification "
                "laisse souvent des anomalies visibles ou structurelles :",
            ],
            bullets=[
                "<strong>Erreur d'arithmétique</strong> : le loyer nu plus "
                "les charges ne donne pas le total affiché, ou le solde "
                "antérieur reporté sur une quittance d'agence ne colle pas "
                "d'un mois à l'autre.",
                "<strong>Éditeur PDF sur une quittance d'agence</strong> : "
                "une agence génère ses quittances depuis un logiciel de "
                "gestion locative (ICS, Crypto, Powimo, Thetranet...), pas "
                "depuis iLovePDF, Canva ou Smallpdf — voir notre guide pour "
                "<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">savoir si "
                "un PDF a été modifié</a>.",
                "<strong>Montants ou noms recouverts</strong> : un rectangle "
                "blanc masquant l'ancien nom du locataire, la date ou le "
                "montant, avec un changement de police sur le texte rajouté.",
                "<strong>Trois quittances créées en même temps</strong> : des "
                "quittances mensuelles censées être émises en janvier, "
                "février et mars mais portant toutes la même date de création "
                "PDF à quelques secondes d'écart méritent une question "
                "(elles peuvent venir d'un export groupé d'agence, ou d'une "
                "fabrication en série).",
                "<strong>Adresse incohérente</strong> : l'adresse indiquée "
                "sur la quittance ne correspond pas à celle de l'avis "
                "d'imposition ou des autres justificatifs du dossier.",
            ],
        ),
        Section(
            heading="Recouper la quittance avec le reste du dossier",
            paragraphs=[
                "Une quittance de loyer ne s'analyse jamais isolément. "
                "Croisez le nom du locataire, l'adresse et les périodes avec "
                "les autres pièces autorisées du dossier — voir <a href=\""
                "/guides/reperer-un-faux-dossier-de-location\">notre guide "
                "sur le dossier de location</a> et <a href=\"/guides/verifier-"
                "un-justificatif-de-domicile\">la vérification d'un "
                "justificatif de domicile</a>. Déposer les PDF sur trustyfile "
                "contrôle automatiquement les métadonnées, les révisions, le "
                "texte recouvert, la clé SIRET de l'agence et la cohérence "
                "des coordonnées bancaires lorsqu'un IBAN figure sur le "
                "document.",
            ],
        ),
    ],
    faq=[
        (
            "Quelles mentions sont obligatoires sur une quittance de loyer en France ?",
            "Selon l'article 21 de la loi du 6 juillet 1989, une quittance "
            "de loyer doit détailler les sommes versées par le locataire en "
            "distinguant le loyer et les charges. En pratique, elle indique "
            "aussi le bailleur, le locataire, l'adresse du logement, la "
            "période réglée et sa date d'émission, sans que cet article "
            "l'exige.",
        ),
        (
            "Quelle différence entre une quittance de loyer et un appel de loyer ?",
            "Un appel de loyer (ou avis d'échéance) est envoyé avant le "
            "paiement pour réclamer la somme due : il ne prouve pas que le "
            "locataire a payé. Une quittance de loyer n'est délivrée "
            "qu'après encaissement intégral du loyer et des charges pour la "
            "période concernée.",
        ),
        (
            "Comment vérifier si une quittance de loyer est authentique ?",
            "Vérifiez l'addition loyer plus charges, contrôlez le SIRET et "
            "l'activité de l'agence immobilière sur l'Annuaire des "
            "Entreprises, et comparez l'adresse à l'avis d'imposition et aux "
            "bulletins de salaire. Examinez enfin le PDF pour repérer un "
            "logiciel d'édition grand public, des révisions ou du texte "
            "recouvert.",
        ),
        (
            "Une quittance de loyer faite sur Word par un propriétaire est-elle suspecte ?",
            "Non, pas en soi. Un bailleur particulier utilise souvent Word, "
            "LibreOffice ou un modèle en ligne pour rédiger ses quittances. "
            "En revanche, un éditeur PDF grand public sur une quittance "
            "portant l'en-tête d'une grande agence immobilière, ou des "
            "traces de texte masqué, constituent un vrai signal d'alerte.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-rent-receipt",
    audience="individuals",
    document_type="attestation",
    counterpart="verifier-une-quittance-de-loyer",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["siret-checker", "iban-checker"],
    title="How to Verify a French Rent Receipt (Quittance de Loyer)",
    description=(
        "Mandatory fields under France's 1989 tenancy law, quittance vs "
        "rent demand vs partial receipt, checking the letting agency SIRET "
        "and spotting edited PDFs."
    ),
    heading="How to verify a French rent receipt",
    intro=(
        "In a French rental application, a rent receipt (<em>quittance de "
        "loyer</em>) serves two purposes: it acts as proof of address and "
        "shows that the applicant paid their previous rent on time. Because "
        "private landlords can type one in a word processor, it is also one "
        "of the easiest documents to fabricate — yet a few structured checks "
        "catch most inconsistencies."
    ),
    key_points=[
        (
            "Article 21 of France's Act of 6 July 1989 requires a rent "
            "receipt to break down base rent and service charges separately, "
            "and to be issued free of charge on request."
        ),
        (
            "A rent demand (appel de loyer) asks for upcoming payment and "
            "proves nothing about actual payment; a partial receipt (reçu) "
            "records only an incomplete payment."
        ),
        (
            "Check the arithmetic (base rent plus charges equals total), "
            "verify any letting agency's SIRET on Annuaire des Entreprises, "
            "and cross-check the address against the tax notice and pay slips."
        ),
        (
            "Covered-up figures under white boxes, a consumer PDF editor on a "
            "letting agency receipt or mismatched fonts are classic signs of "
            "tampering."
        ),
    ],
    sections=[
        Section(
            heading="What French tenancy law requires on a receipt",
            paragraphs=[
                "In France, rent receipts are governed by <a href=\"https://"
                "www.legifrance.gouv.fr/loda/article_lc/LEGIARTI000028806696\">"
                "Article 21 of Act no. 89-462 of 6 July 1989</a> and "
                "summarised on <a href=\"https://www.service-public.fr/"
                "particuliers/vosdroits/F31699\">service-public.fr</a>. Once "
                "a tenant has paid rent and charges in full, the landlord or "
                "managing agent must provide a receipt free of charge whenever "
                "requested.",
                "The law sets no fixed layout. Article 21 requires the "
                "receipt to detail the sums paid, showing rent and charges "
                "separately. The other items below are customary: a missing "
                "one is worth a question, but is not enough to call the "
                "receipt fake.",
            ],
            bullets=[
                "<strong>Required by law: separate rent and charges</strong>: "
                "base rent (<em>loyer nu</em>) listed apart from service "
                "charges (<em>charges</em>).",
                "<strong>Customary: landlord details</strong>: private "
                "landlord's name and address, or the managing agency's legal "
                "name, address and SIRET.",
                "<strong>Customary: tenant details</strong>: tenant's full "
                "name and the exact address of the rented property.",
                "<strong>Customary: period, issue date and total</strong>: the "
                "rental month or dates settled, the date the receipt was "
                "issued and the total paid.",
            ],
        ),
        Section(
            heading="Quittance vs rent demand vs partial receipt",
            paragraphs=[
                "Applicants frequently attach a rent demand (<em>appel de "
                "loyer</em> or <em>avis d'échéance</em>) instead of a "
                "receipt — sometimes by mistake, and sometimes because rent "
                "went unpaid so no receipt was issued. The three documents "
                "carry very different legal weight.",
            ],
            table=(
                ("Document", "When it is issued", "What it proves", "Value in a rental file"),
                [
                    (
                        "Quittance de loyer (rent receipt)",
                        "After full payment of rent and service charges for the period",
                        "The tenant settled all amounts due for that rental period",
                        "Accepted as proof of address and evidence of on-time rent payment",
                    ),
                    (
                        "Appel de loyer (rent demand)",
                        "Before the due date, requesting payment from the tenant",
                        "Only that a lease exists and payment was billed; proves no payment",
                        "Not proof that rent was paid; ask for the actual receipt",
                    ),
                    (
                        "Reçu (partial receipt)",
                        "When the tenant pays only part of the rent or charges",
                        "The exact partial sum received on a given date",
                        "Signals a balance still owed or arrears to clarify before deciding",
                    ),
                ],
            ),
        ),
        Section(
            heading="Checking the issuer: agency or private landlord",
            paragraphs=[
                "When the receipt comes from a letting agency or social "
                "housing provider, validate its SIRET with our <a href=\""
                "/en/tools/siret-checker\">SIRET checker</a> and look up its "
                "active status and address on <a href=\"https://annuaire-"
                "entreprises.data.gouv.fr\">Annuaire des Entreprises</a>. A "
                "genuine agency is registered under property management or "
                "real-estate agency activity codes (NAF 68.31Z or 68.32A) and "
                "prints its professional licence details.",
                "Private landlords do not have a SIRET. Verification then "
                "relies on cross-checking the file: matching the property "
                "address against the tax notice and pay slips, checking that "
                "the rent fits local levels for that type of flat, and — if "
                "the applicant agrees — confirming with the landlord.",
            ],
        ),
        Section(
            heading="Common red flags in rent receipt PDFs",
            paragraphs=[
                "Whether built from an online template or adapted from a "
                "genuine agency PDF edited to show a different tenant, forged "
                "receipts often expose themselves through predictable flaws:",
            ],
            bullets=[
                "<strong>Broken arithmetic</strong>: base rent plus charges "
                "does not equal the total printed, or running balances on an "
                "agency statement do not reconcile from one month to the "
                "next.",
                "<strong>Consumer PDF editor on an agency receipt</strong>: "
                "property agencies export receipts from property-management "
                "software, not iLovePDF, Canva or Smallpdf — see our <a href="
                "\"/en/guides/how-to-tell-if-a-pdf-was-modified\">modified "
                "PDF guide</a>.",
                "<strong>Covered-up amounts or names</strong>: a white box "
                "hiding the original tenant name, date or total, paired with "
                "a substituted font on the new text.",
                "<strong>Three monthly receipts created at the same "
                "second</strong>: receipts for three consecutive months "
                "sharing identical PDF creation timestamps can come from a "
                "bulk agency export, or from a batch forgery — worth "
                "checking.",
                "<strong>Address mismatch</strong>: the rented address on "
                "the receipt contradicts the address on the tax notice or "
                "pay slips.",
            ],
        ),
        Section(
            heading="Cross-checking against the rest of the application",
            paragraphs=[
                "Never evaluate a rent receipt in isolation. Cross-check "
                "names, addresses and dates across the full application — "
                "see our <a href=\"/en/guides/how-to-spot-a-fake-rental-"
                "application\">rental application guide</a> and <a href=\""
                "/en/guides/how-to-verify-a-proof-of-address\">proof of "
                "address guide</a>. Uploading the PDFs to trustyfile checks "
                "metadata, revisions, covered text, agency SIRET check digits "
                "and any IBAN printed on the receipt automatically.",
            ],
        ),
    ],
    faq=[
        (
            "What must a French rent receipt (quittance de loyer) include?",
            "Under Article 21 of Act no. 89-462 of 6 July 1989, a rent "
            "receipt must break down the tenant's payment into base rent and "
            "service charges separately. In practice it also names the "
            "landlord and tenant, the rented property's address, the period "
            "settled and the issue date, though that article does not "
            "require them.",
        ),
        (
            "What is the difference between a quittance de loyer and an appel de loyer?",
            "An appel de loyer (or avis d'échéance) is a payment demand sent "
            "before rent is paid, so it proves nothing about whether the "
            "tenant actually paid. A quittance de loyer can only be issued "
            "once the landlord has received the full rent and charges for "
            "that period.",
        ),
        (
            "How can I verify whether a rent receipt is genuine?",
            "Check that base rent plus charges equals the total, verify any "
            "letting agency's SIRET and registered activity on Annuaire des "
            "Entreprises, and confirm the address matches the tax notice and "
            "pay slips. Then inspect the PDF for consumer editing software, "
            "appended revisions or text hidden under white rectangles.",
        ),
        (
            "Is a rent receipt typed in Word by a private landlord suspicious?",
            "Not on its own. Private landlords commonly issue receipts using "
            "Word, LibreOffice or an online template. By contrast, a consumer "
            "PDF editor listed as Producer on a receipt carrying a large "
            "property agency's letterhead — or hidden text under a white box "
            "— is a serious warning sign.",
        ),
    ],
)
