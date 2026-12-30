"""The pay slip guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-bulletin-de-salaire",
    audience="individuals",
    modified="2026-12-30",
    document_type="payslip",
    tools=["verifier-un-numero-de-securite-sociale"],
    related=[
        "reperer-un-faux-dossier-de-location",
        "verifier-un-avis-d-imposition",
        "verifier-un-releve-bancaire",
        "verifier-un-justificatif-de-domicile",
    ],
    counterpart="how-to-verify-a-pay-slip",
    title="Vérifier un bulletin de salaire",
    description=(
        "Faux bulletins de salaire dans les dossiers de location ou de "
        "crédit : logiciel de paie, calculs, code 2D-Doc — les contrôles "
        "qui révèlent une fiche retouchée."
    ),
    heading="Comment vérifier un bulletin de salaire",
    intro=(
        "Le bulletin de salaire falsifié est devenu un classique des "
        "dossiers de location et des demandes de crédit : un salaire "
        "gonflé sur sa propre fiche, ou un nom remplacé sur celle d'un "
        "tiers. Comme toute retouche, elle laisse des traces — et la "
        "fiche de paie française a une particularité qui la rend plus "
        "vérifiable que la plupart des documents."
    ),
    key_points=[
        (
            "Sur un bulletin de salaire, cherchez d'abord le code 2D-Doc : si le "
            "montant encodé diffère du montant affiché, la fiche a été retouchée."
        ),
        (
            "Les logiciels de paie (Silae, PayFit, ADP, Sage, Cegid) laissent une "
            "empreinte stable ; un bulletin produit par un traitement de texte ou "
            "un convertisseur en ligne contredit ce qu'il prétend être."
        ),
        (
            "Refaites les calculs : brut moins cotisations, net imposable, cumuls "
            "annuels. Un salaire gonflé sans recalcul casse l'addition."
        ),
        (
            "Vérifiez le SIRET de l'employeur à l'annuaire des entreprises, et "
            "demandez le PDF d'origine plutôt qu'un scan."
        ),
    ],
    sections=[
        Section(
            heading="Chercher d'abord le code 2D-Doc",
            paragraphs=[
                "Beaucoup de logiciels de paie français impriment un code "
                "conforme au standard <a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">"
                "2D-Doc de l'ANTS</a> sur le bulletin : un petit carré de "
                "type DataMatrix, généralement en haut ou en bas de page. Il "
                "contient les données clés — nom, période, montant net — "
                "signées cryptographiquement par l'émetteur.",
                "Sa présence change tout : si le salaire affiché sur la "
                "page ne correspond pas à celui encodé dans le code, "
                "quelqu'un a retouché le visuel sans pouvoir toucher au "
                "code. C'est l'un des rares contrôles proches de la "
                "preuve. Le fonctionnement détaillé est décrit dans "
                "<a href=\"/guides/2d-doc-verifier-un-document-officiel\">"
                "notre guide sur le 2D-Doc</a>.",
                "Son absence, en revanche, ne prouve rien : tous les "
                "employeurs n'utilisent pas un logiciel qui en génère.",
            ],
        ),
        Section(
            heading="Identifier le logiciel qui a produit la fiche",
            paragraphs=[
                "Les bulletins de salaire sortent de chaînes de paie "
                "industrielles — Silae, PayFit, ADP, Sage, Cegid — dont "
                "l'empreinte technique est très stable : même producteur "
                "PDF, mêmes polices embarquées, même structure d'un mois "
                "sur l'autre.",
                "Un bulletin dont les métadonnées annoncent un traitement "
                "de texte, un convertisseur en ligne ou un outil de "
                "capture d'écran contredit ce qu'il prétend être "
                "(<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">voir "
                "les traces d'un PDF modifié</a>). Un employeur ne rédige "
                "pas les fiches de paie dans Word.",
            ],
        ),
        Section(
            heading="Refaire les calculs",
            paragraphs=[
                "Une fiche de paie est une addition publique. Le faussaire "
                "qui gonfle le net à payer oublie presque toujours de "
                "corriger tout ce qui en dépend :",
            ],
            table=(
                (
                    "Contrôle sur la fiche de paie",
                    "Ce qu'une retouche rapide oublie",
                    "Niveau d'indice",
                ),
                [
                    (
                        "Code 2D-Doc signé",
                        "Le net encodé dans le DataMatrix reste celui d'origine alors que le net imprimé a été gonflé",
                        "Très fort : écart direct avec la donnée signée",
                    ),
                    (
                        "Empreinte du logiciel de paie",
                        "L'export depuis Word, Canva ou un éditeur PDF remplace le producteur Silae, PayFit, ADP, Sage ou Cegid",
                        "Fort : incompatible avec une chaîne de paie",
                    ),
                    (
                        "Brut, cotisations et montant net social",
                        "Le net à payer est augmenté sans recalculer les lignes de cotisations ni le net imposable",
                        "Fort : l'addition interne ne tombe plus juste",
                    ),
                    (
                        "Cumuls annuels sur plusieurs mois",
                        "Le cumul imposable n'augmente pas du montant du mois ou contredit le revenu déclaré",
                        "Fort lorsqu'on compare trois bulletins consécutifs",
                    ),
                    (
                        "SIRET, code APE et convention collective",
                        "Numéro SIRET invalide, établissement fermé ou convention sans rapport avec l'activité",
                        "Moyen à fort selon l'incohérence relevée",
                    ),
                ],
            ),
            bullets=[
                "<strong>Brut moins cotisations = net</strong> : chaque "
                "ligne de cotisation applique un taux à une base ; un net "
                "modifié sans recalcul des lignes casse l'addition.",
                "<strong>Le montant net social</strong> et le net "
                "imposable doivent rester cohérents avec le net à payer.",
                "<strong>Les cumuls annuels</strong> : un cumul inférieur "
                "au montant du mois, qui ne progresse pas d'un bulletin à "
                "l'autre, ou qui contredit l'<a href=\"/guides/verifier-un-"
                "avis-d-imposition\">avis d'imposition</a> trahit une "
                "retouche isolée.",
                "<strong>Le salaire et le poste</strong> : un montant "
                "hors de proportion avec l'intitulé et la classification "
                "mérite une question.",
            ],
        ),
        Section(
            heading="Examiner la zone du nom et du montant",
            paragraphs=[
                "Comme pour le justificatif de domicile, la fraude "
                "courante ne fabrique pas une fiche entière : elle "
                "remplace un nom ou un montant sur une fiche authentique. "
                "Les indices se concentrent donc sur ces zones : "
                "changement de police au milieu d'une ligne, rectangle "
                "blanc recouvrant l'ancienne valeur, ou bloc d'image collé "
                "par-dessus la couche texte.",
            ],
        ),
        Section(
            heading="Vérifier l'employeur",
            paragraphs=[
                "Le bulletin <a href=\"https://www.service-public.fr/particuliers/vosdroits/F559\">"
                "mentionne obligatoirement</a> l'identification de "
                "l'employeur (SIRET et code APE) et la convention "
                "collective applicable. Tout cela se contrôle de "
                "l'extérieur :",
            ],
            bullets=[
                "Le <strong>SIRET</strong> a-t-il une clé valide "
                "(<a href=\"/outils/verifier-un-siret\">vérifier un "
                "SIRET</a>), existe-t-il sur l'"
                "<a href=\"https://annuaire-entreprises.data.gouv.fr\">"
                "Annuaire des entreprises</a>, et correspond-il au nom "
                "affiché ?",
                "Le <strong>code APE</strong> est-il plausible pour le "
                "poste occupé ?",
                "La <strong>convention collective</strong> mentionnée "
                "est-elle celle du secteur ?",
                "L'entreprise est-elle toujours en activité à la période "
                "du bulletin ?",
            ],
        ),
        Section(
            heading="Le scan, encore une fois : non vérifiable",
            paragraphs=[
                "Un bulletin scanné ou photographié ne conserve ni couche "
                "texte, ni polices, ni métadonnées de paie. La plupart des "
                "contrôles ci-dessus deviennent inapplicables, et "
                "l'absence d'anomalie ne signifie alors rien. Quand vous "
                "êtes en position d'exiger, demandez le PDF d'origine — "
                "celui que le salarié télécharge depuis son espace RH — "
                "plutôt qu'une copie aplatie.",
            ],
        ),
    ],
    faq=[
        (
            "Comment savoir si une fiche de paie est fausse ?",
            "Commencez par lire le code 2D-Doc s'il figure sur le bulletin, "
            "puis vérifiez que les métadonnées du PDF désignent bien une "
            "chaîne de paie et non un éditeur bureautique. Recalculez "
            "ensuite le passage du brut au net, le montant net social et la "
            "progression des cumuls annuels, avant de contrôler le SIRET de "
            "l'employeur.",
        ),
        (
            "Tous les bulletins de salaire ont-ils un code 2D-Doc ?",
            "Non. L'apposition d'un code 2D-Doc dépend du logiciel de paie "
            "choisi par l'entreprise : son absence sur un bulletin n'est "
            "donc jamais un indice de fraude en soi. En revanche, lorsqu'il "
            "est présent, sa signature cryptographique permet de comparer "
            "instantanément le salaire net et le nom encodés avec ceux "
            "imprimés sur la page.",
        ),
        (
            "Peut-on vérifier un bulletin de salaire scanné ?",
            "Seuls les calculs visibles et l'existence du SIRET employeur "
            "restent contrôlables sur un scan ou une photo. La couche texte, "
            "les polices embarquées et l'empreinte du logiciel de paie "
            "disparaissent à la numérisation, si bien que l'absence d'alerte "
            "technique ne prouve rien : demandez toujours le PDF téléchargé "
            "depuis le coffre-fort ou l'espace RH.",
        ),
        (
            "Comment recouper un bulletin de salaire avec l'avis d'imposition ?",
            "Comparez le cumul annuel du net imposable inscrit sur le "
            "bulletin de décembre de l'année N-1 avec les salaires déclarés "
            "sur l'avis d'imposition émis l'année N. Pour un salarié sans "
            "autres revenus, le revenu fiscal de référence correspond "
            "approximativement à ce cumul annuel diminué de l'abattement "
            "forfaitaire de dix pour cent pour frais professionnels.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-pay-slip",
    audience="individuals",
    modified="2026-12-30",
    document_type="payslip",
    tools=["french-social-security-number-checker"],
    related=[
        "how-to-spot-a-fake-rental-application",
        "how-to-verify-a-french-tax-notice",
        "how-to-verify-a-bank-statement",
        "how-to-verify-a-proof-of-address",
    ],
    counterpart="verifier-un-bulletin-de-salaire",
    title="How to verify a pay slip",
    description=(
        "Fake pay slips in rental files and loan applications: payroll "
        "software fingerprints, arithmetic checks and the 2D-Doc barcode that "
        "expose an edited document."
    ),
    heading="How to verify a pay slip",
    intro=(
        "The forged pay slip has become a staple of rental files and "
        "loan applications: an inflated salary on one's own slip, or a "
        "swapped name on somebody else's. Like every edit it leaves "
        "traces — and the French pay slip has one feature that makes it "
        "more verifiable than most documents."
    ),
    key_points=[
        (
            "On a French pay slip, look for the 2D-Doc code first: if the amount it "
            "encodes differs from the printed amount, the slip has been edited."
        ),
        (
            "Payroll software (Silae, PayFit, ADP, Sage, Cegid) leaves a stable "
            "fingerprint; a pay slip produced by a word processor or an online "
            "converter contradicts what it claims to be."
        ),
        (
            "Redo the arithmetic: gross minus contributions, taxable net, year-to-"
            "date totals. An inflated salary that was not recalculated breaks the "
            "sums."
        ),
        (
            "Check the employer's SIRET in the public company directory, and ask "
            "for the original PDF rather than a scan."
        ),
    ],
    sections=[
        Section(
            heading="Look for the 2D-Doc code first",
            paragraphs=[
                "Many French payroll systems print a barcode following the "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">ANTS "
                "2D-Doc standard</a> on the slip: a small DataMatrix square, "
                "usually near the top or bottom of the page. It holds the "
                "key data — name, period, net amount — cryptographically "
                "signed by the issuer.",
                "Its presence changes everything: if the salary printed "
                "on the page does not match the one encoded in the "
                "square, somebody edited the visual without being able "
                "to touch the code. It is one of the few checks close to "
                "proof. The details are in "
                "<a href=\"/en/guides/2d-doc-verifying-official-documents\">"
                "our 2D-Doc guide</a>.",
                "Its absence, on the other hand, proves nothing: not "
                "every employer uses software that generates one.",
            ],
        ),
        Section(
            heading="Identify the software that produced the slip",
            paragraphs=[
                "Pay slips come out of industrial payroll pipelines — "
                "Silae, PayFit, ADP, Sage, Cegid — whose technical "
                "fingerprint is very stable: same PDF producer, same "
                "embedded fonts, same structure month after month.",
                "A slip whose metadata announces a word processor, an "
                "online converter or a screenshot tool contradicts what "
                "it claims to be (<a href=\"/en/guides/how-to-tell-if-a-"
                "pdf-was-modified\">see how modified PDFs betray "
                "themselves</a>). Employers do not type pay slips in Word.",
            ],
        ),
        Section(
            heading="Redo the arithmetic",
            paragraphs=[
                "A pay slip is a public addition. A forger who inflates "
                "the net pay almost always forgets to fix everything "
                "that depends on it:",
            ],
            table=(
                (
                    "Check on the pay slip",
                    "What a quick edit misses",
                    "Signal strength",
                ),
                [
                    (
                        "Signed 2D-Doc barcode",
                        "The net pay encoded inside the DataMatrix keeps its original value while the printed net was inflated",
                        "Very strong: direct mismatch with signed data",
                    ),
                    (
                        "Payroll software fingerprint",
                        "Exporting from Word, Canva or a PDF editor replaces the Silae, PayFit, ADP, Sage or Cegid producer",
                        "Strong: incompatible with a real payroll pipeline",
                    ),
                    (
                        "Gross, contributions and social net",
                        "Net pay is raised without recomputing individual contribution lines or taxable net",
                        "Strong: internal arithmetic no longer adds up",
                    ),
                    (
                        "Year-to-date cumulative totals",
                        "Cumulative taxable pay fails to grow by the monthly amount or contradicts declared annual income",
                        "Strong when comparing three consecutive slips",
                    ),
                    (
                        "SIRET, APE code and collective agreement",
                        "Invalid SIRET checksum, closed establishment or collective agreement unrelated to the business",
                        "Medium to strong depending on the mismatch",
                    ),
                ],
            ),
            bullets=[
                "<strong>Gross minus contributions = net</strong>: each "
                "contribution line applies a rate to a base; a net "
                "edited without recomputing the lines breaks the sum.",
                "<strong>The taxable and social net amounts</strong> "
                "must stay consistent with the net pay.",
                "<strong>Year-to-date totals</strong>: a cumulative "
                "figure lower than the month's amount, one that does not "
                "grow from one slip to the next, or one that contradicts "
                "the <a href=\"/en/guides/how-to-verify-a-french-tax-"
                "notice\">French tax notice</a> betrays an isolated edit.",
                "<strong>Salary versus job title</strong>: an amount out "
                "of proportion with the position and grade deserves a "
                "question.",
            ],
        ),
        Section(
            heading="Examine the name and amount areas",
            paragraphs=[
                "As with proof of address, the common fraud does not "
                "build a slip from scratch: it swaps a name or an amount "
                "on a genuine one. The evidence therefore concentrates "
                "on those areas: a font change mid-line, a white "
                "rectangle covering the old value, or a pasted image block "
                "laid over the text layer.",
            ],
        ),
        Section(
            heading="Verify the employer",
            paragraphs=[
                "A French pay slip <a href=\"https://www.service-public.fr/particuliers/vosdroits/F559?lang=en\">"
                "must state</a> the employer's company registration number "
                "(SIRET), activity code (APE) and applicable collective "
                "agreement. All of it can be checked from outside:",
            ],
            bullets=[
                "Does the <strong>SIRET</strong> pass its checksum "
                "(<a href=\"/en/tools/siret-checker\">check a SIRET</a>), "
                "exist in the <a href=\"https://annuaire-entreprises.data.gouv.fr\">"
                "French public company directory</a>, and match the "
                "displayed name?",
                "Is the <strong>activity code</strong> plausible for the "
                "job held?",
                "Is the <strong>collective agreement</strong> the one "
                "for that sector?",
                "Was the company still active during the slip's period?",
            ],
        ),
        Section(
            heading="Scans, once again: unverifiable",
            paragraphs=[
                "A scanned or photographed slip keeps no text layer, no "
                "fonts, no payroll metadata. Most of the checks above "
                "become inapplicable, and the absence of anomalies then "
                "means nothing. When you are in a position to insist, "
                "ask for the original PDF — the one the employee "
                "downloads from the HR portal — rather than a flattened "
                "copy.",
            ],
        ),
    ],
    faq=[
        (
            "How can I tell if a pay slip is fake?",
            "Start by decoding the 2D-Doc barcode if the slip carries one, "
            "then check that the PDF metadata points to a payroll system "
            "rather than an office editor or online converter. Recompute "
            "gross minus contributions, social net and year-to-date "
            "cumulative totals across consecutive months, and confirm that "
            "the employer's SIRET is active in the business register.",
        ),
        (
            "Do all French pay slips carry a 2D-Doc code?",
            "No. Printing a 2D-Doc barcode depends on the payroll software "
            "the employer uses, so a pay slip without one is completely "
            "normal and never suspicious on its own. When a 2D-Doc square "
            "is present, however, its cryptographic signature lets you "
            "compare the encoded employee name and net pay directly against "
            "the printed figures.",
        ),
        (
            "Can a scanned pay slip be verified?",
            "Only the visible arithmetic and the employer's SIRET "
            "registration can still be checked on a scan or smartphone "
            "photo. Scanning flattens the page into a single image and "
            "erases the text layer, embedded fonts and payroll producer "
            "metadata, so ask for the original PDF downloaded from the "
            "employee's HR portal or digital vault.",
        ),
        (
            "How do I cross-check a pay slip against a French tax notice?",
            "Match the year-to-date taxable net total on the December pay "
            "slip of year N-1 against the wage income reported on the tax "
            "notice issued in year N. For an employee with no outside "
            "income, the reference taxable income should sit close to that "
            "annual taxable net minus the standard ten percent deduction "
            "for professional expenses.",
        ),
    ],
)
