"""The pay slip guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-bulletin-de-salaire",
    audience="individuals",
    modified="2026-12-14",
    tools=["verifier-un-numero-de-securite-sociale"],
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
                "2D-Doc sur le bulletin : un petit carré de type "
                "DataMatrix, généralement en haut ou en bas de page. Il "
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
                "capture d'écran contredit ce qu'il prétend être. Un "
                "employeur ne rédige pas les fiches de paie dans Word.",
            ],
        ),
        Section(
            heading="Refaire les calculs",
            paragraphs=[
                "Une fiche de paie est une addition publique. Le faussaire "
                "qui gonfle le net à payer oublie presque toujours de "
                "corriger tout ce qui en dépend :",
            ],
            bullets=[
                "<strong>Brut moins cotisations = net</strong> : chaque "
                "ligne de cotisation applique un taux à une base ; un net "
                "modifié sans recalcul des lignes casse l'addition.",
                "<strong>Le montant net social</strong> et le net "
                "imposable doivent rester cohérents avec le net à payer.",
                "<strong>Les cumuls annuels</strong> : un cumul inférieur "
                "au montant du mois, ou qui ne progresse pas d'un bulletin "
                "à l'autre, trahit une retouche isolée.",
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
                "blanc recouvrant l'ancienne valeur, bloc d'image collé "
                "dont la résolution ne correspond pas au reste de la page.",
            ],
        ),
        Section(
            heading="Vérifier l'employeur",
            paragraphs=[
                "Le bulletin <a href=\"https://www.service-public.fr/particuliers/vosdroits/F559\">mentionne obligatoirement</a> le SIRET de "
                "l'employeur, le code APE et la convention collective. "
                "Tout cela se contrôle de l'extérieur :",
            ],
            bullets=[
                "Le <strong>SIRET</strong> existe-t-il à l'annuaire des "
                "entreprises (INSEE), et correspond-il au nom affiché ?",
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
            "Contrôlez le code 2D-Doc s'il existe, le logiciel qui a produit le "
            "PDF, la cohérence des calculs et des cumuls, et l'existence de "
            "l'employeur via son SIRET. Les retouches se concentrent sur le nom "
            "et le net à payer.",
        ),
        (
            "Tous les bulletins de salaire ont-ils un code 2D-Doc ?",
            "Non. Tous les logiciels de paie n'en génèrent pas : son absence ne "
            "prouve rien, sa présence permet un contrôle proche de la preuve.",
        ),
        (
            "Peut-on vérifier un bulletin de salaire scanné ?",
            "Très peu : un scan perd la couche texte, les polices et les "
            "métadonnées. Demandez le PDF téléchargé depuis l'espace RH du "
            "salarié.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-pay-slip",
    audience="individuals",
    modified="2026-12-14",
    tools=["french-social-security-number-checker"],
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
                "Many French payroll systems print a 2D-Doc code on the "
                "slip: a small DataMatrix square, usually near the top or "
                "bottom of the page. It holds the key data — name, "
                "period, net amount — cryptographically signed by the "
                "issuer.",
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
                "it claims to be. Employers do not type pay slips in "
                "Word.",
            ],
        ),
        Section(
            heading="Redo the arithmetic",
            paragraphs=[
                "A pay slip is a public addition. A forger who inflates "
                "the net pay almost always forgets to fix everything "
                "that depends on it:",
            ],
            bullets=[
                "<strong>Gross minus contributions = net</strong>: each "
                "contribution line applies a rate to a base; a net "
                "edited without recomputing the lines breaks the sum.",
                "<strong>The taxable and social net amounts</strong> "
                "must stay consistent with the net pay.",
                "<strong>Year-to-date totals</strong>: a cumulative "
                "figure lower than the month's amount, or one that does "
                "not grow from one slip to the next, betrays an isolated "
                "edit.",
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
                "rectangle covering the old value, a pasted image block "
                "whose resolution does not match the rest of the page.",
            ],
        ),
        Section(
            heading="Verify the employer",
            paragraphs=[
                "A French pay slip <a href=\"https://www.service-public.fr/particuliers/vosdroits/F559?lang=en\">must state</a> the employer's company "
                "registration number (SIRET), activity code and "
                "collective agreement. All of it can be checked from "
                "outside:",
            ],
            bullets=[
                "Does the <strong>SIRET</strong> exist in the public "
                "registry, and does it match the displayed name?",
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
            "Check the 2D-Doc code if there is one, the software that produced "
            "the PDF, the arithmetic and year-to-date totals, and that the "
            "employer exists, through its SIRET. Edits concentrate on the name "
            "and the net pay.",
        ),
        (
            "Do all French pay slips carry a 2D-Doc code?",
            "No. Not every payroll package generates one: its absence proves "
            "nothing, its presence allows a check that comes close to proof.",
        ),
        (
            "Can a scanned pay slip be verified?",
            "Barely: a scan loses the text layer, the fonts and the metadata. "
            "Ask for the PDF the employee downloads from their HR portal.",
        ),
    ],
)
