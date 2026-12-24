"""The rental application guide, French and English."""

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.site.content import Guide, Section

FR = Guide(
    slug="reperer-un-faux-dossier-de-location",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-24",
    tools=["verifier-une-mrz", "verifier-un-numero-de-securite-sociale", "verifier-un-siret"],
    counterpart="how-to-spot-a-fake-rental-application",
    title="Repérer un faux dossier de location",
    description=(
        "Bulletins de salaire, avis d'imposition, pièce d'identité : vérifier "
        "un dossier de location pièce par pièce, et ce qu'un bailleur ne peut "
        "pas demander."
    ),
    heading="Comment repérer un faux dossier de location",
    intro=(
        "Un faux dossier de location ne se voit presque jamais d'un coup "
        "d'œil : il est fait de vraies pièces retouchées, souvent juste "
        "assez pour franchir le seuil de revenus demandé. La méthode fiable "
        "consiste à vérifier chaque pièce avec ses propres contrôles, puis à "
        "croiser les pièces entre elles."
    ),
    key_points=[
        (
            "Un faux dossier de location repose le plus souvent sur des "
            "bulletins de salaire, un avis d'imposition ou un justificatif de "
            "domicile retouchés : chaque pièce a ses propres contrôles."
        ),
        (
            "L'avis d'imposition se vérifie sur le service officiel SVAIR des "
            "impôts, avec le numéro fiscal et la référence de l'avis : c'est "
            "le contrôle le plus fiable du dossier."
        ),
        (
            "Croisez les pièces : même nom et même adresse partout, un salaire "
            "cohérent avec le revenu déclaré, un employeur qui existe au "
            "registre des entreprises."
        ),
        (
            "Un bailleur ne peut demander que les pièces de la liste fixée par "
            "le décret n° 2015-1437 : relevés bancaires et attestation de bonne "
            "tenue de compte en sont exclus."
        ),
    ],
    sections=[
        Section(
            heading="Les pièces qu'un bailleur peut demander",
            paragraphs=[
                "La liste est fermée : <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">le décret n° 2015-1437</a> fixe ce "
                "qu'un bailleur peut exiger d'un candidat et de sa "
                "caution. On y trouve une pièce d'identité, un justificatif "
                "de domicile, des justificatifs d'activité professionnelle "
                "(contrat de travail, attestation de l'employeur, extrait "
                "Kbis pour un indépendant) et des justificatifs de "
                "ressources (derniers bulletins de salaire, dernier avis "
                "d'imposition).",
                "Tout ce qui n'y figure pas est interdit, notamment les "
                "relevés de compte, l'attestation de bonne tenue de compte, "
                "la carte Vitale, l'extrait de casier judiciaire, le "
                "dossier médical ou un chèque de réservation.",
            ],
        ),
        Section(
            heading="Vérifier chaque pièce",
            bullets=[
                "<strong>Bulletins de salaire</strong> : code 2D-Doc, "
                "logiciel de paie, calculs et cumuls (<a href=\"/guides/"
                "verifier-un-bulletin-de-salaire\">notre guide</a>).",
                "<strong>Avis d'imposition</strong> : vérification SVAIR et "
                "code 2D-Doc (<a href=\"/guides/verifier-un-avis-d-imposition"
                "\">notre guide</a>).",
                "<strong>Justificatif de domicile</strong> : facture "
                "d'énergie ou quittance retouchée au nom du candidat "
                "(<a href=\"/guides/verifier-un-justificatif-de-domicile\">"
                "notre guide</a>).",
                "<strong>Pièce d'identité</strong> : MRZ et cohérence avec "
                "les autres pièces (<a href=\"/guides/verifier-une-carte-d-"
                "identite\">notre guide</a>).",
                "<strong>Indépendant</strong> : extrait Kbis récent et SIRET "
                "actif (<a href=\"/guides/verifier-un-extrait-kbis\">notre "
                "guide</a>).",
            ],
        ),
        Section(
            heading="Croiser les pièces entre elles",
            paragraphs=[
                "Une pièce falsifiée peut être soignée ; un dossier entier "
                "cohérent est beaucoup plus difficile à fabriquer. Les "
                "contradictions les plus fréquentes :",
            ],
            bullets=[
                "<strong>Le nom et l'adresse</strong> diffèrent d'une pièce "
                "à l'autre, ou l'adresse du justificatif ne correspond pas "
                "à celle de l'avis d'imposition.",
                "<strong>Le salaire</strong> des bulletins, ramené à "
                "l'année, est sans rapport avec le revenu de l'avis "
                "d'imposition, en tenant compte du décalage d'un an.",
                "<strong>L'employeur</strong> : son SIRET n'existe pas, "
                "désigne une autre entreprise, ou l'entreprise est fermée "
                "(<a href=\"/outils/verifier-un-siret\">vérifier un "
                "SIRET</a>).",
                "<strong>Les dates</strong> : une ancienneté sur les "
                "bulletins incompatible avec la date d'embauche du contrat, "
                "des bulletins de trois mois strictement identiques sauf la "
                "période.",
            ],
        ),
        Section(
            heading="Les signaux d'alerte",
            bullets=[
                "Des pièces envoyées uniquement en photo ou en scan alors "
                "qu'elles existent en PDF : une copie aplatie efface la "
                "plupart des traces de retouche.",
                "Des PDF produits par un convertisseur en ligne ou un "
                "éditeur de PDF, là où l'on attend un logiciel de paie ou "
                "le site des impôts.",
                "Des revenus pile au-dessus du seuil demandé, souvent trois "
                "fois le loyer.",
                "Un numéro de téléphone de l'employeur fourni dans le "
                "dossier : appelez plutôt le standard trouvé par vous-même.",
            ],
        ),
        Section(
            heading="DossierFacile : utile, mais pas une preuve",
            paragraphs=[
                "DossierFacile est le service gratuit de l'État pour "
                "constituer un dossier de location. Ses équipes contrôlent "
                "la lisibilité, la cohérence et la conformité des pièces à "
                "la liste autorisée, et les documents sont transmis avec un "
                "filigrane. Le service ne certifie pas pour autant "
                "l'authenticité des pièces : les contrôles ci-dessus "
                "gardent tout leur sens.",
            ],
        ),
        Section(
            heading="Ce que risque l'auteur d'un faux",
            paragraphs=[
                "Fabriquer ou modifier un document et s'en servir relève du "
                "faux et usage de faux (article 441-1 du code pénal), puni "
                "de trois ans d'emprisonnement et de 45 000 euros d'amende. "
                "Conservez les pièces reçues et les échanges si vous "
                "envisagez de porter plainte.",
            ],
        ),
        Section(
            heading="Vérifier tout le dossier d'un coup",
            paragraphs=[
                f"trustyfile accepte plusieurs fichiers à la fois : {ACCOUNT_PER_DAY} PDF par jour avec "
                f"un compte gratuit, {FREE_PER_DAY} sans compte. Déposez les pièces du dossier et chacune reçoit "
                "son analyse (retouches, révisions, logiciel d'origine, "
                "code 2D-Doc, identifiants d'entreprise).",
            ],
        ),
    ],
    faq=[
        (
            "Comment savoir si un dossier de location est faux ?",
            "Vérifiez chaque pièce avec ses propres contrôles (SVAIR pour l'avis "
            "d'imposition, 2D-Doc et calculs pour les bulletins de salaire, MRZ "
            "pour la pièce d'identité), puis croisez noms, adresses, revenus et "
            "employeur d'une pièce à l'autre.",
        ),
        (
            "Quels documents un propriétaire n'a-t-il pas le droit de demander ?",
            "Tout ce qui ne figure pas dans la liste du décret n° 2015-1437, "
            "notamment les relevés de compte, l'attestation de bonne tenue de "
            "compte, la carte Vitale, l'extrait de casier judiciaire, le dossier "
            "médical ou un chèque de réservation.",
        ),
        (
            "DossierFacile garantit-il qu'un dossier est authentique ?",
            "Non. DossierFacile contrôle la lisibilité, la cohérence et la "
            "conformité des pièces, mais ne certifie pas leur authenticité. "
            "Vérifier l'avis d'imposition sur SVAIR reste utile.",
        ),
    ],
)

EN = Guide(
    slug="how-to-spot-a-fake-rental-application",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-24",
    tools=["mrz-checker", "french-social-security-number-checker", "siret-checker"],
    counterpart="reperer-un-faux-dossier-de-location",
    title="How to Spot a Fake Rental Application in France",
    description=(
        "Pay slips, tax notice, ID: how to check a French rental "
        "application document by document, and the papers a landlord is "
        "not allowed to ask for."
    ),
    heading="How to spot a fake rental application",
    intro=(
        "A fake rental application almost never shows at a glance: it is "
        "made of genuine documents, edited just enough to clear the income "
        "threshold. The reliable method is to check each document with its "
        "own checks, then cross-check the documents against each other."
    ),
    key_points=[
        (
            "A fake French rental application usually rests on edited pay "
            "slips, an edited tax notice or an edited proof of address: each "
            "document has its own checks."
        ),
        (
            "The tax notice can be checked on the tax office's official SVAIR "
            "service, with the tax number and the notice reference: it is the "
            "most reliable check in the file."
        ),
        (
            "Cross-check the documents: the same name and address everywhere, "
            "a salary consistent with the declared income, an employer that "
            "exists in the business register."
        ),
        (
            "A landlord in France may only ask for the documents listed in "
            "decree no. 2015-1437: bank statements and certificates of good "
            "account standing are excluded."
        ),
    ],
    sections=[
        Section(
            heading="What a landlord may ask for",
            paragraphs=[
                "The list is closed: <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">decree no. 2015-1437</a> sets what a "
                "landlord may require from an applicant and their "
                "guarantor. It includes an ID document, a proof of address, "
                "proof of occupation (employment contract, employer "
                "certificate, Kbis extract for the self-employed) and proof "
                "of income (latest pay slips, latest tax notice).",
                "Anything not on the list is forbidden, including bank "
                "statements, certificates of good account standing, the "
                "health insurance card, a criminal record extract, medical "
                "records or a holding deposit cheque.",
            ],
        ),
        Section(
            heading="Check each document",
            bullets=[
                "<strong>Pay slips</strong>: 2D-Doc code, payroll software, "
                "arithmetic and year-to-date totals (<a href=\"/en/guides/"
                "how-to-verify-a-pay-slip\">our guide</a>).",
                "<strong>Tax notice</strong>: SVAIR check and 2D-Doc code "
                "(<a href=\"/en/guides/how-to-verify-a-french-tax-notice\">"
                "our guide</a>).",
                "<strong>Proof of address</strong>: an energy bill or rent "
                "receipt edited to the applicant's name (<a href=\"/en/"
                "guides/how-to-verify-a-proof-of-address\">our guide</a>).",
                "<strong>ID document</strong>: the MRZ and its consistency "
                "with the other documents (<a href=\"/en/guides/how-to-"
                "verify-an-id-card-or-passport\">our guide</a>).",
                "<strong>Self-employed</strong>: a recent Kbis extract and "
                "an active SIRET (<a href=\"/en/guides/how-to-verify-a-kbis-"
                "extract\">our guide</a>).",
            ],
        ),
        Section(
            heading="Cross-check the documents",
            paragraphs=[
                "One forged document can be careful; a whole consistent "
                "file is much harder to fabricate. The most common "
                "contradictions:",
            ],
            bullets=[
                "<strong>Name and address</strong> differ from one document "
                "to the next, or the proof of address does not match the "
                "address on the tax notice.",
                "<strong>The salary</strong> on the pay slips, over a year, "
                "bears no relation to the income on the tax notice, "
                "allowing for the one-year lag.",
                "<strong>The employer</strong>: its SIRET does not exist, "
                "belongs to another company, or the company has closed "
                "(<a href=\"/en/tools/siret-checker\">check a SIRET</a>).",
                "<strong>The dates</strong>: seniority on the pay slips "
                "that contradicts the hiring date in the contract, or three "
                "months of pay slips identical except for the period.",
            ],
        ),
        Section(
            heading="Warning signs",
            bullets=[
                "Documents sent only as photos or scans when they exist as "
                "PDFs: a flattened copy erases most traces of editing.",
                "PDFs made by an online converter or a PDF editor, where "
                "payroll software or the tax website is expected.",
                "Income just above the threshold asked for, often three "
                "times the rent.",
                "An employer phone number supplied in the file: call the "
                "switchboard you found yourself instead.",
            ],
        ),
        Section(
            heading="DossierFacile: useful, not proof",
            paragraphs=[
                "DossierFacile is the French state's free service for "
                "putting a rental application together. Its staff check "
                "that documents are legible, consistent and on the "
                "authorised list, and files are shared with a watermark. It "
                "does not certify that the documents are authentic, so the "
                "checks above still matter.",
            ],
        ),
        Section(
            heading="What a forger risks",
            paragraphs=[
                "Making or altering a document and using it is forgery "
                "under French law (article 441-1 of the criminal code), "
                "punishable by three years in prison and a 45,000 euro "
                "fine. Keep the documents and messages you received if you "
                "plan to file a complaint.",
            ],
        ),
        Section(
            heading="Check the whole file at once",
            paragraphs=[
                f"trustyfile takes several files at a time: {ACCOUNT_PER_DAY} PDFs a day with a free "
                f"account, {FREE_PER_DAY} without one. Drop "
                "the PDFs of the application and each one gets its own analysis "
                "(edits, revisions, originating software, 2D-Doc code, "
                "company identifiers).",
            ],
        ),
    ],
    faq=[
        (
            "How can I tell if a rental application is fake?",
            "Check each document with its own checks (SVAIR for the tax notice, "
            "2D-Doc and arithmetic for pay slips, the MRZ for the ID), then "
            "cross-check names, addresses, income and employer across the "
            "documents.",
        ),
        (
            "Which documents may a landlord in France not ask for?",
            "Anything not listed in decree no. 2015-1437, including bank "
            "statements, certificates of good account standing, the health "
            "insurance card, a criminal record extract, medical records or a "
            "holding deposit cheque.",
        ),
        (
            "Does DossierFacile guarantee that an application is genuine?",
            "No. DossierFacile checks that documents are legible, consistent "
            "and on the authorised list, but does not certify that they are "
            "authentic. Checking the tax notice on SVAIR is still worth it.",
        ),
    ],
)
