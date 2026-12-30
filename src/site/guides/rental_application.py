"""The rental application guide, French and English."""

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.site.content import Guide, Section

FR = Guide(
    slug="reperer-un-faux-dossier-de-location",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-30",
    tools=["verifier-une-mrz", "verifier-un-numero-de-securite-sociale", "verifier-un-siret"],
    related=[
        "verifier-un-bulletin-de-salaire",
        "verifier-un-avis-d-imposition",
        "verifier-un-justificatif-de-domicile",
        "verifier-une-carte-d-identite",
    ],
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
                "La liste est fermée : le "
                "<a href=\"https://www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">"
                "décret n° 2015-1437 du 5 novembre 2015</a> fixe limitativement "
                "ce qu'un bailleur peut exiger d'un candidat et de sa caution. "
                "La <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">"
                "fiche pratique de la CNIL</a> rappelle également comment "
                "collecter et supprimer ces justificatifs sans exposer les "
                "candidats.",
                "Tout ce qui n'y figure pas est interdit, notamment les "
                "relevés de compte, l'attestation de bonne tenue de compte, "
                "la carte Vitale, l'extrait de casier judiciaire, le "
                "dossier médical ou un chèque de réservation.",
            ],
            table=(
                (
                    "Pièce du dossier",
                    "Ce que le bailleur peut demander (décret 2015-1437)",
                    "Ce qu'il est interdit d'exiger",
                ),
                [
                    (
                        "Identité",
                        "Une pièce en cours de validité : carte d'identité, passeport, permis ou titre de séjour",
                        "Carte Vitale, copie d'acte de mariage, extrait de casier judiciaire, photo séparée",
                    ),
                    (
                        "Domicile",
                        "Trois dernières quittances de loyer, attestation d'hébergement ou dernier avis de taxe foncière",
                        "Attestation de bonne conduite du précédent bailleur en plus des quittances fournies",
                    ),
                    (
                        "Activité professionnelle",
                        "Contrat de travail ou de stage, attestation employeur, extrait Kbis ou D1 récent, carte étudiante",
                        "Dossier médical, contrat complet lorsqu'une attestation employeur précise déjà l'emploi",
                    ),
                    (
                        "Ressources",
                        "Trois derniers bulletins de salaire, dernier ou avant-dernier avis d'imposition, justificatifs d'aides",
                        "Relevés de compte bancaire, attestation de bonne tenue de compte, chèque de réservation",
                    ),
                ],
            ),
        ),
        Section(
            heading="Vérifier chaque pièce",
            bullets=[
                "<strong>Bulletins de salaire</strong> : code 2D-Doc, "
                "logiciel de paie, calculs et cumuls (<a href=\"/guides/"
                "verifier-un-bulletin-de-salaire\">notre guide</a>).",
                "<strong>Avis d'imposition</strong> : contrôle sur le "
                "<a href=\"https://www.impots.gouv.fr/verifavis2-api/front\">"
                "service officiel SVAIR</a> et lecture du code 2D-Doc "
                "(<a href=\"/guides/verifier-un-avis-d-imposition"
                "\">notre guide</a>).",
                "<strong>Justificatif de domicile</strong> : facture "
                "d'énergie ou quittance retouchée au nom du candidat "
                "(<a href=\"/guides/verifier-un-justificatif-de-domicile\">"
                "notre guide</a>).",
                "<strong>Pièce d'identité</strong> : MRZ et cohérence avec "
                "les autres pièces (<a href=\"/guides/verifier-une-carte-d-"
                "identite\">notre guide</a>).",
                "<strong>Indépendant ou employeur</strong> : immatriculation "
                "active et établissement ouvert sur l'"
                "<a href=\"https://annuaire-entreprises.data.gouv.fr\">"
                "Annuaire des entreprises</a>.",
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
                "désigne une autre société, ou l'établissement est fermé au "
                "répertoire Sirene.",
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
            "Vérifiez d'abord chaque pièce avec son propre canal : service "
            "officiel SVAIR et code 2D-Doc pour l'avis d'imposition, calculs "
            "et logiciel émetteur pour les bulletins de salaire, bande MRZ "
            "pour la pièce d'identité. Croisez ensuite les noms, les adresses, "
            "l'ancienneté, le SIRET de l'employeur et la cohérence des revenus "
            "annuels d'un document à l'autre.",
        ),
        (
            "Quels documents un propriétaire n'a-t-il pas le droit de demander ?",
            "Tout justificatif absent de la liste fermée du décret n° 2015-1437 "
            "est interdit, tant pour le candidat que pour sa caution. Un "
            "bailleur ne peut notamment pas exiger de relevés de compte "
            "bancaire, d'attestation de bonne tenue de compte, de carte Vitale, "
            "d'extrait de casier judiciaire, de dossier médical ni de chèque "
            "de réservation.",
        ),
        (
            "DossierFacile garantit-il qu'un dossier est authentique ?",
            "Non. DossierFacile, le service gratuit de l'État, vérifie que les "
            "pièces déposées sont lisibles, cohérentes entre elles et conformes "
            "à la liste légale, puis applique un filigrane avant partage. En "
            "revanche, il ne certifie pas l'authenticité technique des "
            "fichiers : contrôler l'avis d'imposition sur SVAIR et analyser "
            "les PDF originaux reste indispensable.",
        ),
        (
            "Que faire si un candidat locataire envoie uniquement des scans ou des photos ?",
            "Demandez les fichiers PDF originaux téléchargés depuis l'espace "
            "impots.gouv.fr, le portail RH de l'employeur et l'espace client "
            "du fournisseur d'énergie. Une photo ou un scan aplati efface la "
            "couche texte, les polices et l'historique du fichier, ce qui rend "
            "la plupart des contrôles techniques impossibles alors que "
            "l'original numérique existe presque toujours.",
        ),
    ],
)

EN = Guide(
    slug="how-to-spot-a-fake-rental-application",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-30",
    tools=["mrz-checker", "french-social-security-number-checker", "siret-checker"],
    related=[
        "how-to-verify-a-pay-slip",
        "how-to-verify-a-french-tax-notice",
        "how-to-verify-a-proof-of-address",
        "how-to-verify-an-id-card-or-passport",
    ],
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
                "The list is closed: <a href=\"https://www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">"
                "decree no. 2015-1437 of 5 November 2015</a> sets exhaustively "
                "what a landlord may require from an applicant and their "
                "guarantor. The <a href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-quels-justificatifs\">"
                "CNIL rental guidance</a> also details how landlords must "
                "handle and delete applicants' personal files.",
                "Anything not on the list is forbidden, including bank "
                "statements, certificates of good account standing, the "
                "health insurance card, a criminal record extract, medical "
                "records or a holding deposit cheque.",
            ],
            table=(
                (
                    "Document category",
                    "What the landlord may ask for (decree 2015-1437)",
                    "What is forbidden to demand",
                ),
                [
                    (
                        "Identity",
                        "One valid piece of ID: national ID card, passport, driving licence or residence permit",
                        "Health insurance card (carte Vitale), marriage certificate, criminal record, separate photo",
                    ),
                    (
                        "Address",
                        "Last three rent receipts, sworn hosting certificate or latest property-tax notice",
                        "Extra letter of good conduct from a previous landlord when rent receipts are supplied",
                    ),
                    (
                        "Occupation",
                        "Employment or internship contract, employer certificate, recent Kbis/D1 extract, student card",
                        "Medical records, full contract when a current employer certificate already states the job",
                    ),
                    (
                        "Income",
                        "Last three pay slips, latest or prior-year tax notice, benefit or pension statements",
                        "Bank account statements, certificate of good account standing, holding deposit cheque",
                    ),
                ],
            ),
        ),
        Section(
            heading="Check each document",
            bullets=[
                "<strong>Pay slips</strong>: 2D-Doc code, payroll software, "
                "arithmetic and year-to-date totals (<a href=\"/en/guides/"
                "how-to-verify-a-pay-slip\">our guide</a>).",
                "<strong>Tax notice</strong>: check on the "
                "<a href=\"https://www.impots.gouv.fr/verifavis2-api/front\">"
                "official SVAIR portal</a> and 2D-Doc barcode "
                "(<a href=\"/en/guides/how-to-verify-a-french-tax-notice\">"
                "our guide</a>).",
                "<strong>Proof of address</strong>: an energy bill or rent "
                "receipt edited to the applicant's name (<a href=\"/en/"
                "guides/how-to-verify-a-proof-of-address\">our guide</a>).",
                "<strong>ID document</strong>: the MRZ and its consistency "
                "with the other documents (<a href=\"/en/guides/how-to-"
                "verify-an-id-card-or-passport\">our guide</a>).",
                "<strong>Self-employed or employer</strong>: active company "
                "registration and open establishment on the "
                "<a href=\"https://annuaire-entreprises.data.gouv.fr\">"
                "French public company directory</a>.",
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
                "belongs to another company, or the establishment is closed "
                "in the Sirene business register.",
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
            "Start by checking each document through its own channel: the "
            "official SVAIR portal and 2D-Doc barcode for the tax notice, "
            "payroll software and arithmetic for the pay slips, and the MRZ "
            "check digits for the ID. Then cross-check names, addresses, "
            "seniority dates, the employer's SIRET registration and annual "
            "income totals across the entire file.",
        ),
        (
            "Which documents may a landlord in France not ask for?",
            "Any document outside the closed list set by French decree no. "
            "2015-1437 is unlawful to demand from either the applicant or "
            "their guarantor. In particular, a landlord may never require "
            "bank statements, a certificate of good account standing, a "
            "health insurance card, a criminal record extract, medical "
            "records or a holding deposit cheque.",
        ),
        (
            "Does DossierFacile guarantee that an application is genuine?",
            "No. DossierFacile, the French government's free rental file "
            "service, checks that uploaded documents are legible, internally "
            "consistent and on the authorised legal list before adding a "
            "protective watermark. However, it does not certify that the "
            "underlying files are authentic, so verifying the tax notice on "
            "SVAIR and inspecting the original PDFs still matters.",
        ),
        (
            "What should I do if an applicant sends only scans or photos?",
            "Ask for the original born-digital PDFs downloaded straight from "
            "impots.gouv.fr, the employer's payroll portal and the utility "
            "provider's customer space. Flattening a document into a photo or "
            "scan strips away the text layer, embedded fonts and revision "
            "history, turning checks that are straightforward on a digital "
            "original into guesswork.",
        ),
    ],
)
