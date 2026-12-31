"""The employment contract verification guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-contrat-de-travail",
    audience="individuals",
    document_type="attestation",
    related=[
        "verifier-une-quittance-de-loyer",
        "reperer-un-faux-dossier-de-location",
        "verifier-un-bulletin-de-salaire",
        "verifier-un-avis-d-imposition",
    ],
    counterpart="how-to-verify-an-employment-contract",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["verifier-un-siret", "verifier-un-siren"],
    title="Vérifier un contrat de travail ou une attestation employeur",
    description=(
        "CDI, CDD ou attestation employeur dans un dossier de location ou "
        "de prêt : vérifier le SIRET, croiser avec paie et impôts, et "
        "connaître les limites CNIL."
    ),
    heading="Comment vérifier un contrat de travail ou une attestation employeur",
    intro=(
        "Dans un dossier de location ou une demande de crédit, le contrat de "
        "travail (CDI ou CDD) — ou à défaut une attestation de l'employeur "
        "précisant l'emploi, la rémunération et la date d'entrée en fonctions "
        "— sert à apprécier la stabilité professionnelle du candidat. Comme "
        "ces documents n'ont pas de format standardisé ni de portail public "
        "de vérification, leur contrôle repose sur le registre des "
        "entreprises, le recoupement avec les autres pièces et l'analyse du "
        "PDF."
    ),
    key_points=[
        (
            "Le décret n° 2015-1437 autorise un bailleur à demander le "
            "contrat de travail ou une attestation employeur, mais interdit "
            "toute pièce hors de cette liste officielle."
        ),
        (
            "Vérifiez toujours le SIRET de l'employeur, son statut actif et "
            "son code NAF sur l'Annuaire des Entreprises : une société "
            "radiée ou sans rapport avec le poste est un signal décisif."
        ),
        (
            "Croisez date d'embauche, salaire brut et convention collective "
            "avec les bulletins de salaire, et le niveau de salaire avec "
            "l'avis d'imposition : un faux contrat résiste rarement à cette "
            "comparaison."
        ),
        (
            "En matière d'appel à l'employeur, le RGPD et la CNIL encadrent "
            "la collecte de données personnelles et l'entreprise n'a aucune "
            "obligation de vous répondre sans accord du salarié."
        ),
    ],
    sections=[
        Section(
            heading="Ce que la loi autorise à demander",
            paragraphs=[
                "Pour une location d'habitation, la liste des pièces "
                "autorisées est strictement fixée par le <a href=\"https://"
                "www.legifrance.gouv.fr/loda/id/JORFTEXT000031444493\">décret "
                "n° 2015-1437 du 5 novembre 2015</a> et résumée par la <a "
                "href=\"https://www.cnil.fr/fr/location-dun-bien-immobilier-"
                "quels-justificatifs\">CNIL</a>. Au titre du justificatif "
                "d'activité professionnelle, le bailleur peut demander le "
                "contrat de travail ou de stage, ou, à défaut, une "
                "attestation de l'employeur précisant l'emploi et la "
                "rémunération proposée, la date d'entrée en fonctions "
                "envisagée et, le cas échéant, la durée de la période "
                "d'essai.",
                "Cette précision sur la période d'essai compte : un CDI "
                "signé la semaine précédente avec une période d'essai de "
                "quatre mois renouvelable n'offre pas la même visibilité "
                "qu'un contrat confirmé depuis deux ans. Les banques, en "
                "revanche, ne relèvent pas du décret location et demandent "
                "souvent le contrat complet accompagné des avenants de "
                "rémunération.",
            ],
        ),
        Section(
            heading="Vérifier l'employeur au registre public",
            paragraphs=[
                "Le premier contrôle se fait hors du fichier, sur des données "
                "publiques que le candidat ne maîtrise pas. Contrôlez d'abord "
                "la clé du numéro SIRET, puis "
                "consultez la fiche de l'entreprise sur <a href=\"https://"
                "annuaire-entreprises.data.gouv.fr\">l'Annuaire des "
                "Entreprises</a> :",
            ],
            bullets=[
                "<strong>Statut actif</strong> : vérifiez que l'entreprise et "
                "l'établissement ne sont pas fermés ou radiés avant la date "
                "de signature du contrat.",
                "<strong>Dénomination et adresse</strong> : elles doivent "
                "correspondre à celles de l'en-tête du contrat et des "
                "bulletins de salaire.",
                "<strong>Code NAF / APE et effectif</strong> : une société "
                "déclarée sans salarié ou dans un secteur sans rapport avec "
                "le poste décrit mérite une vérification approfondie.",
                "<strong>Date de création</strong> : un contrat daté de 2023 "
                "pour une entreprise immatriculée en 2025 est immédiatement "
                "contradictoire.",
            ],
        ),
        Section(
            heading="Croiser le contrat avec la paie, les impôts et le registre",
            paragraphs=[
                "Un faux contrat de travail ou une attestation employeur "
                "rédigée sur mesure peut sembler soigné pris isolément. Il "
                "se fissure presque toujours lorsqu'on aligne ses données "
                "avec les <a href=\"/guides/verifier-un-bulletin-de-salaire\">"
                "bulletins de salaire</a> et <a href=\"/guides/verifier-un-"
                "avis-d-imposition\">l'avis d'imposition</a>.",
            ],
            table=(
                ("Élément du contrat", "À comparer avec les bulletins de paie", "À comparer avec l'avis d'imposition / registre", "Incohérence typique"),
                [
                    (
                        "SIRET et raison sociale",
                        "Même SIRET employeur et même adresse d'établissement en en-tête",
                        "Statut actif, adresse et code NAF cohérents sur l'Annuaire des Entreprises",
                        "Entreprise fermée, SIRET invalide ou différent entre contrat et paie",
                    ),
                    (
                        "Date d'embauche et période d'essai",
                        "Date d'entrée et ancienneté reprises sur chaque fiche de paie",
                        "Cohérence avec la date de création de l'entreprise au registre",
                        "Ancienneté différente sur les bulletins, ou embauche antérieure à la création de la société",
                    ),
                    (
                        "Salaire brut et part variable",
                        "Brut mensuel, cumul brut annuel et net imposable cohérents (hors primes exceptionnelles)",
                        "Ordre de grandeur compatible avec les salaires déclarés sur l'avis d'imposition (avec décalage d'un an)",
                        "Salaire brut gonflé dans le contrat sans reflet sur le brut ou les cumuls des fiches de paie",
                    ),
                    (
                        "Convention collective et intitulé de poste",
                        "Code IDCC / convention collective, classification et statut (cadre / non-cadre) identiques",
                        "Convention compatible avec le code NAF de l'employeur",
                        "Convention collective absente ou sans rapport avec le secteur d'activité",
                    ),
                    (
                        "Signature et fichier PDF",
                        "Cohérence du format et des dates d'émission des pièces",
                        "Vérification d'une vraie signature PAdES si le document se dit signé électroniquement",
                        "Tampon visuel sans signature cryptographique (<a href=\"/guides/verifier-une-signature-electronique-pdf\">guide signature PDF</a>)",
                    ),
                ],
            ),
        ),
        Section(
            heading="Les traces de retouche dans le fichier PDF",
            paragraphs=[
                "Un contrat de travail authentique peut légitimement provenir "
                "de Word ou d'une plateforme de signature électronique (qui "
                "appose alors une vraie signature PAdES). Certains indices "
                "restent toutefois révélateurs d'une modification après coup :",
            ],
            bullets=[
                "<strong>Montant de salaire ou date recouverts</strong> : un "
                "rectangle blanc ou une substitution de police sur le seul "
                "chiffre du salaire brut, sur le type de contrat (« CDD » "
                "remplacé par « CDI ») ou sur la date d'entrée.",
                "<strong>Mention de signature électronique sans signature "
                "cryptographique</strong> : un contrat qui affirme être signé "
                "électroniquement (eIDAS / PAdES) mais ne contient aucun "
                "dictionnaire <code>/Sig</code> — voir notre <a href=\""
                "/guides/verifier-une-signature-electronique-pdf\">guide sur "
                "la signature électronique PDF</a>.",
                "<strong>Révisions incrémentales après signature</strong> : "
                "une modification ajoutée après la signature électronique "
                "invalide le scellement d'origine.",
            ],
        ),
        Section(
            heading="Peut-on appeler l'employeur ? Les limites RGPD et CNIL",
            paragraphs=[
                "Sur le plan juridique, la <a href=\"https://www.cnil.fr/fr/"
                "location-dun-bien-immobilier-quels-justificatifs\">CNIL</a> "
                "rappelle que le bailleur ne peut collecter que des données "
                "pertinentes et proportionnées. Appeler un employeur pour "
                "confirmer une embauche touche à des données personnelles : "
                "l'employeur n'a aucune obligation légale de vous répondre et "
                "ne doit pas divulguer d'informations sur un salarié sans "
                "l'accord de celui-ci.",
                "Si une vérification téléphonique est envisagée avec l'accord "
                "du candidat, n'appelez jamais un numéro de portable ou un "
                "numéro direct inscrit sur l'attestation suspecte : passez "
                "par le standard officiel trouvé indépendamment. Dans la "
                "plupart des cas, croiser l'Annuaire des Entreprises, "
                "l'analyse PDF de trustyfile et les autres pièces du <a href="
                "\"/guides/reperer-un-faux-dossier-de-location\">dossier de "
                "location</a> suffit à lever ou confirmer le doute sans "
                "démarche intrusive.",
            ],
        ),
    ],
    faq=[
        (
            "Un propriétaire a-t-il le droit de demander mon contrat de travail en France ?",
            "Oui. Le décret n° 2015-1437 autorise un bailleur à demander le "
            "contrat de travail ou de stage, ou à défaut une attestation "
            "employeur précisant l'emploi, la rémunération, la date d'entrée "
            "et la période d'essai. En revanche, il ne peut pas exiger de "
            "pièces absentes de cette liste, comme des relevés bancaires.",
        ),
        (
            "Comment vérifier si une attestation employeur ou un contrat est vrai ?",
            "Contrôlez d'abord le SIRET, le statut actif, l'adresse et le "
            "code NAF de l'employeur sur l'Annuaire des Entreprises. Croisez "
            "ensuite la date d'embauche, le salaire brut et la convention "
            "collective avec les bulletins de salaire, et le niveau de "
            "salaire avec l'avis d'imposition, puis analysez le PDF pour détecter retouches ou "
            "signature absente.",
        ),
        (
            "Un bailleur peut-il appeler l'employeur d'un candidat locataire ?",
            "Aucun texte n'oblige un employeur à répondre à un bailleur, et "
            "la protection des données personnelles (RGPD et CNIL) interdit "
            "de communiquer des informations confidentielles sur un salarié "
            "sans son accord. Mieux vaut privilégier les vérifications "
            "officielles (Annuaire des Entreprises, SVAIR) et demander "
            "l'accord du candidat avant tout appel.",
        ),
        (
            "Quelle différence entre vérifier un CDI et un CDD dans un dossier ?",
            "Pour un CDI, vérifiez si la période d'essai est terminée ou "
            "toujours en cours et si l'ancienneté concorde avec les "
            "bulletins de salaire. Pour un CDD, contrôlez la date de fin "
            "prévue, le motif et la durée restante, tout en croisant "
            "toujours SIRET, rémunération et intégrité du fichier PDF.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-an-employment-contract",
    audience="individuals",
    document_type="attestation",
    related=[
        "how-to-verify-a-rent-receipt",
        "how-to-spot-a-fake-rental-application",
        "how-to-verify-a-pay-slip",
        "how-to-verify-a-french-tax-notice",
    ],
    counterpart="verifier-un-contrat-de-travail",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["siret-checker", "siren-checker"],
    title="How to Verify a French Employment Contract (CDI / CDD)",
    description=(
        "Checking a French employment contract or employer letter in a "
        "rental or loan file: SIRET lookup, pay-slip and tax cross-checks, "
        "PDF edits and GDPR limits."
    ),
    heading="How to verify a French employment contract or employer letter",
    intro=(
        "In a French rental application or mortgage file, an employment "
        "contract (permanent <em>CDI</em> or fixed-term <em>CDD</em>) — or "
        "an employer certificate (<em>attestation employeur</em>) — shows "
        "job stability and agreed pay. Because contracts have no standard "
        "government template or verification portal, checking one relies on "
        "public company records, cross-checking the rest of the file and "
        "inspecting the PDF."
    ),
    key_points=[
        (
            "French Decree no. 2015-1437 allows landlords to request an "
            "employment contract or employer letter, while banning documents "
            "outside that closed official list."
        ),
        (
            "Always look up the employer's SIRET, active status and NAF "
            "activity code on Annuaire des Entreprises: a dissolved company "
            "or unrelated sector is a decisive red flag."
        ),
        (
            "Cross-check hire date, gross salary and collective agreement "
            "against the pay slips, and the salary level against the tax "
            "notice: fabricated contracts rarely stay consistent across all "
            "three."
        ),
        (
            "Under GDPR and CNIL guidance, an employer has no obligation to "
            "answer a landlord's phone call and must not disclose employee "
            "data without the employee's consent."
        ),
    ],
    sections=[
        Section(
            heading="What French law allows a landlord to request",
            paragraphs=[
                "For residential leases, the documents a landlord may ask for "
                "are strictly limited by <a href=\"https://www.legifrance."
                "gouv.fr/loda/id/JORFTEXT000031444493\">Decree no. 2015-1437 "
                "of 5 November 2015</a> and summarised by France's data "
                "protection authority, the <a href=\"https://www.cnil.fr/fr/"
                "location-dun-bien-immobilier-quels-justificatifs\">CNIL</a>. "
                "As proof of occupation, a landlord may request the "
                "employment or internship contract, or else an employer "
                "letter stating the job, offered salary, expected start date "
                "and any trial period.",
                "The trial period (<em>période d'essai</em>) matters in "
                "practice: a permanent CDI signed a week earlier with a "
                "four-month renewable probation carries different risk from "
                "a confirmed role held for two years. Mortgage lenders are "
                "outside the rental decree and typically ask for the full "
                "contract plus any salary amendments.",
            ],
        ),
        Section(
            heading="Checking the employer in public company records",
            paragraphs=[
                "Start outside the PDF with official public data the "
                "applicant cannot alter. Validate the SIRET check digit, "
                "then look up the company on <a href=\"https://annuaire-"
                "entreprises.data.gouv.fr\">Annuaire des Entreprises</a>:",
            ],
            bullets=[
                "<strong>Active status</strong>: check that neither the "
                "company nor the specific establishment was closed or struck "
                "off before the contract date.",
                "<strong>Legal name and address</strong>: confirm they match "
                "the contract header and the employer block on the pay slips.",
                "<strong>NAF activity code and headcount</strong>: a company "
                "registered with zero employees or in an unrelated industry "
                "warrants closer scrutiny.",
                "<strong>Incorporation date</strong>: a contract dated 2023 "
                "from a company incorporated in 2025 is an immediate "
                "contradiction.",
            ],
        ),
        Section(
            heading="Cross-checking contract, pay slips, tax notice and registry",
            paragraphs=[
                "A fabricated contract or employer letter can look polished "
                "on its own, but contradictions quickly surface when lined up "
                "against <a href=\"/en/guides/how-to-verify-a-pay-slip\">pay "
                "slips</a> and the <a href=\"/en/guides/how-to-verify-a-"
                "french-tax-notice\">French tax notice</a>.",
            ],
            table=(
                ("Contract field", "Check against pay slips", "Check against tax notice / registry", "Typical red flag"),
                [
                    (
                        "Employer SIRET & legal name",
                        "Identical employer SIRET and establishment address on every pay slip",
                        "Active status, address and NAF code confirmed on Annuaire des Entreprises",
                        "Closed company, invalid SIRET, or mismatch between contract and pay slips",
                    ),
                    (
                        "Hire date & trial period",
                        "Entry date and seniority printed on each monthly pay slip",
                        "Hire date cannot predate the company's incorporation date",
                        "Different seniority on pay slips, or hire date before the employer existed",
                    ),
                    (
                        "Gross salary & variable pay",
                        "Monthly gross, year-to-date gross and taxable net align (allowing for bonuses)",
                        "Consistent scale with declared wages on the tax notice (allowing for the one-year lag)",
                        "Inflated gross salary in the contract with no match in pay-slip totals",
                    ),
                    (
                        "Collective agreement & job title",
                        "Same IDCC collective agreement, job classification and cadre/non-cadre status",
                        "Collective agreement fits the employer's NAF sector",
                        "Missing or mismatched collective agreement for that industry",
                    ),
                    (
                        "Signature & PDF integrity",
                        "Consistent document formats and issue timeline",
                        "Real cryptographic PAdES signature if the file claims electronic signing",
                        "Visual stamp without a cryptographic signature (<a href=\"/en/guides/how-to-verify-a-pdf-digital-signature\">PDF signature guide</a>)",
                    ),
                ],
            ),
        ),
        Section(
            heading="PDF tampering traces to look for",
            paragraphs=[
                "A genuine employment contract can legitimately come from "
                "Word or an electronic signing platform (which embeds a real "
                "PAdES signature). Certain PDF signals still stand out as "
                "warnings of post-issue alteration:",
            ],
            bullets=[
                "<strong>Covered salary or contract type</strong>: a white "
                "rectangle or font substitution sitting solely over the gross "
                "salary figure, the contract type (changing \"CDD\" to "
                "\"CDI\") or the start date.",
                "<strong>Claimed electronic signature with no cryptographic "
                "object</strong>: text claiming eIDAS or PAdES signing in a "
                "file with no <code>/Sig</code> dictionary — see our <a href="
                "\"/en/guides/how-to-verify-a-pdf-digital-signature\">PDF "
                "digital signature guide</a>.",
                "<strong>Edits appended after signing</strong>: incremental "
                "revisions changing contract terms after an electronic "
                "signature was applied.",
            ],
        ),
        Section(
            heading="Calling the employer: GDPR and CNIL limits",
            paragraphs=[
                "Under GDPR and <a href=\"https://www.cnil.fr/fr/location-"
                "dun-bien-immobilier-quels-justificatifs\">CNIL guidance</a>, "
                "a landlord may only collect proportionate data. Phoning an "
                "employer touches personal data: the employer has no legal "
                "duty to answer a landlord and must not share confidential "
                "information about an employee without their consent.",
                "If you do call with the applicant's permission, never use a "
                "mobile or direct line printed on a suspicious letter — look "
                "up the company's official switchboard independently. In most "
                "cases, combining Annuaire des Entreprises, trustyfile's PDF "
                "checks and the cross-checks in our <a href=\"/en/guides/"
                "how-to-spot-a-fake-rental-application\">rental application "
                "guide</a> is enough to confirm or clear a doubt without an "
                "intrusive call.",
            ],
        ),
    ],
    faq=[
        (
            "May a landlord in France ask for my employment contract?",
            "Yes. Decree no. 2015-1437 permits landlords to request an "
            "employment or internship contract, or an employer letter "
            "stating the role, pay, start date and trial period. However, "
            "landlords cannot require documents left off that list, such as "
            "bank statements or medical records.",
        ),
        (
            "How can I check whether a French employment contract or employer letter is genuine?",
            "First verify the employer's SIRET, active status, address and "
            "NAF code on Annuaire des Entreprises. Next cross-check the hire "
            "date, gross salary and collective agreement against the pay "
            "slips, and the salary level against the tax notice, and inspect the PDF for edits or a "
            "missing digital signature.",
        ),
        (
            "Can a landlord phone an applicant's employer in France?",
            "No law requires an employer to answer a landlord, and GDPR and "
            "CNIL rules prevent employers from disclosing confidential "
            "employee details without consent. Rely first on official "
            "cross-checks such as Annuaire des Entreprises and SVAIR, and "
            "ask the applicant's permission before calling.",
        ),
        (
            "What is the difference between checking a CDI and a CDD in a rental file?",
            "For a permanent CDI, check whether the trial period is over and "
            "whether seniority matches the pay slips. For a fixed-term CDD, "
            "check the end date, remaining duration and reason for the "
            "contract, while still verifying the employer's SIRET, pay "
            "figures and PDF integrity.",
        ),
    ],
)
