"""The insurance certificate verification guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-une-attestation-d-assurance",
    audience="business",
    document_type="attestation",
    counterpart="how-to-verify-an-insurance-certificate",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["verifier-un-siret", "verifier-un-siren"],
    title="Vérifier une attestation d'assurance (décennale, RC Pro)",
    description=(
        "Assurance décennale BTP, RC Pro et habitation : vérifier l'ORIAS, "
        "les dates de validité, les activités couvertes, le SIRET et les "
        "retouches PDF avant de signer."
    ),
    heading="Comment vérifier une attestation d'assurance",
    intro=(
        "Une attestation d'assurance décennale, de responsabilité civile "
        "professionnelle (RC Pro) ou d'assurance habitation est l'un des "
        "documents les plus souvent retouchés — souvent par simple "
        "prolongation de date après une résiliation pour impayé. Or, en cas "
        "de sinistre, une attestation fausse ou incomplète ne couvre rien : "
        "il faut contrôler à la fois le fichier, les activités garanties et "
        "l'existence réelle du contrat auprès de l'assureur."
    ),
    key_points=[
        (
            "En construction, l'assurance décennale est obligatoire avant "
            "l'ouverture du chantier (article L.241-1 du code des "
            "assurances) et doit couvrir exactement les métiers réalisés."
        ),
        (
            "Si l'attestation passe par un courtier ou un agent, vérifiez "
            "son immatriculation active sur le registre officiel ORIAS avant "
            "d'accepter le document."
        ),
        (
            "Croisez toujours le SIRET, la raison sociale et l'adresse avec "
            "l'extrait Kbis et l'attestation de vigilance Urssaf, puis "
            "vérifiez que la période couvre la date d'ouverture de chantier."
        ),
        (
            "Une attestation PDF retouchée sur la date (année prolongée par "
            "recouvrement) ne se détecte vraiment qu'en combinant analyse du "
            "PDF et appel direct à l'assureur sur un numéro trouvé par vous."
        ),
    ],
    sections=[
        Section(
            heading="Décennale BTP, RC Pro, habitation : ce qu'il faut vérifier",
            paragraphs=[
                "Le terme « attestation d'assurance » recouvre trois usages "
                "courants aux règles distinctes. Dans le bâtiment, <a href=\""
                "https://www.legifrance.gouv.fr/codes/article_lc/"
                "LEGIARTI000031011226\">l'article L.241-1 du code des "
                "assurances</a> impose à tout constructeur de justifier d'une "
                "garantie décennale avant le début des travaux ; le contenu "
                "minimal de l'attestation est détaillé sur <a href=\"https://"
                "entreprendre.service-public.gouv.fr/vosdroits/F2034\">"
                "entreprendre.service-public.gouv.fr</a>. Pour les "
                "prestataires de services, l'attestation de RC Pro encadre "
                "les dommages causés aux tiers ; en location immobilière, "
                "l'attestation d'assurance habitation couvre les risques "
                "locatifs.",
            ],
            table=(
                ("Type d'attestation", "Qui la demande", "Points critiques à contrôler", "Vérification décisive"),
                [
                    (
                        "Décennale BTP",
                        "Maître d'ouvrage, entreprise générale, notaire",
                        "Numéro de contrat, SIRET, période couvrant la date d'ouverture de chantier (DOC), activités exactes garanties, zone géographique",
                        "Contrôle ORIAS du courtier et appel direct à l'assureur pour confirmer un contrat non résilié",
                    ),
                    (
                        "RC Pro",
                        "Donneur d'ordre, client B2B lors du référencement",
                        "SIRET et dénomination identiques au <a href=\"/guides/verifier-un-extrait-kbis\">Kbis</a>, plafonds par sinistre, activités déclarées, dates de validité",
                        "Recoupement avec Kbis et <a href=\"/guides/verifier-une-attestation-de-vigilance-urssaf\">attestation Urssaf</a>, puis appel assureur sur enjeux importants",
                    ),
                    (
                        "Assurance habitation",
                        "Bailleur ou agence immobilière à la remise des clés puis chaque année",
                        "Nom du locataire, adresse exacte du logement assuré, mention des risques locatifs, dates de couverture",
                        "Cohérence d'adresse avec le bail et contrôle des traces de retouche sur la date et l'adresse",
                    ),
                ],
            ),
        ),
        Section(
            heading="Vérifier l'assureur et le courtier sur l'ORIAS",
            paragraphs=[
                "Beaucoup d'attestations professionnelles sont émises par un "
                "courtier ou un agent général au nom d'une compagnie "
                "d'assurance. Avant de vous fier au logo en haut de page, "
                "vérifiez que l'intermédiaire est bien immatriculé et actif "
                "sur le registre unique de <a href=\"https://www.orias.fr\">"
                "l'ORIAS</a>, avec son numéro à huit chiffres ou sa raison "
                "sociale.",
                "Contrôlez également le nom de la compagnie d'assurance qui "
                "porte réellement le risque (l'assureur, distinct du courtier) "
                "et son adresse. Une attestation qui cite un courtier radié, "
                "une compagnie introuvable ou un assureur étranger sans libre "
                "prestation de services vérifiée en France impose une pause "
                "immédiate.",
            ],
        ),
        Section(
            heading="Dates, activités garanties et cohérence SIRET",
            paragraphs=[
                "Même une attestation authentique peut ne pas vous protéger "
                "si son périmètre ne correspond pas à votre contrat :",
            ],
            bullets=[
                "<strong>Période de validité et date d'ouverture de chantier"
                "</strong> : en décennale, la garantie applicable est celle "
                "en vigueur à la date d'ouverture du chantier (DOC), pas "
                "celle du devis ni de la facture finale.",
                "<strong>Activités exactement couvertes</strong> : un artisan "
                "assuré uniquement pour la peinture ou le second œuvre n'est "
                "pas couvert s'il intervient sur la toiture, l'étanchéité ou "
                "le gros œuvre. Lisez la liste des métiers ligne par ligne.",
                "<strong>SIRET et raison sociale</strong> : vérifiez la clé "
                "avec notre outil pour <a href=\"/outils/verifier-un-siret\">"
                "vérifier un SIRET</a> et comparez-le au <a href=\"/guides/"
                "verifier-un-extrait-kbis\">Kbis</a> et à <a href=\"/guides/"
                "verifier-une-attestation-de-vigilance-urssaf\">l'attestation "
                "Urssaf</a>. Un changement de forme juridique ou de SIREN "
                "sans avenant au contrat peut laisser la nouvelle société "
                "sans garantie.",
                "<strong>Plafonds et sous-traitance</strong> : vérifiez le "
                "coût maximal de chantier couvert et si le recours à la "
                "sous-traitance est bien prévu au contrat.",
            ],
        ),
        Section(
            heading="Repérer une attestation PDF retouchée",
            paragraphs=[
                "La fraude la plus répandue consiste à reprendre l'attestation "
                "de l'année précédente — souvent après une résiliation pour "
                "cotisation impayée — et à changer uniquement l'année de "
                "validité ou le nom du client. Ces retouches rapides laissent "
                "souvent des traces dans le fichier :",
            ],
            bullets=[
                "<strong>Date prolongée par recouvrement</strong> : un "
                "rectangle blanc posé sur l'ancienne date de fin, avec une "
                "nouvelle année tapée par-dessus dans une police légèrement "
                "différente.",
                "<strong>Révisions incrémentales ou éditeur PDF</strong> : un "
                "champ <em>Producer</em> nommant un éditeur grand public ou "
                "un convertisseur en ligne là où l'on attend le système de "
                "l'assureur — voir <a href=\"/guides/savoir-si-un-pdf-a-ete-"
                "modifie\">comment savoir si un PDF a été modifié</a>.",
                "<strong>Date d'émission incohérente</strong> : une "
                "attestation couvrant toute l'année 2026 mais dont les "
                "métadonnées PDF indiquent une création en 2024 et une "
                "modification récente.",
            ],
        ),
        Section(
            heading="Le contrôle qui tranche : appeler l'assureur directement",
            paragraphs=[
                "L'analyse du fichier dans trustyfile détecte les retouches "
                "PDF, les révisions, le texte recouvert et les erreurs de "
                "SIRET, mais elle ne peut pas savoir si le contrat a été "
                "résilié pour défaut de paiement deux semaines après l'édition "
                "de l'attestation.",
                "Pour tout chantier ou contrat à enjeu, appelez directement "
                "le service gestion de la compagnie d'assurance — en cherchant "
                "son numéro sur son site officiel, jamais sur l'attestation "
                "reçue — et demandez confirmation avec le numéro de police, "
                "le SIRET de l'entreprise et la date de validité. Un simple "
                "appel de deux minutes évite un sinistre non indemnisé.",
            ],
        ),
    ],
    faq=[
        (
            "Comment vérifier si une attestation d'assurance décennale est vraie ?",
            "Vérifiez d'abord le SIRET de l'entreprise et l'immatriculation "
            "du courtier sur orias.fr, puis contrôlez que la période couvre "
            "la date d'ouverture du chantier et les métiers exacts prévus. "
            "Inspectez enfin le PDF contre les retouches de date et appelez "
            "directement la compagnie d'assurance avec le numéro de contrat.",
        ),
        (
            "À quoi sert le registre ORIAS pour contrôler une attestation ?",
            "L'ORIAS est le registre officiel français des intermédiaires en "
            "assurance, banque et finance. Il permet de vérifier en quelques "
            "secondes qu'un courtier ou un agent général qui a émis une "
            "attestation est bien immatriculé et actif, et qu'il ne s'agit "
            "pas d'un cabinet radié ou usurpé.",
        ),
        (
            "Une attestation d'assurance authentique peut-elle ne plus être valable ?",
            "Oui. Un assureur peut délivrer une attestation annuelle en début "
            "d'exercice, puis suspendre ou résilier le contrat en cours "
            "d'année si l'assuré cesse de payer ses primes. Le PDF d'origine "
            "reste techniquement intact : seul un appel à l'assureur confirme "
            "que la garantie est toujours en vigueur.",
        ),
        (
            "Quels sont les signes les plus courants d'une attestation d'assurance falsifiée ?",
            "Les indices fréquents sont une année de validité modifiée sur "
            "un rectangle blanc avec une police différente, un champ "
            "Producer mentionnant un éditeur PDF grand public, une date de "
            "création PDF ancienne par rapport à la période couverte, ou des "
            "activités ajoutées en marge de la mise en page d'origine.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-an-insurance-certificate",
    audience="business",
    document_type="attestation",
    counterpart="verifier-une-attestation-d-assurance",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["siret-checker", "siren-checker"],
    title="How to Verify a French Insurance Certificate (Décennale)",
    description=(
        "Construction décennale, professional liability (RC Pro) and home "
        "insurance in France: checking ORIAS, validity dates, covered "
        "trades, SIRET and PDF tampering."
    ),
    heading="How to verify a French insurance certificate",
    intro=(
        "An insurance certificate — whether ten-year construction liability "
        "(<em>assurance décennale</em>), professional indemnity (<em>RC Pro"
        "</em>) or tenant home insurance — is one of the documents most "
        "frequently edited, often by extending its expiry year after a "
        "policy lapsed for non-payment. In a claim, a forged or mismatched "
        "certificate covers nothing: you need to check the PDF, the covered "
        "activities and the policy's live status with the insurer."
    ),
    key_points=[
        (
            "In French construction, ten-year liability cover (assurance "
            "décennale) is mandatory before work starts under Article L.241-1 "
            "of the Insurance Code and must list the exact trades performed."
        ),
        (
            "Whenever a broker or agent issued the certificate, verify their "
            "active registration on France's official ORIAS register before "
            "accepting the document."
        ),
        (
            "Cross-check the insured company's SIRET, legal name and address "
            "against its Kbis extract and URSSAF certificate, and confirm the "
            "policy period covers the site opening date."
        ),
        (
            "A PDF whose expiry date was extended by cover-and-retype is best "
            "caught by combining PDF forensic checks with a direct call to "
            "the insurer on an independently found number."
        ),
    ],
    sections=[
        Section(
            heading="Décennale, RC Pro and home insurance: what to check",
            paragraphs=[
                "In France, \"insurance certificate\" covers three everyday "
                "cases with different rules. For building works, <a href=\""
                "https://www.legifrance.gouv.fr/codes/article_lc/"
                "LEGIARTI000031011226\">Article L.241-1 of the French "
                "Insurance Code</a> requires every contractor to hold "
                "ten-year structural liability cover before work begins; the "
                "mandatory certificate details are set out on <a href=\""
                "https://entreprendre.service-public.gouv.fr/vosdroits/"
                "F2034\">entreprendre.service-public.gouv.fr</a>. For B2B "
                "service providers, an <em>RC Pro</em> certificate covers "
                "third-party professional liability, while landlords require "
                "a home insurance certificate covering tenant risks.",
            ],
            table=(
                ("Certificate type", "Who asks for it", "Critical fields to verify", "Decisive check"),
                [
                    (
                        "Décennale BTP (construction)",
                        "Project owner, main contractor, notary",
                        "Policy number, SIRET, validity covering site start date (DOC), exact trades covered, geographic scope",
                        "ORIAS broker check plus direct call to the insurer confirming the policy is active",
                    ),
                    (
                        "RC Pro (professional liability)",
                        "B2B client during supplier onboarding",
                        "SIRET and legal name matching the <a href=\"/en/guides/how-to-verify-a-kbis-extract\">Kbis</a>, claim ceilings, declared activities, validity dates",
                        "Cross-check with Kbis and <a href=\"/en/guides/how-to-verify-an-urssaf-vigilance-certificate\">URSSAF certificate</a>, plus insurer call on large contracts",
                    ),
                    (
                        "Assurance habitation (home)",
                        "Landlord or agency at key handover and annually",
                        "Tenant name, exact insured property address, rental liability clause (risques locatifs), coverage dates",
                        "Address match against the lease plus PDF check for edited dates or address",
                    ),
                ],
            ),
        ),
        Section(
            heading="Checking the insurer and broker on ORIAS",
            paragraphs=[
                "Many commercial insurance certificates are issued by a "
                "broker or tied agent on behalf of an underwriting company. "
                "Before trusting the header logo, verify that the "
                "intermediary holds an active registration on France's "
                "official <a href=\"https://www.orias.fr\">ORIAS register"
                "</a> using their eight-digit number or company name.",
                "Also check the identity of the actual risk-bearing insurer "
                "(separate from the broker) and its registered address. A "
                "certificate naming a struck-off broker, an unidentifiable "
                "company or an overseas insurer whose authorisation in France "
                "cannot be verified should halt onboarding immediately.",
            ],
        ),
        Section(
            heading="Validity dates, covered trades and SIRET match",
            paragraphs=[
                "Even a genuine certificate leaves you unprotected if its "
                "scope does not match the job:",
            ],
            bullets=[
                "<strong>Site opening date (DOC)</strong>: for "
                "<em>décennale</em> cover, the policy in force on the site "
                "opening date is the one that responds — not the date of the "
                "quote or final invoice.",
                "<strong>Exact covered activities</strong>: a contractor "
                "insured only for painting or interior finishing is not "
                "covered for roofing, waterproofing or structural masonry. "
                "Read the listed trades line by line.",
                "<strong>SIRET and legal entity</strong>: validate the check "
                "digit with our <a href=\"/en/tools/siret-checker\">SIRET "
                "checker</a> and match it against the <a href=\"/en/guides/"
                "how-to-verify-a-kbis-extract\">Kbis extract</a> and <a href="
                "\"/en/guides/how-to-verify-an-urssaf-vigilance-certificate\">"
                "URSSAF certificate</a>. A newly incorporated company under a "
                "different SIREN is not covered by the old entity's policy.",
                "<strong>Project ceilings and subcontracting</strong>: check "
                "maximum project value caps and whether subcontracting is "
                "permitted under the policy.",
            ],
        ),
        Section(
            heading="Spotting PDF tampering on an insurance certificate",
            paragraphs=[
                "The most frequent forgery takes last year's certificate — "
                "often after cancellation for unpaid premiums — and alters "
                "only the validity year or client name. Those quick edits "
                "regularly leave forensic clues in the PDF:",
            ],
            bullets=[
                "<strong>Cover-and-retype date extension</strong>: a white "
                "rectangle placed over the old expiry date with a new year "
                "typed on top in a slightly different font.",
                "<strong>Appended revisions or consumer editors</strong>: a "
                "<em>Producer</em> field naming a consumer PDF editor or "
                "online converter where an insurer's document system is "
                "expected — see <a href=\"/en/guides/how-to-tell-if-a-pdf-"
                "was-modified\">how to tell if a PDF was modified</a>.",
                "<strong>Contradictory PDF dates</strong>: a certificate "
                "claiming coverage for all of 2026 whose PDF creation date "
                "goes back to 2024 with a recent modification timestamp.",
            ],
        ),
        Section(
            heading="The check that settles it: calling the insurer directly",
            paragraphs=[
                "Uploading the PDF to trustyfile checks for cover-and-retype "
                "edits, incremental revisions, editor metadata and SIRET "
                "check digits, yet no file inspection can tell whether the "
                "insurer cancelled the policy for non-payment two weeks after "
                "issuing the PDF.",
                "For any construction site or material contract, phone the "
                "insurer directly — using a number found on its official "
                "website, never the number printed on the certificate — and "
                "verify the policy number, insured SIRET and live validity. "
                "A two-minute call prevents an uninsured loss.",
            ],
        ),
    ],
    faq=[
        (
            "How do I verify whether a French décennale insurance certificate is genuine?",
            "Check the contractor's SIRET against its Kbis, verify any "
            "broker's active registration on orias.fr, and confirm the "
            "validity period covers the site opening date and exact trades "
            "involved. Then inspect the PDF for edited dates and call the "
            "insurer directly using the policy number.",
        ),
        (
            "Why check the ORIAS register for an insurance certificate?",
            "ORIAS is France's official register of insurance, banking and "
            "finance intermediaries. Looking up the broker or agent who "
            "issued a certificate confirms in seconds that they are "
            "currently authorised and active, rather than struck off or "
            "impersonated on a fabricated letterhead.",
        ),
        (
            "Can a genuine insurance certificate PDF still be invalid?",
            "Yes. An insurer may issue an annual certificate at the start of "
            "the year and later suspend or cancel the policy if premiums go "
            "unpaid. Because the original PDF stays technically untouched, "
            "calling the insurer directly is the only way to confirm live "
            "cover.",
        ),
        (
            "What are the most common signs of a tampered insurance certificate PDF?",
            "Typical clues include an expiry year typed over a white "
            "rectangle in a mismatched font, a Producer field naming a "
            "consumer PDF editor or online converter, an old PDF creation "
            "date compared with the stated coverage year, or extra trades "
            "squeezed outside the original alignment.",
        ),
    ],
)
