"""The siret checker tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-un-siret",
    guides=["verifier-une-facture-falsifiee", "verifier-un-extrait-kbis", "verifier-une-attestation-de-vigilance-urssaf"],
    kind="siret",
    counterpart="siret-checker",
    modified="2026-12-30",
    title="Vérifier un SIRET : clé de Luhn et exception La Poste",
    description=(
        "Vérifiez la clé d'un numéro SIRET (14 chiffres, formule de Luhn), y "
        "compris la règle spécifique aux établissements de La Poste. Calcul "
        "local, sans envoi."
    ),
    heading="Vérifier un SIRET",
    intro=(
        "Collez un SIRET : l'outil contrôle ses 14 chiffres avec la formule de "
        "Luhn et applique la règle particulière des établissements de La "
        "Poste. Le numéro reste dans votre navigateur."
    ),
    placeholder="552 081 317 66522",
    key_points=[
        "L'outil vérifie les 14 chiffres d'un numéro SIRET (SIREN à 9 chiffres "
        "suivi du NIC à 5 chiffres) par l'algorithme de Luhn, ainsi que la "
        "règle modulo 5 propre aux établissements de La Poste.",
        "La vérification s'effectue entièrement dans votre navigateur : aucun "
        "identifiant d'entreprise n'est envoyé à un serveur.",
        "Une clé SIRET valide atteste uniquement que le numéro est bien formé, "
        "pas que l'établissement existe au répertoire Sirene ni qu'il est "
        "toujours en activité.",
    ],
    sections=[
        Section(
            "SIRET, SIREN, NIC",
            paragraphs=[
                "Le SIRET identifie un établissement : les 9 chiffres du "
                '<a href="https://www.insee.fr/fr/metadonnee/definition/c1898">'
                "SIREN défini par l'INSEE</a> (l'entreprise, vérifiable "
                'séparément avec l\'outil pour <a href="/outils/verifier-un-siren">'
                "vérifier un SIREN</a>) suivis des 5 chiffres du NIC "
                "(l'établissement). Une même entreprise a autant de SIRET que "
                "de sites.",
            ],
        ),
        Section(
            "Ce que ce contrôle prouve",
            paragraphs=[
                "Que le numéro est bien formé : le dernier chiffre est une clé "
                "de Luhn calculée sur les treize autres. Une faute de frappe ou "
                "un numéro inventé échouent.",
            ],
        ),
        Section(
            "Ce qu'il ne prouve pas",
            paragraphs=[
                "Que l'entreprise existe, qu'elle est active, ou qu'elle porte "
                "le nom indiqué sur le document. Pour cela il faut interroger le "
                'registre : l\'<a href="https://annuaire-entreprises.data.gouv.fr/">'
                "Annuaire des entreprises</a> (gratuit, officiel) donne la raison "
                "sociale, l'adresse et l'état de l'établissement. trustyfile "
                "effectue cette interrogation automatiquement lors de l'analyse "
                "d'un document.",
            ],
            bullets=[
                '<a href="/guides/verifier-une-facture-falsifiee">Vérifier une '
                "facture falsifiée</a> : recouper le SIRET, le numéro de TVA, "
                "l'IBAN et les traces d'édition du PDF.",
                '<a href="/guides/verifier-un-extrait-kbis">Vérifier un extrait '
                "Kbis</a> : confirmer l'immatriculation et l'activité réelle "
                "de l'entreprise.",
            ],
        ),
        Section(
            "L'exception La Poste",
            paragraphs=[
                "La Poste (SIREN 356 000 000) compte tant d'établissements que "
                "l'INSEE lui a attribué sa propre règle : seul le siège "
                "(356 000 000 00048) suit la formule de Luhn ; pour tout autre "
                "SIRET de La Poste, la somme des 14 chiffres doit être un "
                "multiple de 5. Un vérificateur qui l'ignore déclare fausses "
                "toutes les factures de La Poste.",
            ],
        ),
        Section(
            "La formule de Luhn",
            bullets=[
                "Doubler un chiffre sur deux, en commençant par le premier.",
                "Si un chiffre doublé dépasse 9, lui retirer 9.",
                "Additionner les 14 chiffres obtenus.",
                "Le total doit être un multiple de 10.",
            ],
        ),
    ],
    faq=[
        (
            "Comment est structuré un numéro SIRET de 14 chiffres ?",
            "Un numéro SIRET comporte 14 chiffres attribués par l'INSEE en "
            "deux blocs successifs. Les 9 premiers chiffres forment le SIREN, "
            "qui identifie l'entreprise et reste identique toute sa vie, "
            "tandis que les 5 derniers chiffres constituent le NIC (numéro "
            "interne de classement), composé de quatre chiffres de site et "
            "d'une clé.",
        ),
        (
            "Pourquoi les SIRET de La Poste ne suivent-ils pas tous la formule de Luhn ?",
            "Avec quatre chiffres de classement et une clé de Luhn, un SIREN "
            "standard ne peut numéroter que 10 000 établissements. La Poste "
            "(SIREN 356 000 000) dépassant cette capacité, l'INSEE valide ses "
            "établissements lorsque la somme des 14 chiffres est un multiple "
            "de 5, tandis que le siège (356 000 000 00048) suit Luhn.",
        ),
        (
            "Comment vérifier gratuitement si un établissement SIRET est toujours actif ?",
            "La formule de Luhn ne renseigne pas sur l'état administratif d'un "
            "établissement. Pour savoir gratuitement s'il est actif ou fermé, "
            "recherchez son SIRET sur le portail officiel "
            "annuaire-entreprises.data.gouv.fr, alimenté par la base Sirene de "
            "l'INSEE, puis vérifiez que la raison sociale et l'adresse "
            "correspondent au document.",
        ),
    ],
)

EN = Tool(
    slug="siret-checker",
    guides=["how-to-spot-a-tampered-invoice", "how-to-verify-a-kbis-extract", "how-to-verify-an-urssaf-vigilance-certificate"],
    kind="siret",
    counterpart="verifier-un-siret",
    modified="2026-12-30",
    title="SIRET checker: Luhn check digit and the La Poste rule",
    description=(
        "Free SIRET checker: validates the 14-digit French establishment "
        "number with the Luhn formula, including the rule for La Poste "
        "establishments. Runs locally."
    ),
    heading="Check a SIRET",
    intro=(
        "Paste a SIRET: the tool validates its 14 digits with the Luhn formula "
        "and applies the special rule for La Poste establishments. The number "
        "stays in your browser."
    ),
    placeholder="552 081 317 66522",
    key_points=[
        "The checker validates all 14 digits of a French SIRET number "
        "(9-digit SIREN plus 5-digit NIC) using the Luhn algorithm, including "
        "the digit-sum multiple-of-5 exception for La Poste establishments.",
        "Everything runs locally in your browser with zero network requests: "
        "the identifier you enter is sent nowhere.",
        "A valid SIRET check digit proves only that the 14 digits are "
        "well-formed, not that the establishment is registered with INSEE or "
        "currently active.",
    ],
    sections=[
        Section(
            "SIRET, SIREN, NIC",
            paragraphs=[
                "A SIRET identifies an establishment: the 9 digits of the "
                '<a href="https://www.insee.fr/fr/metadonnee/definition/c1898">'
                "SIREN defined by INSEE</a> (the company, which you can also "
                'validate with the <a href="/en/tools/siren-checker">SIREN '
                "checker</a>) followed by the 5 digits of the NIC (the site). "
                "One company has as many SIRETs as it has sites.",
            ],
        ),
        Section(
            "What this check proves",
            paragraphs=[
                "That the number is well-formed: the last digit is a Luhn check "
                "digit computed from the other thirteen. A typo or a made-up "
                "number fails.",
            ],
        ),
        Section(
            "What it does not prove",
            paragraphs=[
                "That the company exists, is active, or bears the name printed "
                "on the document. For that you need the registry: the official, "
                'free <a href="https://annuaire-entreprises.data.gouv.fr/">Annuaire '
                "des entreprises</a> returns the legal name, address and status "
                "of the establishment. trustyfile queries it automatically while "
                "analysing a document.",
            ],
            bullets=[
                '<a href="/en/guides/how-to-spot-a-tampered-invoice">How to spot '
                "a tampered invoice</a>: cross-checking the SIRET, VAT number, "
                "IBAN and PDF structure.",
                '<a href="/en/guides/how-to-verify-a-kbis-extract">How to verify '
                "a Kbis extract</a>: confirming company registration and active "
                "status.",
            ],
        ),
        Section(
            "The La Poste exception",
            paragraphs=[
                "La Poste (SIREN 356 000 000) has so many establishments that "
                "INSEE gave it a rule of its own: only the head office "
                "(356 000 000 00048) follows Luhn; for any other La Poste SIRET "
                "the sum of the 14 digits must be a multiple of 5. A checker "
                "that ignores this calls every La Poste invoice a forgery.",
            ],
        ),
        Section(
            "The Luhn formula",
            bullets=[
                "Double every other digit, starting with the first.",
                "If a doubled digit exceeds 9, subtract 9.",
                "Add up the 14 resulting digits.",
                "The total must be a multiple of 10.",
            ],
        ),
    ],
    faq=[
        (
            "How is a 14-digit French SIRET number structured?",
            "A 14-digit SIRET combines two blocks assigned by INSEE: the first "
            "9 digits are the SIREN, which identifies the legal business "
            "entity throughout its lifetime, and the final 5 digits are the "
            "NIC (internal classification number), made up of a four-digit "
            "site sequence number followed by one check digit.",
        ),
        (
            "Why do La Poste SIRET numbers use a multiple-of-5 rule instead of Luhn?",
            "A standard 5-digit NIC reserves one digit for the Luhn check "
            "digit, capping any company at 10,000 establishments. Because La "
            "Poste (SIREN 356 000 000) operates more post offices and sites "
            "than that limit allows, INSEE validates its establishments "
            "whenever the sum of all 14 digits is a multiple of 5.",
        ),
        (
            "How can I check whether a SIRET establishment is still active?",
            "Checksum validation cannot tell you whether a business site has "
            "closed or moved. Look up the 14-digit SIRET for free on the "
            "official French government directory "
            "annuaire-entreprises.data.gouv.fr, which queries the INSEE Sirene "
            "register directly and displays the establishment's legal name, "
            "street address and active or closed status.",
        ),
    ],
)
