"""The kbis guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-un-extrait-kbis",
    audience="business",
    document_type="attestation",
    counterpart="how-to-verify-a-kbis-extract",
    published="2026-09-03",
    modified="2026-12-30",
    tools=["verifier-un-siret", "verifier-un-siren", "verifier-un-numero-de-tva"],
    title="Vérifier un extrait Kbis : authenticité et cohérence",
    description=(
        "Confronter un Kbis au registre (SIREN, dirigeants, siège, état de la "
        "société), repérer un faux dans le PDF, et savoir ce qu'un Kbis "
        "authentique ne prouve pas."
    ),
    heading="Comment vérifier un extrait Kbis",
    intro=(
        "L'extrait Kbis est la « carte d'identité » d'une société "
        "commerciale : il atteste de son immatriculation au registre du "
        "commerce et des sociétés (RCS) et résume ses informations légales. "
        "On l'exige d'un nouveau fournisseur, d'un sous-traitant, d'un "
        "locataire professionnel, d'un client en compte. C'est aussi l'un des "
        "documents les plus faciles à falsifier : un PDF, un modèle que tout "
        "le monde connaît, et une lecture souvent rapide. La bonne nouvelle : "
        "tout ce qu'il contient se vérifie dans des registres publics, "
        "gratuitement."
    ),
    key_points=[
        (
            "Un extrait Kbis se vérifie gratuitement en le comparant ligne à ligne "
            "à l'Annuaire des entreprises, à Infogreffe et au BODACC."
        ),
        (
            "Une clé SIREN fausse (formule de Luhn), un greffe incohérent avec le "
            "siège ou des dates impossibles trahissent un faux Kbis."
        ),
        (
            "Un micro-entrepreneur, un artisan ou un professionnel libéral n'a pas "
            "de Kbis : un « Kbis » présenté par un auto-entrepreneur est un signal "
            "d'alerte."
        ),
        (
            "Un Kbis authentique prouve qu'une société existe, pas que la personne "
            "qui l'envoie la représente."
        ),
    ],
    sections=[
        Section(
            heading="Ce que contient un Kbis, et ce qu'il n'est pas",
            paragraphs=[
                "<a href=\"https://entreprendre.service-public.gouv.fr/vosdroits/F21000\">Un extrait Kbis mentionne</a> la dénomination, la forme juridique, "
                "le capital, l'adresse du siège, le numéro d'identification "
                "(SIREN) et le greffe d'immatriculation (« RCS » suivi de la "
                "ville), le code APE, la date d'immatriculation, la durée de la "
                "société, son activité, l'identité et la date de naissance des "
                "dirigeants, et le cas échéant les procédures collectives en "
                "cours (sauvegarde, redressement, liquidation). Il est délivré "
                "par le greffe du tribunal de commerce, en ligne via Infogreffe, "
                "et daté du jour de sa délivrance : c'est une photographie, "
                "d'où l'usage d'exiger un extrait de moins de trois mois.",
                "Deux confusions fréquentes. L'« extrait K » est l'équivalent "
                "pour un commerçant personne physique. Et un micro-entrepreneur, "
                "un artisan ou un professionnel libéral n'a <em>pas</em> de "
                "Kbis : il justifie de son existence par un avis de situation au "
                "répertoire SIRENE (INSEE) ou un extrait d'immatriculation au "
                "Registre national des entreprises (INPI). Un « Kbis » présenté "
                "par un auto-entrepreneur est, à lui seul, un signal d'alerte.",
            ],
        ),
        Section(
            heading="Confronter le document au registre",
            paragraphs=[
                "C'est le contrôle qui compte, et il est gratuit. L'<a "
                "href=\"https://annuaire-entreprises.data.gouv.fr\">Annuaire des "
                "entreprises</a> (service public) agrège les données de l'INSEE, "
                "de l'INPI et des greffes : état administratif (active ou "
                "cessée), siège, dirigeants, établissements, date de création. "
                "Infogreffe donne la fiche du RCS et délivre l'extrait officiel ; "
                "le <a href=\"https://www.bodacc.fr\">BODACC</a> publie les annonces légales : immatriculation, "
                "modifications, procédures collectives, radiation.",
                "Reprenez le Kbis ligne à ligne et comparez : même SIREN, même "
                "dénomination, même forme, même siège, mêmes dirigeants, même "
                "date d'immatriculation, même greffe. Un dirigeant absent du "
                "registre, une adresse différente, une société « active » sur le "
                "papier mais radiée ou en liquidation dans le registre : chacun "
                "de ces écarts vaut refus jusqu'à explication. Une modification "
                "toute récente peut ne pas être encore publiée : demandez alors "
                "le récépissé du greffe, pas un nouveau Kbis.",
            ],
        ),
        Section(
            heading="Les indices d'un faux dans le document lui-même",
            paragraphs=[
                "Avant même d'ouvrir le registre, le fichier peut se trahir :",
            ],
            bullets=[
                "Un <strong>SIREN dont la clé est fausse</strong> : les neuf "
                "chiffres obéissent à la formule de Luhn (vérifiable avec le "
                '<a href="/outils/verifier-un-siren">vérificateur de SIREN</a>) ; '
                "un numéro inventé ou modifié échoue presque toujours à ce test.",
                "Un <strong>greffe incohérent avec le siège</strong> : une "
                "société immatriculée « RCS Paris » dont le siège est à Lyon. "
                "Les transferts de siège existent, mais le décalage doit "
                "s'expliquer.",
                "Des <strong>dates impossibles</strong> : immatriculation "
                "postérieure à la date de délivrance, dirigeant né après la "
                "création, extrait « de moins de trois mois » daté de l'an "
                "dernier.",
                "Une <strong>mise en page approximative</strong> : police qui "
                "change au milieu d'une ligne, alignements irréguliers, "
                "rectangle blanc sous un champ. Le guide "
                "<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">sur les PDF "
                "modifiés</a> explique comment les révisions et les objets "
                "fantômes trahissent la retouche.",
                "Des <strong>métadonnées d'éditeur PDF</strong> ou de "
                "convertisseur en ligne sur un document censé sortir de la chaîne "
                "du greffe.",
            ],
        ),
        Section(
            heading="Ce qu'un Kbis authentique ne prouve pas",
            paragraphs=[
                "Un Kbis authentique prouve qu'une société existe. Il ne prouve "
                "pas que la personne qui vous l'envoie la représente. Les "
                "usurpations d'identité de sociétés réelles, les sociétés "
                "dormantes rachetées pour servir de façade et les « sociétés "
                "éphémères » créées pour quelques mois d'escroquerie présentent "
                "toutes un Kbis parfaitement valide.",
                "Vérifiez donc aussi que votre interlocuteur figure parmi les "
                "dirigeants (ou dispose d'un mandat), que le domaine de son "
                "adresse e-mail est bien celui de l'entreprise, et que la "
                "société n'est ni radiée ni en procédure collective. Une "
                "immatriculation de quelques mois, un capital symbolique et une "
                "première commande importante forment un ensemble qui justifie "
                "des garanties supplémentaires.",
            ],
        ),
        Section(
            heading="Vérifier l'ensemble du dossier",
            paragraphs=[
                "Le Kbis n'arrive jamais seul. Il faut aussi contrôler "
                '<a href="/guides/detecter-un-faux-rib">le RIB</a>, qui doit '
                "être au nom exact de la dénomination ; la facture doit porter "
                "un SIRET dont les neuf premiers chiffres sont le SIREN du Kbis "
                "et un numéro de TVA intracommunautaire cohérent avec lui "
                "(vérifiable sur le portail européen <a href=\"https://ec.europa.eu/taxation_customs/vies/\">VIES</a>) ; "
                "pour la sous-traitance, "
                '<a href="/guides/verifier-une-attestation-de-vigilance-urssaf">l\'attestation de vigilance Urssaf</a> '
                "complète l'obligation légale. Toute incohérence entre ces "
                "pièces pèse plus lourd que la qualité de chacune prise "
                "isolément.",
                "trustyfile fait ces recoupements sur les PDF que vous déposez : "
                "clés SIREN, SIRET et TVA, existence de l'entreprise auprès de "
                "l'INSEE, et traces de retouche dans le fichier. La confrontation "
                "au registre, elle, reste un geste que rien ne remplace.",
            ],
        ),
    ],
    faq=[
        (
            "Comment vérifier qu'un Kbis est authentique ?",
            "Recherchez le numéro SIREN gratuitement sur l'Annuaire des "
            "entreprises ou Infogreffe, puis comparez ligne à ligne la "
            "dénomination sociale, l'adresse du siège, l'identité des "
            "dirigeants, le greffe d'immatriculation et l'absence de "
            "procédure collective au BODACC. Tout écart entre le PDF et le "
            "registre impose de suspendre le dossier.",
        ),
        (
            "Pourquoi exiger un Kbis de moins de trois mois ?",
            "Un extrait Kbis n'a pas de durée légale de validité fixe, mais "
            "il reflète uniquement l'état du registre du commerce au jour "
            "précis de sa délivrance. Exiger un extrait daté de moins de "
            "trois mois permet de vérifier que les dirigeants, le siège et "
            "la solvabilité n'ont pas changé récemment.",
        ),
        (
            "Comment vérifier une entreprise qui n'a pas de Kbis ?",
            "Les micro-entrepreneurs, artisans non commerçants et professions "
            "libérales ne sont pas inscrits au RCS et ne disposent donc pas "
            "d'extrait Kbis. Demandez-leur un avis de situation au répertoire "
            "SIRENE de l'INSEE ou un extrait du Registre national des "
            "entreprises (INPI), puis vérifiez leur SIREN sur l'Annuaire des "
            "entreprises.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-kbis-extract",
    audience="business",
    document_type="attestation",
    counterpart="verifier-un-extrait-kbis",
    published="2026-09-03",
    modified="2026-12-30",
    tools=["siret-checker", "siren-checker", "vat-number-checker"],
    title="How to verify a Kbis extract (French company registration)",
    description=(
        "Check a Kbis against the public registers (SIREN, directors, "
        "registered office, company status), spot a forged PDF, and know "
        "what a genuine Kbis does not prove."
    ),
    heading="How to verify a Kbis extract",
    intro=(
        "The Kbis extract is the \"identity card\" of a French commercial "
        "company: it certifies its registration in the trade and companies "
        "register (RCS) and summarises its legal particulars. It is asked of "
        "any new supplier, subcontractor, business tenant or trade-credit "
        "customer. It is also one of the easiest documents to forge: a PDF, "
        "a layout everyone knows, and a reading that is often quick. The good "
        "news: everything it contains can be checked in public registers, "
        "for free."
    ),
    key_points=[
        (
            "A Kbis extract is verified for free by comparing it line by line with "
            "the Annuaire des entreprises, Infogreffe and the BODACC."
        ),
        (
            "A wrong SIREN check digit (Luhn formula), a registry inconsistent with "
            "the registered office or impossible dates give away a forged Kbis."
        ),
        (
            "Sole traders, craftspeople and liberal professionals have no Kbis: a "
            "\"Kbis\" from a micro-entrepreneur is a warning sign."
        ),
        (
            "A genuine Kbis proves a company exists, not that the person sending it "
            "represents the company."
        ),
    ],
    sections=[
        Section(
            heading="What a Kbis contains, and what it is not",
            paragraphs=[
                "<a href=\"https://entreprendre.service-public.gouv.fr/vosdroits/F21000?lang=en\">A Kbis states</a> the company name, legal form, share capital, "
                "registered office address, identification number (SIREN) and "
                "registering court (\"RCS\" followed by a city), APE activity "
                "code, registration date, duration, activity, the identity and "
                "date of birth of its directors, and any ongoing insolvency "
                "proceedings (safeguard, receivership, liquidation). It is "
                "issued by the clerk of the commercial court, online through "
                "Infogreffe, and dated the day it is issued: it is a snapshot, "
                "hence the custom of demanding one less than three months old.",
                "Two frequent confusions. The \"extrait K\" is the equivalent for "
                "a sole trader. And a micro-entrepreneur, a craftsperson or a "
                "liberal professional has <em>no</em> Kbis: they prove their "
                "existence with a SIRENE status notice (INSEE) or an extract "
                "from the National Business Register (INPI). A \"Kbis\" "
                "presented by a micro-entrepreneur is, by itself, a warning "
                "sign.",
            ],
        ),
        Section(
            heading="Check the document against the register",
            paragraphs=[
                "This is the check that matters, and it is free. The official "
                "<a href=\"https://annuaire-entreprises.data.gouv.fr\">Annuaire "
                "des entreprises</a> aggregates data from INSEE, INPI and the "
                "court clerks: administrative status (active or ceased), "
                "registered office, directors, establishments, creation date. "
                "Infogreffe shows the RCS record and issues the official "
                "extract; the <a href=\"https://www.bodacc.fr\">BODACC</a> publishes legal notices: registration, "
                "amendments, insolvency proceedings, deregistration.",
                "Go through the Kbis line by line and compare: same SIREN, same "
                "name, same legal form, same office, same directors, same "
                "registration date, same court. A director missing from the "
                "register, a different address, a company \"active\" on paper "
                "but struck off or in liquidation in the register: each of these "
                "gaps means refusal until explained. A very recent amendment may "
                "not be published yet; in that case ask for the court's filing receipt, "
                "not for another Kbis.",
            ],
        ),
        Section(
            heading="Signs of a forgery in the document itself",
            paragraphs=[
                "Before you even open the register, the file can give itself "
                "away:",
            ],
            bullets=[
                "A <strong>SIREN with a wrong check digit</strong>: the nine "
                "digits follow the Luhn formula (testable in our "
                '<a href="/en/tools/siren-checker">SIREN checker</a>); '
                "an invented or altered number almost always fails it.",
                "A <strong>court inconsistent with the office</strong>: a company "
                "registered \"RCS Paris\" whose office is in Lyon. Office "
                "transfers happen, but the gap must be explained.",
                "<strong>Impossible dates</strong>: registration later than the "
                "issue date, a director born after the company was created, an "
                "extract \"less than three months old\" dated last year.",
                "<strong>Sloppy layout</strong>: a font that changes mid-line, "
                "uneven alignment, a white rectangle under a field. The guide "
                "<a href=\"/en/guides/how-to-tell-if-a-pdf-was-modified\">on "
                "modified PDFs</a> explains how revisions and ghost objects "
                "betray editing.",
                "<strong>PDF-editor or online-converter metadata</strong> on a "
                "document supposedly produced by the court clerk's system.",
            ],
        ),
        Section(
            heading="What a genuine Kbis does not prove",
            paragraphs=[
                "A genuine Kbis proves that a company exists. It does not prove "
                "that the person sending it represents that company. "
                "Impersonation of real companies, dormant companies bought as a "
                "front, and short-lived companies created for a few months of "
                "fraud all come with a perfectly valid Kbis.",
                "So also check that your contact is among the directors (or "
                "holds a mandate), that their e-mail domain is the company's, "
                "and that the company is neither struck off nor in insolvency "
                "proceedings. A registration a few months old, a token share "
                "capital and a large first order together justify additional "
                "guarantees.",
            ],
        ),
        Section(
            heading="Check the whole file",
            paragraphs=[
                "A Kbis never comes alone. You should also check "
                '<a href="/en/guides/how-to-spot-a-fake-iban">the bank-detail document</a>, '
                "which must be in the exact company name; the invoice must "
                "carry a SIRET whose first nine digits are the Kbis SIREN and "
                "an intra-EU VAT number consistent with it (verifiable on the "
                "European Commission's <a href=\"https://ec.europa.eu/taxation_customs/vies/\">VIES portal</a>); "
                "for subcontracting, "
                '<a href="/en/guides/how-to-verify-an-urssaf-vigilance-certificate">the URSSAF vigilance certificate</a> '
                "completes the statutory due-diligence file. Any inconsistency "
                "between these documents weighs more than the quality of each "
                "taken alone.",
                "trustyfile runs these cross-checks on the PDFs you upload: "
                "SIREN, SIRET and VAT check digits, the company's existence in "
                "the INSEE register, and traces of editing in the file. "
                "Comparing with the register itself remains a step nothing "
                "replaces.",
            ],
        ),
    ],
    faq=[
        (
            "How do I check that a Kbis is genuine?",
            "Look up the nine-digit SIREN number for free on the French "
            "Annuaire des entreprises or Infogreffe, then compare the company "
            "name, registered office address, listed directors, registering "
            "commercial court and BODACC insolvency notices line by line. Any "
            "discrepancy between the PDF and the public register warrants "
            "holding the onboarding.",
        ),
        (
            "Why ask for a Kbis less than three months old?",
            "A Kbis extract has no fixed statutory expiry date, because it is "
            "simply an official snapshot of the commercial register on the "
            "exact day it was issued. Requesting an extract issued within the "
            "past three months ensures that directors, registered address and "
            "solvency status remain up to date.",
        ),
        (
            "How do I check a French business that has no Kbis?",
            "French micro-entrepreneurs, non-commercial craftspeople and "
            "liberal professionals are not registered with the commercial "
            "court and therefore never receive a Kbis extract. Ask them for "
            "an INSEE SIRENE status notice or an INPI National Business "
            "Register extract instead, and verify their SIREN on the Annuaire "
            "des entreprises.",
        ),
    ],
)
