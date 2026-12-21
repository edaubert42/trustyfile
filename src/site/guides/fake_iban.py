"""The fake iban guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="detecter-un-faux-rib",
    audience="business",
    modified="2026-12-14",
    counterpart="how-to-spot-a-fake-iban",
    tools=["verifier-un-iban"],
    title="Détecter un faux RIB ou un IBAN falsifié",
    description=(
        "La fraude au faux RIB détourne les virements vers l'escroc. Clé IBAN, "
        "cohérence bancaire, traces de retouche : comment vérifier un RIB reçu "
        "par e-mail."
    ),
    heading="Comment détecter un faux RIB",
    intro=(
        "La fraude au faux RIB est l'une des plus coûteuses qui soient : "
        "un fournisseur annonce un « changement de coordonnées "
        "bancaires », le virement part vers le compte de l'escroc, et "
        "l'on s'en aperçoit des semaines plus tard, quand le vrai "
        "fournisseur relance. Le document envoyé est souvent authentique "
        "à un détail près : l'IBAN."
    ),
    key_points=[
        (
            "La fraude au faux RIB remplace l'IBAN d'un document authentique pour "
            "détourner un virement vers le compte de l'escroc."
        ),
        (
            "Une clé IBAN fausse (modulo 97) condamne le document ; une clé valide "
            "ne l'innocente pas, car les fraudeurs ouvrent de vrais comptes."
        ),
        (
            "Le code banque de l'IBAN, le BIC et la banque affichée sur le RIB "
            "doivent désigner le même établissement."
        ),
        (
            "Tout changement de coordonnées bancaires se confirme par téléphone, "
            "sur un numéro que vous possédiez déjà."
        ),
    ],
    sections=[
        Section(
            heading="Comprendre le scénario",
            paragraphs=[
                "L'attaque prend trois formes principales : un e-mail "
                "imitant le fournisseur avec un RIB frauduleux en pièce "
                "jointe ; une boîte mail réellement compromise, d'où part "
                "un message parfaitement crédible ; ou une facture "
                "authentique interceptée puis renvoyée avec le seul IBAN "
                "modifié.",
                "Dans les trois cas, le fichier joint est le point de "
                "contrôle : c'est souvent un vrai document dont un seul "
                "champ a été retouché, et cette retouche localisée est "
                "détectable.",
            ],
        ),
        Section(
            heading="Vérifier la clé de contrôle de l'IBAN",
            paragraphs=[
                "Un IBAN embarque sa propre somme de contrôle : les deux "
                "chiffres après « FR » se calculent à partir du reste du "
                "numéro (modulo 97), sans réseau ni base de données. Un "
                "IBAN modifié à la main — un chiffre changé pour "
                "ressembler à l'original — échoue presque toujours ce "
                "test. La clé RIB, en fin de numéro, offre le même "
                "contrôle au format français.",
                "Attention au sens de ce test : une clé <em>fausse</em> "
                "condamne le document, mais une clé <em>valide</em> ne "
                "l'innocente pas. Les fraudeurs ouvrent de vrais comptes, "
                "avec de vrais IBAN parfaitement valides.",
            ],
        ),
        Section(
            heading="Confronter l'IBAN à la banque affichée",
            paragraphs=[
                "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement/rib-iban-bic\">Dans un IBAN français</a>, les cinq chiffres qui suivent la "
                "clé identifient la banque, les cinq suivants le guichet. "
                "Un RIB qui affiche le logo d'une banque mais dont le "
                "code établissement appartient à une autre — souvent un "
                "établissement de paiement en ligne — se contredit "
                "lui-même. Le BIC, quand il est imprimé, doit désigner le "
                "même établissement.",
                "Un IBAN étranger pour un fournisseur français n'est pas "
                "une preuve de fraude, mais c'est un signal qui justifie "
                "à lui seul une vérification téléphonique.",
            ],
        ),
        Section(
            heading="Chercher la retouche dans le fichier",
            paragraphs=[
                "Quand le RIB frauduleux est une facture ou un RIB "
                "authentique modifié, les indices sont ceux décrits dans "
                "<a href=\"/guides/verifier-une-facture-falsifiee\">le "
                "guide sur les factures falsifiées</a> — concentrés sur "
                "la ligne de l'IBAN :",
            ],
            bullets=[
                "Un <strong>changement de police</strong> au milieu de la "
                "ligne des coordonnées bancaires.",
                "Un <strong>rectangle blanc</strong> recouvrant l'ancien "
                "IBAN, le nouveau écrit par-dessus — l'ancien numéro est "
                "souvent encore présent sous le cache.",
                "Une <strong>révision du PDF</strong> où l'IBAN change "
                "d'une version à l'autre : l'un des rares indices proches "
                "de la preuve.",
                "Des <strong>métadonnées d'éditeur PDF</strong> sur un "
                "document censé sortir d'une chaîne de facturation "
                "automatisée.",
            ],
        ),
        Section(
            heading="Le rappel téléphonique reste la règle",
            paragraphs=[
                "Depuis le 9 octobre 2025, les banques de la zone euro doivent "
                "vérifier la concordance entre le nom du bénéficiaire et "
                "l'IBAN au moment du virement (« vérification du "
                "bénéficiaire »). C'est un filet supplémentaire, pas une "
                "raison de baisser la garde : l'alerte arrive au moment "
                "du paiement, pas au moment où la décision se prend.",
                "La règle d'or ne change pas : tout changement de "
                "coordonnées bancaires se confirme par téléphone, sur un "
                "numéro que vous possédiez déjà — jamais celui du message "
                "qui annonce le changement, ni celui imprimé sur le RIB "
                "suspect.",
            ],
        ),
    ],
    faq=[
        (
            "Comment savoir si un RIB est faux ?",
            "Vérifiez la clé de l'IBAN, la cohérence entre code banque, BIC et "
            "banque affichée, et les traces de retouche sur la ligne de l'IBAN "
            "dans le PDF. Confirmez ensuite par téléphone auprès du "
            "fournisseur, sur un numéro que vous connaissez déjà.",
        ),
        (
            "Un IBAN valide prouve-t-il que le RIB est authentique ?",
            "Non. La clé de contrôle prouve seulement que le numéro est bien "
            "formé. Un fraudeur peut fournir l'IBAN valide d'un compte qu'il a "
            "ouvert ; seul le rappel du fournisseur établit à qui appartient le "
            "compte.",
        ),
        (
            "La vérification du bénéficiaire par la banque suffit-elle ?",
            "Non. Depuis le 9 octobre 2025, les banques de la zone euro "
            "comparent le nom du bénéficiaire et l'IBAN au moment du virement. "
            "C'est un filet supplémentaire, mais l'alerte arrive au paiement, "
            "pas quand la décision de changer de RIB se prend.",
        ),
    ],
)

EN = Guide(
    slug="how-to-spot-a-fake-iban",
    audience="business",
    modified="2026-12-14",
    counterpart="detecter-un-faux-rib",
    tools=["iban-checker"],
    title="How to spot a fake IBAN on an invoice",
    description=(
        "Payment redirection fraud swaps the bank details on a real invoice. "
        "IBAN checksum, bank-code consistency, PDF tampering traces: how to "
        "check emailed details."
    ),
    heading="How to spot fake bank details",
    intro=(
        "Payment redirection fraud is among the most expensive there "
        "is: a supplier announces \"new bank details\", the transfer "
        "goes to the fraudster's account, and nobody notices until the "
        "real supplier chases the unpaid invoice weeks later. The "
        "attached document is often genuine in every detail but one: "
        "the IBAN."
    ),
    key_points=[
        (
            "Fake bank-detail fraud swaps the IBAN on a genuine document to "
            "redirect a payment to the fraudster's account."
        ),
        (
            "A wrong IBAN checksum (mod 97) condemns the document; a valid one does "
            "not clear it, because fraudsters open real accounts."
        ),
        (
            "The bank code inside the IBAN, the BIC and the bank shown on the "
            "document must all point to the same institution."
        ),
        (
            "Any change of bank details is confirmed by phone, on a number you "
            "already had."
        ),
    ],
    sections=[
        Section(
            heading="Understand the scenario",
            paragraphs=[
                "The attack takes three main forms: an email imitating "
                "the supplier with a fraudulent bank-details document "
                "attached; a genuinely compromised mailbox, from which a "
                "perfectly credible message is sent; or an authentic "
                "invoice intercepted and re-sent with only the IBAN "
                "changed.",
                "In all three cases the attachment is the control point: "
                "it is often a real document with a single edited field, "
                "and that localised edit is detectable.",
            ],
        ),
        Section(
            heading="Verify the IBAN checksum",
            paragraphs=[
                "An IBAN carries its own checksum: the two digits after "
                "the country code are computed from the rest of the "
                "number (modulo 97), offline, with no database needed. A "
                "hand-edited IBAN — one digit changed to resemble the "
                "original — almost always fails this test.",
                "Mind what the test means: a <em>wrong</em> checksum "
                "condemns the document, but a <em>valid</em> one does "
                "not clear it. Fraudsters open real accounts, with real, "
                "perfectly valid IBANs.",
            ],
        ),
        Section(
            heading="Match the IBAN against the displayed bank",
            paragraphs=[
                "The digits at the start of the account portion identify "
                "the bank (<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement/rib-iban-bic\">in a French IBAN</a>, the five digits after the "
                "check digits). A document showing one bank's logo while "
                "the bank code belongs to another — often an online "
                "payment institution — contradicts itself. The BIC, when "
                "printed, must name the same institution.",
                "A foreign IBAN for a domestic supplier is not proof of "
                "fraud, but it is a signal that alone justifies a phone "
                "check.",
            ],
        ),
        Section(
            heading="Look for the edit in the file",
            paragraphs=[
                "When the fraudulent document is a genuine invoice or "
                "bank-details sheet that was modified, the evidence is "
                "the same as in "
                "<a href=\"/en/guides/how-to-spot-a-tampered-invoice\">"
                "the tampered-invoice guide</a> — concentrated on the "
                "IBAN line:",
            ],
            bullets=[
                "A <strong>font change</strong> in the middle of the "
                "bank-details line.",
                "A <strong>white rectangle</strong> covering the old "
                "IBAN with the new one typed on top — the old number is "
                "often still present underneath.",
                "A <strong>PDF revision</strong> in which the IBAN "
                "differs from one version to the next: one of the few "
                "pieces of evidence close to proof.",
                "<strong>PDF-editor metadata</strong> on a document "
                "supposedly produced by an automated billing pipeline.",
            ],
        ),
        Section(
            heading="The phone call remains the rule",
            paragraphs=[
                "Since 9 October 2025, euro-area banks must check that the "
                "beneficiary name matches the IBAN at transfer time "
                "(verification of payee). That is an extra net, not a "
                "reason to relax: the alert comes when the payment is "
                "made, not when the decision is taken.",
                "The golden rule does not change: any change of bank "
                "details is confirmed by phone, on a number you already "
                "had — never the one in the message announcing the "
                "change, nor the one printed on the suspicious "
                "document.",
            ],
        ),
    ],
    faq=[
        (
            "How can I tell if an IBAN on an invoice is fake?",
            "Check the IBAN checksum, the consistency between bank code, BIC "
            "and displayed bank, and the editing traces on the IBAN line in the "
            "PDF. Then confirm by phone with the supplier, on a number you "
            "already know.",
        ),
        (
            "Does a valid IBAN prove the bank details are genuine?",
            "No. The checksum only proves the number is well formed. A "
            "fraudster can supply the valid IBAN of an account they opened; "
            "only calling the supplier establishes who owns the account.",
        ),
        (
            "Is the bank's payee name check enough?",
            "No. Since 9 October 2025, euro-area banks compare the payee name "
            "with the IBAN when a transfer is made. It is an extra safety net, "
            "but the alert comes at payment time, not when the decision to "
            "change bank details is taken.",
        ),
    ],
)
