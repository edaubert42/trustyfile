"""The fake iban guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="detecter-un-faux-rib",
    audience="business",
    document_type="invoice",
    modified="2026-12-30",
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
                "modifié. C'est le cœur de "
                '<a href="/guides/fraude-au-faux-fournisseur-changement-de-rib">la fraude au faux fournisseur</a>.',
                "Dans les trois cas, le fichier joint est le point de "
                "contrôle : c'est souvent un vrai document dont un seul "
                "champ a été retouché, et cette retouche localisée est "
                "détectable.",
            ],
        ),
        Section(
            heading="Vérifier la clé de contrôle de l'IBAN",
            paragraphs=[
                "Selon la <a href=\"https://www.iso.org/standard/81090.html\">norme ISO 13616</a>, "
                "un IBAN embarque sa propre somme de contrôle : les deux "
                "chiffres après « FR » se calculent à partir du reste du "
                "numéro (modulo 97), sans réseau ni base de données, par "
                'exemple avec notre <a href="/outils/verifier-un-iban">vérificateur d\'IBAN</a>. '
                "Un IBAN modifié à la main — un chiffre changé pour "
                "ressembler à l'original — échoue presque toujours ce "
                "test. La <a href=\"/outils/calculer-une-cle-rib\">clé RIB</a>, "
                "en fin de numéro, offre le même contrôle au format français.",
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
                "Comme le rappelle <a href=\"https://www.cybermalveillance.gouv.fr/tous-nos-contenus/fiches-reflexes/fraude-au-faux-fournisseur\">Cybermalveillance.gouv.fr</a>, "
                "la règle d'or ne change pas : tout changement de "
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
            "Contrôlez d'abord la clé modulo 97 de l'IBAN et la clé RIB, "
            "vérifiez que le code banque et le code BIC désignent bien la "
            "banque dont le logo figure sur la page, puis cherchez des traces "
            "de retouche PDF sur la ligne du compte. Confirmez enfin par "
            "téléphone sur un numéro déjà connu.",
        ),
        (
            "Un IBAN valide prouve-t-il que le RIB est authentique ?",
            "Non, une clé IBAN valide prouve uniquement que la suite de "
            "chiffres respecte la norme ISO 13616 et ne comporte pas d'erreur "
            "de frappe. Les escrocs utilisent de vrais comptes ouverts à leur "
            "nom ou via des sociétés écrans : seul un contre-appel au "
            "fournisseur confirme l'identité du titulaire.",
        ),
        (
            "La vérification du bénéficiaire par la banque suffit-elle ?",
            "Non, la vérification du bénéficiaire imposée aux banques de la "
            "zone euro depuis le 9 octobre 2025 compare le nom saisi au "
            "titulaire de l'IBAN lors de l'ordre de virement, mais elle ne "
            "couvre pas les comptes hors zone euro ni les sociétés homonymes "
            "et n'intervient qu'au dernier instant.",
        ),
    ],
)

EN = Guide(
    slug="how-to-spot-a-fake-iban",
    audience="business",
    document_type="invoice",
    modified="2026-12-30",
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
                "changed. It is the core mechanism of "
                '<a href="/en/guides/supplier-bank-detail-change-fraud">supplier bank-detail change fraud</a>.',
                "In all three cases the attachment is the control point: "
                "it is often a real document with a single edited field, "
                "and that localised edit is detectable.",
            ],
        ),
        Section(
            heading="Verify the IBAN checksum",
            paragraphs=[
                "Under <a href=\"https://www.iso.org/standard/81090.html\">ISO 13616</a>, "
                "an IBAN carries its own checksum: the two digits after "
                "the country code are computed from the rest of the "
                "number (modulo 97), offline, with no database needed — "
                'for instance with our <a href="/en/tools/iban-checker">IBAN checker</a>. '
                "A hand-edited IBAN — one digit changed to resemble the "
                "original — almost always fails this test, as does a French "
                "account checked with the <a href=\"/en/tools/rib-key-calculator\">RIB key calculator</a>.",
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
                "As <a href=\"https://www.cybermalveillance.gouv.fr/tous-nos-contenus/fiches-reflexes/fraude-au-faux-fournisseur\">official French cyber-response guidance</a> "
                "stresses, the golden rule does not change: any change of "
                "bank details is confirmed by phone, on a number you "
                "already had — never the one in the message announcing the "
                "change, nor the one printed on the suspicious document.",
            ],
        ),
    ],
    faq=[
        (
            "How can I tell if an IBAN on an invoice is fake?",
            "Start by testing the modulo-97 IBAN check digits, verify that "
            "the embedded bank code and printed BIC both belong to the bank "
            "logo displayed on the sheet, and inspect the PDF for font swaps "
            "or covered text on the account line. Always finish by calling "
            "the supplier on a previously recorded phone number.",
        ),
        (
            "Does a valid IBAN prove the bank details are genuine?",
            "No, a valid IBAN checksum only proves that the string of "
            "characters follows ISO 13616 formatting rules without a typing "
            "mistake. Payment diversion fraudsters open real bank or "
            "e-money accounts with completely valid IBANs, so only a "
            "call-back to a known contact confirms who actually owns the "
            "destination account.",
        ),
        (
            "Is the bank's payee name check enough?",
            "No, the euro-area Verification of Payee check introduced on 9 "
            "October 2025 compares the beneficiary name with the IBAN holder "
            "at transfer execution, which adds a useful safety net, but it "
            "does not cover transfers outside the euro area, look-alike "
            "shell companies, or vendor master records updated without "
            "verification.",
        ),
    ],
)
