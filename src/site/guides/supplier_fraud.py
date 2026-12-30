"""The supplier fraud guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="fraude-au-faux-fournisseur-changement-de-rib",
    audience="business",
    document_type="invoice",
    counterpart="supplier-bank-detail-change-fraud",
    published="2026-09-03",
    modified="2026-12-30",
    tools=["verifier-un-iban", "verifier-un-siret"],
    title="Fraude au faux fournisseur : vérifier un changement de RIB",
    description=(
        "Un fournisseur annonce un nouveau RIB ? Le scénario de la fraude, les "
        "signaux d'alerte dans le message et le RIB, et la procédure à suivre "
        "avant de payer."
    ),
    heading="Fraude au faux fournisseur : que faire face à un changement de RIB",
    intro=(
        "La fraude au faux fournisseur consiste à se faire passer pour un "
        "fournisseur habituel afin de détourner ses paiements : un message "
        "annonce un « changement de coordonnées bancaires », la comptabilité "
        "met la fiche à jour, et le règlement suivant part sur le compte de "
        "l'escroc. Le vrai fournisseur ne s'en aperçoit qu'en relançant sa "
        "facture impayée, souvent des semaines plus tard. Ce guide s'adresse à "
        "ceux qui traitent les paiements : reconnaître l'attaque, contrôler le "
        "document reçu, et surtout appliquer la procédure qui la neutralise."
    ),
    key_points=[
        (
            "La fraude au faux fournisseur consiste à usurper un fournisseur "
            "habituel pour faire modifier ses coordonnées bancaires et détourner le "
            "paiement suivant."
        ),
        (
            "Domaine sosie, nouvel interlocuteur, urgence, banque à l'étranger ou "
            "établissement de paiement en ligne : un seul de ces signaux suffit à "
            "déclencher une vérification."
        ),
        (
            "La protection qui fonctionne est le rappel du fournisseur sur un "
            "numéro déjà connu, inscrit dans une procédure validée par deux "
            "personnes."
        ),
        (
            "Si le virement est parti, appelez votre banque immédiatement pour "
            "demander un rappel de fonds, puis déposez plainte."
        ),
    ],
    sections=[
        Section(
            heading="Comment se déroule l'attaque",
            paragraphs=[
                "Le fraudeur commence par se renseigner : qui sont vos "
                "fournisseurs, qui traite les factures chez vous, quand tombent "
                "les échéances. Sites web, appels d'offres, réseaux "
                "professionnels et, de plus en plus souvent, une boîte mail "
                "compromise chez le fournisseur lui-même fournissent tout cela.",
                "Vient ensuite l'usurpation. Dans la version la plus simple, le "
                "message part d'un domaine sosie — une lettre doublée, un "
                "<em>.co</em> à la place d'un <em>.com</em>, un tiret ajouté. "
                "Dans la version la plus dangereuse, il part de la vraie boîte "
                "mail du fournisseur, piratée, en réponse à un échange réel : "
                "l'expéditeur, le fil, la signature, tout est authentique. Seul "
                "le RIB ne l'est pas.",
                "Le déclencheur est un prétexte banal : changement de banque, "
                "fusion, réorganisation comptable, « suite à un contrôle ». Un "
                "RIB est joint, parfois une facture. Puis vient la pression : "
                "un rappel téléphonique, une échéance proche, une remise si le "
                "paiement est rapide. La <a href=\"/guides/detecter-un-faux-rib\">"
                "fraude au faux RIB</a> est le volet documentaire de ce scénario ; "
                "la « fraude au président », où l'ordre de virement urgent vient "
                "d'un prétendu dirigeant, en est la cousine.",
            ],
        ),
        Section(
            heading="Les signaux d'alerte dans le message",
            paragraphs=[
                "Aucun de ces indices ne prouve la fraude ; un seul suffit à "
                "déclencher la vérification décrite plus bas.",
            ],
            bullets=[
                "L'<strong>adresse d'expédition</strong> diffère d'une lettre du "
                "domaine habituel, ou l'adresse de réponse (<em>Reply-To</em>) "
                "n'est pas celle de l'expéditeur affiché.",
                "Un <strong>nouvel interlocuteur</strong> apparaît, ou l'on vous "
                "demande de ne plus passer par le contact habituel, « en congé » "
                "ou « parti ».",
                "<strong>Urgence et confidentialité</strong> : régler avant telle "
                "date, ne pas en parler, traiter « en direct ».",
                "La nouvelle banque est dans un <strong>autre pays</strong> que "
                "le fournisseur, ou c'est un établissement de paiement en ligne "
                "pour une entreprise qui, jusque-là, était dans une banque de "
                "réseau.",
                "Le fournisseur <strong>évite le téléphone</strong> ou ne rappelle "
                "que depuis un numéro inconnu.",
                "Le message arrive <strong>juste après l'émission d'une facture "
                "importante</strong> ou juste avant son échéance.",
            ],
        ),
        Section(
            heading="Ce que révèle le RIB joint",
            paragraphs=[
                "Le document est le seul élément tangible que vous tenez. Trois "
                "contrôles se font en quelques minutes :",
            ],
            bullets=[
                "La <strong>clé de l'IBAN</strong> (<a href=\"https://www.iso.org/standard/81090.html\">norme ISO 13616</a>, testable avec le "
                '<a href="/outils/verifier-un-iban">vérificateur d\'IBAN</a>) '
                "et la clé RIB pour un compte français : une clé fausse "
                "condamne le document. Une clé valide ne l'innocente pas — les "
                "fraudeurs ouvrent de vrais comptes.",
                "La <strong>cohérence bancaire</strong> : selon la structure "
                "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement/rib-iban-bic\">décrite par la Banque de France</a>, "
                "le code établissement dans l'IBAN, le BIC et le nom de banque "
                "imprimé doivent désigner le même établissement ; un logo de "
                "grande banque sur un IBAN d'établissement de paiement se "
                "contredit.",
                "Les <strong>traces de retouche</strong> : changement de police "
                "sur la ligne de l'IBAN, rectangle blanc recouvrant l'ancien "
                "numéro, révision du PDF postérieure à sa création, métadonnées "
                "d'un éditeur PDF sur un document censé sortir de la banque. Le "
                "guide <a href=\"/guides/verifier-une-facture-falsifiee\">sur "
                "les factures falsifiées</a> détaille chacun de ces indices.",
            ],
        ),
        Section(
            heading="La procédure qui protège vraiment : le rappel",
            paragraphs=[
                "Aucun contrôle du document ne peut établir à qui appartient le "
                "compte. Une seule chose le peut : demander au fournisseur, par "
                "un canal que le fraudeur ne contrôle pas.",
                "Rappelez à un <strong>numéro que vous possédiez déjà</strong> — "
                "contrat, ancienne facture, fiche fournisseur, site officiel — "
                "jamais celui du message ni celui imprimé sur le RIB reçu. "
                "Parlez à une personne que vous connaissez, ou à défaut au "
                "service comptable, et faites-lui lire l'IBAN. Si la boîte mail "
                "du fournisseur est compromise, c'est aussi ainsi qu'il "
                "l'apprendra.",
                "Inscrivez ce rappel dans une <strong>procédure</strong> : tout "
                "changement de coordonnées bancaires est validé par deux "
                "personnes, après confirmation téléphonique tracée, et le premier "
                "paiement vers un nouveau compte attend ce feu vert quelle que "
                "soit l'urgence invoquée. L'urgence est l'outil du fraudeur ; la "
                "procédure est le vôtre.",
                "Depuis le 9 octobre 2025, les banques de la zone euro vérifient la "
                "concordance entre le nom du bénéficiaire saisi et le titulaire "
                "de l'IBAN avant d'exécuter un virement. C'est un filet "
                "supplémentaire, pas une raison de sauter le rappel : le compte "
                "frauduleux est souvent ouvert sous un nom proche de celui du "
                "fournisseur, ou au nom d'une société écran.",
            ],
        ),
        Section(
            heading="Si le virement est déjà parti",
            paragraphs=[
                "<a href=\"https://www.cybermalveillance.gouv.fr/medias/2021/01/230602_FicheReflexe_FauxOrdresDeVirement.pdf\">Chaque heure compte</a> : les fonds sont généralement retirés ou "
                "renvoyés à l'étranger en quelques heures ou quelques jours.",
            ],
            bullets=[
                "<strong>Appelez votre banque</strong> immédiatement et demandez "
                "un rappel de fonds (<em>recall</em>) ; les chances baissent "
                "vite mais ne sont pas nulles tant que le compte destinataire "
                "n'a pas été vidé.",
                "<strong>Prévenez le vrai fournisseur</strong> : si sa messagerie "
                "est compromise, il doit la sécuriser et alerter ses autres "
                "clients.",
                "<strong>Déposez plainte</strong> et conservez tout : e-mails "
                "avec leurs en-têtes complets, RIB reçu, ordres de virement, "
                "relevés d'appels.",
                "<strong>Déclarez le sinistre</strong> à votre assureur si vous "
                "avez une garantie fraude ou cyber, dans les délais du contrat.",
                "<strong>Signalez</strong> l'attaque sur "
                "<a href=\"https://www.cybermalveillance.gouv.fr/tous-nos-contenus/fiches-reflexes/fraude-au-faux-fournisseur\">cybermalveillance.gouv.fr</a> "
                "et revoyez la procédure interne qui a laissé passer le "
                "changement.",
            ],
        ),
        Section(
            heading="Ce qu'un contrôle automatique peut et ne peut pas faire",
            paragraphs=[
                "trustyfile vérifie le document : clé de l'IBAN, cohérence des "
                "identifiants d'entreprise (SIRET, TVA) avec "
                '<a href="/guides/verifier-un-extrait-kbis">l\'extrait Kbis</a>, '
                "traces de retouche, révisions et texte recouvert. Il repère le "
                "RIB fabriqué ou modifié, cas le plus fréquent. Il ne peut pas "
                "savoir à qui appartient un compte parfaitement réel : ce "
                "dernier maillon reste le coup de téléphone — et il n'est pas "
                "remplaçable.",
            ],
            table=(
                ("Verrou de protection", "Ce qu'il arrête", "Ce qui lui échappe"),
                [
                    (
                        "<strong>Analyse du PDF et clé IBAN</strong>",
                        "Facture ou RIB retouché, ancien IBAN sous rectangle blanc, clé modulo 97 invalide, code banque contredisant le logo",
                        "Un vrai RIB natif édité directement depuis le compte bancaire ouvert par l'escroc",
                    ),
                    (
                        "<strong>Vérification du bénéficiaire (VoP bancaire)</strong>",
                        "Écart net entre la raison sociale saisie et le titulaire du compte en zone euro",
                        "Compte situé hors zone euro, société écran homonyme ou alerte validée trop vite lors d'un lot",
                    ),
                    (
                        "<strong>Contre-appel sur numéro connu + double validation</strong>",
                        "Aussi bien le domaine sosie que la boîte mail du fournisseur réellement piratée",
                        "Un contournement de la procédure interne sous pression d'urgence ou d'autorité",
                    ),
                ],
            ),
        ),
    ],
    faq=[
        (
            "Que faire quand un fournisseur annonce un changement de RIB ?",
            "Ne modifiez jamais la fiche fournisseur sur la seule foi d'un "
            "e-mail, même dans un fil de discussion réel. Appelez votre "
            "interlocuteur habituel sur un numéro déjà enregistré dans vos "
            "contrats, faites-lui relire l'IBAN complet et exigez une double "
            "validation interne avant tout règlement.",
        ),
        (
            "Que faire si on a payé un faux fournisseur ?",
            "Contactez votre banque sans attendre pour lancer une procédure "
            "de rappel de fonds (recall), puis alertez le fournisseur réel "
            "afin qu'il sécurise sa messagerie. Déposez plainte en conservant "
            "les e-mails avec leurs en-têtes techniques, déclarez le sinistre "
            "à votre assureur et signalez l'incident sur "
            "cybermalveillance.gouv.fr.",
        ),
        (
            "Un logiciel peut-il détecter un faux RIB ?",
            "Un outil d'analyse comme trustyfile détecte un RIB ou une "
            "facture falsifiée : clé IBAN invalide, incohérence entre code "
            "banque, BIC et logo affiché, changement de police ou ancien "
            "numéro masqué dans le PDF. En revanche, aucun logiciel ne sait à "
            "qui appartient un compte réel sans appel téléphonique.",
        ),
    ],
)

EN = Guide(
    slug="supplier-bank-detail-change-fraud",
    audience="business",
    document_type="invoice",
    counterpart="fraude-au-faux-fournisseur-changement-de-rib",
    published="2026-09-03",
    modified="2026-12-30",
    tools=["iban-checker", "siret-checker"],
    title="Supplier bank-detail change fraud: verifying a new IBAN",
    description=(
        "A supplier announces new bank details? How the fraud works, the "
        "warning signs in the message and in the attached document, and the "
        "checks to run before you pay."
    ),
    heading="Supplier bank-detail change fraud: what to do with a new IBAN",
    intro=(
        "Supplier impersonation fraud — also called invoice redirection or "
        "payment diversion fraud — consists of posing as a regular supplier "
        "to hijack its payments: a message announces a \"change of bank "
        "details\", accounts payable updates the vendor record, and the "
        "next payment lands in the fraudster's account. The real supplier "
        "only notices when it chases the unpaid invoice, often weeks later. "
        "This guide is for whoever handles payments: recognise the attack, "
        "check the document you received, and above all follow the one "
        "procedure that defeats it."
    ),
    key_points=[
        (
            "Supplier fraud means impersonating a regular supplier to get its bank "
            "details changed and divert the next payment."
        ),
        (
            "Look-alike domain, new contact, urgency, a bank abroad or an online "
            "payment institution: any one of these signals is enough to trigger a "
            "check."
        ),
        (
            "The protection that works is calling the supplier back on a number you "
            "already had, written into a procedure approved by two people."
        ),
        (
            "If the payment has gone out, call your bank immediately to request a "
            "recall of funds, then file a police report."
        ),
    ],
    sections=[
        Section(
            heading="How the attack unfolds",
            paragraphs=[
                "The fraudster starts with reconnaissance: who your suppliers "
                "are, who processes invoices on your side, when payments fall "
                "due. Websites, tender notices, professional networks and, "
                "increasingly, a compromised mailbox at the supplier itself "
                "provide all of it.",
                "Then comes the impersonation. In the simplest version the "
                "message comes from a look-alike domain — a doubled letter, "
                "<em>.co</em> instead of <em>.com</em>, an added hyphen. In the "
                "most dangerous version it comes from the supplier's real, "
                "hacked mailbox, as a reply inside a genuine thread: sender, "
                "history and signature are all authentic. Only the bank details "
                "are not.",
                "The trigger is a mundane pretext: a change of bank, a merger, "
                "an accounting reorganisation, \"following an audit\". A bank "
                "details document is attached, sometimes an invoice. Then the "
                "pressure: a follow-up call, a close due date, a discount for "
                "fast payment. <a href=\"/en/guides/how-to-spot-a-fake-iban\">"
                "Fake IBAN fraud</a> is the document side of this scenario; "
                "\"CEO fraud\", where the urgent transfer order comes from a "
                "supposed executive, is its cousin.",
            ],
        ),
        Section(
            heading="Warning signs in the message",
            paragraphs=[
                "None of these proves fraud; any one of them is enough to "
                "trigger the verification described below.",
            ],
            bullets=[
                "The <strong>sender address</strong> differs from the usual "
                "domain by one letter, or the reply address (<em>Reply-To</em>) "
                "is not the displayed sender.",
                "A <strong>new contact</strong> appears, or you are asked to stop "
                "going through the usual person, who is \"on leave\" or \"has "
                "left\".",
                "<strong>Urgency and secrecy</strong>: pay before a given date, "
                "keep it quiet, deal \"directly\".",
                "The new bank is in a <strong>different country</strong> from the "
                "supplier, or it is an online payment institution for a company "
                "that had always banked with a high-street bank.",
                "The supplier <strong>avoids the phone</strong> or only calls "
                "back from an unknown number.",
                "The message arrives <strong>right after a large invoice was "
                "issued</strong> or just before it falls due.",
            ],
        ),
        Section(
            heading="What the attached bank-detail document reveals",
            paragraphs=[
                "The document is the only tangible thing you hold. Three checks "
                "take a few minutes:",
            ],
            bullets=[
                "The <strong>IBAN check digits</strong> (<a href=\"https://www.iso.org/standard/81090.html\">ISO 13616</a>, testable in our "
                '<a href="/en/tools/iban-checker">IBAN checker</a>) '
                "and the RIB key for a French account: a wrong key condemns "
                "the document. A valid key does not clear it — fraudsters "
                "open real accounts.",
                "<strong>Bank consistency</strong>: following the structure "
                "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement/rib-iban-bic\">documented by Banque de France</a>, "
                "the bank code inside the IBAN, the BIC and the printed bank "
                "name must all point to the same institution; a major bank's "
                "logo over a payment institution's IBAN contradicts itself.",
                "<strong>Traces of editing</strong>: a font change on the IBAN "
                "line, a white rectangle covering the old number, a PDF "
                "revision later than its creation, PDF-editor metadata on a "
                "document supposedly issued by a bank. The guide "
                "<a href=\"/en/guides/how-to-spot-a-tampered-invoice\">on "
                "tampered invoices</a> details each of these signals.",
            ],
        ),
        Section(
            heading="The procedure that actually protects you: the call-back",
            paragraphs=[
                "No check of the document can establish who owns the account. "
                "Only one thing can: asking the supplier, through a channel the "
                "fraudster does not control.",
                "Call a <strong>number you already had</strong> — the contract, "
                "an old invoice, the vendor record, the official website — never "
                "the one in the message or the one printed on the document you "
                "just received. Speak to someone you know, or failing that to "
                "the accounts department, and have them read the IBAN back. If "
                "the supplier's mailbox is compromised, this is also how they "
                "will find out.",
                "Write the call-back into a <strong>procedure</strong>: every "
                "change of bank details is approved by two people after a logged "
                "phone confirmation, and the first payment to a new account "
                "waits for that approval whatever urgency is claimed. Urgency is "
                "the fraudster's tool; the procedure is yours.",
                "Since 9 October 2025, banks in the euro area check that the payee "
                "name entered matches the IBAN holder before executing a "
                "transfer. That is an extra net, not a reason to skip the call: "
                "the fraudulent account is often opened under a name close to "
                "the supplier's, or in the name of a shell company.",
            ],
        ),
        Section(
            heading="If the payment has already gone out",
            paragraphs=[
                "<a href=\"https://www.cybermalveillance.gouv.fr/medias/2021/01/230602_FicheReflexe_FauxOrdresDeVirement.pdf\">Every hour counts</a>: the funds are usually withdrawn or moved "
                "abroad within hours or days.",
            ],
            bullets=[
                "<strong>Call your bank</strong> immediately and request a "
                "recall of the transfer; the odds fall quickly but are not zero "
                "while the receiving account has not been emptied.",
                "<strong>Warn the real supplier</strong>: if its mailbox is "
                "compromised it must secure it and alert its other customers.",
                "<strong>File a police report</strong> and keep everything: "
                "e-mails with full headers, the bank-detail document, payment "
                "orders, call logs.",
                "<strong>Notify your insurer</strong> if you hold fraud or cyber "
                "cover, within the policy's deadlines.",
                "<strong>Review the internal process</strong> that let the "
                "change through, and report the attack to your national "
                "cybercrime service (<a href=\"https://www.cybermalveillance.gouv.fr/tous-nos-contenus/fiches-reflexes/fraude-au-faux-fournisseur\">Cybermalveillance.gouv.fr</a> in France).",
            ],
        ),
        Section(
            heading="What an automated check can and cannot do",
            paragraphs=[
                "trustyfile checks the document: IBAN check digits, consistency "
                "of company identifiers (SIRET, VAT) against "
                '<a href="/en/guides/how-to-verify-a-kbis-extract">the supplier\'s Kbis extract</a>, '
                "traces of editing, revisions, covered text. It catches the "
                "fabricated or altered bank-detail document, which is the most "
                "common case. It cannot know who owns a perfectly real account: "
                "that last link remains the phone call — and nothing replaces it.",
            ],
            table=(
                ("Control layer", "What it stops", "What slips past it"),
                [
                    (
                        "<strong>PDF analysis and IBAN checksum</strong>",
                        "Doctored invoice or bank sheet, old IBAN under a white box, wrong mod-97 key, bank code contradicting the logo",
                        "A genuine bank certificate freshly downloaded from the fraudster's own account",
                    ),
                    (
                        "<strong>Bank Verification of Payee (VoP)</strong>",
                        "Clear mismatch between the entered company name and the euro-area account holder",
                        "Accounts outside the euro area, near-homonym shell companies, or warnings clicked past during batch runs",
                    ),
                    (
                        "<strong>Call-back on a known number + dual approval</strong>",
                        "Both look-alike domain spoofing and a genuinely hijacked supplier mailbox",
                        "Staff bypassing the written procedure under urgency or executive pressure",
                    ),
                ],
            ),
        ),
    ],
    faq=[
        (
            "What should I do when a supplier announces new bank details?",
            "Never update a vendor master record on the strength of an email "
            "alone, even when it arrives inside an existing thread. Call your "
            "usual supplier contact back on a telephone number already stored "
            "in your contract files, ask them to read out the IBAN, and "
            "require dual approval.",
        ),
        (
            "What should I do if I paid a fake supplier?",
            "Call your bank immediately to request an urgent recall of funds "
            "before the receiving account is emptied, and alert the genuine "
            "supplier so they can lock down any compromised mailbox. Preserve "
            "all raw email headers and PDFs, file a police report, and notify "
            "your cyber or crime insurer.",
        ),
        (
            "Can software detect fake bank details?",
            "Document analysis tools such as trustyfile can catch fabricated "
            "or altered bank sheets by flagging invalid IBAN check digits, "
            "mismatches between bank codes, BICs and logos, mid-line font "
            "substitutions, or hidden text in the PDF. However, no software "
            "can verify who owns a real account without a call-back.",
        ),
    ],
)
