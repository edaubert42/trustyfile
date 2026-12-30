"""The payment proof guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="faux-justificatif-de-virement",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-30",
    document_type="bank_statement",
    tools=["verifier-un-iban"],
    related=[
        "verifier-un-releve-bancaire",
        "verifier-une-carte-d-identite",
        "verifier-un-justificatif-de-domicile",
        "reperer-un-faux-dossier-de-location",
    ],
    counterpart="how-to-spot-a-fake-payment-proof",
    title="Faux justificatif de virement : comment le repérer",
    description=(
        "Capture d'écran de virement, faux e-mail de la banque, paiement « en "
        "attente » : pourquoi un justificatif ne prouve rien, et la seule "
        "vérification qui compte."
    ),
    heading="Faux justificatif de virement : comment ne pas se faire avoir",
    intro=(
        "Vous vendez une voiture, un téléphone ou un meuble, et l'acheteur "
        "envoie une « preuve de virement » pour repartir avec l'objet tout "
        "de suite. C'est l'une des arnaques les plus répandues entre "
        "particuliers, et elle repose sur une confusion simple : un "
        "justificatif n'est pas de l'argent sur votre compte."
    ),
    key_points=[
        (
            "Un justificatif de virement prouve au mieux qu'un ordre a été "
            "saisi, jamais que l'argent est arrivé : seule votre propre banque "
            "fait foi."
        ),
        (
            "Ne remettez l'objet qu'une fois le montant crédité sur votre "
            "compte, vérifié vous-même dans l'application de votre banque, "
            "jamais via un lien reçu par message."
        ),
        (
            "Depuis le 9 octobre 2025, les banques de la zone euro doivent "
            "proposer le virement instantané au prix d'un virement classique : "
            "l'argent peut arriver en quelques secondes."
        ),
        (
            "Un e-mail annonçant un paiement « bloqué » ou « en attente » "
            "jusqu'à ce que vous envoyiez l'objet ou payiez des frais est une "
            "arnaque : aucune banque ne fonctionne ainsi."
        ),
    ],
    sections=[
        Section(
            heading="Ce qu'un justificatif prouve vraiment",
            paragraphs=[
                "Le document que l'acheteur vous montre, capture d'écran "
                "ou PDF, sort de son application à lui. Au mieux, il "
                "prouve qu'un ordre de virement a été saisi. Un virement "
                "programmé ou différé peut encore être annulé avant son "
                "exécution, et un justificatif peut aussi être modifié, ou "
                "fabriqué de toutes pièces, en quelques minutes.",
                "La seule preuve de paiement est le crédit sur votre "
                "compte, constaté par vous.",
            ],
            table=(
                (
                    "Ce que montre l'acheteur",
                    "Délai réel d'encaissement",
                    "Valeur de preuve pour le vendeur",
                ),
                [
                    (
                        "Virement SEPA instantané crédité sur votre compte",
                        "Moins de 10 secondes, 24h/24 et 7j/7",
                        "Preuve fiable : fonds reçus et virement irrévocable",
                    ),
                    (
                        "Avis PDF ou capture d'un virement SEPA standard",
                        "1 jour ouvré en général (davantage le week-end)",
                        "Aucune garantie : document falsifiable et ordre parfois encore annulable",
                    ),
                    (
                        "Ordre de virement programmé à une date future",
                        "Exécuté seulement à l'échéance s'il est maintenu",
                        "Nulle : l'acheteur peut supprimer l'ordre dès son départ",
                    ),
                    (
                        "E-mail ou SMS annonçant des fonds « en attente »",
                        "Jamais : aucune banque ne bloque un virement contre un numéro de colis",
                        "Arnaque caractérisée visant l'objet ou vos identifiants bancaires",
                    ),
                ],
            ),
        ),
        Section(
            heading="Les scénarios les plus courants",
            bullets=[
                "<strong>La capture « virement effectué »</strong>, envoyée "
                "au moment de récupérer l'objet, avec une excuse pour le "
                "délai : « ça met deux ou trois jours ».",
                "<strong>Le faux e-mail de la banque</strong> ou d'un "
                "service de paiement, qui annonce des fonds « en attente de "
                "validation » jusqu'à ce que vous envoyiez un numéro de "
                "suivi ou régliez des frais.",
                "<strong>Le trop-perçu</strong> : l'acheteur affirme avoir "
                "envoyé plus que le prix et demande que vous lui remboursiez "
                "la différence.",
                "<strong>Le lien de « réception du paiement »</strong> qui "
                "mène vers une fausse page de votre banque et vous demande "
                "vos identifiants ou les données de votre carte.",
            ],
        ),
        Section(
            heading="La seule vérification qui compte",
            bullets=[
                "Ouvrez vous-même l'application ou le site de votre "
                "banque, jamais à partir d'un lien reçu.",
                "Vérifiez que l'opération apparaît bien au crédit de votre "
                "compte et que le solde a augmenté.",
                "Proposez un virement instantané : l'acheteur qui est de "
                "bonne foi peut payer en quelques secondes, devant vous.",
                "Tant que l'argent n'est pas sur votre compte, l'objet ne "
                "part pas, quelle que soit l'urgence invoquée.",
            ],
        ),
        Section(
            heading="Les indices de falsification sur le document",
            paragraphs=[
                "Ils servent à confirmer un doute, jamais à lever "
                "l'obligation de vérifier votre compte :",
            ],
            bullets=[
                "<strong>L'IBAN du bénéficiaire</strong> n'est pas "
                "exactement le vôtre, comporte une clé invalide "
                "(<a href=\"/outils/verifier-un-iban\">vérifier un IBAN</a>) "
                "ou est tronqué là où il devrait apparaître en entier.",
                "<strong>Le montant ou le nom</strong> sont dans une police "
                "légèrement différente du reste, mal alignés, ou posés sur "
                "un fond qui ne correspond pas.",
                "<strong>La date et l'heure</strong> ne collent pas avec "
                "votre échange, ou un virement classique est annoncé "
                "« exécuté » un dimanche alors qu'il est en principe traité "
                "les jours ouvrés.",
                "<strong>Le PDF</strong> a été produit par un éditeur de "
                "PDF ou un convertisseur en ligne, pas par le site d'une "
                "banque (<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">"
                "comment le savoir</a>).",
            ],
        ),
        Section(
            heading="Ce que change la vérification du bénéficiaire",
            paragraphs=[
                "En application du <a href=\"https://eur-lex.europa.eu/eli/reg/2024/886/oj\">"
                "règlement européen (UE) 2024/886</a> sur les virements "
                "instantanés, <a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement\">"
                "depuis le 9 octobre 2025</a>, la banque de celui qui paie "
                "vérifie avant chaque virement en euros que le nom saisi "
                "correspond bien au titulaire de l'IBAN. Ce contrôle "
                "protège celui qui envoie l'argent contre une erreur ou "
                "<a href=\"/guides/detecter-un-faux-rib\">un faux RIB</a>. "
                "Il ne protège pas le vendeur contre un faux justificatif : "
                "là encore, seul votre compte fait foi.",
            ],
        ),
        Section(
            heading="Si vous avez été victime",
            bullets=[
                "Gardez tout : annonce, messages, justificatif reçu, "
                "coordonnées de l'acheteur, numéro de suivi si l'objet est "
                "parti.",
                "Signalez le compte de l'acheteur à la plateforme de "
                "petites annonces.",
                "Portez plainte. Pour une escroquerie commise sur internet, "
                "la plainte peut se déposer en ligne via le téléservice "
                "THESEE présenté sur <a href=\"https://www.service-public.fr/particuliers/vosdroits/N31138\">"
                "service-public.fr</a>.",
                "Si vous avez saisi vos identifiants bancaires ou votre "
                "carte sur une fausse page, appelez votre banque "
                "immédiatement.",
            ],
        ),
    ],
    faq=[
        (
            "Une capture d'écran de virement est-elle une preuve de paiement ?",
            "Non, jamais. Une capture d'écran ou un avis d'opération PDF "
            "provient du téléphone ou de l'ordinateur de l'acheteur : il se "
            "retouche en quelques minutes et, même authentique, ne montre "
            "au mieux qu'un ordre saisi. Seul l'encaissement effectif "
            "visible au crédit de votre propre compte bancaire prouve que "
            "vous avez été payé.",
        ),
        (
            "Comment être sûr qu'un virement est bien arrivé ?",
            "Ouvrez vous-même l'application officielle ou le site habituel "
            "de votre banque, sans jamais cliquer sur un lien reçu par SMS "
            "ou par e-mail, puis constatez que la somme figure au crédit de "
            "votre compte. Pour une vente en main propre, demandez un "
            "virement SEPA instantané : les fonds arrivent en quelques "
            "secondes.",
        ),
        (
            "Un virement peut-il être annulé après l'envoi du justificatif ?",
            "Oui, lorsqu'il s'agit d'un virement programmé à une date "
            "ultérieure : le donneur d'ordre peut l'annuler dans son espace "
            "client tant qu'il n'a pas été exécuté par sa banque. À "
            "l'inverse, un virement SEPA instantané exécuté et crédité sur "
            "votre compte est irrévocable en quelques secondes, ce qui "
            "sécurise la remise du bien.",
        ),
        (
            "La vérification du bénéficiaire protège-t-elle le vendeur contre un faux virement ?",
            "Non. Obligatoire dans la zone euro depuis le 9 octobre 2025, "
            "la vérification du bénéficiaire alerte uniquement celui qui "
            "émet un virement lorsque le nom saisi ne correspond pas au "
            "titulaire de l'IBAN visé. Elle évite de payer le mauvais "
            "compte, mais n'empêche aucun escroc de vous montrer un faux "
            "avis de virement.",
        ),
    ],
)

EN = Guide(
    slug="how-to-spot-a-fake-payment-proof",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-30",
    document_type="bank_statement",
    tools=["iban-checker"],
    related=[
        "how-to-verify-a-bank-statement",
        "how-to-verify-an-id-card-or-passport",
        "how-to-verify-a-proof-of-address",
        "how-to-spot-a-fake-rental-application",
    ],
    counterpart="faux-justificatif-de-virement",
    title="Fake Bank Transfer Proof: How to Spot It",
    description=(
        "Selling to a stranger: a transfer screenshot, a fake bank email, a "
        "payment \"on hold\". Why a payment proof proves nothing, and the "
        "one check that counts."
    ),
    heading="Fake bank transfer proof: how not to get caught",
    intro=(
        "You are selling a car, a phone or a sofa, and the buyer sends "
        "\"proof of transfer\" so they can leave with the item right away. "
        "It is one of the most common scams between private sellers and "
        "buyers, and it rests on one simple confusion: a payment proof is "
        "not money in your account."
    ),
    key_points=[
        (
            "A bank transfer proof shows at best that an order was entered, "
            "never that the money arrived: only your own bank's records count."
        ),
        (
            "Hand the item over only once the amount is credited to your "
            "account, checked yourself in your bank's app, never through a "
            "link you were sent."
        ),
        (
            "Since 9 October 2025, banks in the euro area must offer instant "
            "transfers at the price of a regular transfer: the money can "
            "arrive in seconds."
        ),
        (
            "An email saying a payment is \"blocked\" or \"on hold\" until "
            "you ship the item or pay a fee is a scam: no bank works that way."
        ),
    ],
    sections=[
        Section(
            heading="What a payment proof really proves",
            paragraphs=[
                "The document the buyer shows you, a screenshot or a PDF, "
                "comes out of their own banking app. At best it proves a "
                "transfer order was entered. A scheduled or deferred "
                "transfer can still be cancelled before it runs, and a "
                "proof can be edited, or made up from scratch, in a few "
                "minutes.",
                "The only proof of payment is the credit on your account, "
                "seen by you.",
            ],
            table=(
                (
                    "What the buyer shows you",
                    "Actual settlement time",
                    "Proof value for the seller",
                ),
                [
                    (
                        "SEPA instant transfer credited to your account",
                        "Under 10 seconds, 24/7 including weekends",
                        "Reliable proof: settled funds and irrevocable transfer",
                    ),
                    (
                        "PDF receipt or screenshot of a regular SEPA transfer",
                        "Typically 1 business day (longer over weekends)",
                        "No guarantee: easy to forge and queued orders may be cancelled",
                    ),
                    (
                        "Transfer scheduled for a future execution date",
                        "Runs only on the future date if left untouched",
                        "None: the buyer can delete the order right after leaving",
                    ),
                    (
                        "Email or text claiming funds are \"on hold\"",
                        "Never: banks never hold transfers waiting for a parcel number",
                        "Outright scam aimed at stealing the item or your bank login",
                    ),
                ],
            ),
        ),
        Section(
            heading="The most common scenarios",
            bullets=[
                "<strong>The \"transfer sent\" screenshot</strong>, sent "
                "when collecting the item, with an excuse for the delay: "
                "\"it takes two or three days\".",
                "<strong>The fake email from a bank</strong> or a payment "
                "service, announcing funds \"pending validation\" until you "
                "send a tracking number or pay a fee.",
                "<strong>The overpayment</strong>: the buyer claims to have "
                "sent more than the price and asks you to refund the "
                "difference.",
                "<strong>The \"receive your payment\" link</strong> leading "
                "to a fake page of your bank that asks for your login or "
                "card details.",
            ],
        ),
        Section(
            heading="The one check that counts",
            bullets=[
                "Open your bank's app or website yourself, never from a "
                "link you received.",
                "Check that the transaction appears as a credit on your "
                "account and that the balance went up.",
                "Suggest an instant transfer: a buyer acting in good faith "
                "can pay in seconds, in front of you.",
                "Until the money is in your account, the item does not "
                "leave, whatever the urgency.",
            ],
        ),
        Section(
            heading="Signs of forgery on the document",
            paragraphs=[
                "They confirm a doubt; they never replace checking your "
                "account:",
            ],
            bullets=[
                "<strong>The payee IBAN</strong> is not exactly yours, "
                "fails its checksum (<a href=\"/en/tools/iban-checker\">"
                "check an IBAN</a>), or is cut short where it should appear "
                "in full.",
                "<strong>The amount or the name</strong> is in a slightly "
                "different font, misaligned, or laid on a background that "
                "does not match.",
                "<strong>The date and time</strong> do not fit your "
                "conversation, or a regular transfer is shown as "
                "\"executed\" on a Sunday, when such transfers are normally "
                "processed on business days.",
                "<strong>The PDF</strong> was produced by a PDF editor or "
                "an online converter, not by a bank's website (<a href=\"/"
                "en/guides/how-to-tell-if-a-pdf-was-modified\">how to "
                "tell</a>).",
            ],
        ),
        Section(
            heading="What Verification of Payee changes",
            paragraphs=[
                "Under <a href=\"https://eur-lex.europa.eu/eli/reg/2024/886/oj\">"
                "EU Regulation 2024/886</a> on instant euro payments, "
                "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement\">"
                "since 9 October 2025</a>, the payer's bank checks before "
                "every euro transfer that the name entered matches the "
                "IBAN's holder. That protects whoever sends the money "
                "against a mistake or <a href=\"/en/guides/how-to-spot-a-"
                "fake-iban\">fake bank details</a>. It does not protect the "
                "seller against a fake proof: again, only your account "
                "counts.",
            ],
        ),
        Section(
            heading="If you have been scammed",
            bullets=[
                "Keep everything: the ad, the messages, the proof you "
                "received, the buyer's details, the tracking number if the "
                "item was shipped.",
                "Report the buyer's account to the listings platform.",
                "File a police report. In France, a complaint about an "
                "online scam can be filed online through the THESEE portal "
                "on <a href=\"https://www.service-public.fr/particuliers/vosdroits/N31138\">"
                "service-public.fr</a>.",
                "If you typed your bank login or card details on a fake "
                "page, call your bank at once.",
            ],
        ),
    ],
    faq=[
        (
            "Is a screenshot of a bank transfer proof of payment?",
            "No, never. A screenshot or PDF transfer confirmation comes "
            "from the buyer's own device, can be fabricated or altered in "
            "minutes, and even when genuine shows at most that an order was "
            "typed in. The only reliable proof of payment is seeing the "
            "funds actually credited to your own bank account.",
        ),
        (
            "How can I be sure a bank transfer has arrived?",
            "Open your own bank's mobile app or bookmarked website "
            "directly — never follow a link sent by text message or email — "
            "and verify that the amount appears as a settled credit in your "
            "balance. For in-person sales in the euro area, insist on a "
            "SEPA instant transfer so the money settles in seconds.",
        ),
        (
            "Can a transfer be cancelled after the proof was sent?",
            "Yes, whenever the transfer was scheduled for a future date or "
            "is still queued before execution: the payer can cancel a "
            "scheduled order in their banking app right after walking away "
            "with your item. By contrast, a SEPA instant transfer is final "
            "and irrevocable within seconds once it lands as a credit on "
            "your account.",
        ),
        (
            "Does Verification of Payee protect a seller against a fake transfer proof?",
            "No. Mandatory across euro-area banks since 9 October 2025, "
            "Verification of Payee checks that the recipient name entered "
            "by the payer matches the legal holder of the destination IBAN "
            "before money leaves. That protects a payer against misdirected "
            "funds or fake bank details, not a seller shown a forged "
            "transfer receipt.",
        ),
    ],
)
