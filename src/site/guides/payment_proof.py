"""The payment proof guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="faux-justificatif-de-virement",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-14",
    tools=["verifier-un-iban"],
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
                "exactement le vôtre, ou il est tronqué là où il devrait "
                "apparaître en entier.",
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
                "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement\">Depuis le 9 octobre 2025</a>, la banque de celui qui paie "
                "vérifie, avant chaque virement en euros, que le nom saisi "
                "correspond bien au titulaire de l'IBAN. Ce contrôle "
                "protège celui qui envoie l'argent contre une erreur ou un "
                "faux RIB. Il ne protège pas le vendeur contre un faux "
                "justificatif : là encore, seul votre compte fait foi.",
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
                "la plainte peut se déposer en ligne (plateforme THESEE, "
                "accessible depuis service-public.fr).",
                "Si vous avez saisi vos identifiants bancaires ou votre "
                "carte sur une fausse page, appelez votre banque "
                "immédiatement.",
            ],
        ),
    ],
    faq=[
        (
            "Une capture d'écran de virement est-elle une preuve de paiement ?",
            "Non. Elle sort de l'application de l'acheteur et peut être modifiée "
            "ou fabriquée en quelques minutes. La seule preuve est le crédit "
            "visible sur votre propre compte.",
        ),
        (
            "Comment être sûr qu'un virement est bien arrivé ?",
            "Ouvrez vous-même l'application de votre banque, sans passer par un "
            "lien reçu, et vérifiez que l'opération figure au crédit de votre "
            "compte. Un virement instantané arrive en quelques secondes.",
        ),
        (
            "Un virement peut-il être annulé après l'envoi du justificatif ?",
            "Oui, s'il est programmé ou différé : il peut être annulé tant qu'il "
            "n'est pas exécuté. Un virement instantané est en revanche définitif "
            "en quelques secondes.",
        ),
    ],
)

EN = Guide(
    slug="how-to-spot-a-fake-payment-proof",
    audience="individuals",
    published="2026-11-11",
    modified="2026-12-14",
    tools=["iban-checker"],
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
                "<strong>The payee IBAN</strong> is not exactly yours, or "
                "it is cut short where it should appear in full.",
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
                "<a href=\"https://www.banque-france.fr/fr/a-votre-service/particuliers/mieux-connaitre-moyens-paiement\">Since 9 October 2025</a>, the payer's bank checks, before "
                "every euro transfer, that the name entered matches the "
                "IBAN's holder. That protects whoever sends the money "
                "against a mistake or fake bank details. It does not "
                "protect the seller against a fake proof: again, only your "
                "account counts.",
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
                "online scam can be filed online (the THESEE platform, "
                "reached from service-public.fr).",
                "If you typed your bank login or card details on a fake "
                "page, call your bank at once.",
            ],
        ),
    ],
    faq=[
        (
            "Is a screenshot of a bank transfer proof of payment?",
            "No. It comes out of the buyer's app and can be edited or made up "
            "in minutes. The only proof is the credit showing on your own "
            "account.",
        ),
        (
            "How can I be sure a bank transfer has arrived?",
            "Open your bank's app yourself, not through a link you received, "
            "and check that the transaction appears as a credit on your "
            "account. An instant transfer arrives in seconds.",
        ),
        (
            "Can a transfer be cancelled after the proof was sent?",
            "Yes, if it was scheduled or deferred: it can be cancelled until it "
            "runs. An instant transfer, on the other hand, is final within "
            "seconds.",
        ),
    ],
)
