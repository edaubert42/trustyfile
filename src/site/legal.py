"""The legal notice and the privacy page, FR and EN, as plain data.

Rendered by src/site/legal_page.py (render_legal) into public/legal/, served by
Caddy at the paths in chrome.LEGAL_PATHS. The publisher is a private
individual using the anonymity LCEN art. 1-1 II allows: the host's details
and a contact address, the identity being known to the host.

Every statement about data must stay true to the code: documents in memory
only (src/web/store.py), what may leave the server (src/modules/external.py,
src/web/virustotal.py, the disclaimer_api string), the feedback columns
(src/feedback.py), the API-key columns (src/api_keys.py), the accounts and
their delays and their count of the day (src/accounts.py), the results they keep (src/history.py),
the limits on the links sent (src/web/account.py).
The 2D-Doc Scan section is about the phone app, another repository: it links to that section.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.site.content import Section

CONTACT = '<a href="mailto:contact@trustyfile.com">contact@trustyfile.com</a>'
HOST = (
    "Railway Corporation, 548 Market St, Suite 68956, San Francisco, CA 94104, "
    "États-Unis / United States. (415) 707-7675, team@railway.com"
)


@dataclass
class LegalPage:
    """One legal page in one language; `key` pairs it with its translation."""

    key: str  # "legal" or "privacy", the key into chrome.LEGAL_PATHS
    title: str
    description: str
    heading: str
    sections: list[Section]
    modified: str = "2026-12-14"


LEGAL_PAGES: dict[str, list[LegalPage]] = {
    "fr": [
        LegalPage(
            key="legal",
            title="Mentions légales | trustyfile",
            description=(
                "Mentions légales de trustyfile.com : éditeur, hébergeur, contact, "
                "propriété intellectuelle et portée des résultats d'analyse."
            ),
            heading="Mentions légales",
            sections=[
                Section(
                    heading="Éditeur",
                    paragraphs=[
                        "Le site trustyfile.com est édité par un particulier, à titre "
                        "non professionnel. Comme le permet l'article 1-1 de la loi "
                        "n° 2004-575 du 21 juin 2004 pour la confiance dans l'économie "
                        "numérique, ses éléments d'identification ont été communiqués "
                        "à l'hébergeur.",
                        f"Contact : {CONTACT}",
                    ],
                ),
                Section(heading="Hébergeur", paragraphs=[HOST]),
                Section(
                    heading="Propriété intellectuelle",
                    paragraphs=[
                        "Les textes, le code et les éléments graphiques du site sont "
                        "protégés. Toute reproduction demande une autorisation écrite.",
                    ],
                ),
                Section(
                    heading="Portée des résultats",
                    paragraphs=[
                        "trustyfile estime un risque à partir de ce que contient le "
                        "fichier. Ce n'est ni une expertise ni une preuve : un "
                        "résultat ne garantit pas qu'un document est authentique ou "
                        "faux. En cas de doute, vérifiez auprès de l'émetteur du "
                        "document.",
                    ],
                ),
            ],
        ),
        LegalPage(
            key="privacy",
            modified="2026-12-28",
            title="Confidentialité et données personnelles | trustyfile",
            description=(
                "Ce que trustyfile fait de vos documents et données : PDF analysé "
                "en mémoire et jamais gardé, résultats du compte chiffrés, audience "
                "sans cookie, vos droits."
            ),
            heading="Confidentialité",
            sections=[
                Section(
                    heading="Responsable",
                    paragraphs=[
                        "L'éditeur du site (voir les mentions légales). Pour toute "
                        f"question ou demande : {CONTACT}",
                    ],
                ),
                Section(
                    heading="Les documents que vous analysez",
                    paragraphs=[
                        "Un document déposé est analysé en mémoire et n'est jamais "
                        "écrit sur disque. Il est effacé après 15 minutes sans "
                        "consultation de son résultat, et au plus tard une heure "
                        "après l'envoi. Son résultat suit la même règle, sauf si vous êtes "
                        "connecté à un compte (voir « Les résultats de votre compte »). "
                        "Le document ne sert à rien d'autre que l'analyse que "
                        "vous avez demandée.",
                        "Le scanner de 2D-Doc lit les images de votre caméra sur votre "
                        "appareil : elles ne sont jamais envoyées. Seul le contenu du code "
                        "est envoyé au serveur, pour vérifier sa signature. Il suit la même "
                        "règle qu'un document déposé.",
                        "Pendant l'analyse, seuls ces éléments peuvent quitter le "
                        "serveur, pour être vérifiés :",
                    ],
                    bullets=[
                        "les numéros SIREN et SIRET trouvés dans le document, envoyés "
                        "à l'annuaire public des entreprises (api.gouv.fr) ;",
                        "les numéros de TVA, envoyés au service VIES de la Commission "
                        "européenne ;",
                        "l'empreinte SHA-256 du fichier, envoyée à VirusTotal. Le "
                        "fichier lui-même n'est jamais envoyé.",
                    ],
                ),
                Section(
                    heading="L'application 2D-Doc Scan",
                    paragraphs=[
                        "L'application pour téléphone lit et vérifie les 2D-Doc sur votre "
                        "appareil, sans passer par notre serveur. Les images de la caméra et "
                        "le contenu des codes ne sont ni enregistrés, ni envoyés, ni partagés.",
                        "Elle n'a pas de compte, pas de publicité et pas de mesure "
                        "d'audience. Elle demande l'accès à l'appareil photo, seulement pour "
                        "lire les codes.",
                    ],
                ),
                Section(
                    heading="Vos avis",
                    paragraphs=[
                        "Quand vous donnez votre avis sur un résultat, nous gardons "
                        "le vote, le verdict, le type de document, la langue et, si "
                        "vous en écrivez un, votre commentaire. Ni nom, ni fichier. "
                        "Ces avis servent à améliorer l'analyse.",
                    ],
                ),
                Section(
                    heading="Votre compte",
                    paragraphs=[
                        "Si vous créez un compte, nous gardons votre adresse e-mail, la "
                        "date de création et celle de votre dernière visite, jusqu'à ce "
                        "que vous supprimiez le compte dans « Mon compte », ou après "
                        "2 ans sans visite. Se servir de sa clé API vaut une visite. Pas de mot de passe : vous recevez un lien, "
                        "valable 15 minutes.",
                        f"Pour appliquer la limite de {ACCOUNT_PER_DAY} PDF par jour, nous gardons l'heure de "
                        "vos analyses de la journée, jamais le document ni son nom. Elle est "
                        "effacée à la fin de la journée, à minuit (UTC).",
                        "L'e-mail est envoyé par Brevo, société française, qui reçoit "
                        "votre adresse et peut noter l'ouverture de l'e-mail et le clic "
                        "sur le lien. Pour limiter les envois, votre adresse IP est "
                        "gardée en mémoire, jamais sur disque.",
                        "Quand vous demandez un lien, un cookie nommé "
                        "<code>__Host-link</code> reconnaît votre navigateur pendant "
                        "15 minutes : le lien vous connecte alors sans autre étape. Une "
                        "fois connecté, un cookie nommé <code>__Host-session</code> "
                        "garde votre session ouverte : elle se ferme après 7 jours sans "
                        "visite, et au bout de 30 jours au plus. Un troisième, "
                        "<code>__Host-name</code>, contient le début de votre adresse, avant "
                        "le « @ », pour l'afficher en haut des pages. Un bouton de « Mon "
                        "compte » ferme la session sur tous vos appareils. Ces cookies ne servent "
                        "qu'à cela : ils ne demandent donc pas de consentement. Nous ne "
                        "gardons qu'une empreinte du lien et de la session.",
                    ],
                ),
                Section(
                    heading="Les résultats de votre compte",
                    paragraphs=[
                        "Quand vous analysez un PDF sur le site en étant connecté, nous "
                        "gardons son rapport pour que vous le retrouviez dans « Mon compte » : "
                        "nom du fichier, date, verdict, score et points relevés, qui peuvent "
                        "citer le document (dates, montants, IBAN). Avec lui, une petite image de la "
                        "première page, de 160 pixels de large au plus, pour reconnaître le document : le "
                        "texte courant n'y est pas lisible, un titre ou un montant écrit en gros peut "
                        "l'être. Pas d'image pour une page scannée, sans texte, ni pour un document reconnu "
                        "comme pièce d'identité. Jamais le PDF. "
                        "Les analyses faites par l'API ou depuis Claude ne sont pas gardées.",
                        "Un rapport et son image sont effacés après 1 jour. Dans « Mon compte », vous "
                        "pouvez choisir 7 jours, 30 jours ou de ne rien garder : un délai plus "
                        "court s'applique aussi aux rapports déjà gardés. Vous pouvez aussi en "
                        "supprimer un, ou tous, tout de suite. Supprimer le compte les efface.",
                        "Les rapports et les images sont chiffrés dans la base de données, et la clé est "
                        "gardée ailleurs. Aucun autre compte ne peut les lire. Ils ne servent à "
                        "rien d'autre qu'à vous les montrer.",
                    ],
                ),
                Section(
                    heading="Clés API",
                    paragraphs=[
                        "La clé API créée dans « Mon compte » n'est pas conservée : "
                        "seulement ses premiers caractères, une empreinte et sa date de "
                        "création, effacés quand vous la remplacez, la révoquez ou supprimez "
                        "le compte. Ses analyses sont comptées avec celles du compte.",
                        "Pour une clé API que nous créons à votre demande, nous gardons "
                        "le nom et l'adresse e-mail donnés à sa création, et le nombre "
                        "d'analyses faites chaque mois pour appliquer le quota. La clé "
                        "elle-même n'est pas conservée non plus : seulement ses premiers "
                        "caractères et une empreinte.",
                        f"Sans clé ni compte, sur le site comme depuis Claude, {FREE_PER_DAY} analyse par jour est "
                        "gratuite. Pour la compter, votre adresse IP est gardée en "
                        "mémoire, jamais sur disque, et effacée à la première analyse "
                        "gratuite d'un autre jour.",
                    ],
                ),
                Section(
                    heading="Mesure d'audience",
                    paragraphs=[
                        "Le site utilise Umami, hébergé dans l'Union européenne, pour "
                        "compter les visites. Umami ne dépose aucun cookie et ne suit "
                        "pas les visiteurs d'un site à l'autre : aucun consentement "
                        "n'est donc demandé.",
                    ],
                ),
                Section(
                    heading="Hébergement",
                    paragraphs=[
                        "Le site est hébergé par Railway Corporation, société "
                        "américaine. Comme tout hébergeur, elle tient des journaux "
                        "techniques, qui contiennent l'adresse IP, pour faire "
                        "fonctionner et protéger le service.",
                    ],
                ),
                Section(
                    heading="Base légale et vos droits",
                    paragraphs=[
                        "L'analyse est faite, et le compte tenu, parce que vous le demandez ; les avis et "
                        "la mesure d'audience reposent sur l'intérêt légitime à "
                        "améliorer le service.",
                        "Vous pouvez demander l'accès à vos données, leur "
                        f"rectification ou leur effacement, ou vous y opposer : {CONTACT}. "
                        "Vous pouvez aussi saisir la "
                        '<a href="https://www.cnil.fr">CNIL</a>.',
                    ],
                ),
            ],
        ),
    ],
    "en": [
        LegalPage(
            key="legal",
            title="Legal Notice | trustyfile",
            description=(
                "Legal notice of trustyfile.com: publisher, host, contact, "
                "intellectual property and what an analysis result does and does "
                "not mean."
            ),
            heading="Legal notice",
            sections=[
                Section(
                    heading="Publisher",
                    paragraphs=[
                        "trustyfile.com is published by a private individual, on a "
                        "non-professional basis. As article 1-1 of French law "
                        "no. 2004-575 of 21 June 2004 (LCEN) allows, their identity "
                        "has been given to the host.",
                        f"Contact: {CONTACT}",
                    ],
                ),
                Section(heading="Host", paragraphs=[HOST]),
                Section(
                    heading="Intellectual property",
                    paragraphs=[
                        "The site's texts, code and graphics are protected. Any "
                        "reproduction requires written permission.",
                    ],
                ),
                Section(
                    heading="What a result means",
                    paragraphs=[
                        "trustyfile estimates a risk from what the file contains. "
                        "It is neither an expert opinion nor proof: a result does not "
                        "guarantee that a document is genuine or forged. When in "
                        "doubt, check with the document's issuer.",
                    ],
                ),
            ],
        ),
        LegalPage(
            key="privacy",
            modified="2026-12-28",
            title="Privacy Policy | trustyfile",
            description=(
                "What trustyfile does with your documents and data: PDF analysed in "
                "memory and never kept, account results encrypted, cookieless "
                "analytics, your rights."
            ),
            heading="Privacy",
            sections=[
                Section(
                    heading="Controller",
                    paragraphs=[
                        "The site's publisher (see the legal notice). For any "
                        f"question or request: {CONTACT}",
                    ],
                ),
                Section(
                    heading="The documents you analyse",
                    paragraphs=[
                        "An uploaded document is analysed in memory and never "
                        "written to disk. It is deleted after 15 minutes without its "
                        "result being viewed, and at most one hour after upload. Its "
                        "result follows the same rule, unless you are signed in to an "
                        "account (see “The results of your account”). The document "
                        "is used for nothing but the analysis you asked for.",
                        "The 2D-Doc scanner reads the images from your camera on your "
                        "device: they are never sent. Only the content of the code goes to "
                        "the server, to check its signature. It follows the same rule as an "
                        "uploaded document.",
                        "During the analysis, only these may leave the server, to be "
                        "checked:",
                    ],
                    bullets=[
                        "SIREN and SIRET numbers found in the document, sent to the "
                        "French public company register (api.gouv.fr);",
                        "VAT numbers, sent to the European Commission's VIES service;",
                        "the file's SHA-256 fingerprint, sent to VirusTotal. The file "
                        "itself is never sent.",
                    ],
                ),
                Section(
                    heading="The 2D-Doc Scan app",
                    paragraphs=[
                        "The phone app reads and checks 2D-Docs on your device, without our "
                        "server. The camera's images and the content of the codes are not "
                        "saved, sent or shared.",
                        "It has no account, no ads and no analytics. It asks for the camera "
                        "only to read the codes.",
                    ],
                ),
                Section(
                    heading="Your feedback",
                    paragraphs=[
                        "When you rate a result, we keep the vote, the verdict, the "
                        "document type, the language and, if you write one, your "
                        "comment. No name, no file. Feedback is used to improve the "
                        "analysis.",
                    ],
                ),
                Section(
                    heading="Your account",
                    paragraphs=[
                        "If you create an account, we keep your e-mail address, the date "
                        "it was created and the date of your last visit, until you delete "
                        "the account in “My account”, or after 2 years without a visit. Using the "
                        "account's API key counts as a visit. No "
                        "password: you receive a link, valid for 15 minutes.",
                        f"To apply the limit of {ACCOUNT_PER_DAY} PDFs a day, we keep the time of your analyses "
                        "of the day, never the document nor its name. It is erased when the day "
                        "ends, at midnight UTC.",
                        "The e-mail is sent by Brevo, a French company, which receives "
                        "your address and may record that the e-mail was opened and the "
                        "link clicked. To limit the e-mails sent, your IP address is kept "
                        "in memory, never on disk.",
                        "When you ask for a link, a cookie named "
                        "<code>__Host-link</code> recognises your browser for 15 minutes, "
                        "so that the link signs you in without another step. Once you are "
                        "signed in, a cookie named <code>__Host-session</code> keeps your "
                        "session open: it ends after 7 days without a visit, and after 30 "
                        "days at most. A third one, <code>__Host-name</code>, holds the "
                        "start of your address, before the “@”, to show it at the top "
                        "of the pages. A button in “My account” ends the session on all your "
                        "devices. These cookies serve nothing else, so no "
                        "consent is asked. We keep only a fingerprint of the link and of "
                        "the session.",
                    ],
                ),
                Section(
                    heading="The results of your account",
                    paragraphs=[
                        "When you analyse a PDF on the website while signed in, we keep its "
                        "report so that you find it again in “My account”: file name, date, "
                        "verdict, score and findings, which may quote the document (dates, "
                        "amounts, IBAN). With it, a small image of the first page, 160 pixels "
                        "wide at most, to recognise the document: its body text cannot be read, "
                        "a title or an amount in large type may be. No image for a scanned page, "
                        "without text, nor for a document recognised as an identity document. Never the PDF. Analyses made through "
                        "the API or from Claude are not kept.",
                        "A report and its image are erased after 1 day. In “My account”, you can choose 7 "
                        "days, 30 days or to keep nothing: a shorter time also applies to the "
                        "reports already kept. You can also delete one of them, or all, at "
                        "once. Deleting the account erases them.",
                        "The reports and the images are encrypted in the database, and the key is kept "
                        "elsewhere. No other account can read them. They are used for nothing "
                        "but showing them to you.",
                    ],
                ),
                Section(
                    heading="API keys",
                    paragraphs=[
                        "The API key you create in “My account” is not stored: only its "
                        "first characters, a fingerprint and the date it was created, "
                        "erased when you replace it, revoke it or delete the account. Its "
                        "analyses are counted with those of the account.",
                        "For an API key we create at your request, we keep the name and "
                        "email address given when it was created, and the number of "
                        "analyses run each month to apply the quota. The key itself is "
                        "not stored either: only its first characters and a fingerprint.",
                        f"Without a key or an account, on the website or from Claude, {FREE_PER_DAY} analysis a day is "
                        "free. To count it, your IP address is kept in memory, never on "
                        "disk, and erased at the first free analysis of another day.",
                    ],
                ),
                Section(
                    heading="Analytics",
                    paragraphs=[
                        "The site counts visits with Umami, hosted in the European "
                        "Union. Umami sets no cookie and does not follow visitors "
                        "across sites, so no consent is asked.",
                    ],
                ),
                Section(
                    heading="Hosting",
                    paragraphs=[
                        "The site is hosted by Railway Corporation, a US company. "
                        "Like any host, it keeps technical logs, which include IP "
                        "addresses, to run and protect the service.",
                    ],
                ),
                Section(
                    heading="Legal basis and your rights",
                    paragraphs=[
                        "The analysis is run, and the account kept, because you ask for it; feedback and "
                        "analytics rest on the legitimate interest in improving the "
                        "service.",
                        "You may ask to access, correct or erase your data, or object "
                        f"to its use: {CONTACT}. You may also complain to the French "
                        'data protection authority, the <a href="https://www.cnil.fr">CNIL</a>.',
                    ],
                ),
            ],
        ),
    ],
}
