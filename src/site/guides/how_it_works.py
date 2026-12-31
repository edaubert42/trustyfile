"""The how it works guide, French and English."""

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.site.content import Guide, Section

# The method page: what an answer engine needs to describe trustyfile
# itself ("is trustyfile reliable?", "what does it check?") without
# guessing. Every claim here mirrors the code; update it with the code.
FR = Guide(
    slug="comment-fonctionne-trustyfile",
    audience="method",
    counterpart="how-trustyfile-works",
    published="2026-11-11",
    modified="2026-12-30",
    title="Comment fonctionne trustyfile : méthode et limites",
    description=(
        "Ce que trustyfile vérifie dans un PDF, comment les indices "
        "deviennent un score de confiance, ce qu'il ne peut pas prouver et "
        "ce que deviennent vos documents."
    ),
    heading="Comment trustyfile analyse un document",
    intro=(
        "trustyfile est un outil gratuit qui cherche, dans un PDF, les "
        "traces techniques d'une falsification. Il ne lit pas le document "
        "comme un humain : il examine la façon dont le fichier a été "
        "fabriqué, puis il pèse les indices trouvés. Cette page décrit la "
        "méthode, et surtout ses limites."
    ),
    key_points=[
        (
            "trustyfile examine chaque PDF avec 18 modules d'analyse : "
            "métadonnées, révisions, polices, texte recouvert ou invisible, "
            "images, empreinte binaire du logiciel producteur, calculs, "
            "identifiants d'entreprise, signatures PAdES et codes 2D-Doc."
        ),
        (
            "Chaque anomalie devient un indice pondéré ; leur combinaison donne "
            "un score de 0 à 100 et un niveau de risque, et chaque livraison "
            "passe près de 1 900 tests automatisés dans l'image Docker de "
            "production."
        ),
        (
            "Un document qui ne contient rien d'examinable, comme un scan "
            "aplati sans couche texte, est déclaré « non vérifiable » au lieu "
            "de recevoir un bon score par défaut."
        ),
        (
            "Un score élevé signale peu de traces de manipulation, pas une "
            "authenticité certaine ; seules une signature PDF PAdES qualifiée "
            "intacte de l'émetteur ou une signature 2D-Doc ECDSA valide "
            "apportent une preuve cryptographique."
        ),
    ],
    sections=[
        Section(
            heading="Ce qui est examiné",
            paragraphs=[
                "Le fichier déposé traverse <strong>18 modules d'analyse</strong>, "
                "chacun spécialisé dans une famille de traces techniques :",
            ],
            bullets=[
                "<strong>Métadonnées</strong> : logiciel producteur, dates de "
                "création et de modification, divergence entre Info et XMP, "
                "passage par un convertisseur en ligne.",
                "<strong>Structure du PDF</strong> (<a href=\"https://www.iso.org/standard/75839.html\">norme ISO 32000-2</a>) : "
                '<a href="/guides/savoir-si-un-pdf-a-ete-modifie">révisions incrémentales</a>, '
                "objets supprimés mais toujours présents, JavaScript, "
                "signatures électroniques PAdES.",
                "<strong>Empreinte du producteur</strong> : la façon dont le "
                "fichier est écrit, octet par octet, qui trahit un champ "
                "Producer falsifié ou effacé.",
                "<strong>Texte</strong> : police qui change au milieu d'une "
                "ligne, texte recouvert par un rectangle, texte invisible qui "
                "contredit ce qui est affiché, montant ou IBAN écrit "
                "autrement que le reste de la page, ou visible sur la page et "
                "absent de son texte.",
                "<strong>Images</strong> : collages, "
                "métadonnées EXIF, analyse du niveau d'erreur (ELA) sur les "
                "zones retouchées.",
                "<strong>Contenu</strong> : dates impossibles, montants "
                "incohérents, calculs d'un bulletin de salaire, totaux d'une "
                "facture électronique comparés à son XML.",
                "<strong>Identifiants</strong> : clés de contrôle SIREN, SIRET, "
                "TVA et IBAN, accord entre le RIB, l'IBAN et le BIC, "
                "existence de l'entreprise auprès de l'INSEE.",
                "<strong>Preuves cryptographiques et codes officiels</strong> : "
                "signatures PDF PAdES vérifiées hors ligne, code 2D-Doc décodé "
                "et signature ECDSA vérifiée, bande MRZ des pièces d'identité.",
            ],
        ),
        Section(
            heading="Des indices pesés, pas une liste de règles",
            paragraphs=[
                "Chaque anomalie devient un indice, avec un poids qui dépend "
                "de sa force : une police changée au milieu d'un mot pèse plus "
                "qu'un passage par un compresseur en ligne. Les indices sont "
                "combinés en un score de 0 à 100 et un niveau de risque "
                "(faible, moyen, élevé ou critique).",
                "Le type de document compte aussi. trustyfile reconnaît "
                '<a href="/guides/verifier-une-facture-falsifiee">une facture</a>, '
                "un bulletin de salaire, une pièce d'identité ou une "
                "attestation, et n'interprète pas un indice de la même façon "
                "partout : ce qui est normal pour un genre de document ne doit "
                "pas le pénaliser.",
                "La page de résultats explique chaque indice en une phrase et "
                "entoure, sur l'aperçu du document, la zone concernée. Pour "
                "éviter les régressions silencieuses, chaque version exécutée "
                "en production passe <strong>près de 1 900 tests automatisés "
                "en intégration continue</strong> directement dans l'image "
                "Docker de production.",
            ],
            table=(
                ("Niveau de signal", "Ce qui est vérifié", "Portée de la conclusion"),
                [
                    (
                        "<strong>Preuves cryptographiques (PAdES qualifié, 2D-Doc ANTS)</strong>",
                        "Signature PDF vérifiée hors ligne avec pyHanko (770 AC eIDAS), signature ECDSA 2D-Doc (certificats ANTS) et comparaison au texte",
                        "Prouve l'intégrité des seuls octets signés (PAdES) ou champs encodés (2D-Doc) ; ne couvre ni les ajouts postérieurs à la signature ni le reste de la page",
                    ),
                    (
                        "<strong>Preuves structurelles (révisions, texte recouvert)</strong>",
                        "Montant modifié entre deux révisions incrémentales, ancien IBAN masqué sous un rectangle blanc, objet supprimé encore lisible",
                        "Montre matériellement deux versions contradictoires à l'intérieur du même fichier PDF",
                    ),
                    (
                        "<strong>Indices heuristiques (éditeur en ligne, polices)</strong>",
                        "Réécriture par un convertisseur grand public, substitution de police sur un chiffre, empreinte binaire incohérente avec <code>Producer</code>",
                        "Signal pondéré selon le type de pièce : indicatif seul, fort lorsque plusieurs convergent sur une même zone",
                    ),
                    (
                        "<strong>Scan sans couche texte (Non vérifiable)</strong>",
                        "Image aplatie ou photo dépourvue de couche texte, de polices, d'historique d'objets et de code officiel lisible",
                        "Aucun score attribué : faute de matière analysable, l'outil affiche « non vérifiable » et invite à demander le PDF natif",
                    ),
                ],
            ),
        ),
        Section(
            heading="Savoir dire « non vérifiable »",
            paragraphs=[
                "Un scan aplati ou une photo ne contient ni couche texte, ni "
                "polices, ni historique : la plupart des contrôles n'ont rien à "
                "examiner. L'absence d'anomalie ne prouve alors rien, et "
                "trustyfile affiche « non vérifiable », sans score, plutôt qu'un "
                "bon score par défaut. Demander le PDF d'origine rend la "
                "vérification possible.",
            ],
        ),
        Section(
            heading="Les deux contrôles cryptographiques : PAdES qualifié et 2D-Doc",
            paragraphs=[
                "Les indices structurels et heuristiques rendent une "
                "falsification plus ou moins probable. Deux contrôles reposent "
                "en revanche sur la cryptographie à clé publique et sont "
                "exécutés entièrement hors ligne :",
                "D'une part, lorsqu'un PDF porte une <strong>signature "
                "électronique PAdES</strong> de son émetteur, trustyfile la "
                "vérifie hors ligne avec pyHanko à partir de <strong>770 "
                "autorités de certification embarquées</strong> issues des "
                "<a href=\"https://eidas.ec.europa.eu/efda/tl-browser/\">listes de confiance européennes (EU Trusted Lists)</a> : "
                "une signature qualifiée intacte garantit que les octets signés "
                "n'ont pas changé depuis son scellement. Du contenu peut "
                "toutefois être ajouté au fichier après la signature : "
                "trustyfile l'examine à part. D'autre part, "
                "lorsqu'un document porte un code 2D-Doc, trustyfile vérifie "
                "sa signature ECDSA hors ligne avec les certificats publiés par "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">l'ANTS</a>. "
                "Le <a href=\"/guides/2d-doc-verifier-un-document-officiel\">guide "
                "sur le 2D-Doc</a> détaille ce que cela prouve, et ce que cela "
                "ne prouve pas.",
            ],
        ),
        Section(
            heading="Ce que trustyfile ne peut pas faire",
            bullets=[
                "Certifier qu'un document non signé est authentique : un score "
                "élevé signale peu de traces de manipulation, rien de plus.",
                "Détecter à coup sûr un faux fabriqué de bout en bout avec le "
                "logiciel d'origine : il peut ne laisser aucune trace d'édition.",
                "Savoir à qui appartient un compte bancaire, ou si la personne "
                "qui envoie un document est bien celle qu'elle prétend être.",
                "Remplacer la vérification auprès de l'émetteur : SVAIR pour un "
                "avis d'imposition, le code de sécurité Urssaf pour une "
                "attestation de vigilance, un appel au fournisseur pour un "
                "changement de RIB.",
            ],
        ),
        Section(
            heading="Ce que deviennent vos documents",
            paragraphs=[
                "Le fichier est analysé puis supprimé. La page de résultats est "
                "gardée en mémoire seulement, et disparaît après quinze minutes "
                "sans consultation, une heure au plus. Si vous êtes connecté à un "
                "compte, son rapport et une petite image de la première page "
                "(jamais le PDF) y sont aussi gardés, chiffrés, pendant 1 jour ou "
                "le temps que vous choisissez : rien, 7 ou 30 jours. Seuls l'empreinte du "
                "fichier et les identifiants d'entreprise (SIRET, TVA) peuvent "
                "être envoyés à des services externes (VirusTotal, INSEE, "
                "<a href=\"https://ec.europa.eu/taxation_customs/vies/\">VIES</a>) "
                "pour les vérifier.",
                f"L'analyse est gratuite : {FREE_PER_DAY} PDF par jour sans inscription, "
                f"{ACCOUNT_PER_DAY} avec un compte gratuit. Elle "
                'existe aussi <a href="/api/docs">depuis Claude et par API</a> : '
                "POST /api/v1/analyze renvoie le même rapport JSON que la page "
                "de résultats.",
            ],
        ),
    ],
    faq=[
        (
            "trustyfile est-il fiable ?",
            "trustyfile inspecte le PDF avec 18 modules techniques et explique "
            "chaque anomalie détectée, mais il n'est pas un tiers certificateur. "
            "Un score élevé indique peu de traces d'édition et un scan aplati "
            "est déclaré non vérifiable. Seules une signature PAdES qualifiée "
            "intacte ou une signature 2D-Doc valide prouvent cryptographiquement "
            "l'intégrité des données signées.",
        ),
        (
            "trustyfile conserve-t-il mes documents ?",
            "Non, le fichier PDF déposé est supprimé sitôt l'analyse terminée "
            "et le rapport temporaire en mémoire expire après quinze minutes "
            "sans lecture, une heure au maximum. Si vous utilisez un compte, "
            "seuls le rapport chiffré et une miniature de la première page "
            "sont gardés selon la durée choisie : zéro, un, sept ou trente "
            "jours.",
        ),
        (
            "Peut-on utiliser trustyfile par API ?",
            f"Oui, vous pouvez créer une clé dans « Mon compte » pour analyser "
            f"jusqu'à {ACCOUNT_PER_DAY} PDF par jour gratuitement, répartis entre "
            "le site web, le serveur MCP et l'API REST. L'endpoint "
            "POST /api/v1/analyze accepte un PDF et renvoie le rapport "
            "complet en JSON, documenté sur trustyfile.com/api/docs.",
        ),
    ],
)

# The method page — see its French counterpart for why it exists.
EN = Guide(
    slug="how-trustyfile-works",
    audience="method",
    counterpart="comment-fonctionne-trustyfile",
    published="2026-11-11",
    modified="2026-12-30",
    title="How trustyfile works: method and limits",
    description=(
        "What trustyfile checks in a PDF, how the evidence becomes a trust "
        "score, what it cannot prove, and what happens to your documents."
    ),
    heading="How trustyfile analyses a document",
    intro=(
        "trustyfile is a free tool that looks for the technical traces of "
        "forgery in a PDF. It does not read the document the way a person "
        "does: it examines how the file was made, then weighs the evidence "
        "it finds. This page describes the method, and above all its limits."
    ),
    key_points=[
        (
            "trustyfile examines every PDF across 18 analysis modules: "
            "metadata, revisions, fonts, covered or invisible text, images, "
            "the producing software's binary fingerprint, arithmetic, company "
            "identifiers, PAdES signatures and 2D-Doc codes."
        ),
        (
            "Every anomaly becomes a weighted piece of evidence combined into "
            "a 0 to 100 score and risk level, backed by around 1,900 automated "
            "CI tests run inside the production Docker image on every release."
        ),
        (
            "A document with nothing to examine, such as a flattened scan "
            "without a text layer, is marked \"unverifiable\" instead of "
            "receiving a good score by default."
        ),
        (
            "A high score means few signs of manipulation, not certain "
            "authenticity; only an intact qualified PAdES PDF signature from "
            "the issuer or a valid 2D-Doc ECDSA signature provides "
            "cryptographic proof."
        ),
    ],
    sections=[
        Section(
            heading="What gets examined",
            paragraphs=[
                "The uploaded file runs through <strong>18 analysis "
                "modules</strong>, each one specialised in one family of "
                "technical traces:",
            ],
            bullets=[
                "<strong>Metadata</strong>: producing software, creation and "
                "modification dates, Info versus XMP mismatches, a pass "
                "through an online converter.",
                "<strong>PDF structure</strong> (<a href=\"https://www.iso.org/standard/75839.html\">ISO 32000-2</a>): "
                '<a href="/en/guides/how-to-tell-if-a-pdf-was-modified">incremental revisions</a>, '
                "deleted objects still present, JavaScript, PAdES digital "
                "signatures.",
                "<strong>Producer fingerprint</strong>: the way the file is "
                "written, byte by byte, which gives away a forged or stripped "
                "Producer field.",
                "<strong>Text</strong>: a font change mid-line, text covered by "
                "a rectangle, invisible text that contradicts what is shown, an "
                "amount or an IBAN not written like the rest of the page, or "
                "seen on the page and absent from its text.",
                "<strong>Images</strong>: pasted blocks, EXIF "
                "metadata, error level analysis (ELA) on edited areas.",
                "<strong>Content</strong>: impossible dates, inconsistent "
                "amounts, pay slip arithmetic, e-invoice totals compared with "
                "their XML.",
                "<strong>Identifiers</strong>: SIREN, SIRET, VAT and IBAN check "
                "digits, bank details and BIC that match the IBAN, the "
                "company's existence in the French INSEE register.",
                "<strong>Cryptographic proofs and official codes</strong>: "
                "offline PAdES signature verification, 2D-Doc decoding and "
                "ECDSA signature checks, and MRZ lines on identity documents.",
            ],
        ),
        Section(
            heading="Weighed evidence, not a checklist",
            paragraphs=[
                "Every anomaly becomes a piece of evidence, weighted by its "
                "strength: a font changed in the middle of a word weighs more "
                "than a pass through an online compressor. The evidence is "
                "combined into a score from 0 to 100 and a risk level (low, "
                "medium, high or critical).",
                "The type of document matters too. trustyfile recognises "
                '<a href="/en/guides/how-to-spot-a-tampered-invoice">an invoice</a>, '
                "a pay slip, an identity document or an official certificate, "
                "and does not read a clue the same way everywhere: what is "
                "normal for one kind of document must not count against it.",
                "The results page explains each finding in one sentence and "
                "outlines, on the document preview, the area it concerns. To "
                "guard against regressions, every release runs <strong>around "
                "1,900 automated CI tests</strong> directly inside the "
                "production Docker image.",
            ],
            table=(
                ("Signal tier", "What is checked", "Scope of conclusion"),
                [
                    (
                        "<strong>Cryptographic proofs (qualified PAdES, ANTS 2D-Doc)</strong>",
                        "Offline PDF signature check with pyHanko (770 EU Trusted List CAs), offline 2D-Doc ECDSA check (ANTS certificates) and text comparison",
                        "Proves integrity of the signed bytes (PAdES) or encoded fields (2D-Doc) only; covers neither content appended after signing nor the rest of the page",
                    ),
                    (
                        "<strong>Structural evidence (revisions, covered text)</strong>",
                        "Amount altered across incremental revisions, old IBAN hidden under a white rectangle, deleted object still readable in bytes",
                        "Shows two contradictory states physically coexisting inside the same PDF file",
                    ),
                    (
                        "<strong>Heuristic clues (online editor, fonts)</strong>",
                        "Rewrite by a consumer converter, mid-line font substitution on a figure, binary fingerprint mismatching <code>Producer</code>",
                        "Weighted by document type: a prompt to check when isolated, strong when several clues converge on one field",
                    ),
                    (
                        "<strong>Scan without a text layer (Unverifiable)</strong>",
                        "Flattened image or photo lacking a text layer, embedded fonts, object history and any readable official barcode",
                        "No score awarded: with nothing to inspect, trustyfile reports \"unverifiable\" and advises requesting the native PDF",
                    ),
                ],
            ),
        ),
        Section(
            heading="Knowing when to say \"unverifiable\"",
            paragraphs=[
                "A flattened scan or a photo has no text layer, no fonts and "
                "no history: most checks have nothing to examine. Finding no "
                "anomaly then proves nothing, and trustyfile shows "
                "\"unverifiable\", with no score, rather than a good score by "
                "default. Asking for the original PDF makes verification "
                "possible.",
            ],
        ),
        Section(
            heading="The two cryptographic checks: qualified PAdES and 2D-Doc",
            paragraphs=[
                "Structural and heuristic clues make forgery more or less "
                "likely. Two checks, however, rest on public-key cryptography "
                "and run completely offline:",
                "First, when a PDF carries an issuer's <strong>PAdES digital "
                "signature</strong>, trustyfile verifies it offline with "
                "pyHanko against <strong>770 bundled certificate "
                "authorities</strong> from the "
                "<a href=\"https://eidas.ec.europa.eu/efda/tl-browser/\">EU Trusted Lists</a>: "
                "an intact qualified signature proves not a single signed byte "
                "was altered after sealing. Content can still be appended to "
                "the file after signing: trustyfile examines it separately. "
                "Second, when a document carries a "
                "2D-Doc barcode, trustyfile verifies its ECDSA signature "
                "offline against the certificates published by the "
                "<a href=\"https://ants.gouv.fr/Les-solutions/2D-Doc\">French ANTS</a>. "
                "The <a href=\"/en/guides/2d-doc-verifying-official-documents\">2D-Doc "
                "guide</a> details what that proves, and what it does not.",
            ],
        ),
        Section(
            heading="What trustyfile cannot do",
            bullets=[
                "Certify that an unsigned document is genuine: a high score "
                "means few signs of manipulation, nothing more.",
                "Reliably detect a forgery built from scratch with the "
                "original software: it may leave no editing trace at all.",
                "Tell who owns a bank account, or whether the person sending "
                "a document is who they claim to be.",
                "Replace checking with the issuer: SVAIR for a French tax "
                "notice, the URSSAF security code for a vigilance certificate, "
                "a call to the supplier for a change of bank details.",
            ],
        ),
        Section(
            heading="What happens to your documents",
            paragraphs=[
                "The file is analysed, then deleted. The results page is kept "
                "in memory only, and disappears after fifteen minutes without "
                "being viewed, one hour at most. If you are signed in to an "
                "account, its report and a small image of the first page "
                "(never the PDF) are also kept there, "
                "encrypted, for 1 day or the time you choose: nothing, 7 or "
                "30 days. Only the file's hash and the "
                "company identifiers (SIRET, VAT) may be sent to outside "
                "services (VirusTotal, INSEE, "
                "<a href=\"https://ec.europa.eu/taxation_customs/vies/\">VIES</a>) "
                "to check them.",
                f"The analysis is free: {FREE_PER_DAY} PDF a day with no sign-up, "
                f"{ACCOUNT_PER_DAY} with a free account. It is also "
                'available <a href="/api/docs">from Claude and through the API</a>: '
                "POST /api/v1/analyze returns the same JSON report as the "
                "results page.",
            ],
        ),
    ],
    faq=[
        (
            "Is trustyfile reliable?",
            "trustyfile inspects each PDF across 18 technical modules and "
            "explains every anomaly it finds, acting as decision support "
            "rather than a certification authority. A high score signals few "
            "editing traces and a flat scan is marked unverifiable. Only an "
            "intact qualified PAdES signature or a valid 2D-Doc signature "
            "cryptographically proves signed data integrity.",
        ),
        (
            "Does trustyfile keep my documents?",
            "No, the uploaded PDF file is deleted immediately after analysis "
            "and the in-memory results page expires after fifteen minutes "
            "without viewing, or one hour at most. When signed in to an "
            "account, only the encrypted report and a first-page thumbnail "
            "are stored for your chosen retention period: zero, one, seven or "
            "thirty days.",
        ),
        (
            "Can trustyfile be used through an API?",
            f"Yes, you can generate an API key in My account to analyse up to "
            f"{ACCOUNT_PER_DAY} PDFs per day for free across the web app, local "
            "MCP server and REST API combined. Sending a file to "
            "POST /api/v1/analyze returns the full JSON report documented at "
            "trustyfile.com/api/docs.",
        ),
    ],
)
