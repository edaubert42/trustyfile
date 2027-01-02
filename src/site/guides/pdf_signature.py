"""The PDF digital signature verification guide, French and English."""

from src.site.content import Guide, Section

FR = Guide(
    slug="verifier-une-signature-electronique-pdf",
    audience="method",
    document_type="",
    counterpart="how-to-verify-a-pdf-digital-signature",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["verifier-un-siret", "verifier-un-siren"],
    title="Vérifier une signature électronique PDF (PAdES et eIDAS)",
    description=(
        "Tampon visuel ou vrai dictionnaire PAdES, liste de confiance "
        "eIDAS, identité du signataire et modifications après signature : "
        "comment vérifier un PDF signé."
    ),
    heading="Comment vérifier une signature électronique dans un PDF",
    intro=(
        "Une mention « Signé électroniquement » imprimée en bas d'un PDF ne "
        "prouve rien par elle-même : n'importe qui peut coller une image de "
        "tampon ou une phrase sur une page. Une véritable signature "
        "électronique PDF (PAdES) est un objet cryptographique intégré au "
        "fichier qui scelle ses octets et identifie son auteur grâce à un "
        "certificat, à condition de vérifier à la fois l'intégrité, "
        "l'autorité de certification et le nom du signataire."
    ),
    key_points=[
        (
            "Un tampon visuel « Signé électroniquement » sans dictionnaire "
            "cryptographique /Sig dans le PDF n'est qu'une image ou du texte "
            "modifiable, jamais une signature vérifiable."
        ),
        (
            "Une vraie signature PAdES relie les octets du fichier à un "
            "certificat : elle révèle si le document a été altéré après "
            "signature et si l'autorité figure sur la liste de confiance "
            "européenne eIDAS."
        ),
        (
            "Vérifiez toujours qui a signé : un fraudeur muni d'un certificat "
            "valide, ou le client lui-même, peut signer une fausse facture au "
            "nom d'un autre émetteur."
        ),
        (
            "Une validation hors ligne ne vérifie ni la révocation en temps "
            "réel (CRL/OCSP) ni la date exacte de signature lorsqu'aucun "
            "horodatage qualifié n'est joint."
        ),
    ],
    sections=[
        Section(
            heading="Tampon visuel contre vraie signature PAdES",
            paragraphs=[
                "Dans un PDF, deux réalités très différentes se cachent sous "
                "l'expression « signature électronique ». La première est un "
                "simple élément visuel : une image de paraphe, un bloc texte "
                "« Signé électroniquement (eIDAS, PAdES) » ou un certificat "
                "d'audit collé en dernière page. Si le fichier ne contient "
                "aucun objet de signature PDF (<code>/FT /Sig</code>), cette "
                "mention ne protège aucun octet du document : elle demande "
                "simplement d'être crue sur parole.",
                "La seconde est une signature cryptographique au format PAdES "
                "(<em>PDF Advanced Electronic Signatures</em>). Le logiciel du "
                "signataire calcule une empreinte de tous les octets du "
                "fichier (hors l'emplacement réservé à la signature, défini "
                "par le champ <code>/ByteRange</code>), chiffre cette "
                "empreinte avec sa clé privée et embarque le résultat dans "
                "<code>/Contents</code> avec son certificat X.509. Tout "
                "lecteur compatible peut alors vérifier mathématiquement si "
                "les octets signés ont changé d'un seul bit.",
                "Attention aux faux positifs : un PDF légitimement signé puis "
                "« réimprimé en PDF » perd sa signature cryptographique tout "
                "en gardant son tampon visuel. L'absence de signature face à "
                "une mention eIDAS ou PAdES est donc un signal qui impose de "
                "demander le fichier original, jamais une preuve automatique "
                "de falsification.",
            ],
        ),
        Section(
            heading="Le cadre eIDAS et la liste de confiance européenne",
            paragraphs=[
                "Le <a href=\"https://eur-lex.europa.eu/eli/reg/2014/910/oj\">"
                "règlement européen eIDAS (UE n° 910/2014)</a> distingue "
                "trois niveaux de signature (simple, avancée, qualifiée) ainsi "
                "que les cachets électroniques utilisés par les entreprises "
                "pour sceller automatiquement factures et attestations. La "
                "différence décisive tient à qui a vérifié l'identité du "
                "titulaire du certificat.",
                "N'importe qui peut générer un certificat auto-signé portant "
                "le nom d'une grande entreprise ou d'une banque : la signature "
                "sera mathématiquement « intacte », mais aucun tiers de "
                "confiance n'a contrôlé l'identité inscrite dedans. À "
                "l'inverse, un certificat qui remonte à une autorité de "
                "certification qualifiée inscrite sur la <a href=\"https://"
                "eidas.ec.europa.eu/efda/tl-browser/\">liste de confiance "
                "européenne (EU Trusted List)</a> atteste que cette autorité "
                "a contrôlé l'organisation ou la personne avant d'émettre le "
                "certificat.",
                "Le PDF déposé sur trustyfile est envoyé à son serveur et "
                "analysé là. La signature y est validée avec pyHanko, sans "
                "interroger de service tiers, contre un magasin embarqué de "
                "770 autorités de certification qualifiées issues de la liste "
                "européenne.",
            ],
        ),
        Section(
            heading="Ce que les différents états de signature signifient",
            paragraphs=[
                "Un lecteur PDF ou un outil d'analyse n'affiche pas un simple "
                "« vrai » ou « faux ». Chaque état répond à une question "
                "précise sur l'intégrité du fichier et sur la confiance "
                "accordée au signataire.",
            ],
            table=(
                ("État observé", "Ce qui est présent dans le PDF", "Ce que cela prouve", "Conduite à tenir"),
                [
                    (
                        "Tampon visuel sans <code>/Sig</code>",
                        "Texte ou image « Signé électroniquement », aucun dictionnaire de signature",
                        "Rien sur l'intégrité ni sur l'identité ; le fichier a pu être édité ou réimprimé en PDF",
                        "Demander le PDF original signé ; contrôler les traces de retouche (<a href=\"/guides/savoir-si-un-pdf-a-ete-modifie\">PDF modifié</a>)",
                    ),
                    (
                        "Certificat auto-signé",
                        "Signature PAdES intacte, mais émetteur et sujet identiques hors liste eIDAS",
                        "Les octets n'ont pas bougé depuis la signature, mais personne n'a vérifié le nom du signataire",
                        "Ne pas se fier au nom affiché ; recouper l'émetteur hors du fichier",
                    ),
                    (
                        "PAdES qualifié intact",
                        "Empreinte valide couvrant le fichier, chaîne remontant à la liste eIDAS",
                        "L'organisme certifié a scellé ces octets exacts (sous réserve d'identité conforme à l'émetteur)",
                        "Vérifier que le titulaire du certificat est bien l'émetteur du document",
                    ),
                    (
                        "Modifié après signature",
                        "Octets signés altérés ou révision ajoutée changeant le contenu au-delà des mises à jour LTV",
                        "Le document affiché n'est plus celui que le signataire a scellé",
                        "Rejeter la pièce ou comparer avec la révision signée d'origine",
                    ),
                ],
            ),
        ),
        Section(
            heading="Vérifier que le signataire est bien l'émetteur",
            paragraphs=[
                "C'est le piège le plus souvent oublié : une signature "
                "qualifiée parfaitement valide prouve uniquement que son "
                "titulaire a signé le fichier, pas qu'il est l'auteur légitime "
                "de la facture ou de l'attestation. Une entreprise peut "
                "utiliser son propre cachet eIDAS pour signer une facture "
                "falsifiée au nom d'un fournisseur, ou un client dont le nom "
                "apparaît dans le bloc « Facturé à » peut signer le PDF qu'il "
                "a modifié.",
                "Pour éviter cette substitution, comparez les champs du "
                "certificat, raison sociale (<code>O=</code>) et identifiant "
                "d'organisation (<code>organizationIdentifier</code> au format "
                "ETSI, qui porte le numéro de TVA ou le SIREN), aux mentions "
                "de l'émetteur sur la page, en excluant le bloc client et les "
                "mentions « N° TVA client ». Vous pouvez croiser l'identifiant "
                "avec notre outil pour <a href=\"/outils/verifier-un-siret\">"
                "vérifier un SIRET</a>.",
            ],
        ),
        Section(
            heading="Révisions après signature et signatures supprimées",
            paragraphs=[
                "Le format PDF autorise des mises à jour incrémentales après "
                "une signature : ajout d'un horodatage de longue durée "
                "(données LTV/LTA), remplissage d'un champ de formulaire prévu "
                "ou ajout d'une seconde signature. En revanche, une révision "
                "postérieure qui modifie un montant, un IBAN ou un texte "
                "rompt la garantie. L'analyse différentielle de pyHanko "
                "distingue les ajouts autorisés des modifications de contenu "
                "et vérifie que le lecteur affiche bien la version signée.",
                "Pour contourner l'alerte « document modifié », certains "
                "fraudeurs suppriment ou vident la signature avant d'éditer le "
                "PDF. Un éditeur qui retire seulement le champ laisse souvent "
                "des vestiges dans la structure interne :",
            ],
            bullets=[
                "<strong><code>/SigFlags</code> à 3</strong> : le formulaire "
                "déclare encore que le fichier est signé alors qu'aucun champ "
                "ne porte plus de signature.",
                "<strong>Dictionnaire <code>/DSS</code></strong> : le magasin "
                "de certificats de validation de longue durée reste présent "
                "sans signature associée.",
                "<strong>Permissions <code>/Perms /DocMDP</code></strong> : "
                "les restrictions de modification liées à une signature "
                "subsistent dans le catalogue.",
                "<strong><code>/ByteRange</code> orphelin ou vidé</strong> : "
                "une valeur de signature devenue inutilisée, ou remplie de "
                "zéros dans <code>/Contents</code> afin que le lecteur affiche "
                "une erreur plutôt qu'une altération.",
            ],
        ),
        Section(
            heading="Ce que la vérification hors ligne ne contrôle pas",
            paragraphs=[
                "Une vérification hors ligne n'interroge aucun service "
                "extérieur, mais comporte deux limites techniques qu'il faut "
                "connaître pour interpréter le résultat avec rigueur :",
            ],
            bullets=[
                "<strong>La révocation en temps réel (CRL / OCSP)</strong> : "
                "interroger les listes de révocation exige une connexion "
                "réseau vers l'autorité de certification. Hors ligne, un "
                "certificat révoqué avant sa date d'expiration reste accepté.",
                "<strong>La date réelle de signature</strong> : sans jeton "
                "d'horodatage qualifié, la date inscrite dans la signature est "
                "simplement celle déclarée par le logiciel du signataire. Les "
                "certificats étant contrôlés à cette date déclarée, un "
                "certificat aujourd'hui expiré peut encore valider pour un "
                "document ancien : c'est une date déclarée, pas prouvée.",
            ],
        ),
        Section(
            heading="Compléter le contrôle avec les autres preuves",
            paragraphs=[
                "La signature PAdES n'est qu'un mécanisme parmi d'autres. Sur "
                "les avis d'imposition, bulletins ou justificatifs publics "
                "français, l'authenticité repose souvent sur un cachet "
                "<a href=\"/guides/2d-doc-verifier-un-document-officiel\">"
                "2D-Doc</a> plutôt que sur une signature PDF. Pour comprendre "
                "comment trustyfile combine PAdES, détection de signatures "
                "retirées et analyse structurelle du PDF, consultez <a href=\""
                "/guides/comment-fonctionne-trustyfile\">le fonctionnement de "
                "trustyfile</a>.",
            ],
        ),
    ],
    faq=[
        (
            "Un tampon « Signé électroniquement » sur un PDF suffit-il à prouver son authenticité ?",
            "Non. Une mention visuelle ou une image de signature sans objet "
            "cryptographique /Sig dans la structure du PDF ne protège aucun "
            "octet du fichier. N'importe qui peut l'ajouter avec un éditeur. "
            "Elle peut aussi résulter d'un PDF signé puis réimprimé : il faut "
            "toujours réclamer le fichier original pour vérifier la signature "
            "cryptographique.",
        ),
        (
            "Comment savoir si le certificat d'un PDF signé est fiable ?",
            "Vérifiez que la chaîne de certification remonte à une autorité "
            "qualifiée inscrite sur la liste de confiance européenne eIDAS, "
            "et non à un certificat auto-signé créé par l'expéditeur. "
            "Contrôlez ensuite que la raison sociale et le SIREN ou numéro de "
            "TVA du certificat correspondent bien à l'émetteur du document, "
            "et non au client.",
        ),
        (
            "Une modification après signature invalide-t-elle toujours un PDF signé ?",
            "Pas toujours. Le format PDF autorise certaines mises à jour "
            "incrémentales après signature, comme l'ajout de données de "
            "validation longue durée (LTV/LTA) ou le remplissage d'un champ "
            "prévu. En revanche, toute révision qui modifie un montant, un "
            "IBAN ou le texte visible contredit ce que le signataire a "
            "scellé.",
        ),
        (
            "Que ne vérifie pas une validation PAdES hors ligne ?",
            "Une validation hors ligne ne consulte pas les serveurs CRL ou "
            "OCSP de l'autorité de certification : un certificat révoqué "
            "avant son échéance n'est pas détecté. De plus, sans horodatage "
            "qualifié, la date de signature provient seulement de l'horloge "
            "du signataire et n'est donc pas prouvée indépendamment.",
        ),
    ],
)

EN = Guide(
    slug="how-to-verify-a-pdf-digital-signature",
    audience="method",
    document_type="",
    counterpart="verifier-une-signature-electronique-pdf",
    published="2026-12-30",
    modified="2026-12-30",
    tools=["siret-checker", "siren-checker"],
    title="How to Verify a PDF Digital Signature (PAdES & eIDAS)",
    description=(
        "Visual stamp vs real PAdES signature, EU eIDAS Trusted List, "
        "checking the signer matches the issuer, and spotting post-signing "
        "edits or stripped signatures."
    ),
    heading="How to verify a PDF digital signature",
    intro=(
        "A visible \"Digitally signed\" stamp printed at the bottom of a PDF "
        "proves nothing on its own: anyone can paste an image or a line of "
        "text onto a page. A genuine PDF digital signature (PAdES) is a "
        "cryptographic object embedded in the file that seals its bytes and "
        "identifies the signer through a certificate, provided you check "
        "integrity, the certificate authority and who actually signed."
    ),
    key_points=[
        (
            "A visual \"Digitally signed\" stamp with no /Sig cryptographic "
            "dictionary in the PDF is just editable text or an image, never a "
            "verifiable signature."
        ),
        (
            "A genuine PAdES signature binds the file bytes to a certificate: "
            "it shows whether the document was altered after signing and "
            "whether the issuer chains to the EU eIDAS Trusted List."
        ),
        (
            "Always verify who signed: someone with their own valid "
            "certificate, or even the customer listed on the page, can sign a "
            "forged invoice bearing another company's name."
        ),
        (
            "Offline validation does not query live CRL or OCSP revocation "
            "services, and the signing time is only self-reported unless a "
            "qualified timestamp is embedded."
        ),
    ],
    sections=[
        Section(
            heading="Visual stamp versus a real PAdES signature",
            paragraphs=[
                "Two very different things travel under the label \"electronic "
                "signature\" in a PDF. The first is purely visual: a scanned "
                "signature, a box saying \"Electronically signed (eIDAS, "
                "PAdES)\", or an audit trail pasted on the last page. When the "
                "file contains no PDF signature field (<code>/FT /Sig</code>), "
                "that sentence protects zero bytes: it simply asks to be "
                "taken at its word.",
                "The second is a cryptographic PAdES (<em>PDF Advanced "
                "Electronic Signatures</em>) signature. The signing software "
                "hashes every byte of the file except the placeholder hole "
                "declared in <code>/ByteRange</code>, signs that hash with its "
                "private key and stores the result in <code>/Contents</code> "
                "alongside its X.509 certificate. Any compatible validator can "
                "then test mathematically whether a single signed byte has "
                "changed.",
                "Mind the honest edge case: a legitimately signed PDF that "
                "someone re-printed to PDF loses its cryptographic signature "
                "while keeping the visible stamp. A missing signature next to "
                "an eIDAS or PAdES claim is therefore a prompt to request the "
                "original file, not automatic proof of forgery.",
            ],
        ),
        Section(
            heading="The eIDAS framework and the EU Trusted List",
            paragraphs=[
                "The <a href=\"https://eur-lex.europa.eu/eli/reg/2014/910/oj\">"
                "EU eIDAS Regulation (EU No 910/2014)</a> defines simple, "
                "advanced and qualified electronic signatures, as well as "
                "electronic seals used by organisations to seal invoices and "
                "certificates automatically. The crucial question is who "
                "verified the identity printed inside the certificate.",
                "Anyone can generate a self-signed certificate claiming to "
                "belong to a utility company or a bank: the signature will "
                "verify as mathematically intact, yet no authority ever "
                "checked the name. By contrast, a certificate chaining to a "
                "qualified trust service provider listed on the <a href=\""
                "https://eidas.ec.europa.eu/efda/tl-browser/\">EU Trusted "
                "List</a> means a regulated authority verified that "
                "organisation before issuing the certificate.",
                "A PDF submitted to trustyfile is uploaded to its server and "
                "analysed there. The signature is validated on that server "
                "with pyHanko, without querying any third-party service, "
                "against a bundled store of 770 EU qualified certificate "
                "authorities drawn from the Trusted List.",
            ],
        ),
        Section(
            heading="What each signature state means",
            paragraphs=[
                "A PDF reader or validator does not return a simple true or "
                "false. Each state answers a specific question about file "
                "integrity and trust in the signer.",
            ],
            table=(
                ("Observed state", "What is inside the PDF", "What it proves", "Recommended action"),
                [
                    (
                        "Visual stamp without <code>/Sig</code>",
                        "Text or image claiming eIDAS/electronic signing, no signature dictionary",
                        "Nothing about integrity or identity; the file may have been edited or re-printed to PDF",
                        "Ask for the original signed PDF; check for edit traces (<a href=\"/en/guides/how-to-tell-if-a-pdf-was-modified\">modified PDF guide</a>)",
                    ),
                    (
                        "Self-signed certificate",
                        "Intact PAdES signature, but issuer and subject are identical and outside eIDAS",
                        "The signed bytes have not changed since signing, but no authority verified the signer's name",
                        "Do not trust the displayed identity; verify the issuer out of band",
                    ),
                    (
                        "Intact qualified PAdES",
                        "Valid hash covering the file, chain reaching an EU Trusted List CA",
                        "The certified organisation sealed these exact bytes (once matched to the issuer)",
                        "Confirm the certificate subject is the document's issuer, not another party",
                    ),
                    (
                        "Modified after signing",
                        "Signed bytes altered, or an appended revision changed content beyond LTV updates",
                        "The document on screen is no longer what the signer sealed",
                        "Reject the file or compare it against the originally signed revision",
                    ),
                ],
            ),
        ),
        Section(
            heading="Confirming the signer is the issuer, not the customer",
            paragraphs=[
                "A valid qualified signature proves only that its certificate "
                "holder sealed the file, not that they are the legitimate "
                "issuer printed at the top of the page. Someone holding any EU "
                "qualified certificate can sign a forged invoice in another "
                "company's name, and a customer whose name appears under "
                "\"Billed to\" can sign a tampered invoice themselves.",
                "Always compare the certificate's subject, its organisation "
                "name (<code>O=</code>) and ETSI <code>organizationIdentifier"
                "</code> (carrying a VAT number or national company register "
                "number such as a French SIREN), against the issuer details "
                "on the page, ignoring buyer blocks and customer VAT fields. "
                "For French issuers, you can cross-check the identifier with "
                "our <a href=\"/en/tools/siret-checker\">SIRET checker</a>.",
            ],
        ),
        Section(
            heading="Post-signing revisions and removed signatures",
            paragraphs=[
                "The PDF specification allows certain incremental updates "
                "after signing, such as adding long-term validation data "
                "(LTV/LTA timestamps), filling designated form fields or "
                "applying a counter-signature. Appending a revision that "
                "changes an amount, a date or an IBAN breaks that guarantee. "
                "pyHanko's diff analysis separates permitted updates from real "
                "content changes and checks that viewers render the signed "
                "version.",
                "To avoid triggering a \"document modified\" banner, a forger "
                "may strip or empty the signature before editing. An editor "
                "that drops the field often leaves structural leftovers "
                "behind:",
            ],
            bullets=[
                "<strong><code>/SigFlags 3</code></strong>: the form "
                "dictionary still declares the file signed even though no "
                "signature field remains.",
                "<strong><code>/DSS</code> dictionary</strong>: long-term "
                "validation certificates remain in the catalog with no "
                "signature left to validate.",
                "<strong><code>/Perms /DocMDP</code> permissions</strong>: "
                "modification rules set by a former signature stay in the "
                "file.",
                "<strong>Orphan or emptied <code>/ByteRange</code></strong>: "
                "an unreferenced signature object, or a <code>/Contents</code> "
                "value overwritten with zeros so a reader reports an "
                "unreadable signature instead of tampering.",
            ],
        ),
        Section(
            heading="What offline validation cannot check",
            paragraphs=[
                "Offline validation queries no outside service, but it comes "
                "with two technical boundaries you should factor in when "
                "interpreting a green result:",
            ],
            bullets=[
                "<strong>Live revocation (CRL / OCSP)</strong>: checking "
                "whether a certificate was revoked early requires contacting "
                "the certificate authority over the network. Offline "
                "validation accepts a revoked certificate.",
                "<strong>Unproven signing time</strong>: unless a qualified "
                "timestamp token is embedded, the signing date comes solely "
                "from the signer's software clock. Because offline validators "
                "check certificates at that claimed time, an older document "
                "signed with a certificate that has since expired can still "
                "validate: the date is claimed, not proven.",
            ],
        ),
        Section(
            heading="Combining PAdES with other verification signals",
            paragraphs=[
                "A PDF signature is only one authenticity layer. Many French "
                "public documents such as tax notices and utility proofs rely "
                "on a signed <a href=\"/en/guides/2d-doc-verifying-official-"
                "documents\">2D-Doc barcode</a> instead of PAdES. To see how "
                "trustyfile combines PAdES checks, removed-signature detection "
                "and PDF structural analysis, read <a href=\"/en/guides/how-"
                "trustyfile-works\">how trustyfile works</a>.",
            ],
        ),
    ],
    faq=[
        (
            "Does a visible \"Digitally signed\" stamp on a PDF prove authenticity?",
            "No. A visible stamp or line of text without a cryptographic /Sig "
            "dictionary in the PDF structure protects none of the file's "
            "bytes and can be added in any editor. It can also happen when a "
            "signed PDF is re-printed to PDF, so always ask for the original "
            "signed file.",
        ),
        (
            "How can I tell whether a PDF signature certificate is trustworthy?",
            "Check that the certificate chains to a qualified certificate "
            "authority listed on the EU eIDAS Trusted List rather than being "
            "self-signed. Then confirm that the organisation name and company "
            "identifier inside the certificate match the document's issuer "
            "printed on the page, not the customer or an unrelated party.",
        ),
        (
            "Does every incremental update after signing mean the PDF was tampered with?",
            "No. The PDF format permits certain post-signing incremental "
            "updates, such as adding long-term validation data (LTV/LTA "
            "timestamps), filling allowed form fields or adding a second "
            "signature. Tampering occurs when a later revision alters the "
            "visible text, figures, dates or bank details that the signer "
            "sealed.",
        ),
        (
            "What are the limits of offline PAdES signature verification?",
            "Offline validation contacts no outside service, so it cannot "
            "query live CRL or OCSP servers, meaning a certificate revoked "
            "before expiry is still accepted. In addition, without a "
            "qualified timestamp token, the signing date is only what the "
            "signer's software claimed rather than an independently proven "
            "time.",
        ),
    ],
)
