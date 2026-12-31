"""The browser-side PDF metadata & revisions inspector tool, French and English."""

from src.site.content import Section, Tool

FR = Tool(
    slug="verifier-metadonnees-pdf",
    guides=["savoir-si-un-pdf-a-ete-modifie", "verifier-une-facture-falsifiee"],
    kind="pdfmeta",
    counterpart="pdf-metadata-checker",
    modified="2026-12-30",
    title="Vérifier les métadonnées et révisions d'un PDF",
    description=(
        "Inspectez gratuitement les métadonnées d'un PDF (Producer, Creator, "
        "dates, nombre de révisions %%EOF, signature) 100 % localement dans "
        "votre navigateur."
    ),
    heading="Vérifier les métadonnées d'un PDF",
    intro=(
        "Sélectionnez un fichier PDF pour lire immédiatement ses métadonnées "
        "(logiciel producteur, créateur, dates de création et de modification, "
        "nombre de révisions <code>%%EOF</code>, signature ou chiffrement). "
        "L'inspection se fait 100 % dans votre navigateur : votre fichier "
        "n'est envoyé sur aucun serveur."
    ),
    placeholder="",
    key_points=[
        "Cet outil lit localement dans votre navigateur les champs Info et XMP d'un PDF, compte ses révisions %%EOF et repère les éditeurs en ligne courants sans jamais téléverser le fichier.",
        "Plusieurs révisions %%EOF, un logiciel comme iLovePDF ou Canva, ou une date de modification postérieure à la création signalent un PDF réenregistré après coup.",
        "Les métadonnées se modifient ou s'effacent facilement : pour détecter un texte recouvert, un changement de police ou une retouche visuelle, lancez une analyse complète avec trustyfile.",
    ],
    sections=[
        Section(
            "Ce que cet inspecteur local vérifie",
            paragraphs=[
                "Un fichier conforme à la spécification "
                '<a href="https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml" '
                'rel="noopener noreferrer" target="_blank">PDF (ISO 32000, '
                "Library of Congress)</a> conserve dans sa structure brute "
                "plusieurs indices sur la façon dont il a été produit et "
                "enregistré.",
            ],
            bullets=[
                "<strong>Version et taille</strong> : en-tête <code>%PDF-1.x</code> "
                "ou <code>%PDF-2.x</code>.",
                "<strong>Révisions (<code>%%EOF</code>)</strong> : un PDF "
                "enregistré une seule fois comporte un marqueur <code>%%EOF</code> ; "
                "un enregistrement incrémental en ajoute un nouveau. Le second "
                "marqueur que Word écrit sans rien ajouter n'est pas compté.",
                "<strong>Logiciels (<code>/Producer</code> et "
                "<code>/Creator</code>)</strong> : le programme d'origine et "
                "celui qui a écrit le PDF, avec alerte si un éditeur ou "
                "convertisseur en ligne courant apparaît.",
                "<strong>Dates (<code>/CreationDate</code> et "
                "<code>/ModDate</code>)</strong> : un écart supérieur à une "
                "heure entre la création et la dernière modification est "
                "signalé.",
                "<strong>Signature et chiffrement</strong> : présence de "
                "<code>/ByteRange</code> + <code>/Sig</code> ou de "
                "<code>/Encrypt</code>.",
            ],
        ),
        Section(
            "Inspection locale vs analyse complète trustyfile",
            paragraphs=[
                "Lire les métadonnées dans le navigateur donne un premier tri "
                "instantané sans quitter votre machine, mais ne suffit pas "
                "quand un faussaire nettoie les champs Info ou réimprime le "
                "document en PDF.",
            ],
            table=(
                ("Contrôle", "Inspecteur navigateur", "Analyse complète trustyfile"),
                [
                    ("Métadonnées Info / XMP et dates", "Oui (100 % local)", "Oui + empreinte logiciel"),
                    ("Nombre de révisions <code>%%EOF</code>", "Comptage brut", "Comparaison visuelle avant / après"),
                    ("Texte recouvert ou masqué", "Non", "Oui (détection de superposition)"),
                    ("Changements de police en milieu de ligne", "Non", "Oui"),
                    ("Cohérence des montants, IBAN, SIRET, 2D-Doc", "Non", "Oui + vérification de signature"),
                    ("Confidentialité", "Aucun envoi réseau", "Analysé puis supprimé"),
                ],
            ),
            bullets=[
                '<a href="/guides/savoir-si-un-pdf-a-ete-modifie">Comment '
                "savoir si un PDF a été modifié</a> : comprendre ce que "
                "révèlent les révisions, les dates et les objets supprimés.",
                '<a href="/guides/verifier-une-facture-falsifiee">Vérifier une '
                "facture falsifiée</a> : tous les contrôles au-delà des "
                "métadonnées.",
            ],
        ),
        Section(
            "Limites à garder en tête",
            paragraphs=[
                "L'absence d'alerte sur les métadonnées ne prouve jamais "
                "l'authenticité d'un document : un PDF peut avoir des champs "
                "vides, compressés dans un flux d'objets, ou réécrits par un "
                "outil d'exportation. Inversement, plusieurs révisions "
                "<code>%%EOF</code> peuvent simplement provenir d'une "
                "signature électronique légitime ajoutée après la création.",
            ],
        ),
    ],
    faq=[
        (
            "Mon PDF est-il envoyé sur un serveur lors de l'inspection ?",
            "Non. Le navigateur lit les octets du fichier localement via "
            "FileReader et exécute l'analyse en JavaScript sur votre appareil. "
            "Aucune donnée ne quitte votre navigateur.",
        ),
        (
            "Pourquoi certains PDF n'affichent-ils aucune métadonnée ?",
            "Certains logiciels omettent le dictionnaire Info ou stockent "
            "les métadonnées dans des flux compressés (ObjStm ou XMP "
            "compressé), qu'un inspecteur léger sans décompression ne lit "
            "pas. L'analyse complète trustyfile décompresse la structure du PDF.",
        ),
        (
            "Plusieurs révisions %%EOF signifient-elles toujours une fraude ?",
            "Non. Une signature électronique PAdES ou le remplissage d'un "
            "formulaire ajoute légitimement une révision incrémentale. Il "
            "faut regarder ce qui a changé entre les révisions.",
        ),
    ],
)

EN = Tool(
    slug="pdf-metadata-checker",
    guides=["how-to-tell-if-a-pdf-was-modified", "how-to-spot-a-tampered-invoice"],
    kind="pdfmeta",
    counterpart="verifier-metadonnees-pdf",
    modified="2026-12-30",
    title="PDF Metadata & Revisions Checker (100% In-Browser)",
    description=(
        "Inspect a PDF's metadata (Producer, Creator, dates, %%EOF revision "
        "count, signature flag) locally in your browser with zero file upload."
    ),
    heading="Check PDF metadata and revisions",
    intro=(
        "Select a PDF file to inspect its metadata immediately (Producer, "
        "Creator, creation and modification dates, <code>%%EOF</code> "
        "revision count, digital signature or encryption flags). Everything "
        "runs 100% locally in your browser: your file is never uploaded."
    ),
    placeholder="",
    key_points=[
        "This tool reads a PDF's Info dictionary and uncompressed XMP metadata, counts %%EOF revisions and flags common online editors locally in your browser with zero upload.",
        "Multiple %%EOF revisions, an online editor such as iLovePDF or Canva, or a modification date later than creation indicate the PDF was resaved after initial generation.",
        "Metadata can be stripped or forged easily: to catch covered text, mid-line font switches or visual tampering, run a full trustyfile analysis.",
    ],
    sections=[
        Section(
            "What this local inspector checks",
            paragraphs=[
                "A file built to the "
                '<a href="https://www.loc.gov/preservation/digital/formats/fdd/fdd000474.shtml" '
                'rel="noopener noreferrer" target="_blank">PDF specification '
                "(ISO 32000, Library of Congress)</a> keeps structural clues "
                "about how it was created and resaved.",
            ],
            bullets=[
                "<strong>Version and size</strong>: checks the "
                "<code>%PDF-1.x</code> or <code>%PDF-2.x</code> header.",
                "<strong>Revisions (<code>%%EOF</code>)</strong>: a PDF saved "
                "once has one <code>%%EOF</code> marker; each incremental "
                "update appends another. The second marker Word writes without "
                "adding anything is not counted.",
                "<strong>Software (<code>/Producer</code> and "
                "<code>/Creator</code>)</strong>: shows the originating tool "
                "and warns if a common online PDF editor or converter appears.",
                "<strong>Dates (<code>/CreationDate</code> and "
                "<code>/ModDate</code>)</strong>: flags files modified more "
                "than one hour after creation.",
                "<strong>Signature and encryption</strong>: detects "
                "<code>/ByteRange</code> + <code>/Sig</code> and "
                "<code>/Encrypt</code> markers.",
            ],
        ),
        Section(
            "Local browser check vs full trustyfile analysis",
            paragraphs=[
                "Inspecting metadata in your browser gives an instant first "
                "triage without uploading the file, but cannot see visual or "
                "structural tampering when metadata has been scrubbed or "
                "re-exported.",
            ],
            table=(
                ("Check", "Browser inspector", "Full trustyfile analysis"),
                [
                    ("Info / XMP metadata and dates", "Yes (100% local)", "Yes + software fingerprinting"),
                    ("<code>%%EOF</code> revision count", "Raw count", "Before / after revision diff"),
                    ("Covered or hidden text", "No", "Yes (overlay detection)"),
                    ("Mid-line font switches", "No", "Yes"),
                    ("Amount, IBAN, SIRET & 2D-Doc checks", "No", "Yes + cryptographic verification"),
                    ("Privacy", "Never leaves your device", "Analysed then deleted"),
                ],
            ),
            bullets=[
                '<a href="/en/guides/how-to-tell-if-a-pdf-was-modified">How to '
                "tell if a PDF was modified</a>: what revisions, dates and "
                "deleted objects reveal.",
                '<a href="/en/guides/how-to-spot-a-tampered-invoice">How to '
                "spot a tampered invoice</a>: checks beyond metadata.",
            ],
        ),
        Section(
            "Limits to keep in mind",
            paragraphs=[
                "Clean metadata never proves a PDF is authentic: metadata "
                "fields can be omitted, stored inside compressed object "
                "streams, or rewritten on export. Conversely, multiple "
                "<code>%%EOF</code> revisions can simply come from a "
                "legitimate digital signature appended after creation.",
            ],
        ),
    ],
    faq=[
        (
            "Is my PDF uploaded to any server?",
            "No. Your browser reads the file bytes locally with FileReader "
            "and parses them in JavaScript on your device. Nothing is sent "
            "over the network.",
        ),
        (
            "Why do some PDFs show no metadata fields?",
            "Some generators omit the Info dictionary or store metadata "
            "inside compressed object streams that a lightweight parser does "
            "not inflate. A full trustyfile analysis decompresses the full "
            "PDF structure.",
        ),
        (
            "Do multiple %%EOF revisions always mean tampering?",
            "No. Applying a PAdES digital signature or filling a PDF form "
            "legitimately adds an incremental revision. Checking what "
            "actually changed between revisions is what matters.",
        ),
    ],
)
