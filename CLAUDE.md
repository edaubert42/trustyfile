# trustyfile - Document Fraud Detection

## ⚠️ Learning Mode — IMPORTANT

This is a **learning project**. The developer wants to deeply understand every part of the code, not just have working code.

**Rules for Claude Code:**

1. **Explain before coding** — Before writing any function, explain what it does and WHY we do it this way. Ask if I understood before moving on.

2. **Go step by step** — Don't generate a whole module at once. Break it into small pieces:
   - First: explain the concept
   - Then: write one function
   - Then: test it together
   - Then: move to the next

3. **Comment heavily** — Every function needs:
   - A docstring explaining the purpose
   - Inline comments for non-obvious logic
   - Examples of input/output

4. **Teach the libraries** — When using PyMuPDF, OpenCV, etc., explain:
   - What the library does
   - Why we chose it over alternatives
   - How the specific functions work

5. **Ask me questions** — Regularly check my understanding:
   - "Does this make sense?"
   - "Can you explain back what this function does?"
   - "What do you think happens if we pass X?"

6. **No magic code** — If something looks complex, break it down. No one-liners that do 5 things.

7. **Let me try first** — Sometimes ask me to write the code myself, then review it.

**Example interaction:**
```
Claude: "Now we need to extract metadata from the PDF. PyMuPDF gives us a 
        `metadata` property that returns a dict. Before I write the code, 
        do you know what metadata a PDF typically contains?"
Me: "Creation date, author... not sure what else"
Claude: "Exactly! Also: ModDate, Producer (the software), Creator, Title. 
        Let's write a function that extracts all of these. Here's the plan..."
```

---

## Project Overview

trustyfile is a document fraud detection tool inspired by VirusTotal. Users upload invoices/documents (PDF, images) and the system analyzes them through multiple detection modules, returning a trust score (0-100).

**Target**: a public website (trustyfile.com, deployed on Railway) plus a JSON API.

## Tech Stack

- **Language**: Python 3.11+ (production image: 3.13.18 on Debian 13; CI also
  builds the same Dockerfile on 3.14)
- **PDF Parsing**: PyMuPDF (fitz) - preferred over PyPDF2 for speed and robustness
- **Text Extraction**: pytesseract (scanned IDs, and the rows of a page with a
  total or an IBAN, compared with its text — the text layer itself is read
  via PyMuPDF; pdfplumber was dropped and is neither installed nor imported)
- **Date Parsing**: datefinder, python-dateutil
- **QR Code Reading**: OpenCV `cv2.QRCodeDetector` (no system dep; pyzbar was rejected — needs libzbar0)
- **2D-Doc / DataMatrix**: pylibdmtx (needs the libdmtx system lib)
- **Image Processing**: opencv-python-headless (cv2), numpy, Pillow
- **XML (e-invoice)**: defusedxml — untrusted embedded XML, blocks XXE
- **Check digits**: python-stdnum — the rules of VAT numbers, SEPA creditors, payment
  references (SIRET, SIREN, NIR and IBAN keep their own functions)
- **PDF signatures**: pyHanko — PAdES validation offline (integrity, diff
  after signing, chain to the bundled EU trusted list)
- **Web Interface**: FastAPI + Jinja templates, rendered on the server
  (`src/web/app.py`); one uvicorn process behind Caddy, which serves the
  static files itself. Streamlit was dropped in 2026-11.
- **API**: FastAPI (`src/web/api/`), mounted in the same application
- **Testing**: pytest (+ pikepdf/pypdfium2 in requirements-dev.txt)

## Project Structure

```
trustyfile/
├── CLAUDE.md
├── README.md
├── LICENSE                   # Proprietary — all rights reserved
├── requirements.txt          # Runtime deps
├── requirements-dev.txt      # + pytest, pikepdf/pypdfium2, httpx (tests only, not shipped)
├── Dockerfile                # THE build: app / test / runtime stages; Railway builds
│                             # the last stage (railway.json), CI tests the same image.
│                             # System deps (tesseract-ocr-fra, libdmtx0t64) and
│                             # Caddy 2.11.9 live here, nowhere else
├── .dockerignore             # Keeps samples/ (real documents) out of every image
├── start.sh                  # uvicorn (src.web.app:app) + Caddy (/usr/local/bin/caddy);
│                             # sign-in off: takes "My account" out of the generated pages
├── Caddyfile                 # Static files served directly, the rest -> :8000;
│                             # every visitor gets the same bytes, crawler or not
├── .github/workflows/        # CI: builds the Dockerfile, pytest inside the image
│                             # (production Python + 3.14), then boots the runtime
│                             # image and smoke-tests it. Railway builds the same
│                             # Dockerfile and runs no tests: "Wait for CI" is the
│                             # only gate. A second job, `corpus`, runs the detection
│                             # gates on the encrypted private corpus (see Known gaps).
│                             # corpus-names.yml: no file name of the private corpus in the
│                             # files, the commits or the PR text (runs on every PR edit too).
│                             # review.yml: Claude reviews each PR; its `review` job
│                             # fails unless the verdict on the head is "ready to merge".
│                             # labeler.yml: labels each PR (rules in .github/labeler.yml)
│                             # fix.yml: on "changes needed", Claude fixes and pushes
│                             # (Sonnet, then Opus; the 3rd time it hands over to you).
│                             # conflicts.yml: after each merge, Claude rebases the
│                             # PRs that now conflict with main and force-pushes
│                             # implement.yml: label `ready-for-agent` on your own issue, Claude
│                             # implements it and opens the PR (Opus if also `hard`)
├── .github/actions/test-env/ # Python + system libs for the coding/fix/conflict agents
├── src/
│   ├── analyzer.py           # Main orchestrator — wires all 18 analysis modules
│   ├── scoring/              # Evidence ledger -> trust score; __init__.py: create_analysis_result
│   │   ├── weights.py        # what weighs less, or nothing, in the ledger
│   │   ├── proofs.py         # the findings that prove a modification, and how far each proof goes
│   │   ├── modification.py   # proven not to be the original of its issuer, or only edited by someone?
│   │   ├── saved_again.py    # a file only saved again: REVIEW, a scan UNVERIFIABLE, not SUSPICIOUS
│   │   ├── doubts.py         # what proves nothing but asks for a check: REVIEW at best
│   │   └── authenticity.py   # what a signature, a verified 2D-Doc or an e-invoice outweighs
│   ├── evidence.py           # Ledger primitives
│   ├── summary/              # EN/FR verdict and sentences; __init__.py: generate_rich_summary
│   │   ├── themes.py         # the theme of each finding, and the one that weighs the most
│   │   ├── verdicts.py       # the verdict in one sentence, and what to do next
│   │   ├── reasons.py        # which findings are shown with the verdict, and in what order
│   │   ├── sentences.py      # the sentence of a finding, in one language
│   │   ├── wording.py        # the parts of sentences that English and French share
│   │   └── en/, fr/          # one sentence per finding, same file names on both sides (fr/formats.py: French numbers and dates)
│   ├── kind_sentences.py     # Sentences of the findings that come in several kinds (details["kind"])
│   ├── preview.py            # Page render + evidence-box overlay
│   ├── before_after.py       # Earlier version still in the file: the "before"
│   │                         # layer of the preview's before/after bar
│   ├── dates.py              # to_naive_utc: the ONE place aware/naive dates meet; XMP dates
│   ├── report.py             # AnalysisResult -> versioned JSON report (download + API)
│   ├── intake.py             # Shared limits + PDF checks (batch page, API)
│   ├── pipeline.py           # Shared temp file + 2D-Doc scan/signatures (page, batch, API)
│   ├── batch.py              # One BatchItem per uploaded file (batch page)
│   ├── feedback.py           # Thumbs up/down: log line + SQLite (TRUSTYFILE_FEEDBACK_DB);
│   │                         # owner CSV export at /api/v1/feedback.csv (TRUSTYFILE_ADMIN_TOKEN)
│   ├── api_keys.py           # API keys (SHA-256 only) + monthly quotas, SQLite
│   │                         # (TRUSTYFILE_API_DB; unset = a call with a key gets 503);
│   │                         # FreeUse: 1 analysis a day per address without a key,
│   │                         # website (signed out) and API together, in memory
│   ├── accounts.py           # Accounts, sign-in links, sessions (SHA-256 only), in the same
│   │                         # SQLite file; sign_in_enabled: needs BREVO_API_KEY too;
│   │                         # 3 analyses a day per account, website and API key together;
│   │                         # the account's API key (one at most, account_keys)
│   ├── history.py            # The results an account keeps (JSON report + 160 px image of page 1, never the PDF), encrypted with
│   │                         # TRUSTYFILE_HISTORY_KEY (unset = nothing is kept); 1 day by default
│   ├── database.py           # The write transaction the three above share
│   ├── document_type/        # Document-genre classifier (FP suppression); __init__.py: detect_document_type
│   │   ├── words.py          # the words and patterns that count one point each
│   │   ├── titles.py         # the title or the subject line by which a document names itself
│   │   └── headings.py       # the papers known by a heading, a layout or a number
│   ├── models.py             # Flag, ModuleResult, AnalysisResult
│   ├── render_safety.py      # safe_zoom + page caps — every raster module
│   │                         # clamps renders so hostile page geometry
│   │                         # cannot exhaust memory
│   ├── i18n.py, translations/  # EN/FR strings
│   ├── web/                  # The website (display layer)
│   │   ├── app.py            # Puts the site together: pages, accounts, JSON API, icons, hourly clean-up
│   │   ├── pages/            # One file per page, each with its router
│   │   │   ├── landing.py    # / and /en, the old addresses
│   │   │   ├── pricing.py    # /tarifs, /en/pricing
│   │   │   ├── upload.py     # POST /analyse: check, count, analyse, redirect
│   │   │   ├── scan.py       # POST /scan: the live 2D-Doc scanner; the 2D-Doc of a photo
│   │   │   ├── demo.py       # the sample document of /demo
│   │   │   ├── results.py    # /r/<token> and /demo: page, preview images, JSON report
│   │   │   ├── feedback.py   # the thumbs up or down, and its comment
│   │   │   └── batch.py      # /b/<token>: several files at once
│   │   ├── account.py        # Accounts: /compte, /en/account (ask for a link, open it: a
│   │   │                     # button first in another browser, its results), /compte/reglages (API key, delay,
│   │   │                     # sign out, delete); current_account(request); show_name: the cookie the header reads
│   │   ├── mail.py           # The sign-in e-mail, through Brevo's HTTPS API
│   │   ├── rendering.py      # Language, <head>, template and error card of a page,
│   │   │                     # shared by pages/ and account.py
│   │   ├── api/              # JSON API, mounted in the app; __init__.py puts it together
│   │   │   ├── analysis.py   # POST /api/v1/analyze, GET /api/v1/usage, health
│   │   │   ├── auth.py       # the API key of a call: a customer's, or an account's
│   │   │   ├── limits.py     # rate limit, analysis slots, free analyses of the day (shared with the website)
│   │   │   ├── errors.py     # what the API answers when it refuses
│   │   │   ├── docs.py       # the reference page, /api/docs
│   │   │   └── admin.py      # the owner's routes: /api/v1/admin/keys, feedback.csv
│   │   ├── documents.py      # What a page keeps about an upload (StoredDocument,
│   │   │                     # StoredBatch, StoredPhoto) and how it is produced
│   │   ├── limited.py        # Everything that opens an upload runs in a child process
│   │   │                     # (fork server), killed over its time or memory limit: Python
│   │   │                     # cannot interrupt a MuPDF call. Tests call the work
│   │   │                     # directly (tests/conftest.py), except test_limited
│   │   ├── store.py          # In-memory TTL store behind /r/<token> (15 min,
│   │   │                     # capped in count and bytes, nothing on disk)
│   │   ├── templates/        # Jinja: base, landing, results, photo (a scanned 2D-Doc), batch, message, pricing
│   │   ├── static/           # chrome.css/.js (shared header, footer, themes) and app.css
│   │   │                     # on every page; landing.css, pricing.css (and the daily limit, the
│   │   │                     # accounts), account.css, results.css, batch.css on their own pages (a class is styled in one file only,
│   │   │                     # tests/test_css_ownership.py); app.js; scan.js + scan.css, the
│   │   │                     # landing's live 2D-Doc scanner, scan-worker.js reads its images
│   │   │                     # in the browser with zxing-wasm-3.1.9/ (npm, not edited:
│   │   │                     # new version = new folder, cached for a year); fonts/ (/assets)
│   │   ├── viewmodel.py      # DocumentView: per-document data, computed once
│   │   ├── key_facts.py      # The four facts shown under the verdict
│   │   ├── virustotal.py     # File-hash lookup (optional, network)
│   │   └── views/            # Pure functions (data, lang) -> HTML string,
│   │                         # free of any web framework: batch,
│   │                         # verdict, findings, properties, details,
│   │                         # actions, errors, links, common, twod_doc
│   │                         # (the card of a 2D-Doc; twod_summary picks what it shows first),
│   │                         # history, pricing, limit (free PDFs of the day used), account
│   │                         # (sign-in, settings), account_results (grid, one result)
│   ├── site/                 # Static site generator (guides, tools, sitemap):
│   │   ├── guides/, tools/   # Page content as data, one module per page (FR + EN);
│   │   │                     # guides/business/: the guides for companies
│   │   ├── content.py        # Constants, data classes, per-language CHROME
│   │   ├── page.py           # Head, header, footer and fragments every page shares
│   │   ├── guide_page.py, tool_page.py, legal_page.py  # One renderer per page kind
│   │   ├── hub.py            # Guides index, sitemap.xml, llms.txt, llms-full.txt
│   │   ├── render.py         # build(): every generated file
│   │   ├── assets.py         # CSS/JS the pages inline
│   │   ├── chrome.py         # Header + footer of EVERY page: app, guides, API
│   │   └── legal.py          # Legal notice + privacy text, FR/EN
│   ├── modules/              # 18 analysis modules + helpers (see Analysis Modules)
│   │   ├── metadata/             # Module A, one file per subject
│   │   │   ├── producers.py      # The software a file names: online editors, PDF editors, AI tools, virtual printers
│   │   │   ├── file_dates.py     # Creation and modification dates: order, gap, a date that is not one
│   │   │   ├── missing.py        # Metadata that a normal file has and this one does not
│   │   │   └── erased_names.py   # The software name erased or replaced, that an earlier version still holds
│   │   ├── content/              # Module B (also calls amount_words)
│   │   │   ├── date_formats.py   # The dates written in a text
│   │   │   ├── dates.py          # What each date is: invoice, service, due, payment
│   │   │   ├── date_checks.py    # Impossible, in the wrong order, in the future
│   │   │   ├── creation_date.py  # The date of the document vs the day its file was made
│   │   │   ├── amounts.py        # Amounts that should agree
│   │   │   ├── references.py     # Invoice numbers, and the date they carry
│   │   │   ├── check_digits.py   # Is this number well formed? SIRET, SIREN, VAT, IBAN, RIB, NIR
│   │   │   ├── company_ids.py    # The French company numbers of a document
│   │   │   ├── bank_account.py   # Its IBANs: wrong digits, French company paid only abroad
│   │   │   ├── nir.py            # Its social security number
│   │   │   └── amount_words.py   # Amounts in French words vs figures
│   │   ├── visual/               # Module C, one file per subject
│   │   │   ├── qr_codes.py       # The QR codes: finding them, where their links lead, the amounts they hold
│   │   │   ├── watermarks.py     # Watermarks in the text: specimen, copy, draft, the name of a converter
│   │   │   ├── payment_qr.py     # Payment QR code (EPC069-12) vs the IBAN and amount on the page
│   │   │   ├── kept_payment_qr.py # The same, for a code left in an image of the file that no page shows
│   │   │   └── leftovers.py      # What a generator prints when a value is missing: "null", "######", "«Adresse_2»"
│   │   ├── fonts/                # Module D, one file per subject
│   │   │   ├── font_list.py      # The fonts of a PDF, one entry for each
│   │   │   ├── font_choice.py    # Too many families, system fonts, fonts not embedded or in two copies
│   │   │   ├── font_changes.py   # A font that changes in the middle of a line or of a word
│   │   │   ├── font_swaps.py     # Values replaced through the fonts: false /ToUnicode digit, second copy of the font, value font used nowhere else
│   │   │   └── digit_shapes.py   # Which digit a drawing looks like (rendered and compared)
│   │   ├── images/               # Module F, one file per kind of check
│   │   │   ├── embedded_images.py # The images of a PDF, the pages cut into bands
│   │   │   ├── exif.py           # EXIF metadata: date and software of an image
│   │   │   ├── screenshot.py     # A screenshot or a scan instead of a real PDF
│   │   │   ├── image_count.py    # Too many images, or none
│   │   │   └── pasted_amount.py  # An amount pasted on a scan (noise around it)
│   │   ├── structure/            # Module E: analyze_structure runs the checks of these files, one per subject
│   │   │   ├── signatures/       # The digital signatures: is there one, does it hold, what to say of it
│   │   │   │   ├── pades.py      # PDF signature (PAdES) verification, pyHanko,
│   │   │   │   │                 # offline: EU qualified CAs in src/data/eutl_certs/
│   │   │   │   ├── signed_version.py # Does the file still hold the document that was signed? (pades)
│   │   │   │   ├── claim.py      # "Certified signature" said on the page, absent from the file
│   │   │   │   └── removed.py    # Traces of a signature removed or emptied (flags, certificates, zeros)
│   │   │   ├── versions/         # The earlier versions the file keeps: how many, did they change what the reader sees?
│   │   │   │   ├── object_diff.py # What changed between two versions, object by object, and the tool that saved it
│   │   │   │   ├── history.py    # The versions and the text that changed, for the results page
│   │   │   │   ├── other_version.py # Another version of the page, still in the file (old page, attached original)
│   │   │   │   └── page_compare.py # Two versions of one page: what differs, same document or not (other_version)
│   │   │   ├── xmp.py            # The software the XMP packet names, against the one the file declares
│   │   │   ├── xmp_dates.py      # The dates of the file against their XMP copies
│   │   │   ├── later_dates/      # What is later in the file than its last save
│   │   │   │   ├── __init__.py   # The last save, the dates written in the file (page, attachment, history)
│   │   │   │   ├── parts.py      # The day its fonts, colour profiles and Adobe toolkit were built
│   │   │   │   └── software.py   # Release dates of the software a file names (Chrome, macOS, LibreOffice, Office)
│   │   │   ├── delivery.py       # What the issuer's own programs leave, not an edit: a later date set by the server that delivers
│   │   │   │                     # the file (iText, 3-Heights), Adobe's library in a file made in one go
│   │   │   ├── word_dates.py     # The dates of a Word document copied into its PDF (Aspose.Words), not an edit
│   │   │   ├── interactive.py    # JavaScript, form fields, annotations
│   │   │   ├── form_fields.py    # Form fields that contradict the page (value, tick, total)
│   │   │   ├── attachments.py    # The files attached to the PDF
│   │   │   ├── einvoice_traces.py # E-invoice XML announced and absent, or replaced (checksum, size)
│   │   │   ├── ghost_objects.py  # Deleted objects still in the file
│   │   │   ├── acrobat_edit.py   # /TouchUp_TextEdit markers (Acrobat "Edit text")
│   │   │   ├── acrobat_marks.py  # A "COPIE" watermark or a blacked-out zone explains the last save (REVIEW)
│   │   │   ├── editor_marks.py   # Other editors' marks in the page content stream
│   │   │   ├── kept_text.py      # A text kept out of sight (comment, /ActualText, XFA data, property,
│   │   │   │                     # earlier title) that the page contradicts
│   │   │   ├── page_writers.py   # A text that comes from another program than the rest of its page
│   │   │   └── page_drawings.py  # What this other program draws on a line of the page (page_writers)
│   │   ├── external/             # Module G (opt-in, network), one file per kind of check
│   │   │   ├── company_registry.py # What the French registry says of a SIRET or a SIREN
│   │   │   ├── closed_company.py # A company already closed when the document was made
│   │   │   ├── company_names.py  # The name on the document and the one in the registry
│   │   │   ├── vat.py            # What VIES, the EU service, says of a VAT number
│   │   │   ├── iban.py           # Check digits of an IBAN (no network call), name of its bank
│   │   │   └── registry_calls.py # The calls to the registries, and the time they share
│   │   ├── forensics/            # Module H, one file per subject
│   │   │   ├── pictures.py       # The pictures of a PDF that may hold the document
│   │   │   ├── ela.py            # Error Level Analysis: the zones not compressed like the rest
│   │   │   └── clones.py         # Zones copied from another place of the picture (not called: too many false alarms on tables)
│   │   ├── overlay/              # Cover-and-retype: runs its signals on each page, one file per kind of signal
│   │   │   ├── covered_text.py   # A box painted over a text, and what is typed on it
│   │   │   ├── stacked_text.py   # Two texts at the same place, or the same line drawn twice
│   │   │   ├── image_cover.py    # A picture pasted over a text that is still in the file
│   │   │   ├── freehand.py       # A pen stroke flattened into the page
│   │   │   ├── revision_diff/    # Values replaced between two saved revisions of the file
│   │   │   │   ├── row_values.py # The values of a row, each as one word, and what counts as another value
│   │   │   │   ├── row_changes.py # What was replaced or removed between two versions of one row
│   │   │   │   └── row_pairs.py  # Which row of the new page is which row of the old one
│   │   │   ├── outlined_total.py # Grand total drawn as shapes, no text
│   │   │   ├── annotation_values.py # Value typed over another one in a text box
│   │   │   ├── picture_value.py  # Value that a picture shows over another one, read by OCR
│   │   │   ├── page_parts.py     # What the signals read on a page: painted texts, boxes that could cover one
│   │   │   ├── geometry.py       # How much a box covers another, which ones may hide a value
│   │   │   └── corroboration.py  # Was the file saved by an editing tool? (turns a finding into a proof)
│   │   ├── invisible.py          # Invisible / hidden text mismatch
│   │   ├── layout/               # A value written apart from the rest of its page
│   │   │   ├── drawing_order.py  # Out of turn, or in several pieces
│   │   │   ├── ink.py            # Almost the same black, or a setting no other text has
│   │   │   ├── typeface.py       # In a font the file only names, or added to it last, unlike the texts of the same column, row or sentence
│   │   │   ├── leftover_letters.py # Letters a font keeps and no text uses any more: a text was changed or removed
│   │   │   └── chunks.py         # The texts of a page in drawing order; what an IBAN or an amount looks like
│   │   ├── readings/             # The page shows a value, the file holds another
│   │   │   ├── seen_value.py     # Amount or IBAN read on the drawn page (OCR), absent from its text
│   │   │   └── kept_value.py     # Another value in a layer switched off
│   │   ├── coherence/            # The document contradicts itself
│   │   │   ├── identifiers.py    # Check digits of VAT numbers, SEPA creditors, payment references (python-stdnum)
│   │   │   ├── bank_details.py   # RIB, IBAN and BIC that are not of the same account
│   │   │   ├── lists.py          # A list that does not make its total
│   │   │   ├── balances.py       # A balance column that breaks (statement, loan schedule)
│   │   │   ├── card_statement.py # Card statement: the operations, their total, the line of balances; a sum written with its signs
│   │   │   ├── products.py       # A multiplication with a wrong result (quantity x price, base x rate, written out)
│   │   │   ├── legal_dates.py    # Something that did not exist on the day of the document
│   │   │   ├── legal_facts.py    # The dated facts: VAT rates by country, pay slip lines, names
│   │   │   ├── calendar_days.py  # A date that does not exist, a wrong weekday, a duration its dates do not make
│   │   │   ├── document_day.py   # The dates of a row, the day a document says it was made
│   │   │   └── sheet.py          # What these checks read: the visual rows of each page
│   │   ├── provenance/           # Producer structural fingerprints, one file per subject
│   │   │   ├── fingerprint.py    # Which software wrote the bytes of a PDF: its header and trailer keys
│   │   │   ├── converters.py     # An online converter under the name of another software, or under none
│   │   │   ├── converted_pdf.py  # A PDF turned into a document, then exported again by OnlyOffice
│   │   │   ├── rewrites.py       # A file saved again by a library or an editor after the software it names
│   │   │   ├── page_dialect.py   # The page is not written, or not compressed, the way the software named by the file does
│   │   │   └── data/             # provenance_signatures.json (producer fingerprints)
│   │   ├── arithmetic/           # e-invoice XML vs the page, one file per subject (also calls invoice/)
│   │   │   ├── einvoice_xml.py   # The e-invoice XML of a PDF (CII or UBL): finding it, reading its totals
│   │   │   ├── einvoice_totals.py # Its totals against themselves and the page, the kind of document it declares
│   │   │   ├── einvoice_iban.py  # Its bank accounts against those of the page
│   │   │   └── bank_statement.py # Operations vs totals vs balances (debit / credit columns)
│   │   ├── invoice/              # Printed sums of an invoice (net + VAT, rate, lines)
│   │   │   ├── reading.py        # The rows of a page: amounts, labels, kinds of row
│   │   │   ├── checks.py         # The three checks on those rows
│   │   │   └── columns.py        # The same sums printed side by side, under the titles of their columns
│   │   ├── payslip/              # Payslip arithmetic (conditional: payslips only)
│   │   │   ├── checks.py         # One function per check
│   │   │   ├── reading.py        # One value per label, or nothing
│   │   │   ├── gap.py            # The amounts that explain why gross - contributions is not the net
│   │   │   ├── several.py        # Where each payslip starts and ends, in a file that holds several
│   │   │   └── labels.py         # The words a French payslip prints
│   │   ├── identity/             # Module "identity": the MRZ of an identity document (conditional)
│   │   │   ├── detection.py      # Is this file likely to be an identity document? Its words, or a face
│   │   │   ├── mrz_lines.py      # Finding the lines of an MRZ in the text of a PDF
│   │   │   ├── check_digits.py   # The check digits (ICAO 9303), and an MRZ typed by hand
│   │   │   ├── formats.py        # TD3 (passport) and TD1 (card), with their check digits
│   │   │   ├── scanned.py        # An MRZ read by OCR: fields and dates, no check digits
│   │   │   └── coherence.py      # Do the fields agree: kind of document, country, name, validity
│   │   ├── twod_doc/             # French 2D-Doc barcodes, one file per job
│   │   │   ├── spec.py           # The types and fields (src/data/twod_doc_fields.json)
│   │   │   ├── model.py          # What a code holds, and what comparing it gives
│   │   │   ├── parsing.py        # Header, fields and signature of a barcode's text
│   │   │   ├── datamatrix.py     # Finding and reading DataMatrix codes (libdmtx)
│   │   │   ├── scan.py           # The 2D-Docs of a PDF or an image, cached
│   │   │   ├── persons.py        # The persons a code names, on the page
│   │   │   ├── income.py         # The income a signed tax amount allows
│   │   │   ├── compare.py        # The other fields against the visible text
│   │   │   ├── flags.py          # The scoring flags
│   │   │   ├── letter_template.py # An older letter hidden in the template of a signed one explains two findings
│   │   │   ├── signed_text.py    # Retyped texts that the code signs are authentic
│   │   │   ├── clipped_text.py   # Shared helper: texts of a page that a clip hides entirely (letter_template)
│   │   │   ├── values.py         # A signed amount, number, BIC or date, as a page may print it (twod_doc)
│   │   │   ├── other_document.py # A 2D-Doc issued for another kind of document than its page
│   │   │   ├── crypto.py         # 2D-Doc ECDSA verification (offline, certs
│   │   │   │                     # committed under src/data/twod_doc_certs/)
│   │   │   ├── photo/            # 2D-Doc from a phone photo, or the code read by the live scanner
│   │   │   │                     # (memory only, never on disk)
│   │   │   │   └── decode.py     # Finding and reading the code on the photo
│   │   │   └── analyze.py        # Entry points: analyze_twod_doc
│   │   └── shared/               # Helpers that several modules read; none raises a flag of its own
│   │       ├── page_rows.py      # Shared helper: the rows of a page and their amounts, for every table
│   │       ├── values.py         # The IBANs, full dates and amounts written in a text
│   │       ├── total_labels.py   # The words that name a net, VAT, total, discount (invoice, kept_text, visible_total)
│   │       ├── visible_total.py  # The grand total printed on the page
│   │       ├── iban.py           # IBANs in a text: finding, checking (content, arithmetic, payment_qr)
│   │       ├── digital_page.py   # A page written by a program, or the photo of a paper (identity, invoice)
│   │       ├── parties.py        # Whose name or number it is: the issuer's or its customer's (content, pades)
│   │       ├── pdf_objects.py    # Shared helper: the objects of a PDF, what leads to them, where each version ends
│   │       ├── content_stream.py # The content streams of a page, cut into tokens
│   │       ├── text_operators.py # What each font of a page writes, in drawing order (font_swaps)
│   │       ├── font_names.py     # Shared helper: subset prefix, font family
│   │       ├── span_conflict.py  # Shared helper (overlay + revision_diff + invisible)
│   │       ├── hand_signature.py # Shared helper: a pen stroke in the place kept for a signature (structure, overlay)
│   │       └── run_checks.py     # Shared helper: runs a list of small checks, each apart from the others (layout, readings, coherence)
│   └── extractors/
│       ├── pdf_extractor.py  # PDF text/image extraction
│       ├── ocr.py            # OCR of scanned IDs only: MRZ (eng), issuance date (fra)
│       └── scan.py           # Is each page a picture and nothing else, as a scanner writes it
├── mcp_server/               # MCP server people install on their computer (Claude Desktop, Claude
│   │                         # Code...): sends a local PDF to the JSON API
│   ├── trustyfile-mcp.mjs    # The server: Node, one file, no dependency
│   └── manifest.json         # Claude Desktop bundle; the Dockerfile zips trustyfile.mcpb.
│                             # Same `version` in both files (tests/test_mcp_server.py)
├── public/                   # Files Caddy serves as they are
│   ├── guides/, tools/, legal/  # GENERATED pages (fr/, en/) — do not hand-edit;
│   │                         # edit src/site/, then run
│   │                         # python scripts/build_guides.py
│   ├── static/               # Icons, og image, the sample PDF (demo/)
│   ├── sitemap.xml, llms.txt, llms-full.txt (generated), robots.txt
│   └── <key>.txt             # IndexNow ownership key (see scripts/indexnow.py)
├── scripts/                  # build_corpus, generate_tampered, eval_harness,
│                             # corpus_names (no name of a private sample in the repository),
│                             # run_analysis (one file from the CLI), fetch_*_certs,
│                             # generate_demo_pdf / make_demo_invoice (the /demo PDF),
│                             # build_guides (writes what src/site renders),
│                             # indexnow (ping Bing & co.; runs by itself after each
│                             # production deploy via .github/workflows/indexnow.yml)
├── docs/superpowers/         # Specs, plans, research (design history)
├── tests/                    # ~92 files, ~2450 tests locally, ~1900 in CI
└── samples/                  # Corpus — gitignored, holds real documents
    ├── legitimate/
    ├── suspicious/
    └── unverifiable/
```

**Note**: `src/modules/templates.py` and the `templates/` database (Module I)
were specified below but never built — see Analysis Modules.

## Analysis Modules

### Module A: Metadata Analysis (`src/modules/metadata/`) — MVP
- Extract CreationDate, ModDate, Producer, Creator, Author
- Flag online converters: smallpdf, ilovepdf, sejda, pdf24, canva, nitro
- Flag date inconsistencies (ModDate >> CreationDate)
- Flag author/company mismatches
- The name of the software erased or replaced, while an earlier version of the file holds it (`metadata/erased_names.py`)

### Module B: Content Analysis (`src/modules/content/`) — MVP
- Extract all dates using datefinder + regex
- Detect impossible dates (Feb 30, future dates)
- Detect anachronisms (service date > invoice date)
- Check reference number consistency (INV-XXXX patterns)
- Detect duplicate/inconsistent amounts
- Compare an amount in words with its figures (`amount_words.py`)
- French company (SIRET + VAT of one SIREN) paid only on a foreign IBAN

### Module C: Visual Analysis (`src/modules/visual/`) — MVP
- Detect converter watermarks in text ("converted by", "trial version", "edited with")
- Detect "SPECIMEN", "COPY", "DRAFT" watermarks
- Decode QR codes with OpenCV, verify domains match sender; flag URL
  shorteners and phishing TLDs
- Payment QR code (EPC069-12): its IBAN and amount must be on the page
  (`payment_qr.py`); also a code the file keeps and no page shows (`kept_payment_qr.py`)
- What a generator, a mail merge or a template leaves on the page: "null", "######", an unfilled
  field, "Lorem ipsum", broken accents, "745,00 ?" (`leftovers.py`; asks for a check, never accuses)

### Module D: Font Analysis (`src/modules/fonts/`) — MVP
- List all fonts used in document
- Flag excessive font diversity (> 5 different fonts for an invoice)
- Detect system fonts in supposedly professional documents (Arial, Calibri, Times New Roman)
- Detect font changes mid-line or mid-word (sign of text editing)
- Detect values replaced through the fonts (`font_swaps.py`, soft): a digit drawn as a
  9 and declared as a 1 in `/ToUnicode`, an amount written with its own copy of the
  page's font, a value after "Label :" in a family used nowhere else
- Flag missing/embedded font mismatches

### Module E: PDF Structure Analysis (`src/modules/structure/`) — Post-MVP
- Count incremental updates/revisions (each edit adds a revision)
- Detect deleted objects still present in file (ghost data)
- Analyze layer count (clean PDFs usually have 1 layer)
- Detect hidden annotations or comments
- Check for JavaScript (suspicious in invoices)
- Analyze object stream for anomalies
- Compare what a form field shows with what it stores (`form_fields.py`)
- Another version of the page still in the file, with other values (`versions/other_version.py`)
- "Signed electronically (eIDAS, PAdES)" on the page, no signature in the file
  (`signatures/claim.py`)
- A signature removed or emptied: what it leaves in the file (`signatures/removed.py`)
- A date, a font, a colour profile or a software later than the last recorded save (`later_dates/`)
- A text the file keeps out of sight and the page contradicts (`kept_text.py`)
- A text, or a drawing on a line, that comes from another program than the rest of its page
  (`page_writers.py`, `page_drawings.py`)
- E-invoice XML announced by the metadata and absent, or replaced (`einvoice_traces.py`)

### Module F: Embedded Images Analysis (`src/modules/images/`) — MVP
- Extract all images from PDF
- Read EXIF metadata (creation date, software, device)
- Flag EXIF date inconsistencies with document date
- Detect if image is placed over text (covering content)
- Check for screenshots (screen resolution, typical dimensions)
- **Paste detection**: Detect copy-paste artifacts (rectangular regions with different noise/compression)
  - Histogram equalization to amplify micro-differences
  - Edge detection for suspicious rectangular contours
  - Local noise analysis (pasted regions have uniform noise vs natural background noise)
  - White level inconsistency detection (RGB 255,255,255 vs 254,254,255)

### Module G: External Verification (`src/modules/external/`) — Post-MVP (Optional)
- Verify SIRET/SIREN via INSEE API (French companies)
- Verify VAT number format and checksum (EU)
- Validate IBAN checksum
- Verify company email domain exists (DNS MX lookup)
- Check if sender domain age is suspicious (newly registered)

### Module H: Advanced Image Forensics (`src/modules/forensics/`) — Post-MVP
- **Error Level Analysis (ELA)**: Re-save image at known quality, compare error levels to detect edited regions
- **Clone detection**: Find duplicated regions (copy-paste of same area within document)
- **Noise analysis**: Detect inconsistent noise patterns across the image
- **Splicing detection**: Identify images composited from multiple sources
- **JPEG ghost detection**: Find traces of previous JPEG compressions

### Module I: Template Matching — NOT BUILT (design only)

> Neither `src/modules/templates.py` nor the `templates/` directory exists.
> Everything below is the original design sketch, kept for whenever this gets
> picked up. Do not treat it as a description of the codebase.

Compare uploaded documents against known legitimate templates.

**Template database structure** (`templates/`):
```
templates/
├── index.json              # Registry of all templates
├── edf/
│   ├── template.json       # Structure definition
│   ├── reference.png       # Visual reference
│   └── logo.png            # Logo for comparison
├── amazon/
├── free/
├── orange/
└── paypal/
```

**template.json format**:
```json
{
  "company": "EDF",
  "siret": "55208131766522",
  "vat": "FR03552081317",
  "domains": ["edf.fr", "edf.com"],
  "logo_position": {"x_ratio": 0.05, "y_ratio": 0.02, "tolerance": 0.03},
  "expected_fonts": ["Helvetica", "Arial"],
  "structure": {
    "logo": "top-left",
    "amount": "bottom-right",
    "date": "top-right",
    "reference": "top-right"
  }
}
```

**Detection logic**:
- **Logo matching**: Compare logo with reference using image similarity (SSIM)
- **Position verification**: Check if key elements are in expected positions
- **Font consistency**: Verify fonts match known template
- **Legal info validation**: SIRET/VAT matches company database
- **Domain check**: Links/emails match expected domains
- **Structural similarity**: Overall layout matches template

**Scoring**:
- Template found + high match → Trust bonus (+10 to +20)
- Template found + mismatches → Red flags (logo wrong position, different fonts)
- No template found → Neutral (no bonus, no penalty)
- Claims to be from known company but doesn't match → High suspicion

## Scoring System

Each module returns:
```python
@dataclass
class ModuleResult:
    module: str
    flags: list[Flag]
    score: int  # 0 = very suspicious, 100 = looks legitimate
    confidence: float  # 0.0-1.0, how confident is the module in its analysis

@dataclass  
class Flag:
    severity: Literal["low", "medium", "high", "critical"]
    code: str  # e.g., "META_ONLINE_CONVERTER", "CONTENT_FUTURE_DATE"
    message: str
    details: dict | None = None
```

**Superseded.** The weighted-average-of-module-scores engine described here
was replaced by the **evidence ledger** in `src/scoring/`: every flag becomes
a piece of evidence, and `aggregate_evidence` combines the ledger into the
final score. `create_analysis_result` is the entry point. The per-module
weights and flat severity points below no longer drive scoring — read
`src/scoring/` for the live model.

Severity levels are still `low` / `medium` / `high` / `critical`, and a
document with no usable signal fails closed to UNVERIFIABLE rather than
scoring well by default (the coverage gate).

## Code Style & Conventions

- The brand is written `trustyfile`, in lower case, even at the start of a sentence
  (a test in `tests/test_guides.py` checks it); only the class `TrustyFileAnalyzer`
  keeps its capitals
- The repository is public, samples/ is private: never write a sample's file name (tests
  use `sample_key` from `scripts/corpus_names.py`, CI checks it), nor a name, address,
  number or date read in one, not even in a docstring, a commit or a PR. Invent them.
- Use type hints everywhere
- Docstrings in Google format
- Functions should be pure when possible (no side effects)
- Each module must be independently testable
- A Python file of `src/` holds 500 lines at most, a folder 18 modules: past that, split it by subject
  (`tests/test_folder_sizes.py`, with its few exceptions)
- French comments are OK, but code/docstrings in English
- Error handling: never crash on malformed PDFs, return partial results with lower confidence
- Use `logging` module, not print statements

## Commands

```bash
# Install dependencies (use the -dev file to run the full test suite:
# it adds pikepdf/pypdfium2, which several provenance tests importorskip on)
pip install -r requirements-dev.txt

# Install system dependencies (OCR + 2D-Doc DataMatrix)
# Ubuntu/Debian: sudo apt install tesseract-ocr tesseract-ocr-fra libdmtx-dev
# macOS: brew install tesseract libdmtx

# Or the production image, exactly as Railway runs it (see README "Docker")
docker build -t trustyfile . && docker run --rm -p 8080:8080 trustyfile

# Run the site (pages + API). Optional keys are read from the environment:
# IBAN_API_KEY, VIRUSTOTAL_API_KEY, BREVO_API_KEY (sign-in, with TRUSTYFILE_API_DB),
# TRUSTYFILE_HISTORY_KEY (history of results, a Fernet key)
uvicorn src.web.app:app --port 8000

# Run tests (-n auto: one process per CPU, as in CI; drop it to debug one test)
pytest tests/ -q -n auto --dist worksteal

# Run single module test
pytest tests/test_metadata.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Current Phase

Phases 1-5 are largely shipped. The MVP is deployed (Railway, behind Caddy),
18 analysis modules are wired into `analyzer.py`, and ~1900 tests run in CI
on every push (~2450 locally with the corpus). Phase 8 (detection depth) is
where active work sits; the site was redesigned in 2026-12 (see Site).

**Phase 1 - MVP** — done
- [x] Project structure, PDF extraction, Modules A/B/C/D/F
- [x] Scoring system (since replaced by the evidence ledger, see Scoring)
- [x] Web interface (Streamlit then, FastAPI + Jinja now) + tampered-sample generator (`scripts/`)
- [x] Deployed — Railway rather than Streamlit Cloud (system deps for
      tesseract/libdmtx), with Caddy in front serving the static pages

**Phase 2 - MVP+**
- [ ] Module I: Template matching — **not built**. Neither
      `src/modules/templates.py` nor `templates/` exists; the spec below is
      a design, not a description of the code.
- [ ] Template contribution system
- [x] Per-module breakdown in the UI

**Phase 3 - Enhanced**
- [x] Module E: PDF structure analysis (incremental updates, JS, signatures)
- [x] Module G: External verification (SIREN/SIRET via API, opt-in)
- [x] Module H: image forensics — ELA only; clone/splicing/JPEG-ghost not done
- [x] PDF export (print / save as PDF), JSON report download (`src/report.py`)
- [x] FastAPI endpoint (`src/web/api/analysis.py`: `POST /api/v1/analyze`, same JSON as the download)
- [x] Batch upload (`src/batch.py` + batch page in `src/web/pages/batch.py`; up to 10 files, batch JSON envelope)
- [x] Dark mode UI

**Phase 4 - Security**
- [x] Digital signature validation: PAdES, offline with pyHanko (`src/modules/structure/signatures/pades.py`;
      the EU DSS API upload was removed: documents never leave the machine)
- [x] VirusTotal API integration (`src/web/virustotal.py`, requires API key)
- [x] 2D-Doc verification: Decode French government 2D barcodes (libdmtx)

**Phase 5 - Forensics**
- [x] PDF modification history: revision diffs surfaced in the UI
- [ ] Content stream decompression: analyze FlateDecode for hidden changes
- [ ] Object-level diff: compare PDF objects between versions
- [ ] Source URL detection: identify the origin of web-generated PDFs
  - Check for links pointing to same domain
  - Analyze image URLs if loaded from external sources
  - Look for footer/header text with URLs
  - Match document content against known website templates

**Phase 8 - Detection depth** (current)
- [x] Coverage gate — blind documents fail closed to UNVERIFIABLE; the hidden
      text copy of a scan (OCR layer) does not count as text
- [x] MRZ checksums on digital-native identity documents
- [x] Evidence highlighting — tamper-region boxes drawn on the preview
- [x] Producer structural fingerprints (`provenance`) — catches a forged or
      stripped Producer string via byte-level layout tells; `page_dialect.py`
      reads the pages too: a page of TCPDF in a file that names Word
- [x] Crypto verification (part 1): 2D-Doc ECDSA signature verification
      (`twod_doc/crypto.py`) — `TWOD_DOC_SIGNATURE_VALID` is the first
      HARD_POSITIVE code; certs bundled offline in `src/data/twod_doc_certs/`
      (rebuild with `scripts/fetch_twod_doc_certs.py`).
- [x] Crypto verification (part 2): PDF signatures (PAdES) with pyHanko,
      offline (`pades.py`). `STRUCT_SIGNATURE_ISSUER_VERIFIED` (hard positive)
      needs: intact, chains to an EU qualified CA (770 bundled in
      `src/data/eutl_certs/`, rebuild with `scripts/fetch_eutl_certs.py`),
      nothing changed since signing, and the signer's VAT/SIREN or exact
      name on the page as the issuer, not as the customer. It also outweighs soft page findings
      (`scoring.outweighed_codes`). `STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING`
      is proof of modification. Not checked offline: revocation; signing
      time is the one the signer claims.
- [x] Editor marks in the page content stream and its form XObjects, nested
      ones included (`acrobat_edit.py`, `editor_marks.py`) — survive a full
      rewrite of the file
- [x] Form fields that contradict the page (`form_fields.py`): value or tick
      stored differently, computed total that is wrong, value over `/MaxLen`
- [x] A value typed over another one in a text box (`annotation_values.py`): the
      flag names the old and the new IBAN, date or amount
- [x] Before/after bar on the preview (`src/before_after.py`): the earlier
      revision still in the file, rendered next to the submitted one
- [x] 2D-Doc from a phone photo (`twod_doc/photo/`), or live from the camera
      (`src/web/static/scan.js`)
- [x] The uploader may declare the document type instead of the classifier
- [x] The same amount printed twice must agree: words vs figures
      (`amount_words.py`), transfer vs net pay (`payslip/`), operations vs
      totals vs balances (`bank_statement.py`)
- [x] Top of the payslip (`payslip/`): net vs gross pay and contributions,
      taxable net of the month vs year so far

**Site** (2026-12)
- [x] Redesign: Geist, dark/light tokens, shared header/footer (`src/site/chrome.py`)
      on the app, guides and API page; landing "piste B", results page "halo" (the verdict in the
      middle of its colour, four key facts, then the page beside the reasons)
- [x] Pricing page `/tarifs`, `/en/pricing` — paid plans shown, no billing yet; the free
      limit is enforced: 1 PDF a day on the website and the API (`FREE_PER_DAY`), 3 with an
      account (`ACCOUNT_PER_DAY`), website and API key together
- [x] Accounts: sign in with a link sent by e-mail, "My account", its API key (shown once,
      replaced, revoked), delete (`src/accounts.py`, `src/web/account.py`)
- [x] History of results in "My account" (`src/history.py`): encrypted, read only through the
      session's account, deleted after 1 day by default (nothing, 1, 7 or 30 days)

### Known gaps
- The zero-FP corpus gates parametrize over `samples/`, which is gitignored.
  The `image` CI job cannot run them (~1900 tests, not ~2450); the separate
  required `corpus` job decrypts the private `trustyfile-corpus` repository
  and runs them, printing only the counts line (the logs are public). It is
  split over 3 runners (`corpus part N`, `TRUSTYFILE_SHARD` in
  `tests/conftest.py`); `corpus` is green only if all three are. A PR
  that only touches the site, docs or translations skips them.

## Git workflow

- `main` only changes through a PR (direct push refused, admins included).
  Required checks: `image (production)`, `corpus`, `corpus names` (no private
  file name in the files, the commits or the PR text) and `review` (Claude's
  verdict on the PR head must be "ready to merge"). Merging deploys
  production on Railway.
- Issue first: every feature or fix starts from a GitHub issue (what is wanted,
  and when it is done). Its branch is `feat/<n>-<slug>` or `fix/<n>-<slug>`
  from `origin/main`, never stacked, and its PR says `Closes #<n>`. To have a
  CI agent do it, put the `ready-for-agent` label on the issue (`implement.yml`).
- One detection rule per PR, its undecidable cases written as known limits in the
  PR description: the reviewer does not block on those.
- Labels: one kind (`enhancement`, `bug`, `documentation`, `tests`, `chore`) and one or
  more parts (`frontend`, `backend`, `detection`, `ci`, `site`), without prefix. PRs
  get them by themselves from the branch prefix and the files changed; issues are
  labelled by hand.
- Push to `staging` for a Railway preview; CI does not run on that branch.

## Important Notes

- Always use `fitz.open()` with error handling - PDFs can be malformed
- OCR is slow (~2-5s per page): never a whole page, only the rows that matter (< 1 s, `readings/seen_value.py`)
- QR code scanning requires converting PDF pages to images first (use fitz.page.get_pixmap())
- Test with both "clean" and intentionally "dirty" documents
- The goal is risk scoring, NOT definitive fraud detection (minimize false positives)
- Some legitimate documents use online converters - flag but don't over-penalize
- Font analysis requires careful handling of subset fonts (ABCDEF+FontName format)

## Example Usage

```python
from src.analyzer import TrustyFileAnalyzer

analyzer = TrustyFileAnalyzer()
result = analyzer.analyze("invoice.pdf")

print(f"Trust Score: {result.score}/100")
print(f"Risk Level: {result.risk_level}")  # LOW, MEDIUM, HIGH, CRITICAL

for module_result in result.modules:
    print(f"\n[{module_result.module}] Score: {module_result.score}")
    for flag in module_result.flags:
        print(f"  [{flag.severity}] {flag.message}")
```

## Test Document Ideas

For testing, create documents with:
1. **Clean invoice** - Generated from a proper tool, no issues
2. **iLovePDF converted** - Run a clean PDF through iLovePDF
3. **Edited dates** - Change dates using PDF editor
4. **Future dates** - Invoice dated next month
5. **Font mismatch** - Edit text with different font
6. **Pasted logo** - Add a logo with mismatched resolution
7. **Screenshot invoice** - Take screenshot of invoice and save as PDF
8. **Multiple revisions** - Edit same PDF multiple times
9. **Paint copy-paste** - Copy a number/text in Paint, paste elsewhere (tests paste artifact detection)
10. **Amount modification** - Change "1025€" to "2025€" using Paint/Photoshop

## API Response Format

Live: `POST /api/v1/analyze` (`src/web/api/`) returns the report built by
`src/report.py:build_report` — the same bytes as the results page's JSON
download. The schema is pinned by `tests/test_report.py`; bump
`SCHEMA_VERSION` when a field is renamed, removed or changes meaning.

```json
{
  "schema_version": 1,
  "generator": {"name": "trustyfile", "url": "https://www.trustyfile.com"},
  "file": {"name": "invoice.pdf", "sha256": "abc123..."},
  "analysed_at": "2026-09-05T12:59:11+00:00",
  "language": "fr",
  "band": "SUSPICIOUS",
  "risk_level": "HIGH",
  "trust_score": 21,
  "score_range": {"low": 21, "high": 21},
  "document_type": "invoice",
  "analysis_time_ms": 1234,
  "summary": {"verdict": "Ce document a été modifié après sa création.", "bullets": ["..."]},
  "modules": [
    {
      "name": "metadata",
      "score": 65,
      "flags": [
        {
          "severity": "medium",
          "code": "META_ONLINE_CONVERTER",
          "sentence": "Le document a été traité par iLovePDF.",
          "message": "Document processed by iLovePDF",
          "details": {"producer": "iLovePDF"}
        }
      ]
    }
  ]
}
```

`trust_score` and `score_range` are `null` for an UNVERIFIABLE band (the
on-screen "—"). Not included, on purpose: module `confidence` (decorative),
the evidence ledger (internal weights), `ModuleResult.details` (working data).
