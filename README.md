# trustyfile

**Detects tampered invoices, payslips and official documents. Upload a PDF, get a trust score and the evidence behind it.**

**[▶ Try it live at trustyfile.com](https://www.trustyfile.com)**: no account needed, and one click runs the sample invoice.

[![tests](https://github.com/edaubert42/trustyfile/actions/workflows/tests.yml/badge.svg)](https://github.com/edaubert42/trustyfile/actions/workflows/tests.yml)
[![Python 3.13 | 3.14](https://img.shields.io/badge/python-3.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Jinja-009688.svg)](https://fastapi.tiangolo.com/)
[![License: Proprietary](https://img.shields.io/badge/License-Proprietary-red.svg)](LICENSE)

![trustyfile Demo](docs/demo.gif)

*The sample invoice from the landing page ("Try it with an example", also at
[`/demo`](https://www.trustyfile.com/demo)). Its total was retyped over the original
in a later revision, and its date was changed. The bar over the preview slides
between the page as received and the earlier version recovered from inside the file.
Regenerate the GIF and the two screenshots below with `python scripts/record_demo.py`.*

| The evidence, boxed on the page | The verdict |
|---|---|
| <img src="docs/screenshots/preview.png" alt="Preview of the sample invoice: the retyped total and the changed date are highlighted and numbered" width="440"> | <img src="docs/screenshots/verdict.png" alt="The verdict on a phone: do not rely on this document, a trust score of 0 out of 100, then the old and new total and date, the number of revisions and the editor used" width="260"> |

**Contents:** [Why it exists](#why-it-exists) · [Engineering highlights](#engineering-highlights) · [Detection modules](#detection-modules) · [Quick start](#quick-start) · [Scoring](#scoring-the-evidence-ledger) · [Example output](#example-output) · [Usage as library](#usage-as-library) · [Running tests](#running-tests) · [API](#api) · [Next](#next)

## Why it exists

Invoice and document fraud is cheap to commit. A PDF editor is enough to change an
amount or an IBAN, and the result looks perfect on screen. trustyfile reads what the
eye cannot see: the file's revision history, text hidden under a white box, font
subsets, producer fingerprints, checksums, and signed barcodes. It explains each
finding in plain English or French, and draws a box around the spot on the page.

It is for accounting teams checking supplier invoices, landlords and banks checking
payslips and tax notices, and insurers checking claims.

## Engineering highlights

- **14 independent detection modules** feed one **evidence ledger** that combines
  findings in log-odds space. Correlated symptoms of a single edit do not stack.
  Any real tamper evidence discards the "looks genuine" evidence, so a forged
  document cannot buy its way to a good score.
- **Fails closed.** A document the analyzer cannot actually see (no text layer,
  crashed modules) is reported as UNVERIFIABLE instead of passing by default.
- **Cryptography, not only heuristics.** PDF signatures (PAdES) are verified
  against the certificate authorities of the EU trusted list, and French 2D-Doc
  barcodes with ECDSA against government certificates. Both checks run offline, so
  revocation is not covered. Only two findings can guarantee a high score: a valid
  2D-Doc whose fields match the page, or a PDF untouched since the company named
  on the page signed it.
- **Built for hostile input.** Every page render is clamped against crafted page
  geometry (`render_safety.py`). Embedded XML goes through `defusedxml`, which
  blocks XXE attacks. A broken PDF degrades to a partial result instead of crashing.
- **Measured on real documents.** 1,600+ pytest tests include false-positive
  regressions taken from real invoices and corpus band gates. CI runs the suite
  inside the production Docker image (Python 3.13), and again on Python 3.14.
- **Privacy by design.** Uploads are analysed on a temporary file and never
  written to permanent storage. Results live in a bounded in-memory store for
  15 minutes. Signed in, the JSON report is also kept, encrypted, for 1 day by default.
- **Shipped.** FastAPI with server-rendered Jinja pages, a JSON API, batch upload,
  and EN/FR. It runs on Railway behind Caddy, from the same Docker image CI tests.

```mermaid
flowchart LR
    U[PDF / photo] --> I[intake<br/>limits, PDF checks]
    I --> A[analyzer<br/>17 modules, crash-isolated]
    A --> E[evidence ledger<br/>log-odds, hard caps/floors]
    E --> S[score + band<br/>GENUINE / REVIEW / SUSPICIOUS / UNVERIFIABLE]
    S --> W[web page<br/>verdict, boxes on preview]
    S --> J[JSON report<br/>download + API]
```

## Detection Modules

| Module | What it checks |
|---|---|
| metadata | Producer/Creator fingerprints, date sanity, repair marks |
| content | Dates, references, French company ids, IBAN checksums, a French company paid only abroad, anachronisms, amounts in words vs figures |
| visual | Converter/SPECIMEN watermarks, QR codes (OpenCV): sender domain, URL shorteners, phishing TLDs, payment code vs the account and amount on the page; what a generator prints when a value is missing ("null", "######", "«Adresse_2»", "Lorem ipsum") |
| fonts | Font diversity, subset mixing, mid-line changes, digits drawn as one and declared as another, amounts retyped with their own copy of the font |
| images | Screenshots, paste artifacts, EXIF dates/software |
| structure | Incremental updates, signatures (PAdES, offline), JavaScript, embedded files, form fields that contradict the page, certified signature claimed but absent, a date, a font or a software later than the last save |
| overlay | Cover-and-retype boxes, conflicting text, cross-revision value changes, totals drawn as shapes |
| invisible | Text rendered invisibly or hidden behind covering elements |
| layout | A value written apart from the rest of its page: out of turn, in several pieces, in almost the same black, with a setting of its own, in a font the file does not hold |
| readings | The page read as an image, against its text: a total or an IBAN that is seen and not written; another value kept in a hidden layer |
| coherence | Numbers that contradict each other: check digits of a VAT number (EU, UK, Switzerland), a SEPA creditor, a French tax or doctor's number, a payment reference; RIB, IBAN and BIC of different accounts; a list that does not make its total, a balance column that breaks, a multiplication with a wrong result (quantity × price, base × rate, or written out); something that did not exist on the day of the document (a VAT rate, a line of a pay slip, a name); a date that the calendar contradicts (31 September, a wrong weekday, a number of days) |
| provenance | Producer structural fingerprints — catches a forged/stripped Producer string; a page that is not written the way the named software writes |
| arithmetic | e-invoice XML vs visible totals & IBAN — CII (Factur-X) **and** UBL (Peppol); without XML, the printed sums: net + VAT = total, VAT rate, invoice lines; bank statements: operations vs totals vs balances |
| forensics | Error-level analysis (ELA) of the pictures that may hold the document: a scan, not the logo of a page of text |
| identity | MRZ check digits on ID documents (conditional) |
| payslip | Net paid = net before tax − withholding tax, tax = base × rate, bank transfer = net paid, net vs gross and contributions, month vs year so far, payment date vs pay period (conditional: payslips) |
| twod_doc | French 2D-Doc barcodes vs visible text, a barcode issued for another kind of document, ECDSA signature checked offline against bundled certificates (needs libdmtx) |

**Also:**
- **VirusTotal lookup** — Check file hash against malware databases (requires API key)
- **2D-Doc card** — The verdict on the signature, the holder and the main value of the code first, then its other fields by theme; the cross-check itself is scored by the `twod_doc` module above
- **Modification history** — View what changed between PDF revisions with content diffs
- **External verification** — SIRET/SIREN via INSEE, VAT via VIES; requires internet. On by default in the app (`make_analyzer` in `src/web/documents.py`); pass `enable_external=False` to the analyzer to run fully offline
- **JSON report** — Download the analysis as a versioned JSON file (`src/report.py`), or print the results page as a PDF
- **API** — `POST /api/v1/analyze` returns the same JSON report for a PDF (see [API](#api))
- **MCP server** — analyse a PDF of your computer from Claude or another assistant (see [MCP server](#mcp-server))
- **Batch upload** — drop up to 10 PDFs at once: one card per document with its verdict, each opening the full results page, and one JSON report for the whole batch. The free plan applies: 1 PDF a day (`FREE_PER_DAY`), 3 with a free account (`ACCOUNT_PER_DAY`)

## Quick Start

> The source is public to read. Running or reusing it needs written permission
> (see [LICENSE](LICENSE)); to try trustyfile, use the [live site](https://www.trustyfile.com).

### Prerequisites

- Python 3.13 or 3.14
- Tesseract OCR (scanned IDs, and the rows with a total or an IBAN)
- libdmtx (for 2D-Doc barcode scanning — French tax notices, payslips, etc.)

```bash
# Ubuntu/Debian
sudo apt install tesseract-ocr tesseract-ocr-fra libdmtx-dev

# macOS
brew install tesseract libdmtx

# Windows
# Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
# libdmtx: use WSL, or see https://github.com/dmtx/libdmtx
```

### Docker (what production runs)

The `Dockerfile` is the one recipe for production and CI: Python 3.13 on
Debian 13, the system packages above, Caddy 2.11.9 in front of uvicorn
(`start.sh`). Railway builds its last stage (`railway.json`); CI runs the test
suite in its `test` stage, then boots the production image and smoke-tests it.

```bash
docker build -t trustyfile .                    # production image
docker run --rm -p 8080:8080 trustyfile         # http://localhost:8080
docker build --target test -t trustyfile:test . && docker run --rm trustyfile:test
```

`samples/` (real documents) is excluded from the build context by
`.dockerignore` and never enters an image.

### Installation

```bash
# Clone the repository
git clone https://github.com/edaubert42/trustyfile.git
cd trustyfile

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies (requirements-dev.txt adds the test-only libraries)
pip install -r requirements-dev.txt
```

### Run the app

```bash
uvicorn src.web.app:app --port 8000
```

Open http://localhost:8000 in your browser. The site is one FastAPI
application that renders its pages on the server (Jinja templates) and also
serves the API. Four optional keys are read from the environment:
`IBAN_API_KEY` (IBAN verification), `VIRUSTOTAL_API_KEY` (file-hash lookup),
`BREVO_API_KEY` (sign-in e-mails) and `TRUSTYFILE_HISTORY_KEY` (history of results), for
the last two see [Accounts](#accounts).

## Scoring: the evidence ledger

Every module emits flags; each flag becomes a piece of **evidence** —
`soft` or `hard`, pushing toward **tamper** or **genuine** — combined in
log-odds space (see `src/evidence.py`):

- **Soft evidence** (heuristics) is summed per module with diminishing
  returns: the strongest finding counts fully, the rest at half weight, so
  correlated symptoms of one edit don't stack linearly.
- **Genuine evidence** (a trusted signature, e-invoice XML that matches the
  page, a matching signed 2D-Doc) lifts the score — but is discarded
  whenever meaningful tamper evidence exists (anti-laundering guard):
  agreement proves nothing about a document already in question.
- **Hard evidence** is certainty, not heuristics: a hard tamper finding
  caps the score at 15; a hard genuine finding floors it at 85.

The score maps to bands: **GENUINE** (≥ 80), **REVIEW** (50–79),
**SUSPICIOUS** (< 50), or **UNVERIFIABLE** (unreadable input, or 3+
analysis modules crashed on the document).

## Example Output

The sample invoice (`public/static/demo/facture-exemple.pdf`), analysed
offline with the snippet below (modules without findings omitted):

```
Trust Score: 0/100  CRITICAL  (band: SUSPICIOUS)

[metadata] Score: 70
  [high] Document was processed by online converter: ilovepdf

[fonts] Score: 80
  [low] Document uses common system fonts: Times-Roman
  [medium] Font changes mid-line on page 1: 'Date de facture : 14/11/2026' uses 2 different fonts

[structure] Score: 20
  [critical] PDF has been edited 3 times (very suspicious)
  [high] Document was modified 18 days after creation

[overlay] Score: 0
  [critical] A value appears to have been covered and retyped on page 1: "1 025,00 €" was hidden and "2 025,00 €" placed over it (a change of +1,000.00).
  [critical] A value differs between two saved revisions of this PDF on page 1: "04/11/2026" in the earlier revision became "14/11/2026" in the later one. The earlier value was only recoverable by rolling back to a prior incremental revision.
```

## Usage as Library

```python
from src.analyzer import TrustyFileAnalyzer

analyzer = TrustyFileAnalyzer()
result = analyzer.analyze("invoice.pdf")

# trust_score is None when the band is UNVERIFIABLE
print(f"Trust Score: {result.trust_score}/100  {result.risk_level}  (band: {result.band})")

for module_result in result.modules:
    print(f"\n[{module_result.module}] Score: {module_result.score}")
    for flag in module_result.flags:
        print(f"  [{flag.severity}] {flag.message}")
```

<details>
<summary><b>Project structure</b></summary>

```
trustyfile/
├── Dockerfile, railway.json  # The image production and CI both run
├── Caddyfile, start.sh        # Deployment: Caddy in front of one uvicorn process
├── mcp_server/               # MCP server people install to analyse a PDF from Claude: one Node
│                             # file + the manifest of its Claude Desktop bundle (.mcpb)
├── public/                   # Files served as they are: guides/, tools/, legal/ (generated),
│                             # static/ (icons, sample PDF), sitemap.xml, llms*.txt, robots.txt
├── src/
│   ├── web/                  # The website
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
│   │   ├── account.py        # Accounts: sign-in link, "My account", sign out, delete
│   │   ├── mail.py           # The sign-in e-mail (Brevo)
│   │   ├── rendering.py      # Language, <head> and template of a page (pages/, account.py)
│   │   ├── api/              # JSON API (/api/v1/*), mounted in the app
│   │   │   ├── analysis.py   # POST /api/v1/analyze, GET /api/v1/usage, health
│   │   │   ├── auth.py       # the API key of a call: a customer's, or an account's
│   │   │   ├── limits.py     # rate limit, analysis slots, free analyses of the day (shared with the website)
│   │   │   ├── errors.py     # what the API answers when it refuses
│   │   │   ├── docs.py       # the reference page, /api/docs
│   │   │   └── admin.py      # the owner's routes: /api/v1/admin/keys, feedback.csv
│   │   ├── limited.py        # Runs each analysis in a child process: 60 s and 1.5 GB at most
│   │   ├── store.py          # In-memory results store (15 min, bounded)
│   │   ├── key_facts.py      # The four facts shown under the verdict
│   │   ├── templates/, static/   # Jinja templates, stylesheets (app.css + one per page), script
│   │   └── views/            # Pure functions (data, lang) -> HTML (twod_doc.py: the 2D-Doc card,
│   │                         # twod_summary.py: what it shows first)
│   ├── site/                 # Generator of the guides, tools and legal pages, and the header
│   │                         # and footer every page shares (chrome.py). Text in guides/ and
│   │                         # tools/ (one module per page), one renderer per page kind
│   ├── analyzer.py           # Main orchestrator (per-module crash isolation)
│   ├── intake.py, pipeline.py, batch.py  # Upload limits, shared temp file, batch items
│   ├── report.py             # Versioned JSON report (download + API)
│   ├── preview.py            # Page render + evidence boxes
│   ├── before_after.py       # Earlier version still in the file (before/after bar)
│   ├── render_safety.py      # Render caps against hostile page geometry
│   ├── feedback.py           # Thumbs up/down storage + owner CSV export
│   ├── api_keys.py, accounts.py  # API keys and quotas; accounts, sign-in links, sessions
│   ├── history.py            # Results an account keeps, encrypted, 1 day by default
│   ├── database.py           # The write transaction these two share (one SQLite file)
│   ├── evidence.py           # Evidence ledger — the scoring engine (log-odds)
│   ├── scoring/              # Evidence ledger -> trust score; __init__.py: create_analysis_result
│   │   ├── weights.py        # what weighs less, or nothing, in the ledger
│   │   ├── proofs.py         # the findings that prove a modification, and how far each proof goes
│   │   ├── modification.py   # proven not to be the original of its issuer, or only edited by someone?
│   │   ├── saved_again.py    # a file only saved again: REVIEW, a scan UNVERIFIABLE, not SUSPICIOUS
│   │   ├── doubts.py         # what proves nothing but asks for a check: REVIEW at best
│   │   └── authenticity.py   # what a signature, a verified 2D-Doc or an e-invoice outweighs
│   ├── summary/              # EN/FR verdict and sentences; __init__.py: generate_rich_summary
│   │   ├── themes.py         # the theme of each finding, and the one that weighs the most
│   │   ├── verdicts.py       # the verdict in one sentence, and what to do next
│   │   ├── reasons.py        # which findings are shown with the verdict, and in what order
│   │   ├── sentences.py      # the sentence of a finding, in one language
│   │   ├── wording.py        # the parts of sentences that English and French share
│   │   └── en/, fr/          # one sentence per finding, same file names on both sides (fr/formats.py: French numbers and dates)
│   ├── kind_sentences.py     # Sentences of the findings that come in several kinds
│   ├── document_type/        # Document-genre classifier (FP suppression); __init__.py: detect_document_type
│   │   ├── words.py          # the words and patterns that count one point each
│   │   ├── titles.py         # the title or the subject line by which a document names itself
│   │   └── headings.py       # the papers known by a heading, a layout or a number
│   ├── models.py             # Data structures (Flag, ModuleResult)
│   ├── i18n.py, translations/  # EN/FR summary theme strings
│   ├── modules/              # 17 detection modules (see table above)
│   │   ├── metadata/             # metadata, one file per subject
│   │   │   ├── producers.py      # the software a file names: online editors, PDF editors, AI tools, virtual printers
│   │   │   ├── file_dates.py     # creation and modification dates: order, gap, a date that is not one
│   │   │   ├── missing.py        # metadata that a normal file has and this one does not
│   │   │   └── erased_names.py   # the software name erased or replaced, that an earlier version still holds
│   │   ├── content/              # dates, amounts (also in words), references, company numbers, IBAN, NIR: one file each
│   │   ├── visual/               # QR codes and texts seen on the page, one file per subject
│   │   │   ├── qr_codes.py       # the QR codes: finding them, where their links lead, the amounts they hold
│   │   │   ├── watermarks.py     # watermarks in the text: specimen, copy, draft, the name of a converter
│   │   │   ├── payment_qr.py     # payment QR code vs the account and amount on the page
│   │   │   ├── kept_payment_qr.py # payment QR code left in the file, that no page shows
│   │   │   └── leftovers.py      # what a generator prints when a value is missing
│   │   ├── fonts/                # font analysis, one file per subject
│   │   │   ├── font_list.py      # the fonts of a PDF, one entry for each
│   │   │   ├── font_choice.py    # too many families, system fonts, fonts not embedded or in two copies
│   │   │   ├── font_changes.py   # a font that changes in the middle of a line or of a word
│   │   │   ├── font_swaps.py     # values replaced through the fonts
│   │   │   └── digit_shapes.py   # which digit a drawing looks like
│   │   ├── images/               # embedded images, one file per kind of check
│   │   │   ├── embedded_images.py # the images of a PDF, the pages cut into bands
│   │   │   ├── exif.py           # EXIF metadata: date and software of an image
│   │   │   ├── screenshot.py     # a screenshot or a scan instead of a real PDF
│   │   │   ├── image_count.py    # too many images, or none
│   │   │   └── pasted_amount.py  # an amount pasted on a scan (noise around it)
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
│   │   ├── external/             # optional: SIREN/SIRET/VAT (opt-in, network)
│   │   │   ├── company_registry.py # what the French registry says of a SIRET or a SIREN
│   │   │   ├── closed_company.py # a company already closed when the document was made
│   │   │   ├── company_names.py  # the name on the document and the one in the registry
│   │   │   ├── vat.py            # what VIES, the EU service, says of a VAT number
│   │   │   ├── iban.py           # check digits of an IBAN (no network call), name of its bank
│   │   │   └── registry_calls.py # the calls to the registries, and the time they share
│   │   ├── forensics/            # picture forensics, one file per subject
│   │   │   ├── pictures.py       # the pictures of a PDF that may hold the document
│   │   │   ├── ela.py            # Error Level Analysis: the zones not compressed like the rest
│   │   │   └── clones.py         # zones copied from another place of the picture (not called: too many false alarms on tables)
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
│   │   ├── invisible.py          # invisible / hidden text mismatch
│   │   ├── layout/               # a value written apart: drawing_order.py, ink.py, typeface.py, leftover_letters.py (chunks.py: the texts, in drawing order)
│   │   ├── readings/             # the page as seen, against the file: seen_value.py (OCR), kept_value.py
│   │   ├── coherence/            # the document contradicts itself: identifiers.py, bank_details.py, lists.py, balances.py, card_statement.py, products.py, calendar_days.py, legal_dates.py (legal_facts.py: the dated facts, document_day.py: the day of the document, sheet.py: its text, row by row)
│   │   ├── provenance/           # producer structural fingerprints, one file per subject
│   │   │   ├── fingerprint.py    # which software wrote the bytes of a PDF: its header and trailer keys
│   │   │   ├── converters.py     # an online converter under the name of another software, or under none
│   │   │   ├── converted_pdf.py  # a PDF turned into a document, then exported again by OnlyOffice
│   │   │   ├── rewrites.py       # a file saved again by a library or an editor after the software it names
│   │   │   ├── page_dialect.py   # a page not written or compressed the way the named software does
│   │   │   └── data/             # provenance_signatures.json (producer fingerprints)
│   │   ├── arithmetic/           # e-invoice XML vs the page, one file per subject
│   │   │   ├── einvoice_xml.py   # the e-invoice XML of a PDF (CII or UBL): finding it, reading its totals
│   │   │   ├── einvoice_totals.py # its totals against themselves and the page, the kind of document it declares
│   │   │   ├── einvoice_iban.py  # its bank accounts against those of the page
│   │   │   └── bank_statement.py # operations vs totals vs balances
│   │   ├── invoice/              # printed sums of an invoice: net + VAT, rate, lines
│   │   │   ├── reading.py        # the rows of a page: amounts, labels, kinds of row
│   │   │   ├── checks.py         # the three checks on those rows
│   │   │   └── columns.py        # the same sums printed side by side, under their titles
│   │   ├── payslip/              # Payslip arithmetic (conditional: payslips only): checks.py, gap.py (what explains gross - contributions vs net), reading.py (one value per label), several.py (several payslips in one file), labels.py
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
│   │   │   ├── clipped_text.py   # texts of a page that a clip hides entirely (twod_doc/letter_template.py)
│   │   │   ├── values.py         # finds a signed amount, number, BIC or date on the page (twod_doc)
│   │   │   ├── other_document.py # a 2D-Doc issued for another kind of document than its page
│   │   │   ├── crypto.py         # 2D-Doc ECDSA signature verification (offline)
│   │   │   ├── photo/            # 2D-Doc from a phone photo, or read by the live scanner
│   │   │   │   └── decode.py     # finding and reading the code on the photo
│   │   │   └── analyze.py        # Entry points: analyze_twod_doc
│   │   └── shared/               # helpers that several modules read; none raises a flag of its own
│   │       ├── page_rows.py      # shared helper: the rows of a page and their amounts, for every table
│   │       ├── values.py         # the IBANs, full dates and amounts written in a text
│   │       ├── total_labels.py   # the words that name a net, VAT, total, discount
│   │       ├── visible_total.py  # reads the grand total printed on the page
│   │       ├── digital_page.py   # a page written by a program, or the photo of a paper (identity, invoice)
│   │       ├── iban.py           # IBANs in a text: finding, checking
│   │       ├── parties.py        # whose name or number: the issuer's or its customer's
│   │       ├── pdf_objects.py    # reads the objects of a PDF, follows their references, finds its versions (shared)
│   │       ├── content_stream.py # the content streams of a page, cut into tokens
│   │       ├── text_operators.py # what each font of a page writes, in drawing order
│   │       ├── font_names.py     # subset prefix, font family
│   │       ├── span_conflict.py  # shared span helper (overlay + revision_diff + invisible)
│   │       ├── hand_signature.py # is this pen stroke the signature the page asks for? (structure, overlay)
│   │       └── run_checks.py     # runs a list of small checks, each apart from the others (layout, readings, coherence)
│   └── extractors/           # PDF data extraction
│       ├── pdf_extractor.py
│       ├── ocr.py
│       └── scan.py           # is each page a picture and nothing else, as a scanner writes it
├── scripts/                  # Dev tools
│   ├── make_demo_invoice.py  # Build the sample invoice behind /demo
│   ├── generate_demo_pdf.py  # Older suspicious test PDF (iLovePDF, fonts, watermark)
│   ├── generate_tampered.py  # Generate tampered corpus samples
│   ├── build_corpus.py       # Corpus indexing for the band-gate tests
│   ├── eval_harness.py       # Local regression report (per sub-corpus, rewrite
│   │                         # resistance, corpus sha256, commit); not a detection rate
│   ├── corpus_names.py       # No name of a private sample in the repository (CI + tests)
│   ├── corpus_rewrite.py     # Wipe a PDF's file history (rewrite gate + harness)
│   ├── run_analysis.py       # Analyse every PDF of a folder from the command line
│   └── record_demo.py        # Record docs/demo.gif + docs/screenshots/ from the sample invoice
└── tests/                    # Unit tests
```

</details>

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ --cov=src --cov-report=html
```

## API

The same analysis is available programmatically. One request, one PDF, one
JSON report — byte-identical to the "Download report (JSON)" file on the
results page, so scripts and readers share a single schema
(`schema_version` in the body, defined in `src/report.py`).

```bash
curl -H "Authorization: Bearer tf_live_..." -F file=@invoice.pdf \
     "https://www.trustyfile.com/api/v1/analyze?lang=fr"
```

| | |
|---|---|
| Key | `Authorization: Bearer tf_live_...` — `401` when unknown, revoked or expired. Without a key: 1 analysis a day per client address (`FREE_PER_DAY`), counted in memory only, together with the website's uploads without an account. Two kinds of key: the one of a free account, created in [My account](https://www.trustyfile.com/en/account), and the ones made by hand (below) |
| Quota | key of an account: 3 a day (UTC), shared with the website (`ACCOUNT_PER_DAY`). Key made by hand: its own quota per calendar month (UTC). Only successful analyses count. Every answer carries `X-Quota-Limit`, `X-Quota-Remaining`, `X-Quota-Reset`; `429 QUOTA_EXCEEDED` once used up. `GET /api/v1/usage` shows it for free |
| `lang` | `fr` (default) or `en` — language of the sentences and verdict |
| `external` | `true` (default, as in the web app) verifies SIRET/VAT against INSEE/VIES; `false` analyses the file alone, offline |
| `document_type` | optional: `invoice`, `attestation`, `payslip`, `bank_statement`, `tax_document` or `identity`, used instead of the automatic detection; any other value is a `422` |
| Limits | PDF only, 10 MB, 20 pages — `415`, `413`, `422` otherwise, with a JSON `error` body. An analysis over 60 s or 1.5 GB of memory is stopped: `422`, code `TOO_COMPLEX`, no quota spent |
| Load | 2 analyses at a time per server (`503` + `Retry-After` when busy), 20 requests/minute per key (`429`) |
| Docs | interactive OpenAPI at `/api/docs`, schema at `/api/openapi.json`, liveness at `/api/v1/health` |

Documents are analysed on a temporary file that is deleted when the answer is
sent; nothing is retained. Locally: `uvicorn src.web.app:app --port 8000`.

### MCP server

`mcp_server/trustyfile-mcp.mjs` gives an assistant one tool, `analyze_pdf`: it
reads a PDF saved on the person's computer, sends it to the API above and
returns the same JSON report. Same limits: 1 PDF a day without a key, 3 with the
key of a free account. A file that is not a PDF is never sent. Given a folder, it sends
nothing and lists the PDFs in it, newest first, so "check the last invoice I
downloaded" works; several documents are analysed one after the other.

- **Claude Desktop**: open [trustyfile.mcpb](https://www.trustyfile.com/trustyfile.mcpb)
  (the API key is optional). The Dockerfile zips this bundle from `mcp_server/`.
- **Claude Code**: download [trustyfile-mcp.mjs](https://www.trustyfile.com/trustyfile-mcp.mjs)
  (Node 18 or later, no dependency), then:

```bash
claude mcp add trustyfile --scope user -- node /path/to/trustyfile-mcp.mjs
```

With an API key, add `--env TRUSTYFILE_API_KEY=tf_live_...` before the `--`.

- **ChatGPT desktop, Codex, Gemini CLI, Mistral Vibe CLI**, and any MCP client that
  runs a local (stdio) server: the same file, command `node /path/to/trustyfile-mcp.mjs`.
  Their web and phone apps only take a server by URL, which this is not.

It runs on the person's computer because Claude only sends files to remote MCP
servers [listed in its directory](https://claude.com/docs/connectors/building/files).
To try it against a local site, add `--env TRUSTYFILE_URL=http://127.0.0.1:8000`.
After a change, raise `version` in `mcp_server/manifest.json` and in the server.

<details>
<summary><b>Managing keys (owner)</b></summary>

These are the keys made by hand, with a monthly quota; people create the key of
their account themselves (see [Accounts](#accounts)). Keys live in the SQLite file named by `TRUSTYFILE_API_DB` (on Railway, a path
on the Volume such as `/data/api.db`); only their SHA-256 is stored. Without
that variable the API answers `503` to every call. The admin routes use HTTP
Basic auth with `TRUSTYFILE_ADMIN_TOKEN` as the password and are not listed
in `/api/docs`:

```bash
# Create (the answer's "secret" is the key, shown this once)
curl -u admin:$TOKEN -H 'Content-Type: application/json' \
     -d '{"name": "Acme", "email": "it@acme.example", "monthly_quota": 200, "expires_in_days": 7}' \
     https://www.trustyfile.com/api/v1/admin/keys
# List, with this month's usage
curl -u admin:$TOKEN https://www.trustyfile.com/api/v1/admin/keys
# Trial turns paid: new quota, no expiry
curl -u admin:$TOKEN -X PATCH -H 'Content-Type: application/json' \
     -d '{"monthly_quota": 1000, "expires_in_days": null}' https://www.trustyfile.com/api/v1/admin/keys/1
# Revoke
curl -u admin:$TOKEN -X DELETE https://www.trustyfile.com/api/v1/admin/keys/1
```

</details>

## Accounts

A free account needs no password: type an e-mail address, receive a link that
works once for 15 minutes, open it (`/compte`, `/en/account`). In another browser
than the one that asked for it, the link shows a button first: some mail services
open links by themselves and would use it up. The database holds the address and two dates, and only the
SHA-256 of the links and the sessions.

An account analyses 3 PDFs a day (`ACCOUNT_PER_DAY`), counted in
the database, so a restart forgets nothing. "My account" also gives an API key, shown
once, for the API and the MCP server: it takes from the same 3 PDFs. Creating another
one replaces it; revoking it or deleting the account stops it at once. Without one: 1 a day, per internet
address, in memory. A failed or refused analysis does not count.

A session ends after 7 days without a visit, 30 days at most; "My account" can end them
all at once.

The analyses made on the website while signed in are listed in "My account"
(`src/history.py`): the JSON report and an image of page 1, 160 px wide, never the PDF.
They are deleted after 1 day, or the
time the person chooses (nothing, 1, 7 or 30 days), checked every hour. Both are
encrypted with `TRUSTYFILE_HISTORY_KEY`, which must not be stored next to the database.
Without this variable nothing is kept and the list is hidden. Create it once:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Changing or losing the key makes the reports already kept unreadable; they still leave
the database when their time ends.

Sign-in needs two variables: `TRUSTYFILE_API_DB` (above: the accounts live in the same
file) and `BREVO_API_KEY`, the key of the service that sends the link. Without
one of them, sign-in is hidden and the rest of the site works as usual.

In the [Brevo](https://www.brevo.com) account:

- the e-mail leaves from `connexion@mail.trustyfile.com`, replies go to
  `contact@trustyfile.com`. The domain `mail.trustyfile.com` must stay
  authenticated (the DNS records Brevo gives): mailboxes reject an unsigned e-mail;
- turn off the blocking of unknown IP addresses for API keys (Settings >
  Security > Authorized IPs). Brevo turns it on by itself after 30 days without
  a new address, and Railway's outbound address is not fixed: sign-in would
  stop weeks after it first worked.

When an e-mail does not leave, the log says why: `Sign-in e-mail refused by
Brevo: HTTP 401, code unauthorized` (never the address).

## Next

- Template matching: compare a document against known genuine layouts.
- A browser extension.
- Paid access to the full details and the report download. Not started: first measure how often the details are opened.

## Disclaimer

trustyfile provides a **risk assessment**, not a definitive fraud verdict. A low score doesn't prove a document is fake, and a high score doesn't guarantee authenticity. Always combine automated analysis with human judgment for important decisions.

## License

Proprietary — all rights reserved. See [LICENSE](LICENSE).
