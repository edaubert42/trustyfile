# SEO + GEO audit, merged (2026-12-14)

Two audits of https://www.trustyfile.com, run read-only the same day:

- **A** = [claude-seo](https://github.com/AgriciDaniel/claude-seo) 2.7.1 (`/seo audit`, `/seo geo`, `/seo agentic`): health **81/100**
  (technical 88, on-page 85, schema 80, content 78, GEO 72, images 70; performance not measured).
- **B** = [geo-seo-claude](https://github.com/zubair-trabzada/geo-seo-claude) (`/geo audit`, `citability`, `brands`): GEO **47/100**
  (technical 82, schema 74, E-E-A-T 52, citability 45, platforms 40, brand authority **8**).

They agree: the site is technically clean (57 pages crawled, 0 broken links,
server-rendered, every AI bot allowed and served the same bytes, valid
llms.txt, hreflang/canonical OK). They disagree on the score because B weighs
what is *off* the page (brand mentions, authors), where we have nothing.

"Checked" = re-fetched by hand with curl after the audits.

## To fix in the code

| # | Prio | Found by | Problem | Fix | Checked |
|---|---|---|---|---|---|
| 1 | High | A | `trustyfile.com/<path>` 301s to `www.trustyfile.com/` and **loses the path** (any link to the apex lands on the home page). The apex resolves to 84.16.66.164 (Infomaniak, not Railway) and answers `server: gunicorn`. | In Infomaniak's redirect settings, keep the path; or point the apex at Railway. | yes |
| 2 | High | B | No legal / about page: `/mentions-legales`, `/a-propos`, `/about` are 404. Mentions légales are mandatory for a French commercial site (LCEN), and they are also a trust signal for AI. | One FR/EN page naming the publisher, linked in the footer and as `Organization.url`/`publishingPrinciples`. Content = owner's data. | yes |
| 3 | High | B | Guides have **0 outbound links**: every claim is uncited (the GEO paper's strongest finding is that citing sources raises visibility). | Link primary sources in `src/site/content.py`: ISO 32000, ANTS 2D-Doc spec, impots.gouv SVAIR, urssaf.fr, ECB/IBAN standard… | yes (invoice guide) |
| 4 | Med | B | `/` picks FR or EN from `Accept-Language` at the same URL, with no `Vary: Accept-Language`. A crawler sending `en-US` sees the English page at `/` (canonical `/en`): a cache or crawler can mix the two up. | Add `Vary: Accept-Language`, or stop negotiating on `/` (hreflang already covers it). | yes |
| 5 | Med | A | The language switch is `href="?lang=en"`, so `/?lang=en`, `/en?lang=fr`… are crawlable duplicates (canonical limits the damage). | Link to `/en` and `/` directly. | yes |
| 6 | Med | A | `/api/docs`: 36 words, indexable, no canonical, no hreflang, listed in llms.txt. | `noindex` (or real content + canonical). | yes |
| 7 | Med | A | `/tarifs` and `/en/pricing` are not in `sitemap.xml`, have no JSON-LD, title "Tarifs - TrustyFile" is too short, H2→H4 jump. Home `WebApplication` says price 0 only. | Add to the sitemap generator, `Offer` schema (2.99 € pack…), longer title, fix headings. | yes (sitemap) |
| 8 | Med | A+B | `lastmod` / `dateModified` are build dates (all 2026-11-11 or 2026-09-03), not real change dates. | Drive them from each page's real `modified=`. | A+B, not re-checked |
| 9 | Med | B | Answers are short: FAQ answers 1–2 sentences, H2 sections rarely open with a self-contained definition; home page has no "Qu'est-ce que TrustyFile ?" paragraph (403 words). | 40–60-word FAQ answers; open each H2 with 1–2 quotable sentences; a 100–150-word definition on `/` and `/en`. **No detection/FP rates** (owner rule): figures only on formats, laws, deadlines. | no (content judgement) |
| 10 | Med | B | Tools pages (`/outils/*`, `/en/tools/*`): no `dateModified`, no FAQ. `/guides/` index is a bare link list. | `dateModified` + 3-question FAQ on tools; a short "which guide for which document" intro on the index. | no |
| 11 | Low | A | `/logo.png` 420 px / 113 KB shown at 38 px; Organization logo is the 192 px favicon (B wants ≥ 512 px). | Small header logo; a 512 px logo for the schema. | A only |
| 12 | Low | A | Every guide reuses `og-image.png` as Article image. `og:type=article` on the guides index. | Per-guide image (later); `website` on the index. | no |
| 13 | Low | A+B | No `Content-Security-Policy`; no `Cache-Control` on HTML; HSTS without `preload`. | CSP + short HTML cache in the Caddyfile; `preload` after #1. | no |
| 14 | Low | A+B | llms.txt: a `mailto:` link, FR and EN mixed in lines, no `llms-full.txt`. Agentic extras absent (Markdown variant, WebMCP, `/.well-known/api-catalog` for the API). | Optional. | partly |

## Owner only (not code)

- **Off-site mentions** — brand authority 8/100: zero mentions on Wikipedia,
  Wikidata (only an unrelated "TrustyFiles" P2P client), Hacker News, web
  search; LinkedIn `/company/trustyfile` is 404. Brand/category searches
  return Qonto, dCode, Wise, Smallpdf, Klippa instead. Same conclusion as the
  2026-11-11 note: the biggest lever, and not code. Ideas from B: LinkedIn
  page, a YouTube demo, Show HN / French forums for the free IBAN/MRZ tools.
- **`Organization.sameAs`**: add the URLs once those profiles exist.
- **Named author / reviewer** (Person JSON-LD + short bio), flagged High by
  both: personal data, the owner's call.

## Not measured

Core Web Vitals / Lighthouse (would send the URL to Google's API), Search
Console / Bing / GA4 data (credentials), paid AI-citation trackers, live
ChatGPT/Perplexity queries. B's citability script is regex-based and
English-tuned: its 23–29/100 on French guides understates them.

Raw reports (scratchpad, temporary): `claude-seo/FULL-AUDIT-REPORT.md`,
`geo-seo/GEO-AUDIT-REPORT.md`, `GEO-CITABILITY-SCORE.md`, `GEO-BRAND-MENTIONS.md`.

Re-run both on 2027-01-14 to compare (`/seo drift compare`, `/geo audit`).
