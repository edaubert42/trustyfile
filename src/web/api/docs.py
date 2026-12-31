"""
The reference page (/api/docs): Swagger UI inside the header and footer of the site.
"""

from __future__ import annotations

import json

from fastapi import APIRouter
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse

from src.accounts import ACCOUNT_PER_DAY, sign_in_enabled
from src.api_keys import FREE_PER_DAY
from src.site import chrome
from src.site.content import SITE

router = APIRouter()

# Caddy only proxies /api/*: the schema and the page that shows it live there.
OPENAPI_URL = "/api/openapi.json"

DOCS_DESCRIPTION = (
    "trustyfile API reference: send a PDF to POST /api/v1/analyze, get back a "
    "JSON fraud report with a trust score, per-module findings and a verdict."
)

# Above the reference, the page says where to create a key, and who to ask for more analyses.
CONTACT_MAILTO = "mailto:contact@trustyfile.com?subject=trustyfile%20API%20key"
# The site's header and footer around the stock Swagger UI. Swagger only draws
# in light colours: in the dark theme it is inverted (hue turned back so GET
# stays blue, POST green) on the site's background.
DOCS_THEME = (
    f"{chrome.THEME_SCRIPT}\n{chrome.HEAD_TAGS}\n"
    "    <style>\n"
    # Same column as the header (1200px, 24px gutters) for the intro and Swagger.
    "    .tf-docs-intro { max-width: 1200px; margin: 0 auto; padding: 8px 24px 0; color: var(--soft-text); }\n"
    "    body .swagger-ui .wrapper { max-width: 1248px; padding: 0 24px; }  /* border-box; beats swagger-ui.css, linked after */\n"
    "    .tf-docs-intro h1 { margin: 0; font-size: 1.5rem; color: var(--text); letter-spacing: -0.02em; }\n"
    "    .tf-docs-intro p { margin: 0.5rem 0 0; font-size: 0.95rem; }\n"
    "    .tf-docs-intro a { color: var(--accent); }\n"
    "    .tf-docs-intro h2 { margin: 1.5rem 0 0; font-size: 1.1rem; color: var(--text); }\n"
    "    .tf-docs-intro li { margin-top: 0.4rem; font-size: 0.95rem; }\n"
    "    .tf-docs-intro code { overflow-wrap: anywhere; color: var(--text); }\n"
    '    html[data-theme="dark"] .swagger-ui { filter: invert(88%) hue-rotate(180deg); }\n'
    "    </style>"
)

DOCS_CONTACT = (
    "<p>"
    f'Want an API key? Create one in <a href="{chrome.ACCOUNT_PATHS["en"]}">your free account</a>: '
    f"{ACCOUNT_PER_DAY} PDFs a day, website and API together. "
    f'For more: <a href="{CONTACT_MAILTO}">contact@trustyfile.com</a>.<br>'
    f'<span lang="fr">Besoin d\'une clé API ? Créez-la dans <a href="{chrome.ACCOUNT_PATHS["fr"]}">votre compte gratuit</a> : '
    f"{ACCOUNT_PER_DAY} PDF par jour, site et API ensemble. "
    f'Pour plus : <a href="{CONTACT_MAILTO}">contact@trustyfile.com</a>.</span></p>'
)

# The MCP server (mcp_server/). Caddy serves the two files.
_MCP_COMMAND = "<code>claude mcp add trustyfile --scope user -- node /{folder}/trustyfile-mcp.mjs</code>"
_MCP_KEY = "<code>--env TRUSTYFILE_API_KEY=tf_live_...</code>"
DOCS_MCP = (
    "<h2>Use it from Claude, ChatGPT and other assistants (MCP)</h2>"
    "<p>Ask &ldquo;check the last invoice I downloaded&rdquo; and read the report in the conversation. "
    f"The PDF has to be saved on your computer. {FREE_PER_DAY} PDF a day is free, without a key. "
    "With a key, check several at once: &ldquo;check the invoices in my Downloads folder&rdquo;.</p>"
    "<ul>"
    '<li>Claude Desktop: download <a href="/trustyfile.mcpb">trustyfile.mcpb</a> and open it. '
    "The API key is optional.</li>"
    '<li>Claude Code: download <a href="/trustyfile-mcp.mjs">trustyfile-mcp.mjs</a> (needs Node 18 or later), then '
    f"{_MCP_COMMAND.format(folder='path/to')}. With an API key, add {_MCP_KEY} before the <code>--</code>.</li>"
    "<li>ChatGPT on the computer (Settings, MCP servers, STDIO), Codex, Gemini CLI, Mistral Vibe CLI and the other MCP "
    "clients that run a local server: the same file, with the command <code>node /path/to/trustyfile-mcp.mjs</code>.</li>"
    "</ul>"
    '<div lang="fr"><h2>Depuis Claude, ChatGPT ou un autre assistant (MCP)</h2>'
    "<p>Demandez « vérifie la dernière facture que j'ai téléchargée » et lisez le rapport dans la conversation. "
    f"Le PDF doit être enregistré sur votre ordinateur. {FREE_PER_DAY} PDF par jour est gratuit, sans clé. "
    "Avec une clé, vérifiez-en plusieurs à la fois : « vérifie les factures de mon dossier Téléchargements ».</p>"
    "<ul>"
    '<li>Claude Desktop : téléchargez <a href="/trustyfile.mcpb">trustyfile.mcpb</a> et ouvrez-le. '
    "La clé API est facultative.</li>"
    '<li>Claude Code : téléchargez <a href="/trustyfile-mcp.mjs">trustyfile-mcp.mjs</a> (il faut Node 18 ou plus récent), puis '
    f"{_MCP_COMMAND.format(folder='chemin/vers')}. Avec une clé API, ajoutez {_MCP_KEY} avant le <code>--</code>.</li>"
    "<li>ChatGPT sur ordinateur (Settings, MCP servers, STDIO), Codex, Gemini CLI, Mistral Vibe CLI et les autres clients "
    "MCP qui lancent un serveur local : le même fichier, avec la commande <code>node /chemin/vers/trustyfile-mcp.mjs</code>.</li>"
    "</ul></div>"
)


@router.get("/api/docs", include_in_schema=False)
def api_docs() -> HTMLResponse:
    """
    The interactive API reference (Swagger UI), with what search engines ask of
    a page: a language, a meta description and an <h1>.

    FastAPI's stock page has none of the three (Swagger draws its own title
    in JavaScript, as an <h2>), so Bing's site scan reported it. The stock
    HTML is kept and patched; a FastAPI upgrade that changes the markers
    makes the test in tests/test_api.py fail rather than ship a bare page.
    """
    stock = get_swagger_ui_html(openapi_url=OPENAPI_URL, title="trustyfile API - documentation")
    api_ld = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "WebAPI",
            "name": "trustyfile API",
            "description": DOCS_DESCRIPTION,
            "url": f"{SITE}/api/v1/analyze",
            "documentation": f"{SITE}/api/docs",
            "provider": {
                "@type": "Organization",
                "@id": f"{SITE}/#organization",
                "name": "trustyfile",
                "url": SITE,
            },
        },
        ensure_ascii=False,
    )
    docs_head = (
        f'<head>\n{DOCS_THEME}\n'
        f'    <meta name="description" content="{DOCS_DESCRIPTION}">\n'
        f'    <link rel="canonical" href="{SITE}/api/docs">\n'
        '    <meta property="og:type" content="website">\n'
        '    <meta property="og:title" content="trustyfile API - documentation">\n'
        f'    <meta property="og:description" content="{DOCS_DESCRIPTION}">\n'
        f'    <meta property="og:url" content="{SITE}/api/docs">\n'
        f'    <meta property="og:image" content="{SITE}/og-image.png">\n'
        f'    <script type="application/ld+json">{api_ld}</script>'
    )
    page = stock.body.decode()
    page = page.replace("<html>", '<html lang="en" data-theme="dark">', 1)
    page = page.replace("<head>", docs_head, 1)
    page = page.replace(
        '<div id="swagger-ui">',
        # English only, so no FR · EN switch.
        chrome.header_html("en", languages=False, account=sign_in_enabled())
        + '    <div class="tf-docs-intro">\n'
        "    <h1>trustyfile API - documentation</h1>\n"
        f"    {DOCS_CONTACT}\n"
        f"    {DOCS_MCP}\n"
        "    </div>\n"
        '    <div id="swagger-ui">',
        1,
    )
    page = page.replace("</body>", chrome.footer_html("en") + "</body>", 1)
    return HTMLResponse(page)
