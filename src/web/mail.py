"""
The sign-in e-mail, sent by Brevo (HTTPS: the hosting plan blocks SMTP).

One call, no SDK: https://developers.brevo.com/reference/send-transac-email.
It leaves from a subdomain of its own, the one Brevo signs for: mailboxes
reject an unsigned e-mail of trustyfile.com (DMARC), and the main domain stays
with the ordinary mailbox. Nobody reads the subdomain, hence the reply address.
"""

from __future__ import annotations

import logging
import os
import re

import requests

from src.accounts import MAIL_KEY_ENV
from src.site.content import SITE
from src.web.views.common import esc

logger = logging.getLogger(__name__)

BREVO_URL = "https://api.brevo.com/v3/smtp/email"
SENDER = {"name": "trustyfile", "email": "connexion@mail.trustyfile.com"}
REPLY_TO = {"email": "contact@trustyfile.com"}
TIMEOUT_S = 10

COPY = {
    "fr": {
        "subject": "Votre lien de connexion à trustyfile",
        "title": "Votre lien de connexion",
        "lead": "Appuyez sur ce lien pour vous connecter à trustyfile :",
        "link": "Se connecter",
        "once": "Il marche une fois, pendant 15 minutes.",
        "address": "Le bouton ne marche pas ? Copiez cette adresse dans votre navigateur :",
        "ignore": "Vous n'avez rien demandé ? Ignorez cet e-mail, il ne se passera rien.",
    },
    "en": {
        "subject": "Your trustyfile sign-in link",
        "title": "Your sign-in link",
        "lead": "Use this link to sign in to trustyfile:",
        "link": "Sign in",
        "once": "It works once, for 15 minutes.",
        "address": "The button does not work? Copy this address into your browser:",
        "ignore": "You did not ask for it? Ignore this e-mail, nothing will happen.",
    },
}

# Geist is missing on purpose: most mailboxes load no font.
FONT = "font-family:'Segoe UI',system-ui,-apple-system,Roboto,Helvetica,Arial,sans-serif"

# The light theme of static/chrome.css is written inline, for the mailboxes
# that drop this block; the ones that keep it get the dark theme and the
# full-width button of a phone.
STYLE = """
@media (max-width: 480px) {
  .tf-card { padding: 26px 22px !important; }
  .tf-button { width: 100% !important; }
}
@media (prefers-color-scheme: dark) {
  .tf-page { background: #07090d !important; }
  .tf-card { background: #0b0f16 !important; border-color: #1c2431 !important; }
  .tf-text { color: #e6edf7 !important; }
  .tf-muted { color: #8794a8 !important; }
  .tf-accent { color: #4ea8ff !important; }
  .tf-line { border-color: #1c2431 !important; }
  .tf-sunk { background: #0f141d !important; }
  .tf-button td { background: #4ea8ff !important; }
  .tf-button a { color: #04101f !important; }
}
"""


def _html(url: str, lang: str) -> str:
    """
    The e-mail as a page: logo and name, then a card with the button, all centred.

    Tables and inline styles, because the old Outlook for Windows ignores most
    of the rest: it takes the width of the card from `width` and the size of
    the button from `mso-padding-alt`, which it alone reads.

    The address under the button is text, not a second link: with click
    tracking, Brevo would make it lead elsewhere than it says.
    """
    copy = COPY[lang]
    link = esc(url)
    table = '<table role="presentation" cellpadding="0" cellspacing="0" border="0"'
    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<meta name="color-scheme" content="light dark">
<title>{copy["subject"]}</title>
<style>{STYLE}</style>
</head>
<body class="tf-page" style="margin:0;padding:0;background:#f6f8fb">
{table} width="100%" class="tf-page" bgcolor="#f6f8fb" style="background:#f6f8fb"><tr><td align="center" style="padding:32px 16px 40px;{FONT}">
{table} width="520" style="width:100%;max-width:520px">
<tr><td align="center" style="padding:0 4px 18px">
{table}><tr>
<td style="padding-right:10px"><img src="{SITE}/favicon-192x192.png" width="36" height="36" alt="" style="display:block;border:0"></td>
<td class="tf-text" style="{FONT};font-size:19px;font-weight:700;letter-spacing:-0.02em;color:#0b1526">trusty<span class="tf-accent" style="color:#0068dc">file</span></td>
</tr></table>
</td></tr>
<tr><td align="center" class="tf-card" bgcolor="#ffffff" style="padding:36px;background:#ffffff;border:1px solid #e3e8ef;border-radius:18px;{FONT}">
<h1 class="tf-text" style="margin:0 0 10px;font-size:26px;line-height:1.2;letter-spacing:-0.02em;font-weight:700;color:#0b1526">{copy["title"]}</h1>
<p class="tf-text" style="margin:0 0 22px;font-size:16px;line-height:1.55;color:#0b1526">{copy["lead"]}</p>
{table} class="tf-button"><tr><td align="center" bgcolor="#0068dc" style="background:#0068dc;border-radius:10px;mso-padding-alt:13px 26px">
<a href="{link}" style="display:block;padding:13px 26px;{FONT};font-size:16px;line-height:20px;font-weight:600;color:#ffffff;text-decoration:none">{copy["link"]}</a>
</td></tr></table>
<p class="tf-muted" style="margin:14px 0 26px;font-size:14px;line-height:1.55;color:#5b6778">{copy["once"]}</p>
{table} width="100%">
<tr><td align="center" class="tf-line tf-muted" style="padding:20px 0 8px;border-top:1px solid #e3e8ef;{FONT};font-size:14px;line-height:1.55;color:#5b6778">{copy["address"]}</td></tr>
<tr><td align="center" class="tf-sunk tf-accent" bgcolor="#eef2f7" style="padding:12px 14px;background:#eef2f7;border-radius:10px;font-family:Consolas,Menlo,'Courier New',monospace;font-size:13px;line-height:1.55;word-break:break-all;color:#0068dc">{link}</td></tr>
</table>
</td></tr>
<tr><td align="center" class="tf-muted" style="padding:18px 4px 0;{FONT};font-size:14px;line-height:1.55;color:#5b6778">{copy["ignore"]}</td></tr>
</table>
</td></tr></table>
</body>
</html>"""


def _text(url: str, lang: str) -> str:
    """The same e-mail in plain text, for the mailboxes and the people who read it that way."""
    copy = COPY[lang]
    return f"{copy['lead']}\n{url}\n\n{copy['once']}\n{copy['ignore']}\n"


def send_sign_in_link(email: str, url: str, lang: str) -> bool:
    """
    Send the link to one address.

    Args:
        email: The address, already checked (src/accounts.py: clean_email).
        url: The full address of the sign-in page, token included.
        lang: "fr" or "en".

    Returns:
        True when Brevo took the e-mail. On a refusal the log says why, with
        Brevo's error code and never the address nor the link.
    """
    try:
        response = requests.post(
            BREVO_URL,
            headers={"api-key": os.environ[MAIL_KEY_ENV].strip(), "accept": "application/json"},
            json={
                "sender": SENDER,
                "replyTo": REPLY_TO,
                "to": [{"email": email}],
                "subject": COPY[lang]["subject"],
                "htmlContent": _html(url, lang),
                "textContent": _text(url, lang),
            },
            timeout=TIMEOUT_S,
        )
    except requests.RequestException as exc:
        # The class only: the text of an exception may quote the request.
        logger.error("Sign-in e-mail not sent: Brevo unreachable (%s)", type(exc).__name__)
        return False
    if response.ok:
        return True
    logger.error("Sign-in e-mail refused by Brevo: HTTP %d, code %s", response.status_code, _error_code(response))
    return False


def _error_code(response: requests.Response) -> str:
    """Brevo's error code ("unauthorized", "account_under_validation"...), "?" for anything else.

    Its `message` is left out, and so is a code that is not plain words: they could quote the address.
    """
    try:
        code = response.json()["code"]
    except (ValueError, KeyError, TypeError):
        return "?"
    return code if isinstance(code, str) and re.fullmatch(r"[\w -]{1,60}", code) else "?"
