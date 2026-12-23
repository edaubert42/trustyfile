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
from src.web.views.common import esc

logger = logging.getLogger(__name__)

BREVO_URL = "https://api.brevo.com/v3/smtp/email"
SENDER = {"name": "trustyfile", "email": "connexion@mail.trustyfile.com"}
REPLY_TO = {"email": "contact@trustyfile.com"}
TIMEOUT_S = 10

COPY = {
    "fr": {
        "subject": "Votre lien de connexion à trustyfile",
        "lead": "Appuyez sur ce lien pour vous connecter à trustyfile :",
        "link": "Se connecter",
        "once": "Il marche une fois, pendant 15 minutes.",
        "ignore": "Vous n'avez rien demandé ? Ignorez cet e-mail, il ne se passera rien.",
    },
    "en": {
        "subject": "Your trustyfile sign-in link",
        "lead": "Use this link to sign in to trustyfile:",
        "link": "Sign in",
        "once": "It works once, for 15 minutes.",
        "ignore": "You did not ask for it? Ignore this e-mail, nothing will happen.",
    },
}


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
    copy = COPY[lang]
    try:
        response = requests.post(
            BREVO_URL,
            headers={"api-key": os.environ[MAIL_KEY_ENV].strip(), "accept": "application/json"},
            json={
                "sender": SENDER,
                "replyTo": REPLY_TO,
                "to": [{"email": email}],
                "subject": copy["subject"],
                "htmlContent": (
                    f'<html lang="{lang}"><body style="font-family:sans-serif;font-size:16px;line-height:1.5">'
                    f'<p>{copy["lead"]}</p>'
                    f'<p><a href="{esc(url)}" style="font-weight:bold">{copy["link"]}</a></p>'
                    f'<p>{copy["once"]}<br>{copy["ignore"]}</p></body></html>'
                ),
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
