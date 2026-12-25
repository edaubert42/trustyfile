"""The page shown when the free PDFs of the day are used: FREE_PER_DAY without
an account (src/api_keys.py), ACCOUNT_PER_DAY with one (src/accounts.py).

Not an error card: the visitor did nothing wrong. It says when they can come
back, what became of their file, and how to go on today: a free account, or a
key made by hand, with its own quota, for someone who has one already. Drawn with the cards and buttons of the
pricing page (static/pricing.css).
"""

from __future__ import annotations

from datetime import timedelta
from urllib.parse import quote

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.site.chrome import ACCOUNT_PATHS
from src.web.views.common import esc
from src.web.views.links import tool_url_for_flag
from src.web.views.pricing import CONTACT

COPY = {
    "fr": {
        "visitor": {
            "eyebrow": f"Gratuit · {FREE_PER_DAY} sur {FREE_PER_DAY} aujourd'hui",
            "title": "Votre PDF gratuit du jour est utilisé.",
            "back": "Vous pourrez en analyser un autre dans <strong>{wait}</strong>.",
        },
        "account": {
            "eyebrow": f"Compte gratuit · {ACCOUNT_PER_DAY} sur {ACCOUNT_PER_DAY} aujourd'hui",
            "title": f"Vos {ACCOUNT_PER_DAY} PDF gratuits du jour sont utilisés.",
            "back": f"Vous pourrez en analyser {ACCOUNT_PER_DAY} autres dans <strong>{{wait}}</strong>.",
        },
        "one_file": "« {name} » n'a pas été analysé, et nous ne le gardons pas.",
        "files": "Vos {count} fichiers n'ont pas été analysés, et nous ne les gardons pas.",
        "offer_account": {
            "title": f"Continuez avec un compte gratuit : {ACCOUNT_PER_DAY}&nbsp;PDF par jour.",
            "text": "Donnez votre e-mail, on vous envoie un lien pour vous connecter. Pas de mot de passe. "
                    "Déjà un compte ? C'est la même page.",
            "button": "Créer un compte gratuit",
        },
        "offer_key": {
            "title": "Besoin d'en vérifier d'autres aujourd'hui ?",
            "text": "Écrivez-nous : on vous crée une clé avec plus d'analyses, pour continuer depuis Claude ou par l'API.",
            "button": "Demander une clé",
        },
        "subject": "Demande de clé trustyfile",
        "pricing": "Voir les tarifs",
        "home": "Retour à l'accueil",
        "tools": "Sans limite, en attendant : vérifier {links}.",
        "links": (("SIRET", "un SIRET"), ("IBAN", "un IBAN"), ("VAT", "un numéro de TVA")),
        "shared": "La limite est commune à toutes les personnes qui partagent votre connexion internet.",
        "and": " ou ",
    },
    "en": {
        "visitor": {
            "eyebrow": f"Free · {FREE_PER_DAY} of {FREE_PER_DAY} today",
            "title": "Your free PDF for today is used.",
            "back": "You can analyse another one in <strong>{wait}</strong>.",
        },
        "account": {
            "eyebrow": f"Free account · {ACCOUNT_PER_DAY} of {ACCOUNT_PER_DAY} today",
            "title": f"Your {ACCOUNT_PER_DAY} free PDFs for today are used.",
            "back": f"You can analyse {ACCOUNT_PER_DAY} more in <strong>{{wait}}</strong>.",
        },
        "one_file": "“{name}” was not analysed, and we do not keep it.",
        "files": "Your {count} files were not analysed, and we do not keep them.",
        "offer_account": {
            "title": f"Go on with a free account: {ACCOUNT_PER_DAY}&nbsp;PDFs a day.",
            "text": "Type your e-mail address and we send you a link to sign in. No password. "
                    "Already have an account? It is the same page.",
            "button": "Create a free account",
        },
        "offer_key": {
            "title": "Need to check more today?",
            "text": "Write to us: we will create a key with more analyses, so you can go on from Claude or through the API.",
            "button": "Ask for a key",
        },
        "subject": "trustyfile key request",
        "pricing": "See the pricing",
        "home": "Back to the home page",
        "tools": "No limit in the meantime: check {links}.",
        "links": (("SIRET", "a SIRET"), ("IBAN", "an IBAN"), ("VAT", "a VAT number")),
        "shared": "The limit is common to everyone who shares your internet connection.",
        "and": " or ",
    },
}


def wait_text(wait: timedelta) -> str:
    """The time left, rounded up to the minute; the same words in both languages.

    Example:
        >>> wait_text(timedelta(hours=8, minutes=31, seconds=5)), wait_text(timedelta(seconds=20))
        ('8 h 32 min', '1 min')
    """
    hours, minutes = divmod(-(-wait // timedelta(minutes=1)), 60)
    return " ".join(part for part in (f"{hours} h" if hours else "", f"{minutes} min" if minutes else "") if part)


def limit_html(names: list[str], wait: timedelta, lang: str, *, signed_in: bool, offer_account: bool) -> str:
    """
    The body of the page.

    Args:
        names: The files that were sent and not analysed.
        wait: Time left before the next ones.
        lang: "fr" or "en".
        signed_in: The limit reached is the account's, not the visitor's.
        offer_account: Accounts can be created (src/accounts.py: sign_in_enabled).

    Returns:
        The page body as an HTML string.
    """
    copy = COPY[lang]
    used, limit = (copy["account"], ACCOUNT_PER_DAY) if signed_in else (copy["visitor"], FREE_PER_DAY)
    if offer_account and not signed_in:
        more, more_url = copy["offer_account"], ACCOUNT_PATHS[lang]
    else:
        more, more_url = copy["offer_key"], f'mailto:{CONTACT}?subject={quote(copy["subject"])}'
    files = (copy["one_file"].format(name=esc(names[0])) if len(names) == 1
             else copy["files"].format(count=len(names)))
    *first, last = (f'<a href="{tool_url_for_flag(code, lang)}">{text}</a>' for code, text in copy["links"])
    tools = copy["tools"].format(links=", ".join(first) + copy["and"] + last)
    home, pricing = ("/", "/tarifs") if lang == "fr" else ("/en", "/en/pricing")
    shared = "" if signed_in else f'<p class="tf-pr-note">{copy["shared"]}</p>\n'
    return f"""<div class="tf-pricing tf-pr-limit">
<div class="tf-pr-hero">
<p class="tf-pr-eyebrow">{used["eyebrow"]}</p>
<div class="tf-pr-used" aria-hidden="true">{"<span></span>" * limit}</div>
<h1>{used["title"]}</h1>
<p class="tf-pr-lead">{used["back"].format(wait=wait_text(wait))}</p>
<p class="tf-pr-file">{files}</p>
</div>
<div class="tf-pr-card tf-pr-more">
<h2>{more["title"]}</h2>
<p>{more["text"]}</p>
<div class="tf-pr-actions">
<a class="tf-pr-btn" href="{more_url}">{more["button"]}</a>
<a class="tf-pr-btn2" href="{pricing}">{copy["pricing"]}</a>
</div>
</div>
<p class="tf-pr-note">{tools}</p>
{shared}<p class="tf-pr-note"><a href="{home}">{copy["home"]}</a></p>
</div>"""
