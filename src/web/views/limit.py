"""The page shown when the free PDFs of the day are used (src/api_keys.py: FreeUse).

Not an error card: the visitor did nothing wrong. It says when they can come
back, what became of their file, and how to go on today. Drawn with the cards
and buttons of the pricing page (static/pricing.css).
"""

from __future__ import annotations

from datetime import timedelta
from urllib.parse import quote

from src.web.views.common import esc
from src.web.views.links import tool_url_for_flag
from src.web.views.pricing import CONTACT

COPY = {
    "fr": {
        "eyebrow": "Gratuit · {limit} sur {limit} aujourd'hui",
        "title": "Vos {limit} PDF gratuits du jour sont utilisés.",
        "back": "Vous pourrez en analyser {limit} autres dans <strong>{wait}</strong>.",
        "one_file": "« {name} » n'a pas été analysé, et nous ne le gardons pas.",
        "files": "Vos {count} fichiers n'ont pas été analysés, et nous ne les gardons pas.",
        "more_title": "Besoin d'en vérifier d'autres aujourd'hui ?",
        "more_text": "Écrivez-nous : on vous crée une clé pour continuer depuis Claude ou par l'API.",
        "more_button": "Demander une clé",
        "subject": "Demande de clé trustyfile",
        "pricing": "Voir les tarifs",
        "home": "Retour à l'accueil",
        "tools": "Sans limite, en attendant : vérifier {links}.",
        "links": (("SIRET", "un SIRET"), ("IBAN", "un IBAN"), ("VAT", "un numéro de TVA")),
        "shared": "La limite est commune à toutes les personnes qui partagent votre connexion internet.",
        "and": " ou ",
    },
    "en": {
        "eyebrow": "Free · {limit} of {limit} today",
        "title": "Your {limit} free PDFs for today are used.",
        "back": "You can analyse {limit} more in <strong>{wait}</strong>.",
        "one_file": "“{name}” was not analysed, and we do not keep it.",
        "files": "Your {count} files were not analysed, and we do not keep them.",
        "more_title": "Need to check more today?",
        "more_text": "Write to us: we will create a key so you can go on from Claude or through the API.",
        "more_button": "Ask for a key",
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


def limit_html(names: list[str], limit: int, wait: timedelta, lang: str) -> str:
    """
    The body of the page.

    Args:
        names: The files that were sent and not analysed.
        limit: Free PDFs a day.
        wait: Time left before the next ones.
        lang: "fr" or "en".

    Returns:
        The page body as an HTML string.
    """
    copy = COPY[lang]
    files = (copy["one_file"].format(name=esc(names[0])) if len(names) == 1
             else copy["files"].format(count=len(names)))
    *first, last = (f'<a href="{tool_url_for_flag(code, lang)}">{text}</a>' for code, text in copy["links"])
    tools = copy["tools"].format(links=", ".join(first) + copy["and"] + last)
    home, pricing = ("/", "/tarifs") if lang == "fr" else ("/en", "/en/pricing")
    mail = f'mailto:{CONTACT}?subject={quote(copy["subject"])}'
    return f"""<div class="tf-pricing tf-pr-limit">
<div class="tf-pr-hero">
<p class="tf-pr-eyebrow">{copy["eyebrow"].format(limit=limit)}</p>
<div class="tf-pr-used" aria-hidden="true">{"<span></span>" * limit}</div>
<h1>{copy["title"].format(limit=limit)}</h1>
<p class="tf-pr-lead">{copy["back"].format(limit=limit, wait=wait_text(wait))}</p>
<p class="tf-pr-file">{files}</p>
</div>
<div class="tf-pr-card tf-pr-more">
<h2>{copy["more_title"]}</h2>
<p>{copy["more_text"]}</p>
<div class="tf-pr-actions">
<a class="tf-pr-btn" href="{mail}">{copy["more_button"]}</a>
<a class="tf-pr-btn2" href="{pricing}">{copy["pricing"]}</a>
</div>
</div>
<p class="tf-pr-note">{tools}</p>
<p class="tf-pr-note">{copy["shared"]}</p>
<p class="tf-pr-note"><a href="{home}">{copy["home"]}</a></p>
</div>"""
