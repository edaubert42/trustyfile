"""The pricing page (/tarifs, /en/pricing): the plans, the paid ones "coming soon".

The grid was decided on 2026-12-09 and revised on 2026-12-10: the pack is
shown with VAT (individuals buy it), the subscriptions without (businesses).
Nothing is sold yet: no billing. The free plan for the launch: FREE_PER_DAY
without an account, counted per internet address (src/api_keys.py), and
ACCOUNT_PER_DAY with one (src/accounts.py). The page shows the prices and sends anyone who needs more
to the contact address. Like the guides (src/site/guides),
the copy lives here as data per language rather than as translation keys.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import FREE_PER_DAY
from src.web.views.common import esc

CONTACT = "contact@trustyfile.com"

_CHECK = ('<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
          'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
          '<path d="M5 12.5l4.5 4.5L19 7.5"/></svg>')


@dataclass(frozen=True)
class Plan:
    """One pricing card. Empty `unit`, `per_pdf` and `tag` are left out."""

    name: str
    price: str
    unit: str
    per_pdf: str
    features: tuple[str, ...]
    available: bool = False
    tag: str = ""


def _plans(lang: str) -> tuple[tuple[Plan, ...], tuple[Plan, ...]]:
    """(one-off plans, subscriptions) in the page language."""
    if lang == "fr":
        pages, api, month = "Jusqu'à 20 pages par PDF", "API incluse", "HT / mois"
        one_off = (
            Plan("Gratuit", "0 €", "", "", (
                f"{FREE_PER_DAY} PDF par jour, {ACCOUNT_PER_DAY} avec un compte gratuit, pendant le lancement",
                "Rapport complet : score, anomalies, zones modifiées",
                "Export PDF et rapport JSON",
            ), available=True),
            Plan("Pack 10 PDF", "2,99 €", "TTC, une fois", "0,30 € par PDF", (
                "10 analyses, sans abonnement",
                "Pour vérifier un dossier de location, quelques factures",
                pages,
            )),
        )
        subscriptions = (
            Plan("Pro", "15 €", month, "0,075 € par PDF", ("200 PDF par mois", api, pages)),
            Plan("Max", "59 €", month, "0,059 € par PDF", ("1 000 PDF par mois", api, pages), tag="5× PRO"),
            Plan("Ultra", "99 €", month, "0,050 € par PDF", ("2 000 PDF par mois", api, pages), tag="10× PRO"),
        )
    else:
        pages, api, month = "Up to 20 pages per PDF", "API included", "excl. VAT / month"
        one_off = (
            Plan("Free", "€0", "", "", (
                f"{FREE_PER_DAY} PDF a day, {ACCOUNT_PER_DAY} with a free account, during the launch",
                "Full report: score, findings, edited areas",
                "PDF export and JSON report",
            ), available=True),
            Plan("10-PDF pack", "€2.99", "incl. VAT, one-off", "€0.30 per PDF", (
                "10 analyses, no subscription",
                "To check a rental application or a few invoices",
                pages,
            )),
        )
        subscriptions = (
            Plan("Pro", "€15", month, "€0.075 per PDF", ("200 PDFs per month", api, pages)),
            Plan("Max", "€59", month, "€0.059 per PDF", ("1,000 PDFs per month", api, pages), tag="5× PRO"),
            Plan("Ultra", "€99", month, "€0.050 per PDF", ("2,000 PDFs per month", api, pages), tag="10× PRO"),
        )
    return one_off, subscriptions


COPY = {
    "fr": {
        "eyebrow": "Tarifs",
        "title": "Un prix simple, par document.",
        "lead": "L'analyse est gratuite sur le site, dans la limite du jour. Les packs et les abonnements avec API arrivent bientôt.",
        "one_off": "Pour vérifier quelques documents",
        "subscriptions": "Abonnements · API incluse",
        "available": "Disponible",
        "soon": "Bientôt",
        "soon_cta": "Bientôt disponible",
        "free_cta": "Analyser un document",
        "contact_title": "Plus de 2 000 PDF par mois, ou envie de tester l'API ?",
        "contact_text": "Écrivez-nous : on vous crée une clé d'essai.",
        "faq_title": "Questions",
        "faq": (
            ("Quand les offres payantes arrivent-elles ?",
             f"Bientôt. En attendant, {FREE_PER_DAY} PDF par jour est gratuit, {ACCOUNT_PER_DAY} avec un compte gratuit, "
             "et une clé API se crée dans votre compte."),
            ("Qu'est-ce qui compte comme une analyse ?",
             "Un PDF analysé, jusqu'à 20 pages, sur le site, par l'API ou depuis Claude. Une analyse qui échoue ne "
             "compte pas."),
            ("Comment se compte la limite gratuite ?",
             f"Sans compte : {FREE_PER_DAY} PDF par jour et par connexion internet, site, API et Claude ensemble. Avec un "
             f"compte : {ACCOUNT_PER_DAY} PDF par jour pour vous seul, sur le site et avec la clé API du compte ensemble. "
             "Le compte est gratuit et sans mot de passe."),
            ("Mes documents sont-ils conservés ?",
             "Non. Le document est analysé puis effacé ; seul le résultat reste affiché 15 minutes. Avec un compte, "
             "le rapport et une petite image floue de la première page sont aussi gardés, "
             "chiffrés, 1 jour ou le temps que vous choisissez : rien, 7 ou 30 jours."),
        ),
    },
    "en": {
        "eyebrow": "Pricing",
        "title": "Simple pricing, per document.",
        "lead": "Analysis is free on the website, up to the daily limit. Packs and subscriptions with API access are coming soon.",
        "one_off": "To check a few documents",
        "subscriptions": "Subscriptions · API included",
        "available": "Available",
        "soon": "Soon",
        "soon_cta": "Coming soon",
        "free_cta": "Analyse a document",
        "contact_title": "More than 2,000 PDFs a month, or want to try the API?",
        "contact_text": "Write to us and we will set up a trial key.",
        "faq_title": "Questions",
        "faq": (
            ("When do the paid plans arrive?",
             f"Soon. Until then, {FREE_PER_DAY} PDF a day is free, {ACCOUNT_PER_DAY} with a free account, "
             "and you create an API key in your account."),
            ("What counts as one analysis?",
             "One analysed PDF, up to 20 pages, on the website, through the API or from Claude. A failed analysis "
             "does not count."),
            ("How is the free limit counted?",
             f"Without an account: {FREE_PER_DAY} PDF a day per internet connection, website, API and Claude together. With "
             f"an account: {ACCOUNT_PER_DAY} PDFs a day for you alone, on the website and with the account's API key together. "
             "The account is free and has no password."),
            ("Are my documents kept?",
             "No. The document is analysed then deleted; only the result stays on screen for 15 minutes. With an "
             "account, the report and a small blurred image of the first page are also kept, "
             "encrypted, for 1 day or the time you choose: nothing, 7 or 30 days."),
        ),
    },
}

# What search engines and link previews show for the page.
HEAD = {
    "fr": ("Tarifs trustyfile : analyse de PDF gratuite, packs et API",
           f"Tarifs de trustyfile : {FREE_PER_DAY} PDF gratuit par jour, {ACCOUNT_PER_DAY} avec un compte, pack de 10 PDF à 2,99 €, "
           "abonnements avec API de 15 à 99 € HT par mois (bientôt)."),
    "en": ("trustyfile pricing: free PDF analysis, packs and API",
           f"trustyfile pricing: {FREE_PER_DAY} free PDF a day, {ACCOUNT_PER_DAY} with an account, a 10-PDF pack for €2.99, "
           "subscriptions with API access from €15 to €99 a month excl. VAT (coming soon)."),
}


def _card(plan: Plan, copy: dict, home: str) -> str:
    """One plan card: name and status, price, per-PDF cost, features, button."""
    status = (f'<span class="tf-pr-pill tf-pr-ok">{copy["available"]}</span>' if plan.available
              else f'<span class="tf-pr-pill tf-pr-warn">{copy["soon"]}</span>')
    tag = f' <span class="tf-pr-pill tf-pr-na">{esc(plan.tag)}</span>' if plan.tag else ""
    unit = f'<span class="tf-pr-unit">{esc(plan.unit)}</span>' if plan.unit else ""
    # An empty line keeps every card's divider at the same height.
    per_pdf = esc(plan.per_pdf) if plan.per_pdf else "&nbsp;"
    features = "".join(f"<li>{_CHECK}<span>{esc(f)}</span></li>" for f in plan.features)
    cta = (f'<a class="tf-pr-btn" href="{home}">{copy["free_cta"]}</a>' if plan.available
           else f'<span class="tf-pr-soon">{copy["soon_cta"]}</span>')
    return (
        '<div class="tf-pr-card tf-pr-plan">'
        f'<div class="tf-pr-plan-head"><h3>{esc(plan.name)}{tag}</h3>{status}</div>'
        f'<p class="tf-pr-price"><span class="tf-pr-amount">{esc(plan.price)}</span>{unit}</p>'
        f'<p class="tf-pr-per">{per_pdf}</p>'
        f'<ul class="tf-pr-features">{features}</ul>'
        f"{cta}"
        "</div>"
    )


def pricing_html(lang: str) -> str:
    """The whole pricing page body, between the header and the footer.

    Example:
        >>> "2,99 €" in pricing_html("fr") and "€2.99" in pricing_html("en")
        True
    """
    copy = COPY[lang]
    home = "/" if lang == "fr" else "/en"
    one_off, subscriptions = _plans(lang)
    faq = "".join(f'<div class="tf-pr-faq-item"><h3>{q}</h3><p>{a}</p></div>' for q, a in copy["faq"])
    mail = f"mailto:{CONTACT}?subject=trustyfile%20API"
    return f"""<div class="tf-pricing">
<div class="tf-pr-hero">
<p class="tf-pr-eyebrow">{copy["eyebrow"]}</p>
<h1>{copy["title"]}</h1>
<p class="tf-pr-lead">{copy["lead"]}</p>
</div>
<h2 class="tf-pr-eyebrow tf-pr-group">{copy["one_off"]}</h2>
<div class="tf-pr-plans tf-pr-plans-2">{"".join(_card(p, copy, home) for p in one_off)}</div>
<h2 class="tf-pr-eyebrow tf-pr-group">{copy["subscriptions"]}</h2>
<div class="tf-pr-plans tf-pr-plans-3">{"".join(_card(p, copy, home) for p in subscriptions)}</div>
<div class="tf-pr-card tf-pr-contact">
<div><p class="tf-pr-contact-title">{copy["contact_title"]}</p><p>{copy["contact_text"]}</p></div>
<a class="tf-pr-btn2" href="{mail}">{CONTACT}</a>
</div>
<h2>{copy["faq_title"]}</h2>
<div class="tf-pr-faq">{faq}</div>
</div>"""
