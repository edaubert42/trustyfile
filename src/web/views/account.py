"""The account pages: sign in, "look in your mailbox", the link, the settings; their copy and addresses.

Drawn with the cards and buttons of the pricing page (static/pricing.css) and
static/account.css. The results: views/account_results.py. Routes: src/web/account.py. Like the pricing page, the copy
lives here as data per language.
"""

from __future__ import annotations

from datetime import timedelta

from src.accounts import ACCOUNT_PER_DAY, LINK_TTL, Account, AccountKey
from src.site.chrome import ACCOUNT_PATHS, LEGAL_PATHS
from src.history import DEFAULT_DAYS, DELAYS
from src.site.page import format_date
from src.web.views.common import esc
from src.web.views.limit import wait_text

PATHS = {
    "fr": {
        "account": ACCOUNT_PATHS["fr"],
        "settings": "/compte/reglages",
        "link": "/compte/lien",
        "sign_out": "/compte/deconnexion",
        "delete": "/compte/suppression",
        "key": "/compte/cle",
        "revoke_key": "/compte/cle/revocation",
        "sign_out_all": "/compte/deconnexion/partout",
        "keep_days": "/compte/conservation",
        "clear": "/compte/resultats/suppression",
    },
    "en": {
        "account": ACCOUNT_PATHS["en"],
        "settings": "/en/account/settings",
        "link": "/en/account/link",
        "sign_out": "/en/account/sign-out",
        "delete": "/en/account/delete",
        "key": "/en/account/key",
        "revoke_key": "/en/account/key/revoke",
        "sign_out_all": "/en/account/sign-out/everywhere",
        "keep_days": "/en/account/retention",
        "clear": "/en/account/results/delete",
    },
}
# The addresses of one kept result. The id only says which one: whose it is comes from the session.
RESULT_PATHS = {
    "fr": {
        "result": "/compte/resultats/{id}",
        "report": "/compte/resultats/{id}/rapport.json",
        "delete_result": "/compte/resultats/{id}/suppression",
    },
    "en": {
        "result": "/en/account/results/{id}",
        "report": "/en/account/results/{id}/report.json",
        "delete_result": "/en/account/results/{id}/delete",
    },
}
# Where the delay is in the settings.
KEEP_ANCHOR = "tf-keep"

_MINUTES = LINK_TTL // timedelta(minutes=1)


def delay_text(lang: str, days: int) -> str:
    """A delay in words.

    Example:
        >>> delay_text("fr", 1), delay_text("en", 30)
        ('1 jour', '30 days')
    """
    return f"{days} {'jour' if lang == 'fr' else 'day'}{'s' if days > 1 else ''}"


COPY = {
    "fr": {
        "eyebrow": f"Compte gratuit · {ACCOUNT_PER_DAY} PDF par jour",
        "title": "Votre compte, sans mot de passe.",
        "lead": "Donnez votre e-mail, on vous envoie un lien pour vous connecter. "
                "Pas encore de compte ? Il se crée tout seul.",
        "email": "Adresse e-mail",
        "placeholder": "vous@exemple.fr",
        "ask": "Recevoir mon lien",
        "bad_email": "Cette adresse n'est pas complète. Exemple : vous@exemple.fr",
        "kept": f"Nous gardons votre adresse et, {delay_text('fr', DEFAULT_DAYS)} sauf autre choix, vos résultats, "
                "avec une petite image de la première page. Jamais vos PDF.",
        "privacy": "Confidentialité",
        "sent_title": "Regardez votre boîte mail.",
        "sent_lead": "Nous envoyons un lien à <strong>{email}</strong>. Ouvrez-le pour vous connecter.",
        "sent_once": f"Le lien marche une fois, pendant {_MINUTES} minutes.",
        "sent_help": "Rien reçu ? Regardez dans les indésirables et vérifiez l'adresse, puis "
                     '<a href="{url}">demandez un autre lien</a>.',
        "link_eyebrow": "Dernière étape",
        "link_title": "Un clic et c'est bon.",
        "link_lead": "Vous vous connectez avec <strong>{email}</strong>.",
        "sign_in": "Se connecter",
        "link_help": "Vous n'avez rien demandé ? Fermez cette page, il ne se passera rien.",
        "account_title": "Mon compte",
        "space_title": "Mon espace",
        "tab_results": "Mes résultats",
        "tab_settings": "Réglages",
        "since": "Compte créé le {date}",
        "sign_out": "Se déconnecter",
        "sign_out_all": "Se déconnecter partout",
        "results_kept": "{count}, gardé{s} {delay}",
        "results_none": "Aucun résultat pour l'instant.",
        "results_none_text": "Analysez un PDF en étant connecté : son résultat reste ici {delay}.",
        "results_off": "Vos résultats ne sont pas gardés.",
        "analyse": "Analyser un PDF",
        "keep_title": "Durée de conservation",
        "keep_text": "Le rapport des PDF analysés sur le site quand vous êtes connecté, avec une petite image "
                     "de la première page. Chiffrés. Jamais le PDF.",
        "keep_label": "Garder mes résultats",
        "keep_nothing": "Ne rien garder",
        "keep_save": "Enregistrer",
        "keep_warning": "Un délai plus court efface aussi, tout de suite, les résultats déjà gardés qui le dépassent.",
        "clear": "Tout supprimer…",
        "clear_warning": "Tous les résultats de cette page sont effacés tout de suite. C'est définitif.",
        "clear_confirm": "Oui, supprimer tous les résultats",
        "no_score": "Sans score",
        "findings_title": "Ce qui a été relevé",
        "findings_none": "Aucun point relevé.",
        "download": "Télécharger le rapport (JSON)",
        "delete_result": "Supprimer ce résultat",
        "back": "Retour à mes résultats",
        "note_kept": "Résultat et petite image de la page 1 gardés {delay} dans votre compte.",
        "note_nothing": "Résultat non gardé dans votre compte.",
        "note_change": "Changer",
        "key_title": "Clé API",
        "key_text": f"Pour vérifier vos PDF depuis Claude ou par l'API. Les {ACCOUNT_PER_DAY} PDF par jour sont "
                    'les mêmes que sur le site. <a href="/api/docs">Comment s\'en servir</a>',
        "key_create": "Créer une clé",
        "key_new": "Copiez votre clé maintenant : elle ne sera plus affichée.",
        "key_since": "Créée le {date}",
        "key_manage": "Remplacer ou révoquer…",
        "key_warning": "La clé actuelle cesse de marcher tout de suite.",
        "key_replace": "Remplacer par une nouvelle clé",
        "key_revoke": "Révoquer la clé",
        "delete_title": "Supprimer mon compte",
        "delete_text": "Votre adresse, vos connexions, votre clé API et vos résultats sont effacés tout de suite.",
        "delete": "Supprimer…",
        "delete_warning": "C'est définitif. Vous pourrez recréer un compte avec la même adresse.",
        "delete_confirm": "Oui, supprimer mon compte",
    },
    "en": {
        "eyebrow": f"Free account · {ACCOUNT_PER_DAY} PDFs a day",
        "title": "Your account, without a password.",
        "lead": "Type your e-mail address and we send you a link to sign in. "
                "No account yet? It is created on its own.",
        "email": "E-mail address",
        "placeholder": "you@example.com",
        "ask": "Send me the link",
        "bad_email": "This address is not complete. Example: you@example.com",
        "kept": f"We keep your address and, for {delay_text('en', DEFAULT_DAYS)} unless you choose otherwise, your results, "
                "with a small image of the first page. Never your PDFs.",
        "privacy": "Privacy",
        "sent_title": "Look in your mailbox.",
        "sent_lead": "We are sending a link to <strong>{email}</strong>. Open it to sign in.",
        "sent_once": f"The link works once, for {_MINUTES} minutes.",
        "sent_help": "Nothing there? Look in the spam folder and check the address, then "
                     '<a href="{url}">ask for another link</a>.',
        "link_eyebrow": "Last step",
        "link_title": "One click and you are in.",
        "link_lead": "You are signing in as <strong>{email}</strong>.",
        "sign_in": "Sign in",
        "link_help": "You did not ask for this? Close this page, nothing will happen.",
        "account_title": "My account",
        "space_title": "My account",
        "tab_results": "My results",
        "tab_settings": "Settings",
        "since": "Account created on {date}",
        "sign_out": "Sign out",
        "sign_out_all": "Sign out everywhere",
        "results_kept": "{count}, kept for {delay}",
        "results_none": "No result for now.",
        "results_none_text": "Analyse a PDF while signed in: its result stays here for {delay}.",
        "results_off": "Your results are not kept.",
        "analyse": "Analyse a PDF",
        "keep_title": "How long results are kept",
        "keep_text": "The report of the PDFs analysed on the website while signed in, with a small image "
                     "of the first page. Encrypted. Never the PDF.",
        "keep_label": "Keep my results",
        "keep_nothing": "Keep nothing",
        "keep_save": "Save",
        "keep_warning": "A shorter time also erases, at once, the results already kept for longer than that.",
        "clear": "Delete all…",
        "clear_warning": "All the results of this page are erased at once. This is final.",
        "clear_confirm": "Yes, delete all results",
        "no_score": "No score",
        "findings_title": "What was found",
        "findings_none": "Nothing was found.",
        "download": "Download the report (JSON)",
        "delete_result": "Delete this result",
        "back": "Back to my results",
        "note_kept": "Result and a small image of page 1 kept for {delay} in your account.",
        "note_nothing": "Result not kept in your account.",
        "note_change": "Change",
        "key_title": "API key",
        "key_text": f"To check your PDFs from Claude or through the API. The {ACCOUNT_PER_DAY} PDFs a day are "
                    'the same as on the website. <a href="/api/docs">How to use it</a>',
        "key_create": "Create a key",
        "key_new": "Copy your key now: it will not be shown again.",
        "key_since": "Created on {date}",
        "key_manage": "Replace or revoke…",
        "key_warning": "The current key stops working at once.",
        "key_replace": "Replace with a new key",
        "key_revoke": "Revoke the key",
        "delete_title": "Delete my account",
        "delete_text": "Your address, your sessions, your API key and your results are erased at once.",
        "delete": "Delete…",
        "delete_warning": "This is final. You can create an account again with the same address.",
        "delete_confirm": "Yes, delete my account",
    },
}

# What replaces a page when it cannot be shown, or once the account is gone:
# (title, what to do, button). The button leads back to the sign-in form.
NOTICES = {
    "fr": {
        "bad_link": ("Ce lien ne marche plus.",
                     f"Il a déjà servi, ou il a plus de {_MINUTES} minutes. Demandez-en un autre.",
                     "Recevoir un autre lien"),
        "too_many": ("Trop de liens demandés.",
                     "Ouvrez le dernier e-mail reçu, ou réessayez dans {wait}.", "Retour"),
        "not_sent": ("L'e-mail n'est pas parti.",
                     "Le problème vient de chez nous. Réessayez dans quelques minutes.", "Réessayer"),
        "other_site": ("Demande refusée.",
                       "Elle ne vient pas d'une page de trustyfile. Recommencez depuis cette page.",
                       "Ouvrir mon compte"),
        "unavailable": ("Les comptes ne répondent pas.",
                        "Le problème vient de chez nous. Réessayez dans quelques minutes.", "Réessayer"),
        "deleted": ("Votre compte est supprimé.",
                    "Votre adresse, vos connexions, votre clé API et vos résultats sont effacés.",
                    "Créer un autre compte"),
        # Same words for a result that is gone, that never existed or that is someone else's.
        "no_result": ("Ce résultat n'est pas là.",
                      "Il a été supprimé, son délai est passé, ou vous n'êtes pas connecté au bon compte.",
                      "Ouvrir mon compte"),
    },
    "en": {
        "bad_link": ("This link no longer works.",
                     f"It was already used, or it is more than {_MINUTES} minutes old. Ask for another one.",
                     "Send me another link"),
        "too_many": ("Too many links asked for.",
                     "Open the last e-mail you received, or try again in {wait}.", "Back"),
        "not_sent": ("The e-mail did not leave.",
                     "The problem is on our side. Try again in a few minutes.", "Try again"),
        "other_site": ("Request refused.",
                       "It does not come from a trustyfile page. Start again from this page.",
                       "Open my account"),
        "unavailable": ("The accounts are not answering.",
                        "The problem is on our side. Try again in a few minutes.", "Try again"),
        "deleted": ("Your account is deleted.",
                    "Your address, your sessions, your API key and your results are erased.",
                    "Create another account"),
        "no_result": ("This result is not here.",
                      "It was deleted, its time is over, or you are not signed in to the right account.",
                      "Open my account"),
    },
}

_MAILBOX = ('<div class="tf-ac-icon"><svg viewBox="0 0 24 24" width="26" height="26" fill="none" '
            'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" '
            'aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2.5"/>'
            '<path d="M3.5 7l8.5 6 8.5-6"/></svg></div>')


def page_html(title: str, *cards: str, lead: str = "", above: str = "") -> str:
    """The narrow column every account page is: a heading, then its cards."""
    lead = f'\n<p class="tf-pr-lead">{lead}</p>' if lead else ""
    return (f'<div class="tf-pricing tf-account">\n<div class="tf-pr-hero">\n{above}<h1>{title}</h1>{lead}\n</div>\n'
            + "\n".join(cards) + "\n</div>")


def eyebrow_html(text: str) -> str:
    return f'<p class="tf-pr-eyebrow">{text}</p>\n'


def sign_in_html(lang: str, *, refused: str | None = None) -> str:
    """The form that asks for a link; `refused` is what was typed when it is not an address."""
    copy = COPY[lang]
    error, invalid = "", ""
    if refused is not None:
        error = f'<p class="tf-ac-error" id="tf-email-error" role="alert">{copy["bad_email"]}</p>\n'
        invalid = ' aria-invalid="true" aria-describedby="tf-email-error"'
    return page_html(copy["title"], f"""<div class="tf-pr-card tf-ac-card">
<form method="post" action="{PATHS[lang]["account"]}">
<label class="tf-ac-label" for="tf-email">{copy["email"]}</label>
<input class="tf-ac-input" id="tf-email" name="email" type="email" autocomplete="email" required maxlength="254" placeholder="{copy["placeholder"]}" value="{esc(refused)}"{invalid}>
{error}<button class="tf-pr-btn tf-ac-main">{copy["ask"]}</button>
</form>
<p class="tf-ac-help">{copy["kept"]} <a href="{LEGAL_PATHS[lang]["privacy"]}">{copy["privacy"]}</a></p>
</div>""", lead=copy["lead"], above=eyebrow_html(copy["eyebrow"]))


def sent_html(lang: str, email: str) -> str:
    """What to do once the link is on its way. Says nothing of whether the account exists."""
    copy = COPY[lang]
    return page_html(copy["sent_title"], f"""<div class="tf-pr-card tf-ac-card">
<h2>{copy["sent_once"]}</h2>
<p class="tf-ac-help">{copy["sent_help"].format(url=PATHS[lang]["account"])}</p>
</div>""", lead=copy["sent_lead"].format(email=esc(email)), above=_MAILBOX)


def link_html(lang: str, email: str, token: str) -> str:
    """The page the link opens in a browser that did not ask for it. Only its button
    uses the link up: some mail services open every link by themselves."""
    copy = COPY[lang]
    return page_html(copy["link_title"], f"""<div class="tf-pr-card tf-ac-card">
<form method="post" action="{PATHS[lang]["link"]}">
<input type="hidden" name="token" value="{esc(token)}">
<button class="tf-pr-btn tf-ac-main">{copy["sign_in"]}</button>
</form>
<p class="tf-ac-help">{copy["link_help"]}</p>
</div>""", lead=copy["link_lead"].format(email=esc(email)), above=eyebrow_html(copy["link_eyebrow"]))


def _key_card(lang: str, key: AccountKey | None, secret: str | None) -> str:
    """The API key: a button to create one, or its first characters and what replaces or
    revokes it. `secret` is the whole key, right after its creation only."""
    copy, paths = COPY[lang], PATHS[lang]
    if key is None:
        body = (f'<form method="post" action="{paths["key"]}">'
                f'<button class="tf-pr-btn tf-ac-main">{copy["key_create"]}</button></form>')
    else:
        since = copy["key_since"].format(date=format_date(lang, key.created_at.date().isoformat()))
        shown = (f'<p class="tf-ac-new" role="status">{copy["key_new"]}</p>\n<code class="tf-ac-key">{esc(secret)}</code>'
                 if secret else f'<code class="tf-ac-key">{esc(key.shown)}…</code>')
        body = f"""{shown}
<p class="tf-ac-since">{since}</p>
<details><summary>{copy["key_manage"]}</summary>
<div class="tf-ac-confirm">
<p class="tf-ac-help">{copy["key_warning"]}</p>
<div class="tf-ac-choices">
<form method="post" action="{paths["key"]}"><button class="tf-pr-btn2 tf-ac-out">{copy["key_replace"]}</button></form>
<form method="post" action="{paths["revoke_key"]}"><button class="tf-ac-danger">{copy["key_revoke"]}</button></form>
</div>
</div>
</details>"""
    return f"""<div class="tf-pr-card tf-ac-card">
<h2>{copy["key_title"]}</h2>
<p class="tf-ac-help tf-ac-key-text">{copy["key_text"]}</p>
{body}
</div>"""


def space_html(lang: str, tab: str | None, *blocks: str) -> str:
    """The page of someone signed in: a heading, the two tabs, then what is under the one open.

    `tab`: "account" (the results) or "settings", as in PATHS; None for a page without
    tabs, when the site keeps no result and only has the settings to show.
    """
    copy, paths = COPY[lang], PATHS[lang]
    tabs = "\n".join(
        f'<a href="{paths[name]}" aria-current="{"page" if name == tab else "false"}">{copy[label]}</a>'
        for name, label in (("account", "tab_results"), ("settings", "tab_settings")))
    nav = f'<nav class="tf-ac-tabs" aria-label="{copy["space_title"]}">\n{tabs}\n</nav>\n' if tab else ""
    return (f'<div class="tf-pricing tf-account tf-ac-space">\n<h1>{copy["space_title"]}</h1>\n'
            + nav + "\n".join(blocks) + "\n</div>")


def _keep_card(lang: str, days: int) -> str:
    """How long the results are kept."""
    copy = COPY[lang]
    options = "".join(
        f'<option value="{delay}"{" selected" if delay == days else ""}>'
        f'{delay_text(lang, delay) if delay else copy["keep_nothing"]}</option>' for delay in DELAYS)
    return f"""<div class="tf-pr-card tf-ac-card" id="{KEEP_ANCHOR}">
<h2>{copy["keep_title"]}</h2>
<p class="tf-ac-help">{copy["keep_text"]}</p>
<form class="tf-ac-delay" method="post" action="{PATHS[lang]["keep_days"]}">
<label class="tf-ac-label" for="tf-days">{copy["keep_label"]}</label>
<div class="tf-ac-choices"><div class="tf-select tf-ac-pick"><select id="tf-days" name="days">{options}</select></div>
<button class="tf-pr-btn2 tf-ac-out">{copy["keep_save"]}</button></div>
</form>
<p class="tf-ac-help">{copy["keep_warning"]}</p>
</div>"""


def settings_html(lang: str, account: Account, key: AccountKey | None, secret: str | None = None,
                  days: int | None = None) -> str:
    """The settings: the address, sign out, the delay, the API key (`secret`: see `_key_card`), delete.

    `days`: how long the results are kept; None when the site keeps none (no encryption key).
    """
    copy, paths = COPY[lang], PATHS[lang]
    since = copy["since"].format(date=format_date(lang, account.created_at.date().isoformat()))
    return space_html(lang, None if days is None else "settings", f"""<div class="tf-ac-settings">
<div class="tf-pr-card tf-ac-card">
<div class="tf-ac-row">
<div class="tf-ac-who"><p class="tf-ac-email">{esc(account.email)}</p><p class="tf-ac-since">{since}</p></div>
<form method="post" action="{paths["sign_out"]}"><button class="tf-pr-btn2 tf-ac-out">{copy["sign_out"]}</button></form>
</div>
<form class="tf-ac-everywhere" method="post" action="{paths["sign_out_all"]}"><button class="tf-pr-btn2 tf-ac-out">{copy["sign_out_all"]}</button></form>
</div>""", *([] if days is None else [_keep_card(lang, days)]), _key_card(lang, key, secret), f"""<div class="tf-pr-card tf-ac-card tf-ac-delete">
<h2>{copy["delete_title"]}</h2>
<p class="tf-ac-help">{copy["delete_text"]}</p>
<details><summary>{copy["delete"]}</summary>
<form class="tf-ac-confirm" method="post" action="{paths["delete"]}">
<p class="tf-ac-help">{copy["delete_warning"]}</p>
<button class="tf-ac-danger">{copy["delete_confirm"]}</button>
</form>
</details>
</div>
</div>""")


def notice_html(lang: str, notice: str, wait: timedelta = timedelta()) -> str:
    """One of NOTICES: what happened, what to do, a button back to the sign-in form."""
    title, text, button = NOTICES[lang][notice]
    return page_html(title, f"""<div class="tf-pr-card tf-ac-card">
<a class="tf-pr-btn tf-ac-main" href="{PATHS[lang]["account"]}">{button}</a>
</div>""", lead=text.format(wait=wait_text(wait)))
