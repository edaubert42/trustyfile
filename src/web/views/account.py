"""The account pages: sign in, "look in your mailbox", the link, "My account".

Drawn with the cards and buttons of the pricing page (static/pricing.css) and
static/account.css. Routes: src/web/account.py. Like the pricing page, the copy
lives here as data per language.
"""

from __future__ import annotations

from datetime import timedelta

from src.accounts import ACCOUNT_PER_DAY, LINK_TTL, Account, AccountKey
from src.site.chrome import ACCOUNT_PATHS, LEGAL_PATHS
from src.site.page import format_date
from src.web.views.common import esc
from src.web.views.limit import wait_text

PATHS = {
    "fr": {
        "account": ACCOUNT_PATHS["fr"],
        "link": "/compte/lien",
        "sign_out": "/compte/deconnexion",
        "delete": "/compte/suppression",
        "key": "/compte/cle",
        "revoke_key": "/compte/cle/revocation",
    },
    "en": {
        "account": ACCOUNT_PATHS["en"],
        "link": "/en/account/link",
        "sign_out": "/en/account/sign-out",
        "delete": "/en/account/delete",
        "key": "/en/account/key",
        "revoke_key": "/en/account/key/revoke",
    },
}

_MINUTES = LINK_TTL // timedelta(minutes=1)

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
        "kept": "Nous gardons votre adresse, jamais vos PDF.",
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
        "since": "Compte créé le {date}",
        "sign_out": "Se déconnecter",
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
        "delete_text": "Votre adresse, vos connexions et votre clé API sont effacées tout de suite.",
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
        "kept": "We keep your address, never your PDFs.",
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
        "since": "Account created on {date}",
        "sign_out": "Sign out",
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
        "delete_text": "Your address, your sessions and your API key are erased at once.",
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
                    "Votre adresse, vos connexions et votre clé API sont effacées.", "Créer un autre compte"),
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
                    "Your address, your sessions and your API key are erased.", "Create another account"),
    },
}

_MAILBOX = ('<div class="tf-ac-icon"><svg viewBox="0 0 24 24" width="26" height="26" fill="none" '
            'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" '
            'aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2.5"/>'
            '<path d="M3.5 7l8.5 6 8.5-6"/></svg></div>')


def _page(title: str, *cards: str, lead: str = "", above: str = "") -> str:
    """The narrow column every account page is: a heading, then its cards."""
    lead = f'\n<p class="tf-pr-lead">{lead}</p>' if lead else ""
    return (f'<div class="tf-pricing tf-account">\n<div class="tf-pr-hero">\n{above}<h1>{title}</h1>{lead}\n</div>\n'
            + "\n".join(cards) + "\n</div>")


def _eyebrow(text: str) -> str:
    return f'<p class="tf-pr-eyebrow">{text}</p>\n'


def sign_in_html(lang: str, *, refused: str | None = None) -> str:
    """The form that asks for a link; `refused` is what was typed when it is not an address."""
    copy = COPY[lang]
    error, invalid = "", ""
    if refused is not None:
        error = f'<p class="tf-ac-error" id="tf-email-error" role="alert">{copy["bad_email"]}</p>\n'
        invalid = ' aria-invalid="true" aria-describedby="tf-email-error"'
    return _page(copy["title"], f"""<div class="tf-pr-card tf-ac-card">
<form method="post" action="{PATHS[lang]["account"]}">
<label class="tf-ac-label" for="tf-email">{copy["email"]}</label>
<input class="tf-ac-input" id="tf-email" name="email" type="email" autocomplete="email" required maxlength="254" placeholder="{copy["placeholder"]}" value="{esc(refused)}"{invalid}>
{error}<button class="tf-pr-btn tf-ac-main">{copy["ask"]}</button>
</form>
<p class="tf-ac-help">{copy["kept"]} <a href="{LEGAL_PATHS[lang]["privacy"]}">{copy["privacy"]}</a></p>
</div>""", lead=copy["lead"], above=_eyebrow(copy["eyebrow"]))


def sent_html(lang: str, email: str) -> str:
    """What to do once the link is on its way. Says nothing of whether the account exists."""
    copy = COPY[lang]
    return _page(copy["sent_title"], f"""<div class="tf-pr-card tf-ac-card">
<h2>{copy["sent_once"]}</h2>
<p class="tf-ac-help">{copy["sent_help"].format(url=PATHS[lang]["account"])}</p>
</div>""", lead=copy["sent_lead"].format(email=esc(email)), above=_MAILBOX)


def link_html(lang: str, email: str, token: str) -> str:
    """The page the link opens in a browser that did not ask for it. Only its button
    uses the link up: some mail services open every link by themselves."""
    copy = COPY[lang]
    return _page(copy["link_title"], f"""<div class="tf-pr-card tf-ac-card">
<form method="post" action="{PATHS[lang]["link"]}">
<input type="hidden" name="token" value="{esc(token)}">
<button class="tf-pr-btn tf-ac-main">{copy["sign_in"]}</button>
</form>
<p class="tf-ac-help">{copy["link_help"]}</p>
</div>""", lead=copy["link_lead"].format(email=esc(email)), above=_eyebrow(copy["link_eyebrow"]))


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


def account_html(lang: str, account: Account, key: AccountKey | None, secret: str | None = None) -> str:
    """ "My account": the address, sign out, the API key (`secret`: see `_key_card`), delete."""
    copy, paths = COPY[lang], PATHS[lang]
    since = copy["since"].format(date=format_date(lang, account.created_at.date().isoformat()))
    return _page(copy["account_title"], f"""<div class="tf-pr-card tf-ac-card">
<div class="tf-ac-row">
<div class="tf-ac-who"><p class="tf-ac-email">{esc(account.email)}</p><p class="tf-ac-since">{since}</p></div>
<form method="post" action="{paths["sign_out"]}"><button class="tf-pr-btn2 tf-ac-out">{copy["sign_out"]}</button></form>
</div>
</div>""", _key_card(lang, key, secret), f"""<div class="tf-pr-card tf-ac-card tf-ac-delete">
<h2>{copy["delete_title"]}</h2>
<p class="tf-ac-help">{copy["delete_text"]}</p>
<details><summary>{copy["delete"]}</summary>
<form class="tf-ac-confirm" method="post" action="{paths["delete"]}">
<p class="tf-ac-help">{copy["delete_warning"]}</p>
<button class="tf-ac-danger">{copy["delete_confirm"]}</button>
</form>
</details>
</div>""")


def notice_html(lang: str, notice: str, wait: timedelta = timedelta()) -> str:
    """One of NOTICES: what happened, what to do, a button back to the sign-in form."""
    title, text, button = NOTICES[lang][notice]
    return _page(title, f"""<div class="tf-pr-card tf-ac-card">
<a class="tf-pr-btn tf-ac-main" href="{PATHS[lang]["account"]}">{button}</a>
</div>""", lead=text.format(wait=wait_text(wait)))
