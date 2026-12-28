"""The results an account keeps: the grid of "My account", one result, the note next to the upload form.

The rest of the account pages, the copy and the addresses: views/account.py. Routes: src/web/account.py.
"""

from __future__ import annotations

from base64 import b64encode

from src.evidence import GENUINE_CODES
from src.history import KeptResult
from src.i18n import translator
from src.site.page import format_date, short_date
from src.web.views.account import (
    COPY,
    KEEP_ANCHOR,
    PATHS,
    RESULT_PATHS,
    delay_text,
    eyebrow_html,
    page_html,
    space_html,
)
from src.web.views.common import SEVERITY_COLORS, esc


def result_path(lang: str, name: str, result_id: str) -> str:
    """The address `name` of RESULT_PATHS for one result.

    Example:
        >>> result_path("fr", "result", "x1")
        '/compte/resultats/x1'
    """
    return RESULT_PATHS[lang][name].format(id=result_id)


# The colour of a score, by the band of the report (the classes of the plan cards, and one more).
_SCORE_CLASS = {"SUSPICIOUS": "tf-ac-bad", "REVIEW": "tf-pr-warn", "GENUINE": "tf-pr-ok"}


def _score_html(lang: str, report: dict) -> str:
    """The score of a report as a coloured label. No number when nothing could be verified."""
    score = COPY[lang]["no_score"] if report["trust_score"] is None else f'{report["trust_score"]}&nbsp;/&nbsp;100'
    return f'<span class="tf-pr-pill {_SCORE_CLASS.get(report["band"], "tf-pr-na")}">{score}</span>'


_FILE_ICON = ('<svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" stroke-width="1.5" '
              'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
              '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h4"/></svg>')


def _card(lang: str, result: KeptResult) -> str:
    """One card of the grid: the image, the file name, the day and the score. It opens the result."""
    report, name = result.report, esc(result.report["file"]["name"])
    # In the page itself: an address of its own would be one more to protect.
    image = (f'<img src="data:image/webp;base64,{b64encode(result.thumbnail).decode()}" alt="">'
             if result.thumbnail else _FILE_ICON)
    return f"""<li><a href="{result_path(lang, "result", result.id)}">
<span class="tf-ac-thumb">{image}</span>
<span class="tf-ac-file" title="{name}">{name}</span>
<span class="tf-ac-meta"><span>{short_date(lang, result.created_at.date())}</span>{_score_html(lang, report)}</span></a></li>"""


def results_html(lang: str, days: int, results: list[KeptResult]) -> str:
    """The results of the account, the latest first, then a way to delete them all."""
    copy, paths = COPY[lang], PATHS[lang]
    change = f'<a href="{paths["settings"]}#{KEEP_ANCHOR}">{copy["note_change"]}</a>'
    if not results:
        text = copy["results_none_text"].format(delay=delay_text(lang, days)) if days else copy["results_off"]
        return space_html(lang, "account", f"""<div class="tf-pr-card tf-ac-card tf-ac-empty">
<h2>{copy["results_none"]}</h2>
<p class="tf-ac-help">{text} {change}</p>
<a class="tf-pr-btn tf-ac-main" href="{"/" if lang == "fr" else "/en"}">{copy["analyse"]}</a>
</div>""")
    plural = "s" if len(results) > 1 else ""
    count = f'{len(results)} {"résultat" if lang == "fr" else "result"}{plural}'
    kept = copy["results_kept"].format(count=count, s=plural, delay=delay_text(lang, days))
    cards = "\n".join(_card(lang, result) for result in results)
    return space_html(lang, "account", f"""<p class="tf-ac-count"><span>{kept}</span>{change}</p>
<ul class="tf-ac-grid">
{cards}
</ul>
<details><summary>{copy["clear"]}</summary>
<form class="tf-ac-confirm" method="post" action="{paths["clear"]}">
<p class="tf-ac-help">{copy["clear_warning"]}</p>
<button class="tf-ac-danger">{copy["clear_confirm"]}</button>
</form>
</details>""")


def _findings_html(lang: str, report: dict) -> str:
    """Every sentence of the report, the most severe first, each once. A finding in favour of the document is green."""
    flags = [flag for module in report["modules"] for flag in module["flags"]]
    severities = list(SEVERITY_COLORS)  # critical first
    sentences: dict[str, str] = {}  # sentence -> colour; a dict keeps the order and drops the repeats
    for flag in sorted(flags, key=lambda flag: severities.index(flag["severity"])):
        color = "var(--ok)" if flag["code"] in GENUINE_CODES else SEVERITY_COLORS[flag["severity"]]
        sentences.setdefault(flag["sentence"], color)
    if not sentences:
        return f'<p class="tf-ac-help">{COPY[lang]["findings_none"]}</p>'
    items = "\n".join(f'<li><i style="background:{color}" aria-hidden="true"></i><span>{esc(sentence)}</span></li>'
                      for sentence, color in sentences.items())
    return f'<ul class="tf-ac-findings" lang="{esc(report["language"])}">\n{items}\n</ul>'


def result_html(lang: str, result: KeptResult) -> str:
    """One kept result: the verdict, the score, what was found; download it, delete it.

    The report stays in the language of the analysis: its sentences carry their own `lang`.
    """
    copy, report = COPY[lang], result.report
    date = format_date(lang, result.created_at.date().isoformat())
    kind = report["document_type"]
    # "unknown" is the classifier's word for "not recognised": nothing to show.
    kind = f' · {esc(translator(lang)(f"doctype_{kind}"))}' if kind != "unknown" else ""
    verdict = f'<span lang="{esc(report["language"])}">{esc(report["summary"]["verdict"])}</span>'
    return page_html(verdict, f"""<div class="tf-pr-card tf-ac-card">
<div class="tf-ac-row"><h2>{copy["findings_title"]}</h2>{_score_html(lang, report)}</div>
{_findings_html(lang, report)}
</div>""", f"""<div class="tf-pr-card tf-ac-card">
<a class="tf-pr-btn tf-ac-main" href="{result_path(lang, "report", result.id)}" download>{copy["download"]}</a>
<div class="tf-ac-choices">
<form method="post" action="{result_path(lang, "delete_result", result.id)}"><button class="tf-ac-danger">{copy["delete_result"]}</button></form>
<a class="tf-pr-btn2" href="{PATHS[lang]["account"]}">{copy["back"]}</a>
</div>
</div>""", lead=f'<strong>{esc(report["file"]["name"])}</strong>', above=eyebrow_html(f"{date}{kind}"))


def kept_note_html(lang: str, days: int) -> str:
    """Next to the upload form, for a signed-in person: how long the result will be kept, and where to change it."""
    copy = COPY[lang]
    note = copy["note_kept"].format(delay=delay_text(lang, days)) if days else copy["note_nothing"]
    return (f'<p class="tf-upload-note tf-kept-note">{note} '
            f'<a href="{PATHS[lang]["settings"]}#{KEEP_ANCHOR}">{copy["note_change"]}</a></p>')
