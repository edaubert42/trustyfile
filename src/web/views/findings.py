"""Findings blocks of the results page: the reasons, the clean checks, the history timeline."""

from __future__ import annotations

import re
from datetime import datetime

from src.i18n import translator
from src.models import AnalysisResult
from src.summary import get_flag_sentence
from src.web.viewmodel import DocumentView
from src.web.views.common import esc, tool_label
from src.web.views.history import fill_covered_values, pair_changes


def _more_lines(n: int, t) -> str:
    """'… and 1 more change' / '… and 3 more changes' (FR: '1 autre changement')."""
    return t("and_one_more_line") if n == 1 else t("and_n_more_lines").format(n=n)


# Findings about a scientific paper, a legal notice...: the type itself is
# worth a line, since the checks are tuned for business documents.
_SECONDARY_TYPES = {"scientific", "legal_notice", "technical", "unknown"}

# The spaces where a line must not end: inside « », and inside "2 025,00 €".
_NEVER_CUT = re.compile(r"(?<=«) | (?=»)|(?<=\d) (?=\d{3}\b|€)")

_ICON_CHECK = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" '
               'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>')


def title_and_description(sentence: str, lang: str) -> tuple[str, str]:
    """
    Split a finding's sentence at its first colon: a short title, then the rest.

    Example (fr):
        "Une valeur semble avoir été masquée : « 1 200 » a été cachée."
        -> ("Une valeur semble avoir été masquée", "« 1 200 » a été cachée.")
    """
    title, colon, rest = sentence.partition(" : " if lang == "fr" else ": ")
    if not colon:
        return sentence, ""
    return title, rest[:1].upper() + rest[1:]


def _reason(number: int, title: str, description: str) -> str:
    """One numbered line of the list: a title, then a sentence (may be empty)."""
    title, description = (_NEVER_CUT.sub("\u00a0", text) for text in (title, description))
    text = f'<div class="tf-reason-text">{esc(description)}</div>' if description else ""
    return (f'<li class="tf-reason"><span class="tf-num">{number}</span>'
            f'<div><div class="tf-reason-title">{esc(title)}</div>{text}</div></li>')


def reasons_html(result: AnalysisResult, view: DocumentView, lang: str) -> str:
    """
    "Why": the few most severe findings, numbered like the boxes on the preview.

    Each reason shows its position; a reason with a region on the page has
    the same number on its box (src/preview.py draws it, the located reasons
    come first). Every other finding is in the checks fold at the bottom.

    Args:
        result: The analysis (band, document type).
        view: The per-document data computed once after the analysis.
        lang: "fr" or "en".

    Returns:
        The section as an HTML string, "" when there is nothing to say.
    """
    t = translator(lang)
    reasons = [title_and_description(get_flag_sentence(flag, lang), lang) for flag in view.reasons]
    scan = next((flag for flag in view.all_flags if flag.code == "COVERAGE_NO_TEXT_LAYER"), None)
    if scan and result.band == "UNVERIFIABLE":
        # Last: the numbers before it are drawn on the page.
        details = scan.details or {}
        if not details.get("scan", True):
            reasons.append((t("no_text_reason_title"), t("no_text_reason")))
        else:
            hidden_text = details.get("ocr_layer")
            reasons.append((t("scan_reason_title"), t("scan_reason_hidden_text" if hidden_text else "scan_reason")))
    rows = "".join(_reason(number, *reason) for number, reason in enumerate(reasons, start=1))
    why = f'<h2 class="tf-sec-label">{t("why_label")}</h2><ol class="tf-reasons">{rows}</ol>' if rows else ""
    banner = ""
    # On a scan the type is unknown only because there is no text to read:
    # the headline already says so.
    if result.document_type in _SECONDARY_TYPES and result.band != "UNVERIFIABLE":
        banner = f'<p class="tf-note">{t(f"doctype_banner_{result.document_type}")}</p>'
    return f"<section>{banner}{why}</section>" if banner or why else ""


def clean_checks_html(checks: list[tuple[str, str, int]], lang: str) -> str:
    """
    The checks that found nothing, by name, in two columns.

    Args:
        checks: viewmodel.module_checks() of the result.
        lang: "fr" or "en".
    """
    t = translator(lang)
    names = [name for name, status, _ in checks if status == "ok"]
    if not names:
        return ""
    title = t("clean_checks_one") if len(names) == 1 else t("clean_checks_many").format(n=len(names))
    rows = "".join(f'<li>{_ICON_CHECK}<span>{esc(t(f"check_{name}"))}</span></li>' for name in names)
    return f'<section><h2 class="tf-sec-label">{title}</h2><ul class="tf-clean">{rows}</ul></section>'


def _elapsed(created: datetime, modified: datetime, t) -> str:
    """The last save, counted from the creation: "18 jours après la création", "2 h 5 min après la création"."""
    seconds = int((modified - created).total_seconds())
    if seconds < 0:
        return t("prop_reason_before_creation")
    days = seconds // 86400
    if days == 1:
        return t("prop_reason_one_day_after")
    if days > 1:
        return t("prop_reason_days_after").format(days=days)
    if seconds >= 3600:
        time = f"{seconds // 3600} h {seconds % 3600 // 60} min"
    else:
        time = f"{seconds // 60} min" if seconds >= 60 else f"{seconds} s"
    return f'{time} {t("after_creation")}'


def _history_step(title: str, when: str, body: str, dot: str, is_last: bool) -> str:
    """One step of the timeline: dot and connector on the left, title, date and body."""
    connector = "" if is_last else '<span class="tf-hstep-line"></span>'
    when_html = f'<span class="tf-hstep-date">{when}</span>' if when else ""
    return (
        f'<div class="tf-hstep{" tf-hstep-last" if is_last else ""}">'
        f'<div class="tf-hstep-rail"><span class="tf-hstep-dot" style="background:{dot}"></span>{connector}</div>'
        f'<div class="tf-hstep-body"><div class="tf-hstep-head"><b>{title}</b>{when_html}</div>{body}</div></div>'
    )


def history_html(view: DocumentView, lang: str) -> str:
    """
    The modification history as a vertical timeline, or "" without one.

    One step per version of the file: grey dot for the creation, red for each
    later save, each change written "old new", the old value struck out. A PDF stores two dates only
    (creation, last modification), so only those two steps are dated.

    Args:
        view: The per-document data computed once after the analysis.
        lang: "fr" or "en".

    Returns:
        The steps as an HTML string; "" when the file has a single version.
    """
    history = view.history
    if history["version_count"] <= 1 or not history.get("diffs"):
        return ""
    t = translator(lang)
    # new text -> text it covers, from the cover-and-retype findings: lets an
    # "added" line show the value it replaced.
    covered_by = {
        f.details["replacement"]: f.details["covered"]
        for f in view.all_flags
        if f.details and f.details.get("replacement") and f.details.get("covered")
    }
    max_changes = 3            # changes shown per step; the rest is folded
    max_visible_steps = 3      # later saves are folded
    date_format = "%d/%m/%Y %H:%M" if lang == "fr" else "%Y-%m-%d %H:%M"
    created, modified = view.metadata.creation_date, view.metadata.mod_date

    first_tool = history["diffs"][0].get("from_tool", "")
    steps = [_history_step(
        t("history_step_created"),
        created.strftime(date_format) if created else "",
        f'<div class="tf-hstep-tool">{esc(tool_label(first_tool, t))}</div>' if first_tool else "",
        "var(--muted)", is_last=False,
    )]
    count = len(history["diffs"])
    for position, diff in enumerate(history["diffs"], start=1):
        is_last = position == count
        tool_parts = [tool_label(diff["to_tool"], t)] if diff.get("to_tool") else []
        when = ""
        if is_last and modified:
            when = modified.strftime(date_format)
            if created:
                tool_parts.append(_elapsed(created, modified, t))
        body = f'<div class="tf-hstep-tool">{esc(", ".join(tool_parts))}</div>' if tool_parts else ""

        pairs = []
        for change in diff["changes"] or []:
            pairs += pair_changes(change.get("removed", []), change.get("added", []))
        pairs = fill_covered_values(pairs, covered_by)
        changes = []
        for old, new in pairs:
            old_html = f'<del>{esc(old[:80])}</del>' if old else ""
            new_html = f'<ins>{esc(new[:80])}</ins>' if new else ""
            changes.append(f'<div class="tf-change">{old_html}{new_html}</div>')
        body += "".join(changes[:max_changes])
        if len(changes) > max_changes:
            body += (f'<details><summary class="tf-hstep-more">{_more_lines(len(changes) - max_changes, t)}</summary>'
                     + "".join(changes[max_changes:]) + '</details>')
        if not pairs:
            body += f'<div class="tf-hstep-note">{t("non_text_changes")}</div>'

        title = (t("history_step_modified") if count == 1
                 else t("history_step_modified_n").format(n=position))
        steps.append(_history_step(title, when, body, "var(--red)", is_last))

    # A file saved many times would push everything else down: the first
    # saves stay visible, the rest waits behind "show N more" (opened on print).
    visible, hidden = steps[:1 + max_visible_steps], steps[1 + max_visible_steps:]
    html_out = "".join(visible)
    if hidden:
        html_out += (
            '<details><summary class="tf-hstep-more">'
            f'{t("history_show_more").format(n=len(hidden))}</summary>'
            + "".join(hidden) + '</details>'
        )
    return html_out
