"""Findings blocks of the results page: the reasons, the history timeline, the bars."""

from __future__ import annotations

import math
from datetime import datetime

from src.evidence import (
    BAND_GENUINE_MIN, BAND_REVIEW_MIN, GENUINE_CODES, PRIOR_LOG_ODDS, module_contributions,
)
from src.i18n import translator
from src.models import AnalysisResult
from src.summary import get_flag_sentence
from src.web.viewmodel import DocumentView
from src.web.views.common import esc, tool_label
from src.web.views.history import fill_covered_values, pair_changes


def _nats_to_reach(score: int) -> float:
    """Tamper evidence (nats) that alone brings a clean document down to `score`.

    score = 100 * (1 - sigmoid(PRIOR_LOG_ODDS + nats)), solved for nats.

    Examples:
        >>> round(_nats_to_reach(50), 2)   # 4.0 with PRIOR_LOG_ODDS = -4.0
        4.0
        >>> round(_nats_to_reach(80), 2)
        2.61
    """
    tamper_share = 1 - score / 100
    return math.log(tamper_share / (1 - tamper_share)) - PRIOR_LOG_ODDS


BAR_FULL_NATS = _nats_to_reach(BAND_REVIEW_MIN)    # full bar: down to 50 alone
BAR_RED_NATS = _nats_to_reach(BAND_GENUINE_MIN)    # red: out of GENUINE alone


def _more_lines(n: int, t) -> str:
    """'… and 1 more change' / '… and 3 more changes' (FR: '1 autre changement')."""
    return t("and_one_more_line") if n == 1 else t("and_n_more_lines").format(n=n)


def evidence_bars_html(result: AnalysisResult, lang: str) -> str:
    """
    Four horizontal bars: how much each family of checks weighed on the score.

    Args:
        result: The analysis (modules and evidence ledger).
        lang: "fr" or "en".

    Returns:
        The bars as an HTML string.
    """
    t = translator(lang)
    # Grouped score bars (4 categories instead of 7 modules)
    # Map module names to their results for easy lookup
    module_map = {m.module: m for m in result.modules}

    # Define the 4 groups: (label, list of module names, tooltip)
    groups = [
        (t("group_modifications"), ["structure", "overlay"], t("tip_modifications")),
        (t("group_consistency"), ["content", "arithmetic", "payslip"], t("tip_consistency")),
        (t("group_tampering"), ["images", "fonts", "visual", "metadata", "forensics"], t("tip_tampering")),
        (t("group_authenticity"), ["external", "identity", "twod_doc"], t("tip_authenticity")),
    ]

    # Evidence-ledger contributions (audit item 23): the bars show the
    # ACTUAL score pressure per group — the same group-capped sums the
    # aggregation used — not the old (deleted) weighted-average formula.
    contrib = module_contributions(result.evidence_ledger)

    def _group_net(names: list[str]) -> float:
        return sum(contrib.get(n, {}).get("tamper", 0.0)
                   - contrib.get(n, {}).get("genuine", 0.0)
                   for n in names)

    # Codes that forced the band, per module (proven modification, virtual
    # printer). Their weight in nats says nothing: the band was imposed.
    forced_band_by_module: dict[str, str] = {}
    for m in result.modules:
        for f in m.flags:
            band = result.forced_codes.get(f.code)
            if band and forced_band_by_module.get(m.module) != "SUSPICIOUS":
                forced_band_by_module[m.module] = band

    bars_html = ""
    for label, member_names, tooltip in groups:
        # Collect modules that actually ran for this group
        members = [module_map[name] for name in member_names if name in module_map]

        if not members:
            # No modules ran for this group (e.g., external disabled)
            # Show a greyed-out bar with N/A
            bars_html += f'''
                    <div style="display:flex; align-items:center; margin-bottom:6px;">
                        <span style="width:100px; flex-shrink:0;">
                            <span class="tf-label" tabindex="0" style="color:var(--muted);">{label}<span class="tf-tip">{tooltip}</span></span>
                        </span>
                        <div style="flex:1; background:#1a1a1a; border-radius:4px;
                            height:10px; overflow:hidden;">
                        </div>
                        <span style="width:35px; text-align:right; font-size:0.8rem;
                            color:#555; margin-left:8px;">N/A</span>
                    </div>'''
            continue

        # Net evidence pressure for this group (positive = pushed the
        # score DOWN; negative = genuine evidence lifted it).
        net = _group_net(member_names)
        hard = any(contrib.get(n, {}).get("hard_tamper") for n in member_names)
        forced = {forced_band_by_module.get(n) for n in member_names}

        # No number next to the bar: the values are log-odds "nats",
        # an internal unit that means nothing to a reader ("+3.7").
        # Bar length and colour carry the comparison on their own.
        #
        # ABSOLUTE scale (2026-11-12): a full bar is the evidence that alone
        # brings the score down to 50 (BAR_FULL_NATS), red from the amount
        # that alone takes a document out of GENUINE. The old bars showed
        # each group's SHARE of the total, so the only weak hint of a
        # GENUINE 92 document filled its bar.
        if hard or "SUSPICIOUS" in forced:
            width, bar_color, value_label = 100, "#ef233c", ""
        elif net > 0 or "REVIEW" in forced:
            width = min(100, round(100 * max(net, 0.0) / BAR_FULL_NATS))
            if "REVIEW" in forced:
                width = max(width, round(100 * BAR_RED_NATS / BAR_FULL_NATS))
            bar_color = "#ef233c" if net >= BAR_RED_NATS else "#ffb627"
            value_label = ""
        elif net < 0:
            width, bar_color, value_label = 25, "#28a745", ""
        else:
            width, bar_color, value_label = 0, "#28a745", ""

        bars_html += f'''
                <div style="display:flex; align-items:center; margin-bottom:6px;">
                    <span style="width:100px; flex-shrink:0;">
                        <span class="tf-label" tabindex="0" style="color:var(--text);">{label}<span class="tf-tip">{tooltip}</span></span>
                    </span>
                    <div style="flex:1; background:var(--line); border-radius:4px;
                        height:10px; overflow:hidden;">
                        <div style="width:{width}%; height:100%;
                            background:{bar_color}; border-radius:4px;
                            transition:width 1s ease;"></div>
                    </div>
                    <span style="width:35px; text-align:right; font-size:0.8rem;
                        color:var(--text); margin-left:8px; font-weight:bold;">{value_label}</span>
                </div>'''
    return bars_html


# Severity -> pill / number-badge class (see .p-* in app.css).
_SEVERITY_CLASS = {"critical": "p-bad", "high": "p-bad", "medium": "p-warn", "low": "p-na"}
# Findings about a scientific paper, a legal notice...: the type itself is
# worth a line, since the checks are tuned for business documents.
_SECONDARY_TYPES = {"scientific", "legal_notice", "technical", "unknown"}


def _title_and_description(sentence: str, lang: str) -> tuple[str, str]:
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


def reasons_html(result: AnalysisResult, view: DocumentView, lang: str) -> str:
    """
    "Why": the few most severe findings, numbered like the boxes on the preview.

    A reason with a region on the page shows the same number as its box
    (src/preview.py draws it); one without shows a dot, since a number with
    no counterpart on the page would confuse. Every other finding is in the
    checks fold at the bottom of the page.

    Args:
        result: The analysis (band, document type).
        view: The per-document data computed once after the analysis.
        lang: "fr" or "en".

    Returns:
        The section as an HTML string.
    """
    t = translator(lang)
    rows = ""
    for flag, number in zip(view.reasons, view.reason_numbers):
        title, description = _title_and_description(get_flag_sentence(flag, lang), lang)
        if flag.code in GENUINE_CODES:
            badge_class, pill = "p-ok", ""
        else:
            badge_class = _SEVERITY_CLASS.get(flag.severity, "p-na")
            pill = (f'<span class="tf-hidephone"><span class="tf-pill {badge_class}">'
                    f'{esc(t(f"severity_{flag.severity}").upper())}</span></span>')
        description_html = f'<div class="tf-reason-text">{esc(description)}</div>' if description else ""
        rows += (
            '<div class="tf-reason">'
            f'<span class="tf-num {badge_class}">{number if number is not None else "&bull;"}</span>'
            '<div style="min-width:0; flex:1">'
            f'<div class="tf-reason-head"><b>{esc(title)}</b>{pill}</div>'
            f'{description_html}</div></div>'
        )
    if not view.all_flags:
        rows = f'<p class="tf-reason" style="color:var(--ok); margin:0">{t("no_issues")}</p>'
    banner = ""
    # On a scan the type is unknown only because there is no text to read:
    # the headline already says so.
    if result.document_type in _SECONDARY_TYPES and result.band != "UNVERIFIABLE":
        banner = f'<p class="tf-note">{t(f"doctype_banner_{result.document_type}")}</p>'
    return f'<section><p class="tf-sec-label">{t("why_label")}</p>{banner}{rows}</section>'


def _elapsed(created: datetime, modified: datetime, lang: str) -> str:
    """Time between creation and the last save: "+18j 12h", "+2h5min", "+3min", "+40s"."""
    seconds = (modified - created).total_seconds()
    hours = seconds / 3600
    if hours >= 24:
        day = "j" if lang == "fr" else "d"  # jours / days
        return f"+{int(hours // 24)}{day} {int(hours % 24)}h"
    if hours >= 1:
        return f"+{int(hours)}h{int((hours % 1) * 60)}min"
    if int(hours * 60) > 0:
        return f"+{int(hours * 60)}min"
    return f"+{int(seconds)}s"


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
    later save, each change written "old -> new". A PDF stores two dates only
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
    max_changes = 3            # changes shown per step; the rest is counted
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
                tool_parts.append(f'{_elapsed(created, modified, lang)} {t("after_creation")}')
        body = f'<div class="tf-hstep-tool">{esc(" · ".join(tool_parts))}</div>' if tool_parts else ""

        pairs = []
        for change in diff["changes"] or []:
            pairs += pair_changes(change.get("removed", []), change.get("added", []))
        pairs = fill_covered_values(pairs, covered_by)
        for old, new in pairs[:max_changes]:
            old_html = f'<span class="tf-old">{esc(old[:80])}</span>' if old else ""
            new_html = f'<b class="tf-new">{esc(new[:80])}</b>' if new else ""
            # The arrow only makes sense between two values.
            arrow = '<span class="tf-arrow">&rarr;</span>' if old and new else ""
            body += f'<div class="tf-change">{old_html}{arrow}{new_html}</div>'
        if len(pairs) > max_changes:
            body += f'<div class="tf-hstep-note">{_more_lines(len(pairs) - max_changes, t)}</div>'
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
