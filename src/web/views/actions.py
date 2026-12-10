"""Top row of the results page (file, actions) and the feedback lines."""

from __future__ import annotations

from datetime import datetime

from src.i18n import translator
from src.web.views.common import esc

# Stroke icons (24-unit grid), drawn in currentColor.
_ICON = ('<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
         'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{path}</svg>')
ICON_FILE = _ICON.format(size=20, width=1.8, path='<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
                         '<path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/>')
ICON_PRINT = _ICON.format(size=17, width=1.8, path='<path d="M7 9V3h10v6M7 17H5a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-2"/>'
                          '<path d="M7 14h10v7H7z"/>')
ICON_DOWNLOAD = _ICON.format(size=17, width=1.8, path='<path d="M12 4v11m-5-5 5 5 5-5"/><path d="M5 20h14"/>')
ICON_PLUS = _ICON.format(size=16, width=2.2, path='<path d="M12 5v14M5 12h14"/>')


def feedback_question_html(lang: str) -> str:
    """"Was this result useful?", next to the thumbs."""
    t = translator(lang)
    return f'<span class="tf-feedback-q">{t("feedback_question")}</span>'


def feedback_thanks_html(lang: str) -> str:
    """Green "thank you" line shown once a vote is recorded."""
    t = translator(lang)
    return f'<p style="color:var(--ok); font-size:13px; margin:0;">{t("feedback_thanks")}</p>'


def feedback_privacy_html(lang: str) -> str:
    """Small grey line: what a vote stores (never the document)."""
    t = translator(lang)
    return f'<p style="color:var(--muted); font-size:12px; margin:0;">{t("feedback_privacy")}</p>'


def _seconds(ms: int, lang: str) -> str:
    """Analysis time in seconds, one decimal: 2140 -> "2,1" (fr) / "2.1" (en)."""
    text = f"{ms / 1000:.1f}"
    return text.replace(".", ",") if lang == "fr" else text


def meta_line(doctype_label: str, page_count: int, analysis_ms: int,
              analysed_at: str, lang: str, demo: bool = False) -> str:
    """
    The line under the file name: what it is, its pages, when it was analysed.

    Example (fr):
        "Facture · 1 page · analysée le 10/12/2026 en 2,1 s"
        demo: "Facture fictive, falsifiée exprès pour la démo · 1 page · analysée en 2,1 s"
    """
    t = translator(lang)
    pages = t("meta_pages_one") if page_count == 1 else t("meta_pages_many").format(n=page_count)
    seconds = _seconds(analysis_ms, lang)
    if demo:
        return " · ".join((t("demo_meta"), pages, t("meta_analysed_in").format(s=seconds)))
    try:
        day = datetime.strptime(analysed_at[:10], "%Y-%m-%d")
        date = day.strftime("%d/%m/%Y") if lang == "fr" else day.strftime("%Y-%m-%d")
    except ValueError:
        date = analysed_at
    return " · ".join((doctype_label, pages, t("meta_analysed_on").format(date=date, s=seconds)))


def top_row_html(file_name: str, meta: str, report_url: str, lang: str,
                 demo: bool = False) -> str:
    """
    First row of the results page: file tile, name, meta line, and actions.

    The actions are an icon-only print button, the JSON report (icon only
    on a phone) and the primary "New analysis" link back to the upload page.
    """
    t = translator(lang)
    pill = f'<span class="tf-pill p-warn">{t("demo_pill")}</span>' if demo else ""
    return f"""
            <div class="tf-top">
                <div class="tf-top-file">
                    <span class="tf-tile">{ICON_FILE}</span>
                    <div style="min-width:0">
                        <div class="tf-file-name"><span>{esc(file_name)}</span>{pill}</div>
                        <div class="tf-file-meta">{esc(meta)}</div>
                    </div>
                </div>
                <div class="tf-actions">
                    {print_button_html(lang)}
                    <a class="tf-btn2" href="{report_url}" download aria-label="{t("download_report")}" title="{t("download_report")}">{ICON_DOWNLOAD}<span class="tf-hidephone">{t("report_json")}</span></a>
                    <a id="tf-new-analysis" class="tf-btn1" href="/?lang={lang}">{ICON_PLUS}{t("new_analysis")}</a>
                </div>
            </div>
            """


def print_button_html(lang: str) -> str:
    """
    "Print" button and its script.

    The script opens every <details> before printing (CSS cannot) and
    restores the reader's state afterwards. It stays in the same HTML block
    as the button: it binds by id when the element mounts.
    """
    t = translator(lang)
    return f"""
                <button id="tf-print" class="tf-btn2 tf-btn-icon" type="button" aria-label="{t("print_report")}" title="{t("print_report")}">{ICON_PRINT}</button>
                <script>
                (function() {{
                    const btn = document.getElementById('tf-print');
                    if (btn && !btn.dataset.bound) {{
                        btn.dataset.bound = '1';
                        btn.addEventListener('click', function() {{ window.print(); }});
                    }}
                    if (!window.__tfPrintHooks) {{
                        window.__tfPrintHooks = true;
                        window.addEventListener('beforeprint', function() {{
                            document.querySelectorAll('details:not([open])').forEach(function(d) {{
                                d.dataset.tfAutoOpen = '1';
                                d.open = true;
                            }});
                        }});
                        window.addEventListener('afterprint', function() {{
                            document.querySelectorAll('details[data-tf-auto-open]').forEach(function(d) {{
                                d.open = false;
                                delete d.dataset.tfAutoOpen;
                            }});
                        }});
                    }}
                }})();
                </script>
                """
