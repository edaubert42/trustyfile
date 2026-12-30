"""The actions of the results page and the feedback lines."""

from __future__ import annotations

from src.i18n import translator

# Stroke icons (24-unit grid), drawn in currentColor.
_ICON = ('<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
         'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{path}</svg>')
ICON_PRINT = _ICON.format(size=18, width=2, path='<path d="M7 9V3h10v6M7 17H5a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-2"/>'
                          '<path d="M7 14h10v7H7z"/>')
ICON_DOWNLOAD = _ICON.format(size=18, width=2, path='<path d="M12 4v11m-5-5 5 5 5-5"/><path d="M5 20h14"/>')
ICON_PLUS = _ICON.format(size=18, width=2, path='<path d="M12 5v14M5 12h14"/>')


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
    return f'<p>{t("feedback_privacy")}</p>'


def actions_html(report_url: str, lang: str) -> str:
    """Print, the JSON report, and under them the link back to the upload page."""
    t = translator(lang)
    return f"""
                <div class="tf-actions">
                    {print_button_html(lang)}
                    <a class="tf-btn2" href="{report_url}" download title="{t("download_report")}">{ICON_DOWNLOAD}{t("report_json")}</a>
                    <a id="tf-new-analysis" class="tf-btn1" href="/?lang={lang}">{ICON_PLUS}{t("new_analysis")}</a>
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
                <button id="tf-print" class="tf-btn2" type="button" title="{t("print_report")}">{ICON_PRINT}{t("print_button")}</button>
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
