"""Small pieces shared by several views: escaping, colours, the name of a tool."""

from __future__ import annotations

import html

# One colour per finding severity (pills and dots).
SEVERITY_COLORS = {
    "critical": "#ef233c",
    "high": "#ff6b35",
    "medium": "#ffb627",
    "low": "#555",
}


def esc(s) -> str:
    """Escape a value for safe interpolation into unsafe_allow_html markdown.

    PDF metadata (Producer, Creator, editor, signer) and the uploaded
    filename are attacker-controlled: a malicious PDF can set these fields
    to arbitrary strings. Because the file-properties block is rendered via
    st.markdown(..., unsafe_allow_html=True), any unescaped value would be
    interpreted as raw HTML, enabling stored XSS (e.g. a Producer of
    "<img src=x onerror=alert(1)>"). Always wrap attacker-controlled values
    with this helper before interpolating them into HTML, in both element
    text and attribute (e.g. title="...") positions.
    """
    return html.escape(str(s if s is not None else ""), quote=True)


# structure/versions/object_diff.py writes a re-saved revision's tool as "Word → modified with
# iLovePDF" (viewmodel._editor_name parses that exact text). Only the page
# translates it, so the French history no longer shows English.
_MODIFIED_WITH = " → modified with "


# The token a browser adds to its "Mozilla/5.0 ..." name, the most specific first:
# Edge and Opera also say "Chrome", and Chrome also says "Safari".
_BROWSERS = (("Edg", "Edge"), ("OPR/", "Opera"), ("Firefox/", "Firefox"), ("FxiOS/", "Firefox"),
             ("Chrome/", "Chrome"), ("CriOS/", "Chrome"), ("Safari/", "Safari"), ("AppleWebKit/", "Safari"))


def short_software(name: str) -> str:
    """
    A software name as shown on the page: a browser is named, not quoted in full.

    Example:
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko)
        Chrome/1.0 Safari/537.36" -> "Chrome"
        "Microsoft Word" -> "Microsoft Word"
    """
    if not name.startswith("Mozilla/"):
        return name
    return next((browser for token, browser in _BROWSERS if token in name), name)


def tool_label(tool: str, t) -> str:
    """A revision's tool, in the page language.

    Example (fr):
        "Word → modified with iLovePDF" -> "Word → enregistré avec iLovePDF"
    """
    return f" → {t('history_saved_with')} ".join(map(short_software, tool.split(_MODIFIED_WITH)))
