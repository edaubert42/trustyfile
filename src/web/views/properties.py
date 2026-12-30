"""The "File" block: dates, software, pages, hash; doubtful rows stand out."""

from __future__ import annotations

from src.i18n import translator
from src.web.viewmodel import DocumentView, doubtful_properties, software_rows
from src.web.views.common import esc, short_software


def _short_hash(file_hash: str) -> str:
    """First and last four characters: "9f3a…c41e" (the full hash is the tooltip)."""
    return f"{file_hash[:4]}…{file_hash[-4:]}" if len(file_hash) > 12 else file_hash


def properties_label_html(view: DocumentView, lang: str) -> str:
    """Section title, with "N to check" on the right when some rows are doubtful."""
    t = translator(lang)
    count = len(doubtful_properties(view))
    to_check = f'<span class="tf-to-check">{t("props_to_check").format(n=count)}</span>' if count else ""
    return f'<div class="tf-sec-head"><h2 class="tf-sec-label">{t("file_properties")}</h2>{to_check}</div>'


def file_properties_html(view: DocumentView, lang: str) -> str:
    """
    The rows of the "File" block. A doubtful one (see viewmodel.doubtful_properties)
    has its value in the alert colour and its reason under the label.

    Args:
        view: The per-document data computed once after the analysis.
        lang: "fr" or "en".

    Returns:
        The rows as an HTML string (no section label).
    """
    t = translator(lang)
    meta = view.metadata
    day_format = "%d/%m/%Y" if lang == "fr" else "%Y-%m-%d"
    date_format = f"{day_format} %H:%M"

    def date(value) -> str:
        return value.strftime(date_format) if value else "—"

    # (label key, value HTML, tooltip). Values from the PDF are attacker
    # controlled: every one goes through esc().
    rows: list[tuple[str, str, str]] = []
    if view.stated_date:
        rows.append(("label_stated_date", view.stated_date.strftime(day_format), ""))
    rows.append(("label_creation_date", date(meta.creation_date), ""))
    rows.append(("label_modification_date", date(meta.mod_date), ""))
    software = software_rows(view) or [("label_producer", "—")]
    rows += [(key, esc(short_software(name)), name) for key, name in software]
    if view.editor_name:
        rows.append(("label_editor", esc(view.editor_name), view.editor_name))
    if view.signature_info:
        rows.append(("label_signed_by", esc(view.signature_info), view.signature_info))
    rows.append(("label_pages", str(view.page_count), ""))
    rows.append(("label_sha256", f'<span class="tf-code">{_short_hash(esc(view.file_hash))}</span>', view.file_hash))
    vt = view.virustotal
    if vt is not None:
        if vt["status"] == "clean":
            vt_text = t("vt_no_threats")
        elif vt["status"] == "malicious":
            vt_text = t("vt_threats").format(malicious=vt["malicious"], total=vt["total"])
        else:  # "unknown": the file is not in VirusTotal's database
            vt_text = t("vt_unknown")
        rows.append(("label_virustotal",
                     f'<a href="{esc(vt["link"])}" target="_blank" rel="noopener noreferrer">{vt_text} ↗</a>', ""))

    doubtful = doubtful_properties(view)
    out = ""
    for key, value, tooltip in rows:
        title = f' title="{esc(tooltip)}"' if tooltip else ""
        if key in doubtful:
            reason_key, args = doubtful[key]
            out += (
                '<div class="tf-row tf-row-doubt">'
                f'<span><span class="tf-row-key">{t(key)}</span>'
                f'<span class="tf-row-why">{esc(t(reason_key).format(**args))}</span></span>'
                f'<span class="tf-row-val"{title}>{value}</span></div>'
            )
        else:
            out += (f'<div class="tf-row"><span class="tf-muted">{t(key)}</span>'
                    f'<span class="tf-row-val"{title}>{value}</span></div>')
    return out
