""""File properties" block: name, dates, producer, hash, doubtful rows highlighted."""

from __future__ import annotations

from src.i18n import translator
from src.web.viewmodel import DocumentView, doubtful_properties
from src.web.views.common import esc


def _short_hash(file_hash: str) -> str:
    """First and last four characters: "9f3a…c41e" (the full hash is the tooltip)."""
    return f"{file_hash[:4]}…{file_hash[-4:]}" if len(file_hash) > 12 else file_hash


def properties_label_html(view: DocumentView, lang: str) -> str:
    """Section label, with an "N to check" pill when some rows are doubtful."""
    t = translator(lang)
    count = len(doubtful_properties(view))
    pill = f'<span class="tf-check-pill">{t("props_to_check").format(n=count)}</span>' if count else ""
    return f'<p class="tf-sec-label" style="display:flex; align-items:center">{t("file_properties")}{pill}</p>'


def file_properties_html(view: DocumentView, lang: str) -> str:
    """
    The file properties rows. A doubtful one (see viewmodel.doubtful_properties)
    gets a red edge, a tint, and its reason under the label.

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
    rows: list[tuple[str, str, str]] = [("label_name", esc(view.file_name), view.file_name)]
    if view.stated_date:
        rows.append(("label_stated_date", view.stated_date.strftime(day_format), ""))
    rows.append(("label_creation_date", date(meta.creation_date), ""))
    rows.append(("label_modification_date", date(meta.mod_date), ""))
    producer = meta.producer or meta.creator or "—"
    rows.append(("label_producer", esc(producer), producer))
    # Creator when it differs from Producer: it often names the device or app.
    creator = meta.creator or ""
    if creator and creator.lower() != (meta.producer or "").lower():
        rows.append(("label_creator", esc(creator), creator))
    if view.editor_name:
        rows.append(("label_editor", esc(view.editor_name), view.editor_name))
    if view.signature_info:
        rows.append(("label_signed_by", esc(view.signature_info), view.signature_info))
    rows.append(("label_sha256", f'<span class="tf-mono">{_short_hash(esc(view.file_hash))}</span>', view.file_hash))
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
