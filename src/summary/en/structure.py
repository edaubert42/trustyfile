"""
English sentences: what the PDF file holds: versions, forms, attachments, signatures.
"""

from src.summary.wording import _count, _first, _named, _revisions_sentence

# What is younger than the last save (STRUCT_DATE_AFTER_LAST_SAVE), when it is not a date written in the file
_LATER_EN = {
    "font": "a font it contains{name} was built later",
    "colour profile": "the colour profile it contains was made later",
    "toolkit": "the tool that wrote its properties{name} was built later",
    "software": "the software it names{name} came out later",
}
# Where a kept text was found (src/modules/structure/kept_text.py).
_KEPT_TEXT_EN = {
    "drawing": "a line of text switched off in its drawing instructions",
    "screen reader text": "a text meant for screen readers",
    "form data": "a total in the data of its form",
    "property": "a total in its properties",
    "earlier title": "an earlier title",
}

SENTENCES: dict[str, callable] = {
    "STRUCT_ACROFORM_DETECTED": lambda f: (
        f"The PDF contains {_count((f.details or {}).get('total_count', '?'), 'fillable form field')}: "
        "anyone who opens it can change their values."
    ),
    "STRUCT_SIGNATURE_ISSUER_VERIFIED": lambda f: (
        "The document is signed by the company it names, with an EU-trusted "
        f"certificate ({(f.details or {}).get('signer', 'unknown signer')}), "
        "and nothing changed since it was signed."
    ),
    "STRUCT_SIGNATURE_TRUSTED": lambda f: (
        "The document carries a valid EU-trusted digital signature "
        f"({(f.details or {}).get('signer', 'unknown signer')})."
    ),
    "STRUCT_SIGNATURE_TRUSTED_EXPIRED": lambda f: (
        "The document carries an EU-trusted digital signature "
        f"({(f.details or {}).get('signer', 'unknown signer')}); its certificate "
        "may have expired since."
    ),
    "STRUCT_SIGNATURE_UNVERIFIED": lambda f: (
        "The document carries a digital signature, but it could not be checked here."
    ),
    "STRUCT_MARKUP_ANNOTATIONS": lambda f: (
        "Someone drew, highlighted or wrote on the document after it was issued."
    ),
    "STRUCT_ACROBAT_TEXT_EDIT": lambda f: (
        "Text in this document was changed with Adobe Acrobat's text editing tool."
    ),
    "STRUCT_EDITOR_MARKER": lambda f: (
        f"Content was added or changed on this document with "
        f"{', '.join(sorted((f.details or {}).get('editors') or [])) or 'a PDF editor'}, "
        f"which left its mark in the page."
    ),
    "STRUCT_EMPTY_TEXT_OPERATOR": lambda f: (
        "Text was deleted from this document with a PDF editor: the instruction "
        "that drew it is still in the page, emptied."
    ),
    "STRUCT_OTHER_PAGE_VERSION": lambda f: (
        f"The file still holds another version of the page, which no reader shows: it says "
        f"\"{_first(f)['old']}\" where the page says \"{_first(f)['new']}\"."
    ),
    "STRUCT_HIDDEN_PAGE": lambda f: (
        f"The file holds a page that no reader shows any more. It starts with: "
        f"\"{f.details['text']}\"."
    ),
    "STRUCT_ATTACHED_OTHER_VERSION": lambda f: (
        f"A PDF attached to this file is the same document with other values: it says "
        f"\"{_first(f)['old']}\" where the page says \"{_first(f)['new']}\"."
    ),
    "STRUCT_FORM_VALUE_MISMATCH": lambda f: (
        f"The form field \"{_first(f)['name']}\" shows \"{_first(f)['shown']}\" on the page, "
        f"but the file stores \"{_first(f)['stored']}\"."
    ),
    "STRUCT_FORM_BOX_MISMATCH": lambda f: (
        f"The box \"{_first(f)['name']}\" is ticked on the page, but the file stores it "
        f"as not ticked."
    ),
    "STRUCT_FORM_TOTAL_MISMATCH": lambda f: (
        f"The form computes the field \"{_first(f)['name']}\" itself: its fields add up to "
        f"{_first(f)['stored']}, but it holds {_first(f)['shown']}."
    ),
    "STRUCT_FORM_VALUE_TOO_LONG": lambda f: (
        f"The form field \"{_first(f)['name']}\" holds \"{_first(f)['shown']}\", longer than "
        f"the {_first(f)['stored']} characters it accepts: it was not typed in the form."
    ),
    "STRUCT_INCREMENTAL_UPDATES": lambda f: (
        "The PDF was saved again after its creation, but its pages look exactly "
        "like the original: only metadata or attachments changed."
        if f.details and f.details.get('visible_content_changed') is False
        else "The PDF was written in several saves, starting from a blank page."
        if f.details and f.details.get('original_blank')
        else _revisions_sentence(f.details.get('edit_count'), "en")
        if f.details else "The PDF has been edited after its initial creation."
    ),
    "STRUCT_DELETED_OBJECTS": lambda f: (
        "The PDF contains deleted objects (ghost data), suggesting content "
        "was removed but traces remain."
    ),
    "STRUCT_HIDDEN_MODIFICATION": lambda f: (
        "The file was saved again without updating its modification date, but "
        "no existing content was altered."
        if f.details and f.details.get('nothing_altered')
        else "The file was edited after its creation, but its modification date "
             "was left unchanged — as if to hide the edit."),
    "STRUCT_JAVASCRIPT_DETECTED": lambda f: (
        "The PDF contains JavaScript code, which is suspicious "
        "and potentially dangerous."
    ),
    "STRUCT_EMBEDDED_FILES": lambda f: (
        f"The PDF contains {_count(f.details.get('file_count', '?'), 'embedded file')}, "
        f"which could be malicious."
        if f.details else "The PDF contains embedded files."
    ),
    "STRUCT_ATTACHMENT_REPLACED": lambda f: (
        "A file attached to the document does not have the checksum or the size written next to it: "
        "it was probably replaced."
    ),
    "STRUCT_EINVOICE_XML_MISSING": lambda f: (
        "The document says it is an electronic invoice, but its data file is gone "
        "(some tools that compress PDFs also lose it): the amounts printed cannot be checked against it."
    ),
    "STRUCT_HIDDEN_ANNOTATIONS": lambda f: (
        "Hidden annotations were found in the PDF."
    ),
    "STRUCT_SUSPICIOUS_ANNOTATIONS": lambda f: (
        "Suspicious annotation types were found in the PDF "
        "(file attachments, multimedia, etc.)."
    ),
    "STRUCT_XMP_EDITOR_MISMATCH": lambda f: (
        f"The scan bears the trace of {(f.details or {}).get('detected_editor', 'another tool')}."
        if (f.details or {}).get("is_scanned") else
        f"Created with {(f.details or {}).get('original_producer') or 'one tool'}, "
        f"then saved with {(f.details or {}).get('detected_editor', 'another tool')}."
    ),
    "STRUCT_XMP_DATE_MISMATCH": lambda f: (
        f"The file's XMP metadata records a change "
        f"{f.details['difference_days']} days after the visible modification "
        f"date."
        if f.details and f.details.get("date_field") == "ModifyDate" else
        f"The visible creation date is "
        f"{f.details['difference_days']} days earlier than the one stored in "
        f"the file's XMP metadata — a sign the date was moved back."
        if f.details and f.details.get("difference_days")
        else "The visible creation date disagrees with the one stored in the "
        "file's XMP metadata."
    ),
    "STRUCT_PAGE_TWO_WRITERS": lambda f: (
        f"Two programs wrote page {f.details['page_number']}: a drawing on the line \"{f.details['text']}\" "
        "does not come from the same one as the rest of the page. A value hidden or drawn again "
        "leaves this, and so does a small image that software adds."
        if f.details.get("drawn") else
        f"Two programs wrote page {f.details['page_number']}: \"{f.details['text']}\" does not come "
        "from the same one as the rest of the page. A text typed over a document leaves this, "
        "and so does a mention that software adds to it."
    ),
    "STRUCT_KEPT_TEXT_DIFFERS": lambda f: (
        f"The file keeps {_KEPT_TEXT_EN[f.details['place']]}"
        + (f" that does not match the page (“{f.details['text']}”)" if f.details["text"] else "")
        + ": either the page was changed since, or it comes from an older document used as a model."
        if f.details else "The file keeps a text that does not match the page."
    ),
    "STRUCT_DATE_AFTER_LAST_SAVE": lambda f: (
        f"The file says it was last saved on {f.details['last_save']}, but "
        f"{_LATER_EN.get(f.details['place'], 'it holds a later date').format(name=_named(f, ', “', '”,'))} "
        f"({f.details['date']}): it was probably made or changed since "
        f"(some tools also rebuild an old document and keep its dates)."
        if f.details else "The file holds a date later than its last recorded save."
    ),
    "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING": lambda f: (
        "The document was changed after it was signed: its digital signature "
        "no longer covers what the page shows."
    ),
    "STRUCT_SIGNATURE_REMOVED": lambda f: (
        "The document holds an empty digital signature, which protects nothing: either it was "
        "erased, or the document was sent before it was signed."
        if (f.details or {}).get("trace") == "emptied"
        else "The document was signed, and its signature has been removed: the file still holds "
             "traces of it (some tools that compress or merge PDFs also lose it)."
    ),
    "STRUCT_CLAIMED_SIG_MISSING": lambda f: (
        "The page says it holds a certified electronic signature, but the file has none "
        "(a signed document printed again to PDF also loses it)."
    ),
    "STRUCT_SIGNATURE_INVALID": lambda f: (
        "The document's digital signature failed cryptographic verification: "
        "it was not made with the key of the certificate it carries."
    ),
    "STRUCT_SIGNATURE_SELF_SIGNED": lambda f: (
        "The document is signed with a certificate its signer made: anyone can write any name in it."
    ),
    "STRUCT_SIGNATURE_NOT_TRUSTED": lambda f: (
        "The document is signed, but the certificate is not on the EU trusted list."
    ),
    "STRUCT_SIGNATURE_UNVERIFIABLE": lambda f: (
        "The document has a signature in a format that could not be verified."
    ),
}
