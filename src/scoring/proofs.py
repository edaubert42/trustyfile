"""
The findings that prove a modification: SUSPICIOUS band, and how far the proof goes.

User decisions 2026-11-12, see docs/superpowers/plans/2026-11-12-scoring-provenance-rules.md.
"""

# Proof that visible content changed after the file was first written. True
# for any document genre: a revision diff does not depend on what the text says.
MODIFICATION_PROOF_CODES: frozenset[str] = frozenset({
    "OVERLAY_REVISION_TEXT_CHANGED",   # text differs between two revisions
    "OVERLAY_REVISION_VALUE_CHANGED",  # an amount/date/ID differs between revisions
    "OVERLAY_ANNOTATION_OVER_VALUE",   # an amount/date/IBAN typed over another one
                                       # in an annotation: the page still holds the old
    "OVERLAY_IMAGE_SHOWS_OTHER_VALUE",  # the same, with a picture of the new value
    "FONTS_MIDWORD_CHANGE",            # two font families inside ONE word
                                       # (no legit hit, local corpus 2026-11-12)
    "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING",  # signed bytes changed, or a
                                       # revision appended after signing changed
                                       # the content (pyHanko diff analysis)
    "STRUCT_OTHER_PAGE_VERSION",       # the file still holds the page with other
                                       # values. 0 of 228 legit files, 2026-12-22
    # Not STRUCT_HIDDEN_MODIFICATION: legit Factur-X toolkits (Symtrax) append
    # the XML without touching ModDate — measured on the ZUGFeRD corpus.
})

# Proof that the file is not what the issuer's software produced: it went
# through a consumer editor, or was reopened and saved later. Only meaningful
# for documents an issuer generates once and sends (invoices, official papers);
# a CV or an article is legitimately edited by its own author.
PROVENANCE_BREAK_CODES: frozenset[str] = frozenset({
    "META_ONLINE_CONVERTER",       # iLovePDF, PDF Candy, Sejda...
    "META_IMAGE_EDITOR",           # Photoshop, GIMP... in the Producer chain
    "META_DOCUMENT_MODIFIED",      # ModDate > CreationDate (high = gap over 30 min)
    "STRUCT_XMP_EDITOR_MISMATCH",  # XMP says Acrobat edited it, Producer says otherwise
    "META_NO_CREATION_DATE",       # creation date dropped by a rebuilding tool (Smallpdf)
    "STRUCT_MARKUP_ANNOTATIONS",   # ink, text box, highlight added by a reader
    "OVERLAY_DUPLICATED_TEXT",     # a line pasted again on top of itself
    "OVERLAY_FREEHAND_DRAWING",    # a pen stroke flattened into the page
    "META_MALFORMED_DATE",         # a metadata date that is not a date (hand-edited)
    "STRUCT_ACROBAT_TEXT_EDIT",    # Acrobat's "Edit text" marker in the page itself:
                                   # survives a full rewrite of the file
    "STRUCT_EDITOR_MARKER",        # another editor's own marker in the page (Adobe
                                   # Fill & Sign, Wondershare, Infix): survives a
                                   # rewrite too. 0 of 176 legit files, 2026-11-13
    "STRUCT_EMPTY_TEXT_OPERATOR",  # a text operator left with no characters: an
                                   # editor deleted text. 0 of 176 legit files
    "PROVENANCE_FILE_REWRITTEN",   # bytes laid out by PyMuPDF, pdf-lib or PDFium
                                   # while the Producer names a known other tool:
                                   # the file was written again afterwards (the pass
                                   # that wipes an edit's traces). 0 legit files
                                   # (measures in modules/provenance/)
    "PROVENANCE_PAGE_OTHER_WRITER",  # the page is not written by the software the
                                   # file names. 0 honest file of 1500 from the web
                                   # (measures in modules/provenance/page_dialect.py)
})

# Among the provenance codes, the ones showing that an editor WROTE ON THE
# PAGE (typed, drew, deleted), as opposed to a tool that only saved the file
# again. What was written before is not known: no earlier version to compare.
PAGE_EDIT_CODES: frozenset[str] = frozenset({
    "STRUCT_ACROBAT_TEXT_EDIT", "STRUCT_EDITOR_MARKER", "STRUCT_EMPTY_TEXT_OPERATOR",
    "STRUCT_MARKUP_ANNOTATIONS", "OVERLAY_DUPLICATED_TEXT", "OVERLAY_FREEHAND_DRAWING",
})


def modification_level(proven: list[str]) -> str | None:
    """Return what the strongest proof in `proven` establishes.

    Three levels, strongest first. Each has its own score ceiling
    (evidence.MODIFICATION_CEILINGS) and its own verdict sentence (summary):

      "content_changed"  a MODIFICATION_PROOF_CODES entry: the changed content
                         itself is shown (text before and after, two fonts in
                         one word).
      "page_edited"      a PAGE_EDIT_CODES entry: an editor wrote on the page,
                         what it changed is not known.
      "not_original"     any other proven code: the file was saved again by
                         another tool (converter, compressor, later re-save);
                         nothing shows that the page changed.

    Args:
        proven: Result of proven_modification_codes().

    Returns:
        The level name, or None when nothing is proven.

    Examples:
        >>> modification_level(["META_ONLINE_CONVERTER"])
        'not_original'
        >>> modification_level(["META_ONLINE_CONVERTER", "STRUCT_ACROBAT_TEXT_EDIT"])
        'page_edited'
        >>> modification_level(["STRUCT_ACROBAT_TEXT_EDIT", "OVERLAY_REVISION_TEXT_CHANGED"])
        'content_changed'
        >>> modification_level([]) is None
        True
    """
    if not proven:
        return None
    codes = set(proven)
    if codes & MODIFICATION_PROOF_CODES:
        return "content_changed"
    if codes & PAGE_EDIT_CODES:
        return "page_edited"
    return "not_original"
