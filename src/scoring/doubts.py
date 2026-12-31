"""
The findings that prove nothing but ask for a check: never GENUINE, REVIEW at best.
"""

from src.models import Flag

# The file's origin cannot be verified: an issued document re-printed through a
# virtual printer may be the issuer's own export or a screen edit printed again.
# Nothing proves tampering, so it is capped at REVIEW (never GENUINE), not forced
# into SUSPICIOUS. Measured 2026-11-12: 2 legit invoices use one (both already
# REVIEW for other reasons), and no suspicious corpus doc needs it.
#
# Same reasoning for PROVENANCE_WRITER_UNVERIFIED (2026-11-13): the bytes were
# laid out by a general-purpose tool (qpdf, pdftk, or PyMuPDF under a Producer name
# that cannot be checked). An issuer's own pipeline does that, and so does the
# one pass that erases an edit's traces. Measured then, for qpdf and PyMuPDF: 0 legit
# issued document carries it; all 12 rewritten copies of the 6 forgeries that scored GENUINE do.
UNVERIFIED_ORIGIN_CODES: frozenset[str] = frozenset({
    "META_VIRTUAL_PRINTER", "PROVENANCE_WRITER_UNVERIFIED",
    "META_PDF_EDITOR", "META_REOPENED_IN_DRAW", "CONTENT_REMADE_AFTER_ISSUE", "PROVENANCE_PDF_CONVERTED",
    "META_NAMES_ERASED",                    # an earlier version names other software
    "STRUCT_SIGNATURE_SELF_SIGNED",         # anyone can write any name in such a certificate
    "STRUCT_ACROBAT_MARK",                  # "COPIE" or a black box explains the last save,
                                            # not what may have been done before it
})

# The document contradicts itself, or announces something it does not hold. The
# issuer may have made the mistake, so nothing is proven: a person must look at
# it. One such finding is enough for that, while in the ledger a lone "high"
# weighs 1.5 nats and scores 92, GENUINE. Low-severity flags never count.
# The score then stops at evidence.CONTRADICTION_CEILING, lower than for a doubt
# on the origin; the WEIGHTLESS_KINDS below stay with those doubts.
CONTRADICTION_CODES: frozenset[str] = frozenset({
    "LAYOUT_VALUE_APART",                   # one value is not written like the rest of its page
    "PROVENANCE_PAGE_APART",                # one page was saved again, the rest of the file was not
    "READINGS_DIFFER",                      # the eye and the file do not find the same value
    "COHERENCE_IDENTIFIER",                 # a number whose own check digits are wrong
    "COHERENCE_BANK_DETAILS",               # RIB, IBAN and BIC are not of the same account
    "COHERENCE_SUM",                        # a list does not make its total, a balance does not follow
    "COHERENCE_CALENDAR",                   # 31 September, a wrong weekday, a number of days its dates do not make
    "COHERENCE_DATE",                       # a rate, a line, a name that did not exist on the day of the document
    "CONTENT_INCONSISTENT_REFERENCES",      # two numbers for one invoice
    "CONTENT_FOREIGN_IBAN_FR_ISSUER",       # a French company paid on a foreign account only
    "ARITH_XML_HIDDEN_IBAN",                # the same, and only the e-invoice XML says so
    "ARITH_XML_DOC_TYPE_MISMATCH",          # an invoice on the page, a credit note in its XML
    "CONTENT_INVALID_SIRET", "CONTENT_INVALID_SIREN", "CONTENT_INVALID_VAT",
    "CONTENT_INVALID_NIR", "CONTENT_INVALID_IBAN",
    "STRUCT_CLAIMED_SIG_MISSING",           # "signed electronically", no signature
    "TWOD_DOC_OTHER_DOCUMENT",              # a tax notice with the 2D-Doc of a bill
    "TWOD_DOC_FIELD_MISMATCH",              # a name, an IBAN, an amount that its 2D-Doc does not sign
    "MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH",
    "VISUAL_QR_SUSPICIOUS_TLD",
    "VISUAL_GENERATOR_LEFTOVER",            # "null", "######", "«Adresse_2»" printed on the page
})

# Among them, the kinds (details["kind"]) that honest programs leave as well. They
# ask for a check and weigh nothing: a name printed by a server on a template is
# also seen by STRUCT_PAGE_TWO_WRITERS, and twice the same trace would accuse.
WEIGHTLESS_KINDS: frozenset[tuple[str, str]] = frozenset({
    ("LAYOUT_VALUE_APART", "font"),
    ("LAYOUT_VALUE_APART", "added"),
    ("LAYOUT_VALUE_APART", "letters"),
    ("PROVENANCE_PAGE_APART", "recompressed"),
})

# The 2D-Doc fields (details["di"]) that an honest page may write in a way
# twod_doc does not recognise: not found, they stay a hint in the ledger. Any
# other field, a new one included, asks for a check on its own.
LOOSE_TWOD_DOC_FIELDS: frozenset[str] = frozenset({
    "22", "25", "6A",                       # street, town, birthplace: "av.", "St Denis"
    "CALC", "INCOME_CHECK",                 # worked out by us, not signed
})


def _asks_for_a_check(flag: Flag, verified: bool) -> bool:
    """Whether this finding alone is a contradiction that denies GENUINE.

    A verified document (VERIFIED_DOCUMENT_CODES) excuses them, with two exceptions:
      - a field that contradicts its 2D-Doc: another code of the page may be the valid one;
      - a retyped text: a 2D-Doc signs a few fields, not the page (#444). A text it signs
        is "low" already (twod_doc/signed_text.py), and the caller sets aside what an
        issuer's signature of the whole file outweighs.

    Examples:
        >>> from dataclasses import replace
        >>> name = Flag("medium", "TWOD_DOC_FIELD_MISMATCH", "", {"di": "10"})
        >>> _asks_for_a_check(name, verified=True)
        True
        >>> _asks_for_a_check(replace(name, details={"di": "22"}), verified=False)
        False
    """
    if flag.severity == "low" or flag.code not in CONTRADICTION_CODES:
        return False
    if flag.code == "TWOD_DOC_FIELD_MISMATCH":
        return (flag.details or {}).get("di") not in LOOSE_TWOD_DOC_FIELDS
    return not verified or flag.code == "LAYOUT_VALUE_APART"
