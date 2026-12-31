"""
Metadata that a normal file has and this one does not.
"""

from src.models import Flag


def check_missing_metadata(metadata_dict: dict) -> list[Flag]:
    """
    Check for suspiciously missing metadata.

    Professional invoices from billing systems usually have:
    - Producer (the software that made it)
    - Creation date

    If these are missing, it might indicate the metadata was stripped
    (to hide evidence of editing).

    Args:
        metadata_dict: Raw metadata dictionary from PyMuPDF

    Returns:
        List of Flag objects for any suspicious findings
    """
    flags = []

    # Check for completely empty metadata
    non_empty_fields = [k for k, v in metadata_dict.items() if v]

    if len(non_empty_fields) == 0:
        flags.append(Flag(
            severity="medium",
            code="META_NO_METADATA",
            message="Document has no metadata (possibly stripped)",
            details={"raw_metadata": metadata_dict}
        ))
    elif not metadata_dict.get("producer") and not metadata_dict.get("creator"):
        # Has some metadata but no producer/creator
        flags.append(Flag(
            severity="low",
            code="META_NO_PRODUCER",
            message="Document has no producer or creator information",
            details={"raw_metadata": metadata_dict}
        ))

    # A tool named itself, but no creation date. Keyed on Producer/Creator,
    # not "any field": PyMuPDF always fills "format", so a fully stripped file
    # would otherwise count as "present".
    #
    # Graded on ModDate (measured 2026-11-12 on every local sample):
    #   - ModDate present, CreationDate absent -> HIGH. The file was saved
    #     again and its creation date dropped: only Smallpdf ("Pdftools SDK")
    #     does this in the corpus.
    #   - neither date -> LOW (shown, near-weightless). Some libraries never
    #     write dates: Mustang Factur-X (8 legit invoices), a Chrome-printed
    #     notice. 9 legit vs 0 suspicious: anti-correlated, like
    #     META_NO_PRODUCER (see scoring.NON_EVIDENCE_CODES).
    #   - ModDate written by iText ("modified using iText") -> MEDIUM. It keeps the
    #     properties of the template it fills, which had no date, and drops none.
    #     Not low: a forger may have used it on a file without a date.
    names_tool = metadata_dict.get("producer") or metadata_dict.get("creator")
    if names_tool and not metadata_dict.get("creationDate"):
        by_itext = "modified using iText" in names_tool
        rewritten = bool(metadata_dict.get("modDate")) and not by_itext
        flags.append(Flag(
            severity="high" if rewritten else "medium" if by_itext else "low",
            code="META_NO_CREATION_DATE",
            message=("Document has a modification date but its creation date "
                     "was removed" if rewritten else
                     "Document has no creation date"),
            details={
                "producer": metadata_dict.get("producer"),
                "mod_date": metadata_dict.get("modDate") or None,
                "explanation": "PDF software records when the file was created. " + (
                    "iText keeps the properties of the file it completes: "
                    "that one had no creation date." if by_itext else
                    "A file that keeps a modification date but lost "
                    "its creation date was rebuilt by another tool."),
            }
        ))

    return flags
