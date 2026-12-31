"""
English sentences: an analysis that could not run.
"""

SENTENCES: dict[str, callable] = {
    "EXTRACTION_FAILED": lambda f: (
        "The file is password-protected and could not be read. "
        "Send a copy without the password."
        if (f.details or {}).get("encrypted")
        else "The file could not be read as a valid PDF, so it cannot "
             "be verified."),
    "MODULE_ERROR": lambda f: (
        f"One analysis ({f.details.get('module', '?')}) failed on this "
        "document and was skipped."
        if f.details else "One analysis failed on this document and was skipped."),
    "COVERAGE_NO_TEXT_LAYER": lambda f: (
        "The document has too little text: the content checks could not run."
        if not (f.details or {}).get("scan", True) else
        "The document is a scan. The text that software reads in it is a hidden "
        "copy of the picture, and nothing proves that the two say the same."
        if (f.details or {}).get("ocr_layer") else
        "The document has no machine-readable text layer (scan or photo), "
        "so content checks could not run."),
}
