"""
English sentences: what the page shows: covered or hidden text, fonts, images, QR codes.
"""

from src.summary.wording import _count

SENTENCES: dict[str, callable] = {
    "FONTS_NOT_EMBEDDED": lambda f: (
        "Some fonts are not embedded in the file "
        f"({', '.join((f.details or {}).get('non_embedded_fonts', []))}): common "
        "with office software."
    ),
    "FONTS_SYSTEM_FONTS": lambda f: (
        "The document uses common system fonts "
        f"({', '.join((f.details or {}).get('system_fonts', []))}), like most "
        "office software."
    ),
    "IMAGES_EXCESSIVE_COUNT": lambda f: (
        f"The document holds many images ({(f.details or {}).get('image_count', '?')} "
        f"for {_count((f.details or {}).get('page_count', '?'), 'page')})."
    ),
    "OVERLAY_DUPLICATED_TEXT": lambda f: (
        "A line of text was pasted a second time on top of itself."
    ),
    "OVERLAY_FREEHAND_DRAWING": lambda f: (
        "A hand-drawn stroke was merged into the page."
    ),
    "FONTS_EXCESSIVE_DIVERSITY": lambda f: (
        f"The document uses {f.details.get('font_count', 'many')} different fonts, "
        f"which is unusual for a professional document."
        if f.details else "The document uses an excessive number of fonts."
    ),
    "FONTS_HIGH_DIVERSITY": lambda f: (
        f"The document uses {f.details.get('font_count', 'several')} different fonts, "
        f"more than typical for a professional document."
        if f.details else "The document uses more fonts than typical."
    ),
    "FONTS_MIXED_SUBSETS": lambda f: (
        f"The font \"{f.details.get('font_name', 'unknown')}\" appears in both "
        f"subset and full forms, which can indicate text editing."
        if f.details else "A font appears in mixed forms, suggesting editing."
    ),
    "FONTS_MIDLINE_CHANGE": lambda f: (
        f"A font change was detected mid-line, suggesting text was edited after creation."
    ),
    "FONTS_MIDWORD_CHANGE": lambda f: (
        "Part of a word is written in a different font, as if those characters "
        "had been retyped over the original."
    ),
    "FONTS_TOUNICODE_DIGIT_COLLISION": lambda f: (
        "The letter's template still holds an older version of the letter, which is "
        "not visible. The values signed by its 2D-Doc match the page."
        if f.details and f.details.get('letter_template')
        else f"The page shows a {f.details['hits'][0]['shown']}, but the file says it is a "
        f"{f.details['hits'][0]['read']}: what you see is not what software reads."
        if f.details and f.details.get('hits')
        else "Some digits on the page are not the ones software reads in the file."
    ),
    "FONTS_DUPLICATE_MICRO_SUBSET": lambda f: (
        f"\"{f.details['hits'][0]['text']}\" is written with its own copy of the font, "
        f"as if it had been retyped."
        if f.details and f.details.get('hits')
        else "An amount is written with its own copy of the font, as if it had been retyped."
    ),
    "FONTS_CROSSLINE_RARE_VALUE_FAMILY": lambda f: (
        f"\"{f.details['hits'][0]['text']}\" is not in the same font as its label "
        f"\"{f.details['hits'][0]['label']}\", as if the value had been retyped."
        if f.details and f.details.get('hits')
        else "A value is not in the same font as its label, as if it had been retyped."
    ),
    "IMAGES_PASTE_NOISE_ANOMALY": lambda f: (
        "A region of the document shows abnormal noise patterns consistent "
        "with a copy-paste operation."
    ),
    "OVERLAY_COVER_AND_RETYPE": lambda f: (
        f"A value appears to have been covered and replaced: "
        f"\"{f.details.get('covered', '')}\" was hidden and "
        f"\"{f.details.get('replacement', '')}\" placed over it."
        if f.details and f.details.get('covered') is not None
        else "A value appears to have been covered by a box and retyped over it."
    ),
    "OVERLAY_COVER_AND_RETYPE_CONFIRMED": lambda f: (
        f"A value was covered and replaced: "
        f"\"{f.details.get('covered', '')}\" was hidden and "
        f"\"{f.details.get('replacement', '')}\" placed over it. This is "
        f"corroborated by the document's Producer/Creator, which shows it "
        f"was saved by an interactive editing tool."
        if f.details and f.details.get('covered') is not None
        else ("A value was covered by a box and retyped over it, corroborated "
              "by the document's Producer/Creator showing an interactive "
              "editing tool was used.")
    ),
    "OVERLAY_OPAQUE_FILL_OVER_TEXT": lambda f: (
        f"An opaque box covers still-present text "
        f"(\"{f.details.get('hidden', '')}\"), which remains recoverable underneath."
        if f.details and f.details.get('hidden')
        else "An opaque box covers text that is still recoverable underneath it."
    ),
    "OVERLAY_CONFLICTING_TEXT": lambda f: (
        "The letter's template still holds an older version of the letter, which is "
        "not visible. The values signed by its 2D-Doc match the page."
        if f.details and f.details.get('letter_template')
        else "Two conflicting values overlap at the same position, "
        "suggesting the original value was retyped."
    ),
    "OVERLAY_REVISION_VALUE_CHANGED": lambda f: (
        f"A value changed between two saved revisions of this document: "
        f"\"{f.details.get('old_value', '')}\" became "
        f"\"{f.details.get('new_value', '')}\"."
        if f.details and f.details.get('old_value') is not None
        else "A value changed between two saved revisions of this document."
    ),
    "OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED": lambda f: (
        f"A value changed between two saved revisions of this document: "
        f"\"{f.details.get('old_value', '')}\" became "
        f"\"{f.details.get('new_value', '')}\". This is corroborated by the "
        f"revision that made the change having been saved by an interactive "
        f"editing tool."
        if f.details and f.details.get('old_value') is not None
        else ("A value changed between two saved revisions of this document, "
              "corroborated by the changing revision having been saved by an "
              "interactive editing tool.")
    ),
    "OVERLAY_REVISION_TEXT_CHANGED": lambda f: (
        f"The mention \"{f.details['old_value']}\" was removed between two saved "
        f"revisions of this document."
        if f.details and f.details.get('old_value') and not f.details.get('new_value') else
        f"Text was rewritten between two saved revisions of this document: "
        f"\"{f.details.get('old_value', '')}\" became "
        f"\"{f.details.get('new_value', '')}\"."
        if f.details and f.details.get('old_value') is not None
        else "Text was rewritten between two saved revisions of this document."
    ),
    "OVERLAY_ANNOTATION_OVER_VALUE": lambda f: (
        f"Someone typed \"{f.details['new_value']}\" over \"{f.details['old_value']}\", "
        f"which the page still holds underneath."
    ),
    "OVERLAY_VECTOR_OUTLINED_TOTAL": lambda f: (
        "The total to pay is drawn as shapes, not written: no text stands behind "
        "its digits, unlike the rest of the page."
    ),
    "OVERLAY_IMAGE_SHOWS_OTHER_VALUE": lambda f: (
        f"A picture shows \"{f.details['new_value']}\" over \"{f.details['old_value']}\", "
        f"which the page still holds underneath."
    ),
    "OVERLAY_IMAGE_OVER_VALUE": lambda f: (
        f"An image is placed over a still-present value "
        f"(\"{f.details.get('covered', '')}\"), which remains recoverable "
        f"underneath it."
        if f.details and f.details.get('covered')
        else "An image is placed over a value that is still recoverable underneath it."
    ),
    "OVERLAY_IMAGE_OVER_TEXT": lambda f: (
        f"An image is placed over still-present text "
        f"(\"{f.details.get('covered', '')}\"), which remains recoverable "
        f"underneath it."
        if f.details and f.details.get('covered')
        else "An image is placed over text that is still recoverable underneath it."
    ),
    "INVISIBLE_TEXT_VALUE_CONFLICT": lambda f: (
        f"An invisible copy of a value disagrees with what is shown on the "
        f"page: hidden text reads \"{f.details.get('instances', [{}])[0].get('hidden', '')}\" "
        f"while the visible text reads "
        f"\"{f.details.get('instances', [{}])[0].get('visible', '')}\" — a reader "
        f"extracting the text would get a different value than what a human sees."
        if f.details and f.details.get('instances')
        else "An invisible copy of a value disagrees with what is shown on the page."
    ),
    "INVISIBLE_TEXT_VALUE_CONFLICT_CONFIRMED": lambda f: (
        f"An invisible copy of a value disagrees with what is shown on the "
        f"page: hidden text reads \"{f.details.get('instances', [{}])[0].get('hidden', '')}\" "
        f"while the visible text reads "
        f"\"{f.details.get('instances', [{}])[0].get('visible', '')}\". This is "
        f"corroborated by the document's Producer/Creator, which shows it was "
        f"saved by an interactive editing tool."
        if f.details and f.details.get('instances')
        else ("An invisible copy of a value disagrees with what is shown on the "
              "page, corroborated by the document's Producer/Creator showing an "
              "interactive editing tool was used.")
    ),
    "INVISIBLE_TEXT_INJECTION": lambda f: (
        f"Invisible value-bearing text "
        f"(\"{f.details.get('instances', [{}])[0].get('hidden', '')}\") is hidden "
        f"in a blank area of the page."
        if f.details and f.details.get('instances')
        else "Invisible value-bearing text is hidden in a blank area of the page."
    ),
    "FORENSICS_ELA_MAJOR_EDIT": lambda f: (
        "Error-level analysis shows a region whose compression history differs "
        "sharply from the rest of the page — consistent with a pasted or "
        "edited area."),
    "FORENSICS_ELA_MINOR_EDIT": lambda f: (
        "Error-level analysis shows a small region with a different "
        "compression history — possibly an edited area."),
    "VISUAL_QR_URL_SHORTENER": lambda f: (
        f"A QR code uses a URL shortener ({f.details.get('domain', 'unknown')}), "
        f"which can hide the real destination."
        if f.details else "A QR code uses a URL shortener."
    ),
    "VISUAL_QR_SUSPICIOUS_TLD": lambda f: (
        f"A QR code points to a suspicious domain "
        f"({f.details.get('domain', 'unknown')})."
        if f.details else "A QR code points to a suspicious domain."
    ),
    "VISUAL_QR_EPC_IBAN_MISMATCH": lambda f: (
        f"The payment QR code pays the account {(f.details or {}).get('qr_iban', '')}, "
        f"but the page shows {(f.details or {}).get('iban', 'another one')}."
    ),
    "VISUAL_QR_EPC_KEPT_MISMATCH": lambda f: (
        "An image in the file is a payment QR code that does not match the page: it "
        + (f"pays the account {f.details['qr_iban']}, but the page shows {f.details['iban']}"
           if "qr_iban" in (f.details or {}) else
           f"asks for {(f.details or {}).get('qr_amount', 0):.2f} EUR, an amount printed nowhere in the document")
        + ". Either the document was changed, or the image comes from an older one used as a model."
    ),
    "VISUAL_QR_AMOUNT_MISMATCH": lambda f: (
        f"The QR code of the document says {f.details['amount']}, which is not the total printed."
    ),
    "VISUAL_QR_EPC_AMOUNT_MISMATCH": lambda f: (
        f"The payment QR code asks for {(f.details or {}).get('qr_amount', 0):.2f} EUR, "
        "an amount printed nowhere in the document."
    ),
    "VISUAL_QR_DOMAIN_MISMATCH": lambda f: (
        f"A QR code points to {f.details.get('qr_domain', 'an unexpected domain')}, "
        f"which is not an expected domain."
        if f.details else "A QR code domain doesn't match the expected domain."
    ),
    "VISUAL_CONVERTER_WATERMARK": lambda f: (
        f"A visible watermark from a converter/editor was detected "
        f"(\"{f.details.get('matched_text', '')}\")."
        if f.details and f.details.get('matched_text')
        else "A visible converter/editor watermark was detected."
    ),
    "IMAGES_SCREENSHOT_DETECTED": lambda f: (
        "An image with screen-like dimensions was detected, "
        "suggesting the document may be a screenshot."
    ),
    "IMAGES_IMAGE_ONLY_PDF": lambda f: (
        "The document is images only, with no text: a scan, a photo or a screenshot."
    ),
    "IMAGES_MOSTLY_IMAGE_PDF": lambda f: (
        "The document is mostly images with very little text."
    ),
    "IMAGES_NO_IMAGES": lambda f: (
        "The document contains no images (no logo or letterhead), which is "
        "unusual for a professional document."),
    "IMAGES_EXIF_DATE_AFTER_DOC": lambda f: (
        "An embedded image carries an EXIF timestamp LATER than the document's "
        "creation date — it was made after the document supposedly existed."),
    "IMAGES_EXIF_EDITOR_SOFTWARE": lambda f: (
        "An embedded image was saved by an image editor (per its EXIF data). "
        "Common for logos; meaningful only alongside other findings."),
}
