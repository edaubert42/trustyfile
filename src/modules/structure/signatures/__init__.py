"""
The digital signatures of a PDF: is there one, does it hold, what to say of it.

The verification itself is in pades.py. claim.py looks for a signature that the
page announces and the file does not have, removed.py for one taken out.
"""

import logging
import re

import fitz  # PyMuPDF

from src.models import Flag

logger = logging.getLogger(__name__)


def has_digital_signature(pdf_path: str) -> bool:
    """
    Check if the PDF contains a digital signature field.

    Note: This only checks for PRESENCE of a signature, not validity.
    Use verify_signature() to check what the signature proves.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        True if the PDF has a digital signature field
    """
    try:
        doc = fitz.open(pdf_path)
        try:
            # Method 1: Check for signature fields in AcroForm
            for page_num in range(len(doc)):
                page = doc[page_num]
                for widget in page.widgets() or []:
                    if widget.field_type_string == "Signature":
                        return True

            # Method 2: Check for signature objects in the PDF structure
            xref_len = doc.xref_length()
            for xref in range(1, xref_len):
                try:
                    obj_str = doc.xref_object(xref)
                    if obj_str and '/Type /Sig' in obj_str:
                        return True
                    if obj_str and '/SubFilter /adbe.pkcs7' in obj_str:
                        return True
                    if obj_str and '/SubFilter /ETSI' in obj_str:
                        return True
                except Exception:
                    continue

            return False
        finally:
            doc.close()

    except Exception as e:
        logger.error(f"Error checking for digital signature: {e}")
        return False


def count_signature_fields(pdf_path: str) -> int:
    """
    Count SIGNED digital-signature fields in the PDF (no crypto validation).

    Each signing pass appends exactly one incremental update, so the SIGNED
    field count bounds how many updates a legitimately-signed document
    accumulates (e.g. a 3-signer attestation has 3 signed fields, 3 updates).

    Empty/unsigned signature fields are deliberately NOT counted: adding an
    empty field is itself an edit representing zero signing passes — counting
    it would let a fraudster launder a tamper edit by dropping an empty
    AcroForm signature widget into the same incremental save (adversarial-
    review finding, reproduced).

    Returns 0 on any error.
    """
    count = 0
    try:
        doc = fitz.open(pdf_path)
        try:
            for page_num in range(len(doc)):
                for widget in doc[page_num].widgets() or []:
                    if (widget.field_type_string == "Signature"
                            and getattr(widget, "is_signed", False)):
                        count += 1
        finally:
            doc.close()
    except Exception as e:
        logger.error(f"Error counting signature fields: {e}")
        return 0
    return count


def _has_signature_value(pdf_path: str) -> bool:
    """
    True if the PDF contains an actual signature VALUE dictionary — evidence
    a signing pass really happened. An unsigned field only carries /FT /Sig;
    the /Type /Sig (or PKCS7/ETSI SubFilter) value dict exists once signed.
    Used as a fallback when the signed widget is not countable via AcroForm.
    """
    try:
        doc = fitz.open(pdf_path)
        try:
            for xref in range(1, doc.xref_length()):
                try:
                    obj_str = doc.xref_object(xref)
                except Exception:
                    continue
                # Whole name: /SigFieldLock and /SigRef are not signatures.
                if obj_str and (re.search(r'/Type\s*/Sig\b', obj_str)
                                or '/SubFilter /adbe.pkcs7' in obj_str
                                or '/SubFilter /ETSI' in obj_str):
                    return True
        finally:
            doc.close()
    except Exception as e:
        logger.error(f"Error scanning for signature value: {e}")
    return False


def verify_signature(pdf_path: str, page_text: str = "") -> dict:
    """Check the PDF's signatures offline (pyHanko) and summarise them.

    The document never leaves the machine: the chain is checked against the
    EU qualified CAs bundled in src/data/eutl_certs (see src/modules/structure/signatures/pades.py
    for what is and is not checked).

    Args:
        pdf_path: The PDF to check.
        page_text: The document's visible text, to find the signer on it.

    Returns:
        A summary of every signature in the file:
          has_signature      a signature field or value is present
          checked            pyHanko could read the file and its signatures
          count              filled signatures found by pyHanko
          is_invalid         one signature does not verify (bytes intact)
          modified_after     content changed after a signature was made
          is_valid           every signature intact and verifying
          is_trusted         one of them chains to an EU qualified CA
          issuer_verified    a trusted signature, nothing changed since it,
                             and its signer's VAT/SIREN or name is on the page
          cert_expired, signer, signed_at  of the signature described
                             (the issuer-verified one, else the last one)

    Example:
        An EDF invoice -> {"has_signature": True, "checked": True, "count": 1,
        "is_valid": True, "is_trusted": True, "issuer_verified": True,
        "cert_expired": True, "signer": "Common Name: ELECTRICITE DE FRANCE, ...",
        "signed_at": "2024-03-08T06:44:08+01:00", ...}
    """
    from src.modules.structure.signatures.pades import signer_on_page, verify_signatures

    info = {
        "has_signature": False, "checked": False, "count": 0,
        "is_invalid": False, "modified_after": False, "is_valid": False,
        "is_trusted": False, "issuer_verified": False, "cert_expired": False,
        "signer": None, "signed_at": None, "self_signed": False,
    }
    try:
        info["has_signature"] = has_digital_signature(pdf_path)
    except Exception as e:
        logger.error(f"Signature presence check failed: {e}")
    if not info["has_signature"]:
        return info

    checks = verify_signatures(pdf_path)
    if checks is None:
        return info     # pyHanko could not read it: checked stays False
    info["checked"] = True
    info["count"] = len(checks)
    if not checks:
        return info     # a field without a filled signature pyHanko can see

    info["modified_after"] = any(c.modified_after for c in checks)
    info["is_invalid"] = any(c.intact and not c.valid for c in checks)
    info["is_valid"] = all(c.intact and c.valid for c in checks)

    trusted = [c for c in checks if c.trusted and c.valid and not c.modified_after]
    info["is_trusted"] = info["is_valid"] and bool(trusted)
    verified = [c for c in trusted if c.untouched and signer_on_page(c, page_text)]
    info["issuer_verified"] = (info["is_trusted"] and not info["modified_after"]
                               and bool(verified))

    described = (verified or trusted or checks)[-1]
    info["cert_expired"] = described.cert_expired
    info["signer"] = described.signer
    # A client who signs after the issuer often uses a certificate of their own
    info["self_signed"] = all(c.self_signed for c in checks)
    info["signed_at"] = described.signed_at.isoformat() if described.signed_at else None
    return info


def check_signature(signature_info: dict) -> list[Flag]:
    """Turn the signature summary into at most one flag.

    Strongest finding first:
      MODIFIED_AFTER_SIGNING  high: the signed content changed. Proof of
                              modification (scoring.MODIFICATION_PROOF_CODES)
      INVALID                 high: the signature does not verify
      ISSUER_VERIFIED         hard positive: trusted, untouched since signed,
                              signer named on the page (user rule 2026-11-14)
      TRUSTED / TRUSTED_EXPIRED  low, soft positive: trusted, but the signer
                              is not the issuer the page names (or the
                              document changed in permitted ways since)
      SELF_SIGNED             medium: valid, but the signer made the certificate:
                              anyone can write any name in it
      NOT_TRUSTED             medium: valid, but no EU qualified CA vouches
      UNVERIFIABLE            low: pyHanko could not read the signature
      UNVERIFIED              low: a signature field with nothing pyHanko sees

    Example:
        {"has_signature": False, ...} -> []
    """
    info = signature_info
    if not info.get("has_signature"):
        return []
    signer = info.get("signer") or "unknown signer"
    details = {k: info.get(k) for k in ("signer", "signed_at", "cert_expired", "count")}

    def flag(severity: str, code: str, message: str) -> list[Flag]:
        return [Flag(severity=severity, code=code, message=message, details=details)]

    if not info.get("checked"):
        return flag("low", "STRUCT_SIGNATURE_UNVERIFIABLE",
                    "Document has a signature that could not be read for verification")
    if info.get("count", 0) == 0:
        return flag("low", "STRUCT_SIGNATURE_UNVERIFIED",
                    "Document has a signature field, but no signature could be verified")
    if info.get("modified_after"):
        return flag("high", "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING",
                    "The content was changed after the document was signed")
    if info.get("is_invalid"):
        return flag("high", "STRUCT_SIGNATURE_INVALID",
                    "Document has an INVALID digital signature")
    if info.get("issuer_verified"):
        # severity medium like TWOD_DOC_SIGNATURE_VALID: kind=hard comes from
        # evidence.HARD_POSITIVE_CODES.
        return flag("medium", "STRUCT_SIGNATURE_ISSUER_VERIFIED",
                    f"Signed by the issuer named on the page, EU-trusted "
                    f"certificate, unchanged since signing: {signer}")
    if info.get("is_trusted"):
        if info.get("cert_expired"):
            return flag("low", "STRUCT_SIGNATURE_TRUSTED_EXPIRED",
                        f"Document has EU trusted signature (certificate expired since): {signer}")
        return flag("low", "STRUCT_SIGNATURE_TRUSTED",
                    f"Document has EU trusted signature: {signer}")
    if info.get("self_signed"):
        return flag("medium", "STRUCT_SIGNATURE_SELF_SIGNED",
                    f"Signed with a certificate the signer made: {signer}")
    return flag("medium", "STRUCT_SIGNATURE_NOT_TRUSTED",
                f"Document has signature but NOT from EU trusted list: {signer}")
