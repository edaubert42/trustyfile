"""What a 2D-Doc holds, and what comparing it with its page gives."""


from dataclasses import dataclass, field
from datetime import date


# The 2D-DOC always starts with this marker
HEADER_MARKER = "DC"

# Header sizes by version
HEADER_SIZES = {
    "01": 22,
    "02": 22,
    "03": 24,
    "04": 26,
}

# Reference date for date calculations: January 1, 2000
DATE_REFERENCE = date(2000, 1, 1)

# Control characters used in the message zone
GS = chr(29)  # Group Separator — separates variable-length fields
RS = chr(30)  # Record Separator — indicates truncated field
US = chr(31)  # Unit Separator — marks end of message, start of signature

# A name in one field, or the (first name, surname) fields an issuer may write instead.
SPLIT_NAME_DIS = {"10": ("12", "13"), "14": ("16", "17"), "1I": ("1K", "1L"), "1M": ("1O", "1P")}


@dataclass
class TwoDocHeader:
    """
    Parsed 2D-DOC header.

    The header is the first 22-26 characters of the barcode data,
    depending on the version:
    - Version 01/02: 22 chars
    - Version 03: 24 chars (adds perimeter)
    - Version 04: 26 chars (adds country)

    All 2D-DOCs start with "DC" (Document Code marker).
    """
    # Raw data
    raw: str

    # Parsed fields (present in all versions)
    version: str              # "01", "02", "03", or "04"
    ca_id: str                # Certificate Authority ID (4 chars)
    cert_id: str              # Certificate ID (4 chars)
    emission_date: date | None  # When the document was created (None if FFFF)
    signature_date: date | None # When it was signed (None if FFFF)
    document_type: str        # 2-char code: "01" = facture, "02" = taxe habitation, etc.

    # Version 03+ only
    perimeter: str | None = None    # "01" = justificatif domicile

    # Version 04+ only
    country: str | None = None      # ISO 3166 Alpha-2 (e.g., "FR")


@dataclass
class TwoDocField:
    """
    A single data field extracted from the 2D-DOC message.

    Each field has:
    - di: Data Identifier (2 chars) — tells us what kind of data this is
    - value: The actual data
    - name: Human-readable field name (looked up in FIELDS)
    - truncated: the issuer had to cut the value short
    """
    di: str           # e.g., "24" (postal code), "18" (invoice number)
    value: str        # e.g., "75001", "FAC-2024-001"
    name: str = ""    # e.g., "Code postal", "Numéro de facture"
    truncated: bool = False


@dataclass
class TwoDocData:
    """
    Complete parsed 2D-DOC barcode data.
    """
    header: TwoDocHeader
    fields: list[TwoDocField] = field(default_factory=list)
    signature: bytes | None = None  # Raw signature bytes
    raw_message: str = ""           # Raw message zone (for debugging)
    page: int = 0                   # Page it was read on, from 0

    # Convenience accessors for common fields
    def get_field(self, di: str) -> str | None:
        """Get field value by DI code, or None if not present."""
        for f in self.fields:
            if f.di == di:
                return f.value
        return None

    def person_name(self, di: str) -> str | None:
        """Get a person's name: field `di`, or its first name + surname fields (SPLIT_NAME_DIS)."""
        parts = [self.get_field(part) for part in SPLIT_NAME_DIS.get(di, ())]
        return self.get_field(di) or " ".join(filter(None, parts)) or None

    @property
    def beneficiary_name(self) -> str | None:
        """Get the beneficiary name (DI 10 or 12+13)."""
        return self.person_name("10")

    @property
    def postal_code(self) -> str | None:
        """Get postal code (DI 24)."""
        return self.get_field("24")

    @property
    def city(self) -> str | None:
        """Get city/locality (DI 25)."""
        return self.get_field("25")

    @property
    def street_address(self) -> str | None:
        """Get street address (DI 22)."""
        return self.get_field("22")

    @property
    def invoice_number(self) -> str | None:
        """Get invoice number (DI 18)."""
        return self.get_field("18")

    @property
    def invoice_amount(self) -> str | None:
        """Get invoice amount (DI 1D)."""
        return self.get_field("1D")


@dataclass
class ComparisonMatch:
    """
    Result of comparing a 2D-DOC field against visible PDF text.

    Attributes:
        di: Data Identifier code
        field_name: Human-readable field name
        twod_doc_value: Value from the 2D-DOC (signed, trusted)
        pdf_value: Value found in the visible PDF text
        match: True if values match, False if mismatch (potential fraud)
        confidence: How confident we are in the comparison (0.0-1.0)
        notes: Additional context (e.g., "partial match", "normalized")
    """
    di: str
    field_name: str
    twod_doc_value: str
    pdf_value: str | None
    match: bool
    confidence: float = 1.0
    notes: str = ""


@dataclass
class TwoDocVerificationResult:
    """
    Complete verification result comparing 2D-DOC against PDF content.

    Attributes:
        twod_doc: The parsed 2D-DOC data
        comparisons: List of field comparisons
        overall_match: True if all fields match, False if any mismatch
        fraud_indicators: List of specific fraud indicators found
    """
    twod_doc: TwoDocData
    comparisons: list[ComparisonMatch]
    overall_match: bool
    fraud_indicators: list[str]

    @property
    def match_count(self) -> int:
        """Number of fields that matched."""
        return sum(1 for c in self.comparisons if c.match)

    @property
    def mismatch_count(self) -> int:
        """Number of fields that didn't match (potential fraud)."""
        return sum(1 for c in self.comparisons if not c.match)
