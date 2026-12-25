"""The text of a barcode read into its header, fields and signature."""


from datetime import date, timedelta

from src.modules.twod_doc.model import (
    DATE_REFERENCE, GS, HEADER_MARKER, HEADER_SIZES, RS, US, TwoDocData, TwoDocField, TwoDocHeader)
from src.modules.twod_doc.spec import FIELDS


def hex_date_to_date(hex_str: str) -> date | None:
    """
    Convert a 4-character hex date to a Python date.

    The 2D-DOC encodes dates as the number of days since January 1, 2000,
    stored as a 4-character hexadecimal string.

    Args:
        hex_str: 4-character hex string (e.g., "2A5F")

    Returns:
        date object, or None if hex_str is "FFFF" (meaning "no date")

    Examples:
        >>> hex_date_to_date("0000")  # Jan 1, 2000
        datetime.date(2000, 1, 1)
        >>> hex_date_to_date("FFFF")  # No date
        None
        >>> hex_date_to_date("2A5F")  # 10847 days after Jan 1, 2000
        datetime.date(2029, 9, 28)
    """
    # FFFF means "no date" (not specified)
    if hex_str.upper() == "FFFF":
        return None

    try:
        # Convert hex to number of days
        days = int(hex_str, 16)
        # Add to reference date
        return DATE_REFERENCE + timedelta(days=days)
    except ValueError:
        # Invalid hex string
        return None


def parse_header(raw_data: str) -> TwoDocHeader | None:
    """
    Parse the header from raw 2D-DOC barcode data.

    The header structure varies by version:

    Version 01/02 (22 chars):
        DC VV CCCC IIII DDDD SSSS TT
        │  │  │    │    │    │    └── Document type (2)
        │  │  │    │    │    └─────── Signature date (4 hex)
        │  │  │    │    └──────────── Emission date (4 hex)
        │  │  │    └───────────────── Certificate ID (4)
        │  │  └────────────────────── CA ID (4)
        │  └───────────────────────── Version (2)
        └──────────────────────────── Marker "DC" (2)

    Version 03 (24 chars): adds Perimeter (2) after document type
    Version 04 (26 chars): adds Country (2) after perimeter

    Args:
        raw_data: Raw barcode data string

    Returns:
        TwoDocHeader object, or None if parsing fails

    Example:
        >>> header = parse_header("DC03FR000001234512340101")
        >>> header.version
        '03'
        >>> header.document_type
        '01'
    """
    # Minimum check: must start with "DC"
    if not raw_data or len(raw_data) < 4:
        return None

    if not raw_data.startswith(HEADER_MARKER):
        return None

    # Extract version (characters 2-4, i.e., positions 2 and 3)
    version = raw_data[2:4]

    # Validate version
    if version not in HEADER_SIZES:
        return None

    # Check we have enough data for this version's header
    header_size = HEADER_SIZES[version]
    if len(raw_data) < header_size:
        return None

    # Extract common fields (same position in all versions)
    ca_id = raw_data[4:8]           # Certificate Authority ID
    cert_id = raw_data[8:12]        # Certificate ID
    emission_hex = raw_data[12:16]  # Emission date (hex)
    signature_hex = raw_data[16:20] # Signature date (hex)
    document_type = raw_data[20:22] # Document type

    # Convert dates
    emission_date = hex_date_to_date(emission_hex)
    signature_date = hex_date_to_date(signature_hex)

    # Version-specific fields
    perimeter = None
    country = None

    if version in ("03", "04"):
        perimeter = raw_data[22:24]

    if version == "04":
        country = raw_data[24:26]

    return TwoDocHeader(
        raw=raw_data[:header_size],
        version=version,
        ca_id=ca_id,
        cert_id=cert_id,
        emission_date=emission_date,
        signature_date=signature_date,
        document_type=document_type,
        perimeter=perimeter,
        country=country,
    )


def parse_message(message_data: str) -> list[TwoDocField]:
    """
    Parse the message zone into a list of DI+DATA fields.

    Each field is a 2-character identifier (DI) followed by its value. The value
    ends at the first of:
    - GS (ASCII 29): end of a value shorter than its maximum;
    - RS (ASCII 30): the same, and the issuer had to cut the value short;
    - the maximum length of the field: nothing separates it from the next one.

    Args:
        message_data: The message zone string (everything after the header).
            Stops at US (ASCII 31), where the signature starts.

    Returns:
        List of TwoDocField objects

    Example:
        >>> [(f.di, f.value) for f in parse_message("10JEAN DUPONT\x1d247500125PARIS")]
        [('10', 'JEAN DUPONT'), ('24', '75001'), ('25', 'PARIS')]
    """
    message = message_data.split(US, 1)[0]
    fields = []
    pos = 0
    while pos + 2 <= len(message):
        if message[pos] in (GS, RS):
            pos += 1
            continue
        di = message[pos:pos + 2]
        known = FIELDS.get(di, {})
        start = end = pos + 2
        limit = min(len(message), start + known.get("max", len(message)))
        while end < limit and message[end] not in (GS, RS):
            end += 1
        fields.append(TwoDocField(
            di=di,
            value=message[start:end],
            name=known.get("fr", f"Champ {di}"),
            truncated=message[end:end + 1] == RS,
        ))
        pos = end
    return fields


def parse_twod_doc(raw_data: str) -> TwoDocData | None:
    """
    Parse a complete 2D-DOC barcode into structured data.

    This is the main entry point for parsing. It:
    1. Parses the header
    2. Extracts and parses the message zone
    3. Extracts the signature (if present)

    Args:
        raw_data: Complete raw barcode data string

    Returns:
        TwoDocData object with header, fields, and signature,
        or None if parsing fails

    Example:
        >>> data = parse_twod_doc("DC03FR0000012345123401011024750012275001␟signature")
        >>> data.header.document_type
        '01'
        >>> data.postal_code
        '75001'
    """
    # Parse header first
    header = parse_header(raw_data)
    if header is None:
        return None

    # Get header size to find where message starts
    header_size = HEADER_SIZES[header.version]

    # Find message zone (from end of header to US or end of data)
    message_start = header_size
    message_end = raw_data.find(US, message_start)

    if message_end == -1:
        # No US found — message goes to end (no signature)
        message_data = raw_data[message_start:]
        signature_data = None
    else:
        message_data = raw_data[message_start:message_end]
        # The signature follows US and ends at GS: an optional annex (ANTS
        # spec) may come after it, and is not part of the signature.
        signature_data = raw_data[message_end + 1:].split(GS, 1)[0]

    # Parse message fields
    fields = parse_message(message_data)

    # Convert signature to bytes if present (Base32 text in C40 barcodes).
    # latin-1, NOT the default utf-8: the scanner decoded the barcode bytes
    # with latin-1 (a lossless byte<->str mapping), so latin-1 is the only
    # encoding that reproduces the original bytes for any content >= 0x80.
    signature = signature_data.encode("latin-1") if signature_data else None

    return TwoDocData(
        header=header,
        fields=fields,
        signature=signature,
        raw_message=message_data,
    )
