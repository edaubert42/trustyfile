"""Parse a fake 2D-Doc and print it: python -m src.modules.twod_doc"""


from src.modules.twod_doc import GS, US, document_type_name, parse_twod_doc


if __name__ == "__main__":
    # Build a fake 2D-DOC for testing (version 03, type 01 = facture)
    #
    # Structure:
    # - Header (24 chars for v03)
    # - Message: DI+DATA pairs separated by GS
    # - US + Signature

    # Header: DC + 03 + FR00 + 0001 + 2345 + 2345 + 01 + 01
    header = "DC03FR0000012345234501" + "01"  # 24 chars

    # Message zone with sample fields:
    # - 10: Name (variable) -> "JEAN DUPONT" + GS
    # - 22: Street (variable) -> "123 RUE DE PARIS" + GS
    # - 24: Postal code (fixed 5) -> "75001" (no GS needed)
    # - 25: City (variable) -> "PARIS" + GS
    # - 18: Invoice number (variable) -> "FAC-2024-001"
    message = (
        "10" + "JEAN DUPONT" + GS +
        "22" + "123 RUE DE PARIS" + GS +
        "24" + "75001" +  # Fixed length, no GS
        "25" + "PARIS" + GS +
        "18" + "FAC-2024-001"
    )

    # Fake signature (in real 2D-DOC this would be Base32-encoded ECDSA)
    signature = "FAKESIGNATURE123"

    # Complete 2D-DOC
    test_data = header + message + US + signature

    print("=" * 60)
    print("TEST: Parsing fake 2D-DOC")
    print("=" * 60)
    print(f"Raw data ({len(test_data)} chars):")
    print(f"  Header: {test_data[:24]}")
    print(f"  Message: {repr(test_data[24:test_data.find(US)])}")
    print()

    # Parse it
    result = parse_twod_doc(test_data)

    if result:
        print("HEADER:")
        print(f"  Version: {result.header.version}")
        print(f"  Document type: {result.header.document_type} ({document_type_name(result.header)})")
        print(f"  Emission date: {result.header.emission_date}")
        print(f"  Perimeter: {result.header.perimeter}")
        print()

        print("FIELDS:")
        for f in result.fields:
            print(f"  [{f.di}] {f.name}: {f.value}")
        print()

        print("CONVENIENCE ACCESSORS:")
        print(f"  Name: {result.beneficiary_name}")
        print(f"  Street: {result.street_address}")
        print(f"  Postal code: {result.postal_code}")
        print(f"  City: {result.city}")
        print(f"  Invoice #: {result.invoice_number}")
        print()

        print(f"SIGNATURE: {result.signature}")
    else:
        print("Failed to parse 2D-DOC")
