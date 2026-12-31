"""The fields of a 2D-Doc compared with the visible text of its page."""


import re

from src.modules.twod_doc.income import estimate_income_from_tax
from src.modules.twod_doc.model import ComparisonMatch, TwoDocData, TwoDocVerificationResult
from src.modules.twod_doc.persons import (
    _cut_fields, _find_other_first_names, _holder_identity_comparisons, _person_comparisons,
    find_name_in_pdf)
from src.modules.twod_doc.values import (
    find_amount_in_pdf, find_bic_in_pdf, find_number_in_pdf, find_text_in_pdf, normalize_amount,
)


def verify_2d_doc_against_pdf(
    twod_doc: TwoDocData,
    pdf_text: str,
) -> TwoDocVerificationResult:
    """
    Compare 2D-DOC data against visible PDF text to detect tampering.

    This is the main fraud detection function. It compares each field
    in the 2D-DOC against the visible text in the PDF. If there's a
    mismatch, it could indicate fraud (someone edited the visible text
    but couldn't modify the signed 2D-DOC data).

    Args:
        twod_doc: Parsed 2D-DOC data
        pdf_text: Full text extracted from the PDF

    Returns:
        TwoDocVerificationResult with all comparisons and fraud indicators

    Example:
        >>> result = verify_2d_doc_against_pdf(twod_doc, pdf_text)
        >>> if not result.overall_match:
        ...     print("WARNING: Potential fraud detected!")
        ...     for indicator in result.fraud_indicators:
        ...         print(f"  - {indicator}")
    """
    comparisons = []
    fraud_indicators = []

    # =========================================================================
    # Compare text fields (names, addresses)
    # =========================================================================

    # Name field (DI 10 or 12+13)
    name = twod_doc.beneficiary_name
    if name:
        # The name ends with field 10, or with the surname (13) written after the first name (12).
        found = (find_name_in_pdf(pdf_text, name, cut=bool(_cut_fields(twod_doc) & {"10", "13"}))
                 or _find_other_first_names(twod_doc, pdf_text))
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="10",
            field_name="Nom du bénéficiaire",
            twod_doc_value=name,
            pdf_value=found,
            match=match,
            confidence=0.9 if match else 0.8,  # Names can have variations
        ))
        if not match:
            fraud_indicators.append(
                f"Nom non trouvé dans le PDF: 2D-DOC contient '{name}'"
            )

    # Postal code (DI 24) - exact match required
    postal = twod_doc.postal_code
    if postal:
        found = find_text_in_pdf(pdf_text, postal, normalize=False)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="24",
            field_name="Code postal",
            twod_doc_value=postal,
            pdf_value=found,
            match=match,
            confidence=1.0,  # Postal codes should match exactly
        ))
        if not match:
            fraud_indicators.append(
                f"Code postal non trouvé: 2D-DOC contient '{postal}'"
            )

    # City (DI 25)
    city = twod_doc.city
    if city:
        found = find_text_in_pdf(pdf_text, city)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="25",
            field_name="Ville",
            twod_doc_value=city,
            pdf_value=found,
            match=match,
            confidence=0.9,
        ))
        if not match:
            fraud_indicators.append(
                f"Ville non trouvée: 2D-DOC contient '{city}'"
            )

    # Street address (DI 22)
    street = twod_doc.street_address
    if street:
        found = find_text_in_pdf(pdf_text, street)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="22",
            field_name="Adresse",
            twod_doc_value=street,
            pdf_value=found,
            match=match,
            confidence=0.8,  # Addresses can have variations
        ))

    # =========================================================================
    # Compare amounts (tax documents)
    # =========================================================================

    # Tax amount (DI 4V - Impôt sur le revenu net)
    tax_amount_str = twod_doc.get_field("4V")
    if tax_amount_str:
        tax_amount = normalize_amount(tax_amount_str)
        if tax_amount is not None:
            found = find_amount_in_pdf(pdf_text, tax_amount)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="4V",
                field_name="Impôt sur le revenu",
                twod_doc_value=tax_amount_str,
                pdf_value=found,
                match=match,
                confidence=1.0,  # Amounts should match exactly
            ))
            if not match:
                fraud_indicators.append(
                    f"Montant impôt non trouvé: 2D-DOC contient {tax_amount}€"
                )

    # Withheld amount (DI 4X - Retenue à la source)
    withheld_str = twod_doc.get_field("4X")
    if withheld_str:
        withheld = normalize_amount(withheld_str)
        if withheld is not None:
            found = find_amount_in_pdf(pdf_text, withheld)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="4X",
                field_name="Retenue à la source",
                twod_doc_value=withheld_str,
                pdf_value=found,
                match=match,
                confidence=1.0,
            ))
            if not match:
                fraud_indicators.append(
                    f"Montant retenue non trouvé: 2D-DOC contient {withheld}€"
                )

    # =========================================================================
    # Verify calculated amounts (solde = impôt - retenue)
    # =========================================================================

    if tax_amount_str and withheld_str:
        tax_amount = normalize_amount(tax_amount_str)
        withheld = normalize_amount(withheld_str)
        if tax_amount is not None and withheld is not None:
            # Calculate expected balance
            expected_balance = tax_amount - withheld

            # Search for this balance in the PDF
            found = find_amount_in_pdf(pdf_text, expected_balance)
            match = found is not None

            comparisons.append(ComparisonMatch(
                di="CALC",
                field_name="Solde calculé (4V - 4X)",
                twod_doc_value=f"{expected_balance:.0f}",
                pdf_value=found,
                match=match,
                confidence=0.95,  # Calculated value
                notes=f"Attendu: {tax_amount} - {withheld} = {expected_balance}",
            ))
            if not match:
                fraud_indicators.append(
                    f"Solde calculé ({expected_balance:.0f}€) non trouvé dans le PDF"
                )

    # =========================================================================
    # Critical tax fields (high fraud risk)
    # =========================================================================

    # Revenu fiscal de référence (DI 41) - CRITICAL for social benefits fraud
    # This amount determines eligibility for: CAF, housing aid, scholarships, etc.
    # Lowering it = qualify for more benefits
    rfr_str = twod_doc.get_field("41")
    if rfr_str:
        rfr = normalize_amount(rfr_str)
        if rfr is not None:
            found = find_amount_in_pdf(pdf_text, rfr)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="41",
                field_name="Revenu fiscal de référence",
                twod_doc_value=rfr_str,
                pdf_value=found,
                match=match,
                confidence=1.0,  # Critical field - must match exactly
                notes="Champ critique pour les aides sociales",
            ))
            if not match:
                fraud_indicators.append(
                    f"CRITIQUE: Revenu fiscal de référence ({rfr}€) non trouvé - "
                    f"possible fraude aux aides sociales"
                )

    # Nombre de parts (DI 43) - Affects tax calculation
    # Increasing parts = lower tax rate
    parts_str = twod_doc.get_field("43")
    if parts_str:
        parts = normalize_amount(parts_str)
        if parts is not None:
            # Parts can be decimal (1.5, 2.5, etc.)
            found = find_amount_in_pdf(pdf_text, parts, tolerance=0.001)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="43",
                field_name="Nombre de parts",
                twod_doc_value=parts_str,
                pdf_value=found,
                match=match,
                confidence=1.0,
            ))
            if not match:
                fraud_indicators.append(
                    f"Nombre de parts ({parts}) non trouvé dans le PDF"
                )

    # Numéro fiscal déclarant 1 (DI 47) - Tax ID number
    # Changing this would associate the document with another person
    fiscal_num = twod_doc.get_field("47")
    if fiscal_num:
        found = find_number_in_pdf(pdf_text, fiscal_num)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="47",
            field_name="Numéro fiscal déclarant 1",
            twod_doc_value=fiscal_num,
            pdf_value=found,
            match=match,
            confidence=1.0,
        ))
        if not match:
            fraud_indicators.append(
                f"Numéro fiscal '{fiscal_num}' non trouvé - "
                f"possible usurpation d'identité fiscale"
            )

    # =========================================================================
    # Income consistency check (detect falsified "revenu brut global")
    # =========================================================================
    # The "revenu brut global" is NOT in the 2D-DOC, but we can verify it's
    # plausible by checking against the signed tax amount (4V).
    #
    # Example fraud: Someone shows "revenu = 10,000€" to qualify for social aid,
    # but the signed tax (6,215€) proves their real income is ~43,500€.

    tax_amount_str = twod_doc.get_field("4V")
    parts_str = twod_doc.get_field("43")

    if tax_amount_str:
        tax_amount = normalize_amount(tax_amount_str)
        parts = normalize_amount(parts_str) if parts_str else 1.0

        if tax_amount is not None and parts is not None and parts > 0:
            # Estimate plausible income range from the signed tax amount
            min_income, max_income = estimate_income_from_tax(tax_amount, parts)

            # Search for income-related amounts in the PDF
            # Common labels: "revenu brut global", "revenu imposable", "revenu net"
            import re

            # Find all amounts in the PDF that could be income figures
            # (typically 4-6 digit numbers, could be the falsified income)
            income_pattern = r'\d{1,3}(?:[\s\u00a0]\d{3})*(?:[.,]\d{2})?'
            potential_incomes = []

            for match in re.finditer(income_pattern, pdf_text):
                amount_str = match.group()
                amount = normalize_amount(amount_str)
                if amount is not None and 1000 <= amount <= 500000:
                    # Check context — is this near income-related keywords?
                    start = max(0, match.start() - 50)
                    end = min(len(pdf_text), match.end() + 20)
                    context = pdf_text[start:end].lower()

                    income_keywords = [
                        'revenu brut', 'revenu imposable', 'revenu net',
                        'revenu fiscal', 'revenu global', 'revenus',
                        'net imposable', 'brut global'
                    ]

                    if any(kw in context for kw in income_keywords):
                        potential_incomes.append((amount, amount_str, context.strip()))

            # Check if any found income is suspiciously outside the plausible range
            for income, income_str, context in potential_incomes:
                if income < min_income * 0.5:  # Way too low
                    comparisons.append(ComparisonMatch(
                        di="INCOME_CHECK",
                        field_name="Cohérence revenu/impôt",
                        twod_doc_value=f"Impôt {tax_amount}€ → revenu estimé {min_income:.0f}-{max_income:.0f}€",
                        pdf_value=income_str,
                        match=False,
                        confidence=0.85,
                        notes=f"Revenu affiché ({income:.0f}€) incohérent avec impôt signé ({tax_amount}€)",
                    ))
                    fraud_indicators.append(
                        f"CRITIQUE: Revenu affiché ({income:.0f}€) incohérent avec impôt signé ({tax_amount}€). "
                        f"L'impôt de {tax_amount}€ correspond à un revenu d'environ {min_income:.0f}-{max_income:.0f}€"
                    )
                    break  # Only flag once
                elif income > max_income * 2:  # Way too high (less common fraud)
                    comparisons.append(ComparisonMatch(
                        di="INCOME_CHECK",
                        field_name="Cohérence revenu/impôt",
                        twod_doc_value=f"Impôt {tax_amount}€ → revenu estimé {min_income:.0f}-{max_income:.0f}€",
                        pdf_value=income_str,
                        match=False,
                        confidence=0.75,
                        notes=f"Revenu affiché ({income:.0f}€) semble trop élevé pour l'impôt signé ({tax_amount}€)",
                    ))
            else:
                # No suspicious income found — add a positive note
                if potential_incomes:
                    # Check if found incomes are in plausible range
                    plausible = [inc for inc, _, _ in potential_incomes
                                 if min_income * 0.5 <= inc <= max_income * 2]
                    if plausible:
                        comparisons.append(ComparisonMatch(
                            di="INCOME_CHECK",
                            field_name="Cohérence revenu/impôt",
                            twod_doc_value=f"Impôt {tax_amount}€ → revenu estimé {min_income:.0f}-{max_income:.0f}€",
                            pdf_value=f"{plausible[0]:.0f}€",
                            match=True,
                            confidence=0.85,
                            notes=f"Revenu affiché cohérent avec l'impôt signé",
                        ))

    # Numéro fiscal déclarant 2 (DI 49) - For couples
    fiscal_num_2 = twod_doc.get_field("49")
    if fiscal_num_2:
        found = find_number_in_pdf(pdf_text, fiscal_num_2)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="49",
            field_name="Numéro fiscal déclarant 2",
            twod_doc_value=fiscal_num_2,
            pdf_value=found,
            match=match,
            confidence=1.0,
        ))
        if not match:
            fraud_indicators.append(
                f"Numéro fiscal déclarant 2 '{fiscal_num_2}' non trouvé"
            )

    # =========================================================================
    # Invoice fields (for factures)
    # =========================================================================

    # Invoice number (DI 18)
    invoice_num = twod_doc.invoice_number
    if invoice_num:
        found = find_number_in_pdf(pdf_text, invoice_num)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="18",
            field_name="Numéro de facture",
            twod_doc_value=invoice_num,
            pdf_value=found,
            match=match,
            confidence=1.0,
        ))
        if not match:
            fraud_indicators.append(
                f"Numéro de facture non trouvé: 2D-DOC contient '{invoice_num}'"
            )

    # Invoice amount (DI 1D)
    invoice_amount_str = twod_doc.invoice_amount
    if invoice_amount_str:
        invoice_amount = normalize_amount(invoice_amount_str)
        if invoice_amount is not None:
            found = find_amount_in_pdf(pdf_text, invoice_amount)
            match = found is not None
            comparisons.append(ComparisonMatch(
                di="1D",
                field_name="Montant facture",
                twod_doc_value=invoice_amount_str,
                pdf_value=found,
                match=match,
                confidence=1.0,
            ))
            if not match:
                fraud_indicators.append(
                    f"Montant facture non trouvé: 2D-DOC contient {invoice_amount}€"
                )

    # =========================================================================
    # Bank details (DI 31 IBAN, DI 32 BIC) — the payment-redirection fields
    # =========================================================================
    # These were in the DI registry from day one but never compared — the
    # exact gap a "fraude au faux RIB" walks through: edit the visible IBAN
    # on a genuine invoice, keep every other barcode-covered field intact.
    # IBAN/BIC print with arbitrary spacing, so both sides are compared
    # de-spaced and upper-cased.
    # NOTE: `re` must be imported HERE: an `import re` higher in this
    # function sits inside a conditional branch, which makes the name
    # function-local and unbound whenever that branch is skipped.
    import re
    iban = twod_doc.get_field("31")
    if iban:
        iban_norm = re.sub(r"\s+", "", iban).upper()
        text_norm = re.sub(r"\s+", "", pdf_text).upper()
        match = bool(iban_norm) and iban_norm in text_norm
        comparisons.append(ComparisonMatch(
            di="31",
            field_name="IBAN",
            twod_doc_value=iban,
            pdf_value=iban if match else None,
            match=match,
            confidence=1.0,
            notes="compared space-insensitively",
        ))
        if not match:
            fraud_indicators.append(
                f"IBAN non trouvé: le 2D-DOC contient '{iban}' mais le texte "
                "visible affiche d'autres coordonnées bancaires"
            )

    bic = twod_doc.get_field("32")
    if bic:
        found = find_bic_in_pdf(pdf_text, bic)
        match = found is not None
        comparisons.append(ComparisonMatch(
            di="32",
            field_name="BIC",
            twod_doc_value=bic,
            pdf_value=found,
            match=match,
            confidence=1.0,
            notes="with or without its branch code",
        ))
        if not match:
            fraud_indicators.append(
                f"BIC non trouvé: 2D-DOC contient '{bic}'"
            )

    # =========================================================================
    # Determine overall result
    # =========================================================================

    # =========================================================================
    # Other persons named (account holder, taxpayers, recipients), then the
    # holder's identity (driving-licence record and other personal records)
    # =========================================================================
    for c in _person_comparisons(twod_doc, pdf_text) + _holder_identity_comparisons(twod_doc, pdf_text):
        comparisons.append(c)
        if not c.match:
            fraud_indicators.append(
                f"{c.field_name} non trouvé: 2D-DOC contient '{c.twod_doc_value}'"
            )

    overall_match = all(c.match for c in comparisons) if comparisons else True

    return TwoDocVerificationResult(
        twod_doc=twod_doc,
        comparisons=comparisons,
        overall_match=overall_match,
        fraud_indicators=fraud_indicators,
    )
