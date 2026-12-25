"""The income a signed tax amount allows."""


def estimate_income_from_tax(tax_amount: float, parts: float = 1.0) -> tuple[float, float]:
    """
    Estimate a plausible income range given a tax amount.

    Uses the French progressive tax brackets (2024 rates for 2023 income).
    Returns a (min, max) range of plausible "revenu fiscal de référence".

    This is an approximation — the real calculation is more complex
    (décote, réductions, crédits d'impôt, etc.), but it gives us a
    sanity check to detect obvious fraud.

    Args:
        tax_amount: The signed tax amount from 2D-DOC (field 4V)
        parts: Number of household shares (field 43), default 1.0

    Returns:
        Tuple of (minimum_income, maximum_income) that could produce this tax

    Example:
        >>> estimate_income_from_tax(6215, parts=1)
        (32624, 54373)  # Rounded
    """
    # French 2024 tax brackets (revenus 2024) — per part
    # These are the marginal rates applied to income slices
    BRACKETS = [
        (11497, 0.00),   # 0% up to 11,497€
        (29315, 0.11),   # 11% from 11,498€ to 29,315€
        (83823, 0.30),   # 30% from 29,316€ to 83,823€
        (180294, 0.41),  # 41% from 83,824€ to 180,294€
        (float('inf'), 0.45),  # 45% above 180,294€
    ]

    # Tax per part
    tax_per_part = tax_amount / parts

    # If tax is 0 or negative, income could be anything up to first bracket
    if tax_per_part <= 0:
        return (0, BRACKETS[0][0] * parts)

    # Calculate cumulative tax at each bracket boundary
    cumulative_tax = 0
    prev_limit = 0

    for limit, rate in BRACKETS:
        if rate == 0:
            prev_limit = limit
            continue

        # Tax for this bracket (if fully used)
        bracket_tax = (limit - prev_limit) * rate

        if cumulative_tax + bracket_tax >= tax_per_part:
            # Tax falls within this bracket
            # Solve: cumulative + (income - prev_limit) * rate = tax_per_part
            income_in_bracket = (tax_per_part - cumulative_tax) / rate
            estimated_income = (prev_limit + income_in_bracket) * parts

            # Return a range (±20% to account for deductions, décote, etc.)
            margin = 0.25
            return (estimated_income * (1 - margin), estimated_income * (1 + margin))

        cumulative_tax += bracket_tax
        prev_limit = limit

    # Very high income (top bracket)
    return (177106 * parts, float('inf'))
