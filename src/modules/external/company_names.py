"""
Is it the same company? Its name on the document and in the registry.
"""

import re


def normalize_company_name(name: str) -> str:
    """
    Normalize a company name for comparison.

    Removes common variations like:
    - Legal form suffixes (SA, SAS, SARL, etc.)
    - Punctuation and extra spaces
    - Case differences

    Args:
        name: Company name

    Returns:
        Normalized name for comparison
    """
    if not name:
        return ""

    name = name.upper()

    # Remove legal form suffixes
    legal_forms = [
        r"\bSA\b", r"\bSAS\b", r"\bSARL\b", r"\bEURL\b",
        r"\bSNC\b", r"\bSCI\b", r"\bSCOP\b", r"\bSEL\b",
        r"\bGIE\b", r"\bSE\b", r"\bSCA\b",
    ]
    for form in legal_forms:
        name = re.sub(form, "", name)

    # Remove punctuation
    name = re.sub(r"[^\w\s]", "", name)

    # Normalize whitespace
    name = " ".join(name.split())

    return name.strip()


def company_names_match(name1: str, name2: str, threshold: float = 0.8) -> bool:
    """
    Check if two company names match, allowing for minor variations.

    Uses a simple similarity check based on common words.

    Args:
        name1: First company name
        name2: Second company name
        threshold: Minimum similarity score (0.0 to 1.0)

    Returns:
        True if names are similar enough
    """
    n1 = normalize_company_name(name1)
    n2 = normalize_company_name(name2)

    if not n1 or not n2:
        return False

    # Exact match after normalization
    if n1 == n2:
        return True

    # Check word overlap
    words1 = set(n1.split())
    words2 = set(n2.split())

    if not words1 or not words2:
        return False

    # Calculate Jaccard similarity
    intersection = len(words1 & words2)
    union = len(words1 | words2)

    similarity = intersection / union if union > 0 else 0

    return similarity >= threshold
