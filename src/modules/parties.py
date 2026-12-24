"""Whose name or number is it: the issuer's or its customer's?

An invoice names two companies. These helpers read the text around a place of the page
to say which one it speaks of (content: SIRET of the issuer; pades: who signed).
"""

import re

# At the start of its line: "Service client" and "N° client" name nobody, nor does a
# customer number ("Client n° 1042", "Client : C-1042").
_BUYER_LABEL = re.compile(
    r"^[ \t]*(?:client|customer|buyer|acheteur|destinataire|(?:factur|livr|adress)[ée]e?[ \t]+[àa]"
    r"|(?:bill(?:ed)?|invoiced?|sold|ship)[ \t]+to|(?:billing|invoice|shipping|delivery)[ \t]+address"
    r"|adresse[ \t]+de[ \t]+(?:facturation|livraison)|kunde|rechnungsempf[äa]nger|rechnung[ \t]+an"
    r"|rechnungsadresse|lieferadresse)\b"
    r"(?![ \t:-]*(?:(?:n[°º]|(?:no|num[ée]ro|r[ée]f(?:[ée]rence)?|id|code|number)\b)[ \t.:#]*(?:$|[\w./-]*\d)"
    r"|[\w./-]*\d[\w./-]*[ \t]*$))",
    re.IGNORECASE | re.MULTILINE)
# How far under "Client :" its address and its company numbers can go.
_BUYER_BLOCK = 250
# What comes before the value: "N° TVA client : ", which can be on the line above, "Nom du client : ".
_BUYER_FIELD = re.compile(
    r"\b(?:tva|vat|siren|siret)\b[^\n]{0,30}\b(?:client|customer|buyer|acheteur|preneur)\b"
    r"\W{0,10}(?:FR\W?\d\d\W?)?$"
    r"|\b(?:client|customer|buyer|acheteur|preneur)[ \t]*:[ \t]*$", re.IGNORECASE)
# The customer's block ends where the issuer's starts.
_ISSUER_LABEL = re.compile(
    r"^[ \t]*(?:[ée]metteur|vendeur|fournisseur|prestataire|issuer|seller|supplier|vendor"
    r"|verk[äa]ufer|lieferant)\b", re.IGNORECASE | re.MULTILINE)


def is_the_buyers(text: str, place: int) -> bool:
    """True when what is written at `place` is a few lines under a buyer label, or in a buyer field.

    Example:
        "Facturé à :\\nMartin Conseil\\nSIREN 552 081 317" -> True at "Martin" and at "552"
        "Facturé à :\\nMartin Conseil\\nÉmetteur :\\nNovalis" -> False at "Novalis"
    """
    if _BUYER_FIELD.search(text, max(0, place - 80), place):
        return True
    labels = list(_BUYER_LABEL.finditer(text, max(0, place - _BUYER_BLOCK), place))
    return bool(labels) and not _ISSUER_LABEL.search(text, labels[-1].end(), place)
