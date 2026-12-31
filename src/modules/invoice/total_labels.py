"""
The words that name the sums of an invoice: net, VAT, total, amount to pay, discount.

Two modules read these labels: visible_total.py (invoices with an XML) and
invoice/reading.py (all invoices). A word added here is known to both. What
each one does with a label, or with a word it does not know, stays its own rule.

Lower case, "ß" written "ss". A word with an accent is listed without it too:
some fonts lose accents, and invoice/reading.py removes them all.
"""

# --- Whole labels, looked for inside a line -----------------------------------

# These say nothing about WHICH total: "Total commande" may be another one.
BARE_TOTAL_LABELS = ("total", "montant total")
GRAND_TOTAL_LABELS = (
    "total ttc", "montant ttc", "total à payer", "total a payer", "net à payer",
    "net a payer", "amount due", "grand total", "gesamtbetrag", "bruttobetrag",
)
NET_LABELS = (
    "total ht", "montant ht", "sous-total", "sous total", "subtotal",
    "net amount", "nettobetrag", "zwischensumme",
)

# --- Single words, for a label read word by word ------------------------------

# "sous" is half of "sous-total", "hors" of "hors taxes": they name a net only in
# a label whose other words are all known. Other languages: see SAME_WORDS.
NET_WORDS = frozenset({"ht", "hors", "excl", "excluding", "subtotal", "sous"})
VAT_NAMES = frozenset({"tva", "vat", "mwst", "ust"})
VAT_WORDS = VAT_NAMES | {
    "tax", "taxe", "taxes", "mehrwertsteuer", "umsatzsteuer", "steuer", "steuern",
}
TAX_INCLUDED_WORDS = frozenset({
    "ttc", "with", "avec", "incl", "inc", "inkl", "including", "included",
    "compris", "comprise", "comprises", "inclus", "incluse", "incluses",
    "mit", "inklusive", "enthält", "enthalt", "enthalten", "einschliesslich", "einschl", "brutto",
})
DUE_WORDS = frozenset({"payer", "régler", "regler", "due", "payable"})
DISCOUNT_WORDS = frozenset({
    "remise", "remises", "rabais", "ristourne", "ristournes", "escompte", "escomptes",
    "discount", "discounts",
})

# --- Words of other countries, for the invoice package ----------------------------

# Each one with the word above that means the same: Belgium (in French), Germany,
# Spain, Italy, the Netherlands. No accents.
SAME_WORDS = {
    "htva": "ht", "tvac": "ttc",
    "summe": "total", "gesamt": "total", "gesamtsumme": "total", "gesamtbetrag": "total", "endbetrag": "total",
    "endsumme": "total", "rechnungssumme": "total", "rechnungsbetrag": "total", "rechnungsendbetrag": "total",
    "betrag": "montant", "ohne": "hors", "exkl": "hors", "netto": "ht", "nettobetrag": "ht", "nettosumme": "ht",
    "gesamtnetto": "ht", "zwischensumme": "subtotal", "bruttobetrag": "ttc", "bruttosumme": "ttc",
    "gesamtbrutto": "ttc", "steuerbetrag": "tva", "zu": "a", "in": "en", "zahlender": "payer", "zahlbetrag": "payer",
    "iva": "tva", "imposta": "tva", "cuota": "montant", "imponible": "ht", "imponibile": "ht", "totale": "total", "importe": "montant",
    "importo": "montant", "factura": "facture", "fattura": "facture", "pagar": "payer", "da": "a", "pagare": "payer",
    "btw": "tva", "subtotaal": "subtotal", "totaal": "total", "bedrag": "montant", "betalen": "payer", "te": "a",
}
