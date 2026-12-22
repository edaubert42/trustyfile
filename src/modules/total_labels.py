"""
The words that name the sums of an invoice: net, VAT, total, amount to pay, discount.

Two modules read these labels: visible_total.py (invoices with an XML) and
invoice_sums.py (invoices without). A word added here is known to both. What
each one does with a label, or with a word it does not know, stays its own rule.

Lower case, "ß" written "ss". A word with an accent is listed without it too:
some fonts lose accents, and invoice_sums removes them all.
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
# a label whose other words are all known. No German here: see invoice_sums.py.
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
