"""The words a French payslip prints, matched on rows without accents, in lower case."""
import re

# --- Labels (matched on accent-stripped, lower-cased lines) --------------------
# Official wording of the 2019 model payslip, plus the common software variants.
BEFORE_TAX_LABELS = ("net a payer avant impot", "net avant impot")
PAS_LABELS = (
    "impot sur le revenu preleve a la source",
    "prelevement a la source",
    "impot preleve a la source",
)

# "Net payé" / "Net à payer" — but NOT the before-tax line, which also starts
# with "net à payer" ("Net à payer avant impôt sur le revenu").
NET_PAID_LABELS = ("net paye", "net a payer")

# The label of a rate, not of the tax: "Taux de prélèvement à la source   5,00".
# "Taux neutre - prélèvement à la source   43,00" names the kind of rate, then prints the tax.
RATE_LABEL = re.compile(r"\btaux (?:(?:[a-z]+ ){0,3}(?:du |de |d'|de l'))?(?:impot|prelevement)\b.*a la source|a la source\W*\btaux\W*$")

# On a contract of two months at most, half a minimum wage is taken off the base before
# the neutral rate, and the full base may be the only one printed.
# shortcut: 624 in 2019, 766 since June 2026: raise the end when half the net minimum wage nears 900.
SHORT_CONTRACT = re.compile(
    r"\b(?:c\.?d\.?d\.?u?|duree determ\w*|contrats? (?:courts?|d'usage|d'engagement|de (?:mission|remplacement))|fin de mission|"
    r"missions? (?:du|n)|ctt|travail temporaire|interim\w*|saisonni\w*|vacataires?|tesa)\b")
SHORT_CONTRACT_CUT = (600, 900)

# The PAS base is, by law, the taxable net ("net imposable" / "net fiscal").
TAXABLE_NET_LABELS = ("net imposable", "net fiscal")

# A year-to-date line is read apart: "Cumul annuel net imposable".
YEAR_TO_DATE_WORDS = ("cumul", "annuel")
TAXABLE_CUMUL_LABELS = (
    "cumul annuel net imposable", "cumul annuel du net imposable", "cumul net imposable",
    "cumul du net imposable", "cumul imposable", "net imposable cumule", "net imposable annuel",
    "cumul annuel net fiscal", "cumul net fiscal",
)
GROSS_LABELS = ("salaire brut", "remuneration brute", "total brut", "brut mensuel")
CONTRIBUTION_LABELS = (
    "total des cotisations salariales", "total cotisations salariales",
    "total des cotisations et contributions salariales",
    "total des retenues salariales", "total retenues salariales",
    "total des charges salariales", "total charges salariales",
)
# One row for the employee's total and the employer's, and nothing to say which is which.
BOTH_TOTALS_LABELS = ("total des cotisations et contributions", "total cotisations et contributions")

# A net this much above the gross cannot come from a rounding or a small line.
NET_OVER_GROSS = 1.05

# Lines between "net before tax" and "net paid" that legitimately change the
# identity: an advance already paid this month, a garnishment, a loan
# repayment... When the payslip mentions one, the net check is skipped: the
# simple identity no longer holds and we cannot read every adjustment.
ADJUSTMENT_WORDS = (
    "acompte", "avance", "saisie", "cession", "opposition", "pret ",
    "regularisation", "retenue sur net",
)

# Meal vouchers, however worded: "Titres restaurant", "Tickets-restaurant",
# "Chèques déjeuner"... Their employee share is taken from the net.
MEAL_VOUCHER_RE = re.compile(r"(?:titre|ticket|cheque)s?[\s-]*(?:restaurant|dejeuner|repas)")

# Money paid on top of the gross, or an earlier month corrected: the net may then
# honestly exceed gross - contributions. Searched anywhere on the payslip.
CORRECTION_WORDS = ("regularisation", "rappel")
ADDITION_WORDS = CORRECTION_WORDS + (
    "frais", "transport", "indemnit", "prime", "rembours", "avantage", "deplacement",
    "panier", "non soumis", "interessement", "participation", "ijss", "subrogation",
    "activite partielle", "teletravail", "mobilite", "forfaitaire", "forfait velo",
)

# Of a childminder: a day or a meal has its own price, and no word of the list above.
CHILDMINDER_WORDS = ("entretien", "repas", "gouter", "kilometr")

# With one of these the net may be higher than what is left after tax: an advance
# handed over, a loan, a refund, a bonus paid apart.
RAISES_NET = ADDITION_WORDS + (
    "avance", "pret ", "kilometr", "vacances", "trop-percu", "trop percu", "navigo", "depense",
)

# Always part of the gross pay, and on many payslips
GROSS_BONUS = re.compile(r"primes? d'(?:anciennete|assiduite)")

# "Versement mobilité", paid to the city, is on most payslips: no money for the
# employee, unlike "versement mobilités durables" or "transport domicile-travail".
EMPLOYER_TRANSPORT_TAX = re.compile(r"versement (?:mobilite|transport)\b(?!\s*(?:durable|domicile|travail|salarie|en commun))")

# Contributions counted apart, which the printed total may or may not include.
CONTRIBUTION_DETAILS = ("csg", "crds", "mutuelle", "prevoyance", "exoneration")

# "Virement de 2 313,14 EUR sur votre compte bancaire": words allowed around the
# amount of the transfer line, on top of reading._FILLER_WORDS.
TRANSFER_LABELS = ("virement",)
TRANSFER_WORDS = frozenset({"bancaire", "votre", "compte", "d", "un", "par", "net", "paye"})

# Part of the pay handed over another way: the transfer is legitimately lower.
OTHER_PAYMENT_WORDS = ("cheque", "especes")
