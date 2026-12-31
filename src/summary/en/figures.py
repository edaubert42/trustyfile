"""
English sentences: figures that must agree: e-invoice, bank statement, payslip, 2D-Doc.
"""

SENTENCES: dict[str, callable] = {
    "ARITH_XML_CONSISTENT": lambda f: (
        "The e-invoice data embedded in the file matches the visible page"
        + (" (total checked)" if (f.details or {}).get("total_verified") else "")
        + (" (IBAN checked)" if (f.details or {}).get("iban_verified") else "") + "."
    ),
    "ARITH_VISIBLE_TOTALS_MISMATCH": lambda f: (
        f"The invoice does not add up: {f.details['net']:,.2f} before tax plus "
        f"{f.details['vat']:,.2f} of VAT gives {f.details['expected']:,.2f}, but the total "
        f"shown is {f.details['gross']:,.2f}."
        if f.details["vat"] else
        f"The invoice does not add up: it shows {f.details['net']:,.2f} before tax and a total of "
        f"{f.details['gross']:,.2f}, and no amount printed explains the gap."
    ),
    "ARITH_VISIBLE_VAT_RATE_MISMATCH": lambda f: (
        f"The VAT is wrong: {f.details['rate']:g}% of {f.details['net']:,.2f} is "
        f"{f.details['expected']:,.2f}, but the invoice shows {f.details['vat']:,.2f}."
    ),
    "ARITH_VISIBLE_LINES_MISMATCH": lambda f: (
        f"The lines of the invoice add up to {f.details['lines']:,.2f}, but the total before "
        f"tax shown is {f.details['net']:,.2f}."
    ),
    "ARITH_IBAN_MISMATCH": lambda f: (
        f"The e-invoice data embedded in the file names a bank account that the page does "
        f"not show (IBAN {', '.join(f.details['hidden_ibans'])}). Accounting software reads "
        f"the data, not the page: check the account before paying."
        if (f.details or {}).get("hidden_ibans") else
        f"The bank account shown on the page (IBAN "
        f"{', '.join(f.details.get('visible_ibans', []))}) does not match the "
        f"payment account in the document's embedded e-invoice data "
        f"({', '.join(f.details.get('xml_ibans', []))}) — the signature of a "
        f"payment-redirection edit."
        if f.details else ("The visible bank account (IBAN) does not match the "
                           "embedded e-invoice payment data.")
    ),
    "ARITH_XML_INTERNAL_INCONSISTENT": lambda f: (
        f"The embedded e-invoice data does not add up: basis "
        f"{f.details.get('basis', 0):,.2f} + tax {f.details.get('tax', 0):,.2f} "
        f"does not equal the grand total {f.details.get('grand', 0):,.2f}."
        if f.details else "The embedded e-invoice totals do not add up."
    ),
    "ARITH_XML_VISIBLE_MISMATCH": lambda f: (
        f"The e-invoice data embedded in the file asks for {f.details['due']:,.2f}, while the invoice "
        f"comes to {f.details['grand']:,.2f} and the page does not show the higher amount. "
        f"Accounting software pays the amount of the data."
        if (f.details or {}).get("due") else
        f"The total printed on the page ({f.details.get('visible', 0):,.2f}) does "
        f"not match any total in the document's embedded e-invoice data. The "
        f"visible and machine-readable amounts disagree."
        if f.details else ("The printed total does not match the embedded "
                            "e-invoice data.")
    ),
    "ARITH_XML_DOC_TYPE_MISMATCH": lambda f: (
        "The page is an invoice to pay, but the e-invoice data embedded in the file declares a credit "
        "note: accounting software would record the opposite of what the page says."
    ),
    "ARITH_BANK_TOTALS_MISMATCH": lambda f: (
        f"The statement does not add up: its {f.details['side']} operations come to "
        f"{f.details['operations']:,.2f}, but the total shown is {f.details['printed']:,.2f}."
    ),
    "ARITH_BANK_BALANCE_MISMATCH": lambda f: (
        f"The statement does not add up: its opening balance and its operations lead to "
        f"{f.details['expected']:,.2f}, but the closing balance shown is {f.details['printed']:,.2f}."
    ),
    "CONTENT_AMOUNT_WORDS_MISMATCH": lambda f: (
        f"The amount written in words ({f.details['words']:,.2f}) is not the one "
        + (f"in figures next to it ({f.details['figures']:,.2f})."
           if f.details['figures'] is not None else "in figures: no figure in the document matches it.")
    ),
    "PAYSLIP_NET_EXCEEDS_GROSS": lambda f: (
        f"The net before tax ({f.details['net_before_tax']:,.2f}) is higher than the gross "
        f"pay ({f.details['gross']:,.2f})."
    ),
    "PAYSLIP_GROSS_CONTRIB_MISMATCH": lambda f: (
        f"Gross pay ({f.details['gross']:,.2f}) minus contributions "
        f"({f.details['contributions']:,.2f}) gives {f.details['expected']:,.2f}, but the net "
        f"before tax shown is {f.details['net_before_tax']:,.2f}."
    ),
    "PAYSLIP_TAXABLE_EXCEEDS_CUMUL": lambda f: (
        f"The taxable net of the month ({f.details['taxable_net']:,.2f}) is higher than the "
        f"total since January ({f.details['taxable_cumul']:,.2f})."
    ),
    "PAYSLIP_TRANSFER_MISMATCH": lambda f: (
        f"The payslip announces a bank transfer of {f.details['transfer']:,.2f}, but the net "
        f"paid shown is {f.details['net_paid']:,.2f}."
    ),
    "PAYSLIP_NET_MISMATCH": lambda f: (
        f"The payslip does not add up: net before tax {f.details['net_before_tax']:,.2f} "
        f"minus withholding tax {f.details['pas_amount']:,.2f} gives "
        f"{f.details['expected']:,.2f}, but the net paid shown is {f.details['net_paid']:,.2f}."
        if f.details else "The payslip's net paid does not match its other amounts."
    ),
    "PAYSLIP_PAS_RATE_MISMATCH": lambda f: (
        f"The withholding tax shown ({f.details['amount']:,.2f}) does not match its base "
        f"{f.details['base']:,.2f} at the rate shown ({f.details['rate']:g} %), which gives "
        f"{f.details['expected']:,.2f}."
        if f.details else "The withholding tax does not match its base and rate."
    ),
    "PAYSLIP_PAID_BEFORE_PERIOD": lambda f: (
        f"The salary is dated as paid on {f.details['payment_date']}, before the pay "
        f"period even started ({f.details['period_start']})."
        if f.details else "The payment date is before the pay period."
    ),
    "TWOD_DOC_FIELD_MISMATCH": lambda f: (
        f"The signed 2D-Doc barcode says {f.details.get('field', 'a field')} "
        f"= \"{f.details.get('expected', '')}\", but the visible text shows "
        "something else — the printed value may have been edited."
        if f.details else
        "A field in the signed 2D-Doc barcode does not match the visible text."),
    "TWOD_DOC_CONSISTENT": lambda f: (
        "All fields of the signed 2D-Doc barcode match the visible text."),
    "TWOD_DOC_SIGNATURE_VALID": lambda f: (
        "The 2D-Doc barcode's cryptographic signature is valid and its fields "
        "match the visible text: the document's key data is authentic."),
    "TWOD_DOC_SIGNATURE_INVALID": lambda f: (
        "The 2D-Doc barcode's cryptographic signature does not verify: the "
        "barcode data was altered or fabricated."),
    "ARITH_XML_HIDDEN_IBAN": lambda f: (
        f"The e-invoice data embedded in the file has a French company paid on a foreign account "
        f"that the page does not show (IBAN {(f.details or {}).get('iban', '')}). Check it with the "
        f"company, by a number you already have."
    ),
}
