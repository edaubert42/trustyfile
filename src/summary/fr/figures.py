"""
French sentences: figures that must agree: e-invoice, bank statement, payslip, 2D-Doc.
"""

from src.summary.fr.formats import _date_fr, _eur_fr

SENTENCES: dict[str, callable] = {
    "ARITH_XML_CONSISTENT": lambda f: (
        "Les données de facture électronique intégrées au fichier correspondent à la page"
        + (" (total vérifié)" if (f.details or {}).get("total_verified") else "")
        + (" (IBAN vérifié)" if (f.details or {}).get("iban_verified") else "") + "."
    ),
    "ARITH_VISIBLE_TOTALS_MISMATCH": lambda f: (
        f"La facture ne tombe pas juste : {_eur_fr(f.details['net'])} hors taxes plus "
        f"{_eur_fr(f.details['vat'])} de TVA donne {_eur_fr(f.details['expected'])}, mais le "
        f"total affiché est {_eur_fr(f.details['gross'])}."
        if f.details["vat"] else
        f"La facture ne tombe pas juste : elle affiche {_eur_fr(f.details['net'])} hors taxes et un "
        f"total de {_eur_fr(f.details['gross'])}, et aucun montant imprimé n'explique l'écart."
    ),
    "ARITH_VISIBLE_VAT_RATE_MISMATCH": lambda f: (
        f"La TVA est fausse : {str(f.details['rate']).removesuffix('.0').replace('.', ',')} % de {_eur_fr(f.details['net'])} donne "
        f"{_eur_fr(f.details['expected'])}, mais la facture affiche {_eur_fr(f.details['vat'])}."
    ),
    "ARITH_VISIBLE_LINES_MISMATCH": lambda f: (
        f"Les lignes de la facture font {_eur_fr(f.details['lines'])} au total, mais le total "
        f"hors taxes affiché est {_eur_fr(f.details['net'])}."
    ),
    "ARITH_IBAN_MISMATCH": lambda f: (
        f"Les données de facture électronique intégrées au fichier contiennent un compte "
        f"bancaire que la page n'affiche pas (IBAN {', '.join(f.details['hidden_ibans'])}). "
        f"Un logiciel de comptabilité lit ces données, pas la page : vérifiez le compte avant de payer."
        if (f.details or {}).get("hidden_ibans") else
        f"Le compte bancaire indiqué sur la page (IBAN "
        f"{', '.join(f.details.get('visible_ibans', []))}) ne correspond pas au "
        f"compte de paiement des données de facture électronique intégrées "
        f"({', '.join(f.details.get('xml_ibans', []))}) : c'est la signature d'une "
        f"redirection de paiement."
        if f.details else ("Le compte bancaire (IBAN) visible ne correspond pas "
                           "aux données de paiement de la facture électronique intégrée.")
    ),
    "ARITH_XML_INTERNAL_INCONSISTENT": lambda f: (
        f"Les données de la facture électronique intégrée ne sont pas cohérentes : "
        f"base {f.details.get('basis', 0):,.2f} + taxe {f.details.get('tax', 0):,.2f} "
        f"ne correspond pas au total {f.details.get('grand', 0):,.2f}."
        if f.details else "Les totaux de la facture électronique intégrée ne sont pas cohérents."
    ),
    "ARITH_XML_VISIBLE_MISMATCH": lambda f: (
        f"Les données de facture électronique intégrées au fichier demandent {_eur_fr(f.details['due'])}, "
        f"alors que la facture fait {_eur_fr(f.details['grand'])} et que la page n'affiche pas le montant "
        f"le plus élevé. Un logiciel de comptabilité paie le montant de ces données."
        if (f.details or {}).get("due") else
        f"Le total imprimé sur la page ({f.details.get('visible', 0):,.2f}) ne "
        f"correspond à aucun total des données de facture électronique intégrées. "
        f"Les montants visibles et lisibles par machine divergent."
        if f.details else ("Le total imprimé ne correspond pas aux données de "
                           "facture électronique intégrées.")
    ),
    "ARITH_XML_DOC_TYPE_MISMATCH": lambda f: (
        "La page est une facture à payer, mais les données de facture électronique intégrées au fichier "
        "déclarent un avoir : un logiciel de comptabilité enregistrerait l'inverse de ce que dit la page."
    ),
    "ARITH_BANK_TOTALS_MISMATCH": lambda f: (
        f"Le relevé ne tombe pas juste : ses opérations au {'débit' if f.details['side'] == 'debit' else 'crédit'} font "
        f"{_eur_fr(f.details['operations'])}, mais le total affiché est {_eur_fr(f.details['printed'])}."
    ),
    "ARITH_BANK_BALANCE_MISMATCH": lambda f: (
        f"Le relevé ne tombe pas juste : l'ancien solde et les opérations mènent à "
        f"{_eur_fr(f.details['expected'])}, mais le nouveau solde affiché est {_eur_fr(f.details['printed'])}."
    ),
    "CONTENT_AMOUNT_WORDS_MISMATCH": lambda f: (
        f"Le montant écrit en lettres ({_eur_fr(f.details['words'])}) n'est pas celui "
        + (f"écrit en chiffres à côté ({_eur_fr(f.details['figures'])})."
           if f.details['figures'] is not None else "écrit en chiffres : aucun montant du document n'y correspond.")
    ),
    "PAYSLIP_NET_EXCEEDS_GROSS": lambda f: (
        f"Le net avant impôt ({_eur_fr(f.details['net_before_tax'])}) dépasse le salaire "
        f"brut ({_eur_fr(f.details['gross'])})."
    ),
    "PAYSLIP_GROSS_CONTRIB_MISMATCH": lambda f: (
        f"Le salaire brut ({_eur_fr(f.details['gross'])}) moins les cotisations "
        f"({_eur_fr(f.details['contributions'])}) donne {_eur_fr(f.details['expected'])}, mais "
        f"le net avant impôt affiché est {_eur_fr(f.details['net_before_tax'])}."
    ),
    "PAYSLIP_TAXABLE_EXCEEDS_CUMUL": lambda f: (
        f"Le net imposable du mois ({_eur_fr(f.details['taxable_net'])}) dépasse le cumul "
        f"depuis janvier ({_eur_fr(f.details['taxable_cumul'])})."
    ),
    "PAYSLIP_TRANSFER_MISMATCH": lambda f: (
        f"Le bulletin annonce un virement de {_eur_fr(f.details['transfer'])}, mais le net "
        f"payé affiché est {_eur_fr(f.details['net_paid'])}."
    ),
    "PAYSLIP_NET_MISMATCH": lambda f: (
        f"Le bulletin ne tombe pas juste : net avant impôt {_eur_fr(f.details['net_before_tax'])} "
        f"moins prélèvement à la source {_eur_fr(f.details['pas_amount'])} donne "
        f"{_eur_fr(f.details['expected'])}, mais le net payé affiché est {_eur_fr(f.details['net_paid'])}."
        if f.details else "Le net payé du bulletin ne correspond pas à ses autres montants."
    ),
    "PAYSLIP_PAS_RATE_MISMATCH": lambda f: (
        f"Le prélèvement à la source affiché ({_eur_fr(f.details['amount'])}) ne correspond pas "
        f"à sa base {_eur_fr(f.details['base'])} au taux affiché ({_eur_fr(f.details['rate']).rstrip('0').rstrip(',')} %), "
        f"qui donne {_eur_fr(f.details['expected'])}."
        if f.details else "Le prélèvement à la source ne correspond pas à sa base et à son taux."
    ),
    "PAYSLIP_PAID_BEFORE_PERIOD": lambda f: (
        f"Le salaire est indiqué payé le {_date_fr(f.details['payment_date'])}, avant même "
        f"le début de la période de paie ({_date_fr(f.details['period_start'])})."
        if f.details else "La date de paiement précède la période de paie."
    ),
    "TWOD_DOC_FIELD_MISMATCH": lambda f: (
        f"Le code 2D-Doc signé indique {f.details.get('field', 'un champ')} "
        f"= « {f.details.get('expected', '')} », mais le texte visible montre "
        "autre chose : la valeur imprimée a pu être modifiée."
        if f.details else
        "Un champ du code 2D-Doc signé ne correspond pas au texte visible."),
    "TWOD_DOC_CONSISTENT": lambda f: (
        "Tous les champs du code 2D-Doc signé correspondent au texte visible."),
    "TWOD_DOC_SIGNATURE_VALID": lambda f: (
        "La signature cryptographique du code 2D-Doc est valide et ses champs "
        "correspondent au texte visible : les données clés du document sont "
        "authentiques."),
    "TWOD_DOC_SIGNATURE_INVALID": lambda f: (
        "La signature cryptographique du code 2D-Doc est invalide : les "
        "données du code ont été modifiées ou fabriquées."),
    "ARITH_XML_HIDDEN_IBAN": lambda f: (
        f"Les données de facture électronique intégrées au fichier font payer une entreprise française "
        f"sur un compte étranger que la page n'affiche pas (IBAN {(f.details or {}).get('iban', '')}). "
        f"Vérifiez auprès d'elle, par un numéro que vous avez déjà."
    ),
}
