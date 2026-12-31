"""
French sentences: dates, company and bank identifiers, identity documents.
"""

from src.summary.fr.formats import _date_fr
from src.summary.wording import _references_sentence

SENTENCES: dict[str, callable] = {
    "CONTENT_FAR_FUTURE_DATE": lambda f: (
        f"Une date lointaine dans le futur a été trouvée"
        f" ({f.details.get('date', '')})"
        f"{' près de : ' + f.details.get('context', '') if f.details and f.details.get('context') else ''}."
        if f.details else "Une date lointaine dans le futur a été trouvée dans le document."
    ),
    "CONTENT_VERY_OLD_DATE": lambda f: (
        "Une date suspicieusement ancienne (avant 2000) a été trouvée dans le document."
    ),
    "CONTENT_ANACHRONISM_SERVICE": lambda f: (
        "La date de prestation est postérieure à la date de facture, ce qui est incohérent."
    ),
    "CONTENT_ANACHRONISM_DUE": lambda f: (
        "La date d'échéance est antérieure à la date de facture, ce qui est incohérent."
    ),
    "CONTENT_ANACHRONISM_ORDER": lambda f: (
        "La date de commande est postérieure à la date de facture, ce qui est incohérent."
    ),
    "CONTENT_FUTURE_DOCUMENT_DATE": lambda f: (
        "La date du document est dans le futur."
    ),
    "CONTENT_DATE_CREATION_MISMATCH": lambda f: (
        "Le fichier a été créé après la date écrite dedans — en général un "
        "duplicata ou un document retéléchargé plus tard."
        if f.details and f.details.get("direction") == "created_after"
        else "Le fichier a été créé avant la date écrite dedans : c'est "
             "inhabituel, et typique d'une date modifiée."),
    "CONTENT_EXPIRED_DOCUMENT": lambda f: (
        "Le document fait référence à une période de validité déjà expirée."),
    "CONTENT_INVALID_SIRET": lambda f: (
        f"Le numéro SIRET ({f.details.get('siret', 'inconnu')}) a un checksum invalide."
        if f.details else "Un numéro SIRET avec un checksum invalide a été trouvé."
    ),
    "CONTENT_INVALID_SIREN": lambda f: (
        f"Le numéro SIREN ({f.details.get('siren', 'inconnu')}) a un checksum invalide."
        if f.details else "Un numéro SIREN avec un checksum invalide a été trouvé."
    ),
    "CONTENT_INVALID_VAT": lambda f: (
        f"Le numéro de TVA ({f.details.get('vat', 'inconnu')}) est invalide."
        if f.details else "Un numéro de TVA invalide a été trouvé."
    ),
    "CONTENT_SIREN_VAT_MISMATCH": lambda f: (
        "Le numéro SIREN dérivé du numéro de TVA ne correspond pas "
        "au SIREN/SIRET trouvé dans le document."
    ),
    "CONTENT_MISSING_COMPANY_ID": lambda f: (
        "Aucun numéro SIRET, SIREN ou RCS n'a été trouvé, "
        "ce qui est obligatoire sur les factures françaises."
    ),
    "CONTENT_INCONSISTENT_REFERENCES": lambda f: (
        _references_sentence(f.details.get("unique_references"), "fr")
        if f.details else "Des numéros de référence incohérents ont été trouvés."
    ),
    "CONTENT_REFERENCE_DATE_MISMATCH": lambda f: (
        "Le numéro de référence de la facture ne correspond pas à la date de facture."
    ),
    "EXTERNAL_SIRET_NOT_FOUND": lambda f: (
        f"Le numéro SIRET ({f.details.get('siret', 'inconnu')}) n'a pas été trouvé "
        f"dans le registre officiel français."
        if f.details else "Un numéro SIRET n'a pas été trouvé dans le registre officiel."
    ),
    "EXTERNAL_SIREN_NOT_FOUND": lambda f: (
        f"Le numéro SIREN ({f.details.get('siren', 'inconnu')}) n'a pas été trouvé "
        f"dans le registre officiel français."
        if f.details else "Un numéro SIREN n'a pas été trouvé dans le registre officiel."
    ),
    "EXTERNAL_COMPANY_CLOSED": lambda f: (
        f"L'entreprise \"{f.details.get('company_name', 'inconnue')}\" est enregistrée "
        f"comme fermée/inactive"
        + (f" depuis le {_date_fr(f.details['closure_date'])}." if f.details.get("closure_date") else ".")
        if f.details else "L'entreprise est enregistrée comme fermée/inactive."
    ),
    "EXTERNAL_COMPANY_NAME_MISMATCH": lambda f: (
        f"Le nom de l'entreprise dans le document ne correspond pas au registre officiel "
        f"(attendu : \"{f.details.get('name_in_registry', 'inconnu')}\")."
        if f.details else "Le nom de l'entreprise ne correspond pas au registre officiel."
    ),
    "EXTERNAL_VAT_INVALID": lambda f: (
        f"Le numéro de TVA ({f.details.get('vat', 'inconnu')}) est invalide "
        f"selon le système EU VIES."
        if f.details else "Un numéro de TVA est invalide selon EU VIES."
    ),
    "CONTENT_FOREIGN_IBAN_FR_ISSUER": lambda f: (
        f"Une entreprise française demande à être payée uniquement sur un compte étranger (IBAN "
        f"{(f.details or {}).get('iban', '')}). Vérifiez auprès d'elle, par un numéro que vous avez déjà."
    ),
    "CONTENT_INVALID_IBAN": lambda f: (
        f"L'IBAN {f.details['iban']} imprimé sur le document échoue à sa clé de "
        "contrôle (mod 97) — faute de frappe ou numéro de compte inventé."
        if f.details and f.details.get("iban")
        else "Un IBAN imprimé sur le document échoue à sa clé de contrôle."
    ),
    "CONTENT_INVALID_NIR": lambda f: (
        f"Le numéro de sécurité sociale {f.details['nir']} figurant sur le document "
        "échoue à sa clé de contrôle — faute de frappe ou numéro inventé."
        if f.details and f.details.get("nir")
        else "Un numéro de sécurité sociale figurant sur le document échoue à sa clé de contrôle."
    ),
    "EXTERNAL_IBAN_INVALID": lambda f: (
        "Un IBAN imprimé sur le document échoue à sa somme de contrôle — ce "
        "ne peut pas être un compte réel."),
    "EXTERNAL_IBAN_VERIFICATION_FAILED": lambda f: (
        "L'IBAN n'a pas pu être vérifié."),
    # L'erreur brute de l'API (proxy, délai, statut HTTP) reste dans les logs
    # serveur : illisible pour le lecteur, et elle expose des détails internes.
    "EXTERNAL_SIRET_VERIFICATION_FAILED": lambda f: (
        f"Le registre officiel des entreprises n'a pas pu être consulté pour "
        f"vérifier le SIRET {(f.details or {}).get('siret', '')} — cela ne dit "
        f"rien du document ; réessayez plus tard."),
    "EXTERNAL_SIREN_VERIFICATION_FAILED": lambda f: (
        f"Le registre officiel des entreprises n'a pas pu être consulté pour "
        f"vérifier le SIREN {(f.details or {}).get('siren', '')} — cela ne dit "
        f"rien du document ; réessayez plus tard."),
    "EXTERNAL_VAT_VERIFICATION_FAILED": lambda f: (
        f"Le service européen de la TVA (VIES) n'a pas pu être consulté pour "
        f"vérifier le numéro {(f.details or {}).get('vat', '')} — cela ne dit "
        f"rien du document ; réessayez plus tard."),
    "MRZ_DOC_NUMBER_CHECK_FAIL": lambda f: (
        "Le numéro de document échoue à son chiffre de contrôle MRZ — un "
        "document authentique ne peut pas échouer à ce test."),
    "MRZ_DOB_CHECK_FAIL": lambda f: (
        "La date de naissance échoue à son chiffre de contrôle MRZ."),
    "MRZ_DOB_IMPOSSIBLE": lambda f: (
        "La date de naissance encodée dans la MRZ est impossible."),
    "MRZ_EXPIRY_CHECK_FAIL": lambda f: (
        "La date d'expiration échoue à son chiffre de contrôle MRZ."),
    "MRZ_DOCUMENT_EXPIRED": lambda f: (
        "La pièce d'identité est expirée."),
    "MRZ_OPTIONAL_CHECK_FAIL": lambda f: (
        "Le champ optionnel de la MRZ échoue à son chiffre de contrôle."),
    "MRZ_FINAL_CHECK_FAIL": lambda f: (
        "Le chiffre de contrôle global de la MRZ échoue — la zone de lecture "
        "automatique a été altérée ou mal saisie."),
    "MRZ_INVALID_SEX": lambda f: (
        "Le champ sexe de la MRZ contient une valeur invalide."),
    "MRZ_DOC_TYPE_UNEXPECTED": lambda f: (
        "Le code de type de document MRZ ne correspond pas à ce type de pièce."),
    "MRZ_PASSPORT_TYPE_UNUSUAL": lambda f: (
        "Le code de type MRZ du passeport est inhabituel."),
    "MRZ_ISSUER_FORMAT_INVALID": lambda f: (
        "Le code pays émetteur de la MRZ est mal formé."),
    "MRZ_NAME_FORMAT_INVALID": lambda f: (
        "Le champ nom de la MRZ est mal formé."),
    "MRZ_NATIONALITY_FORMAT_INVALID": lambda f: (
        "Le code nationalité de la MRZ est mal formé."),
    "MRZ_DOC_NUMBER_FORMAT_INVALID": lambda f: (
        "Le numéro de document de la MRZ est mal formé."),
    "MRZ_CNI_TYPE_UNEXPECTED": lambda f: (
        "Le code de type MRZ de la carte d'identité française est inattendu."),
    "MRZ_CNI_OPTIONAL2_NOT_EMPTY": lambda f: (
        "Un champ MRZ de la carte d'identité française qui doit rester vide "
        "ne l'est pas."),
    "MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH": lambda f: (
        "Le champ émetteur de la passport card américaine contredit le type "
        "de document."),
    "MRZ_US_VALIDITY_PERIOD_UNEXPECTED": lambda f: (
        "La période de validité du document américain n'est pas la période "
        "standard."),
    "MRZ_VALIDITY_PERIOD_UNUSUAL": lambda f: (
        "La période de validité du document est inhabituelle pour son type."),
}
