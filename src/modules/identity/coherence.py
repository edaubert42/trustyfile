"""
Do the fields of an MRZ agree with each other? Kind of document, country, name, length of validity.
"""

import re

from src.models import Flag

# La Passport Card américaine est un document TD1 dont le préfixe de type
# est "IP" (I = Identity document, P = Passport — convention propre aux USA).
# Tous les autres pays TD1 utilisent "I" ou "A" seul (ex : "IR" pour la France,
# "ID" pour l'Allemagne). "IP" est donc un identifiant quasi-unique pour ce document.
US_PASSPORT_CARD_PREFIX = "IP"   # Préfixe TD1 exclusif à la Passport Card américaine

# Code ICAO 3 lettres pour les États-Unis
US_ISSUER_CODE = "USA"

# Durées de validité légales des passeports et Passport Cards US (loi fédérale) :
#   - Titulaires de 16 ans et plus à la date de délivrance → 10 ans
#   - Titulaires de moins de 16 ans à la date de délivrance → 5 ans
US_PASSPORT_VALIDITY_ADULT = 10  # ans, pour les adultes (âge ≥ 16 à la délivrance)
US_PASSPORT_VALIDITY_MINOR = 5   # ans, pour les mineurs (âge < 16 à la délivrance)


def _check_mrz_coherence(
    mrz_lines: list[str],
    fields: dict,
    issuance_date: str | None = None,
) -> tuple[list[Flag], dict]:
    """
    Vérifie la cohérence des champs MRZ entre eux (cross-field validation).

    Contrairement aux checksums ICAO (inutilisables sur OCR), ces vérifications
    sont robustes aux petites erreurs OCR : elles portent sur des formats larges
    (3 lettres pour le pays) et des plages raisonnables (1-20 ans de validité).

    Vérifications effectuées :
    - Type de document : TD3 → ligne1[0] doit être 'P' ; TD1 → ligne1[0:2] doit être 'I' ou 'A'
    - Code pays émetteur : 3 lettres majuscules A-Z (pas de chiffres)
    - Nationalité : idem
    - Numéro de document : uniquement [A-Z0-9], pas de '<' au milieu
    - Période de validité : expiry.year - issuance_date.year doit être dans [1, 20]
      (uniquement si issuance_date est fourni — sinon pas de flag)
    - Format du nom : la ligne de nom doit contenir '<<' (séparateur nom/prénom)

    Génère uniquement des flags LOW ou MEDIUM (jamais HIGH/CRITICAL) car l'OCR
    peut introduire des erreurs qui invalideraient des documents authentiques.

    Args:
        mrz_lines: 2 lignes (TD3) ou 3 lignes (TD1) de la MRZ
        fields: Champs déjà extraits par _validate_mrz_structure_only()
        issuance_date: Date de délivrance au format ISO "YYYY-MM-DD", ou None.
            Si fournie, utilisée pour calculer la durée de validité (expiry - issuance).
            Si None, la vérification de validité est ignorée (pas de faux positif).

    Returns:
        Tuple (liste de flags LOW/MEDIUM, dict de résultats de cohérence)

    Example:
        >>> flags, coherence = _check_mrz_coherence(mrz_lines, fields, "2021-08-09")
        >>> coherence["doc_type_valid"]
        True
        >>> coherence["validity_period_years"]
        10  # expiry 2031 - issuance 2021 = 10 ans ✓
    """
    flags: list[Flag] = []
    coherence: dict = {}

    mrz_format = fields.get("mrz_format", "")
    is_td3 = mrz_format == "TD3"

    # --- Extraction des champs bruts depuis les lignes MRZ ---
    line1 = mrz_lines[0]

    if is_td3:
        # TD3 : ligne1[0:2] = type doc (ex. "P<", "PO", "PD"), ligne1[2:5] = pays émetteur
        doc_type_prefix = line1[0:2] if len(line1) >= 2 else (line1[0] if line1 else "")
        issuer = line1[2:5] if len(line1) >= 5 else ""
        name_field = line1[5:] if len(line1) > 5 else ""
    else:
        # TD1 : ligne1[0:2] = type doc, ligne1[2:5] = pays émetteur
        doc_type_prefix = line1[0:2] if len(line1) >= 2 else ""
        issuer = line1[2:5] if len(line1) >= 5 else ""
        # Pour TD1 : le nom est sur la ligne 3
        name_field = mrz_lines[2] if len(mrz_lines) >= 3 else ""

    nationality = fields.get("nationality", "")
    doc_number = fields.get("doc_number", "")

    coherence["doc_type_prefix"] = doc_type_prefix
    coherence["issuer"] = issuer

    # --- Vérification 1 : type de document ---
    if is_td3:
        # Passeport TD3 : le premier caractère doit être 'P'
        # Le second caractère qualifie le type : '<' = standard, 'O' = officiel, 'D' = diplomatique
        doc_type_valid = doc_type_prefix[0:1] == "P"
        coherence["doc_type_valid"] = doc_type_valid
        if not doc_type_valid:
            flags.append(Flag(
                severity="low",
                code="MRZ_DOC_TYPE_UNEXPECTED",
                message=(
                    f"MRZ TD3 : préfixe type document inattendu ('{doc_type_prefix}', attendu 'P<') "
                    f"— possible erreur OCR"
                ),
                details={"found": doc_type_prefix, "expected": "P<"},
            ))
        else:
            # Vérification du second caractère : doit être '<', 'O', ou 'D' (ICAO 9303)
            second_char = doc_type_prefix[1:2] if len(doc_type_prefix) >= 2 else ""
            if second_char and second_char not in ("<", "O", "D"):
                flags.append(Flag(
                    severity="low",
                    code="MRZ_PASSPORT_TYPE_UNUSUAL",
                    message=(
                        f"MRZ passeport : second caractère inhabituel ('{doc_type_prefix}', attendu 'P<') "
                        f"— possible erreur OCR ou passeport diplomatique"
                    ),
                    details={"doc_type_found": doc_type_prefix},
                ))
    else:
        # Carte TD1 : les deux premiers caractères doivent être 'I' ou 'A' (selon le pays)
        doc_type_valid = doc_type_prefix[0:1] in ("I", "A") if doc_type_prefix else False
        coherence["doc_type_valid"] = doc_type_valid
        if not doc_type_valid:
            flags.append(Flag(
                severity="low",
                code="MRZ_DOC_TYPE_UNEXPECTED",
                message=(
                    f"MRZ TD1 : préfixe type document inattendu ('{doc_type_prefix}', attendu 'I' ou 'A') "
                    f"— possible erreur OCR"
                ),
                details={"found": doc_type_prefix, "expected": "I ou A"},
            ))

    # --- Vérification 2 : format code pays émetteur (3 lettres A-Z) ---
    issuer_clean = issuer.replace("<", "")
    issuer_format_valid = bool(issuer_clean) and re.match(r'^[A-Z]{1,3}$', issuer_clean) is not None
    coherence["issuer_format_valid"] = issuer_format_valid
    if not issuer_format_valid and issuer_clean:
        flags.append(Flag(
            severity="medium",
            code="MRZ_ISSUER_FORMAT_INVALID",
            message=(
                f"MRZ : code pays émetteur invalide ('{issuer_clean}' — doit être 1-3 lettres A-Z) "
                f"— possible chiffre mal lu par OCR"
            ),
            details={"issuer_found": issuer_clean},
        ))

    # --- Cas particulier : US Passport Card (préfixe "IP") ---
    # La Passport Card américaine est le seul document TD1 standard à utiliser
    # le préfixe "IP". Si on le détecte, on :
    #   1. Enrichit le dict coherence avec le sous-type exact (pour l'affichage UI)
    #   2. Vérifie que l'émetteur est bien "USA" — si ce n'est pas le cas, c'est
    #      soit un document frauduleux, soit une erreur OCR grave → flag HIGH
    # Note : issuer_clean est maintenant défini (Vérification 2 ci-dessus)
    if not is_td3 and doc_type_prefix == US_PASSPORT_CARD_PREFIX:
        coherence["document_subtype"] = "US Passport Card"
        if issuer_clean != US_ISSUER_CODE:
            flags.append(Flag(
                severity="high",
                code="MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH",
                message=(
                    f"US Passport Card détectée (préfixe 'IP') mais l'émetteur est "
                    f"'{issuer_clean}' au lieu de 'USA' — incohérence suspecte"
                ),
                details={"expected_issuer": US_ISSUER_CODE, "found_issuer": issuer_clean},
            ))

    # --- Vérification spécifique CNI française (issuer = "FRA") ---
    if not is_td3 and issuer_clean == "FRA":
        # Fix 2 : pour une CNI française, le préfixe type doit être "IR" (norme ICAO + règle française)
        if doc_type_valid and doc_type_prefix != "IR":
            flags.append(Flag(
                severity="low",
                code="MRZ_CNI_TYPE_UNEXPECTED",
                message=(
                    f"CNI française : préfixe type inattendu ('{doc_type_prefix}', attendu 'IR') "
                    f"— possible erreur OCR"
                ),
                details={"found": doc_type_prefix, "expected": "IR", "issuer": "FRA"},
            ))

        # Fix 3 : pour une CNI française, le champ optionnel 2 (line2[18:29]) doit être tout '<'
        if len(mrz_lines) >= 2:
            line2_local = mrz_lines[1]
            if len(line2_local) >= 29:
                optional2 = line2_local[18:29]
                if optional2 and optional2 != "<" * len(optional2):
                    flags.append(Flag(
                        severity="low",
                        code="MRZ_CNI_OPTIONAL2_NOT_EMPTY",
                        message=(
                            f"CNI française : champ optionnel 2 non vide ('{optional2}') "
                            f"— devrait être '<' selon la norme"
                        ),
                        details={"optional2_found": optional2},
                    ))

    # --- Vérification spécifique documents US (passeport et Passport Card) ---
    # La loi fédérale américaine fixe des durées de validité précises selon l'âge
    # du titulaire à la date de délivrance :
    #   - Adulte (≥ 16 ans) → 10 ans
    #   - Mineur (< 16 ans) → 5 ans
    #
    # On peut calculer cette durée si on dispose de issuance_date (date de délivrance).
    # Sans elle, on ne flag rien pour éviter les faux positifs.
    #
    # Pourquoi HIGH n'est pas utilisé ici ?
    # La date de délivrance vient d'un OCR qui peut se tromper → on reste en LOW.
    if issuer_clean == US_ISSUER_CODE:
        # Note : la clé dans fields est "date_of_birth" (posée par _validate_mrz_structure_only)
        # et "expiry_date" (idem) — on lit directement ici car expiry_str n'est pas encore déclaré
        dob_str = fields.get("date_of_birth")
        us_expiry_str = fields.get("expiry_date")
        if issuance_date and dob_str and us_expiry_str:
            try:
                from datetime import date as _date
                dob = _date.fromisoformat(dob_str)
                issuance = _date.fromisoformat(issuance_date)
                expiry_us = _date.fromisoformat(us_expiry_str)

                # Âge du titulaire à la date de délivrance (en années, approximatif)
                age_at_issuance = (issuance - dob).days / 365.25

                # Durée légale attendue selon l'âge
                expected_years = (
                    US_PASSPORT_VALIDITY_MINOR if age_at_issuance < 16
                    else US_PASSPORT_VALIDITY_ADULT
                )

                # Durée réelle mesurée (expiration - délivrance)
                actual_years = (expiry_us - issuance).days / 365.25

                # Tolérance de ±1.5 an pour absorber les dates arrondies au mois
                if abs(actual_years - expected_years) > 1.5:
                    flags.append(Flag(
                        severity="low",
                        code="MRZ_US_VALIDITY_PERIOD_UNEXPECTED",
                        message=(
                            f"Document US : durée de validité inhabituelle "
                            f"({actual_years:.1f} ans) — attendu {expected_years} ans "
                            f"pour un titulaire de {age_at_issuance:.0f} ans à la délivrance"
                        ),
                        details={
                            "actual_years": round(actual_years, 1),
                            "expected_years": expected_years,
                            "age_at_issuance": round(age_at_issuance, 1),
                            "issuance_date": issuance_date,
                            "expiry_date": us_expiry_str,
                        },
                    ))
            except (ValueError, TypeError):
                pass  # Dates non parsables → déjà signalé ailleurs

    # --- Vérification 3 : format nationalité ---
    nat_format_valid = (
        not nationality or  # Champ vide = pas de données → pas d'erreur
        bool(re.match(r'^[A-Z]{1,3}$', nationality))
    )
    coherence["nationality_format_valid"] = nat_format_valid
    if not nat_format_valid:
        flags.append(Flag(
            severity="low",
            code="MRZ_NATIONALITY_FORMAT_INVALID",
            message=(
                f"MRZ : code nationalité invalide ('{nationality}' — doit être 1-3 lettres A-Z) "
                f"— possible erreur OCR"
            ),
            details={"nationality_found": nationality},
        ))

    # --- Vérification 4 : format numéro de document ---
    # Le numéro ne doit contenir que [A-Z0-9], pas de '<' au milieu
    # (sauf si c'est entièrement des '<', ce qui signifie champ vide)
    doc_number_format_valid = True
    if doc_number and doc_number != "<" * len(doc_number):
        # Contient des données réelles → vérifier qu'il n'y a que [A-Z0-9]
        doc_number_format_valid = bool(re.match(r'^[A-Z0-9]+$', doc_number))
        if not doc_number_format_valid:
            flags.append(Flag(
                severity="low",
                code="MRZ_DOC_NUMBER_FORMAT_INVALID",
                message=(
                    f"MRZ : numéro de document contient des caractères invalides "
                    f"('{doc_number}' — attendu [A-Z0-9]) — probable erreur OCR"
                ),
                details={"doc_number_found": doc_number},
            ))
    coherence["doc_number_format_valid"] = doc_number_format_valid

    # --- Vérification 5 : période de validité ---
    # On calcule expiry - issuance_date (date de délivrance) pour obtenir la durée réelle.
    # IMPORTANT : on n'utilise PAS la date de naissance (dob) ici — ce serait faux.
    # Ex: DOB=1982, expiry=2031 → 49 ans (absurde)
    #     issuance=2021, expiry=2031 → 10 ans ✓
    # Si issuance_date n'est pas disponible (non trouvée par OCR), on ne flag rien
    # pour éviter les faux positifs.
    expiry_str = fields.get("expiry_date")
    validity_years = None
    validity_plausible = True  # défaut : pas de flag si on ne peut pas calculer

    if issuance_date and expiry_str:
        try:
            from datetime import date as _date
            issuance = _date.fromisoformat(issuance_date)
            expiry = _date.fromisoformat(expiry_str)
            validity_years = expiry.year - issuance.year
            # Valeurs plausibles : 1 à 20 ans
            # (5 ou 10 pour passeport ; 10 ou 15 pour CNI — on laisse de la marge)
            validity_plausible = 1 <= validity_years <= 20
            if not validity_plausible:
                flags.append(Flag(
                    severity="low",
                    code="MRZ_VALIDITY_PERIOD_UNUSUAL",
                    message=(
                        f"MRZ : période de validité inhabituelle ({validity_years} ans) "
                        f"— valeurs attendues : 5, 10 ou 15 ans. Possible erreur OCR."
                    ),
                    details={
                        "validity_years": validity_years,
                        "issuance_date": issuance_date,
                        "expiry": expiry_str,
                    },
                ))
        except (ValueError, TypeError):
            pass  # Dates non parsables → déjà signalé ailleurs

    coherence["validity_period_years"] = validity_years
    coherence["validity_plausible"] = validity_plausible
    coherence["issuance_date"] = issuance_date

    # --- Vérification 6 : format du nom (doit contenir '<<') ---
    name_format_valid = "<<" in name_field
    coherence["name_format_valid"] = name_format_valid
    if not name_format_valid and name_field:
        flags.append(Flag(
            severity="low",
            code="MRZ_NAME_FORMAT_INVALID",
            message=(
                "MRZ : le champ nom ne contient pas le séparateur '<<' nom/prénom "
                "— possible erreur OCR sur la ligne 1"
            ),
            details={"name_field_preview": name_field[:20]},
        ))

    return flags, coherence
