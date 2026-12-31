"""
The two formats of an MRZ, with their check digits: TD3 (passport) and TD1 (card).
"""

import logging
from datetime import date

from src.models import Flag
from src.modules.identity.check_digits import mrz_check_digit

logger = logging.getLogger(__name__)


def parse_mrz_date(yymmdd: str, is_expiry: bool = False) -> date | None:
    """
    Convertit une date MRZ format YYMMDD en objet Python date.

    Deux règles selon le type de date (norme ICAO 9303 §4.7) :

    Date de NAISSANCE (is_expiry=False) :
        On cherche l'année la plus récente qui ne soit pas dans le futur.
        - "92" → 1992  (2092 serait dans le futur)
        - "05" → 2005  (2005 est passé)
        - "26" → 2026  (si on est en 2026, 2026 ≤ aujourd'hui)

    Date d'EXPIRATION (is_expiry=True) :
        Toujours 20XX. Aucun document valide n'expire dans les années 1900.
        - "31" → 2031  (et non 1931 comme la règle naïve donnerait)
        - "99" → 2099

    Args:
        yymmdd: Chaîne de 6 chiffres (ex: "850101" = 1er janvier 1985)
        is_expiry: True pour les dates d'expiration

    Returns:
        Objet date Python, ou None si le format est invalide

    Example:
        >>> parse_mrz_date("850101")
        date(1985, 1, 1)
        >>> parse_mrz_date("310808", is_expiry=True)
        date(2031, 8, 8)   # et non 1931 !
    """
    if len(yymmdd) != 6 or not yymmdd.isdigit():
        return None

    try:
        yy = int(yymmdd[0:2])
        mm = int(yymmdd[2:4])
        dd = int(yymmdd[4:6])

        if is_expiry:
            # Dates d'expiration : toujours dans le 21e siècle
            # (aucun document en circulation n'expire dans les années 1900)
            year = 2000 + yy
        else:
            # Dates de naissance : année la plus récente ≤ aujourd'hui
            year_2000s = 2000 + yy
            year_1900s = 1900 + yy
            today_year = date.today().year
            year = year_2000s if year_2000s <= today_year else year_1900s

        return date(year, mm, dd)

    except ValueError as e:
        logger.debug(f"Date MRZ invalide '{yymmdd}': {e}")
        return None


def validate_td3(line1: str, line2: str) -> tuple[list[Flag], dict]:
    """
    Valide les chiffres de contrôle d'une MRZ format TD3 (passeport).

    Champs vérifiés sur la ligne 2 :
      [0-8]  : numéro de document (9 chars)
      [9]    : checksum du numéro de document
      [10-12]: nationalité
      [13-18]: date de naissance YYMMDD
      [19]   : checksum DDN
      [20]   : sexe (M/F/<)
      [21-26]: date d'expiration YYMMDD
      [27]   : checksum expiration
      [28-41]: données optionnelles (14 chars)
      [42]   : checksum données optionnelles
      [43]   : checksum composite final
                (couvre [0-9] + [13-19] + [21-42])

    Args:
        line1: Première ligne MRZ (44 chars)
        line2: Deuxième ligne MRZ (44 chars)

    Returns:
        Tuple (liste de flags, dict de champs extraits)
    """
    flags: list[Flag] = []
    fields: dict = {"mrz_format": "TD3"}

    # --- Extraction des champs ---
    doc_number  = line2[0:9]
    doc_cd_char = line2[9]
    nationality = line2[10:13]
    dob_raw     = line2[13:19]
    dob_cd_char = line2[19]
    sex         = line2[20]
    expiry_raw  = line2[21:27]
    expiry_cd_char = line2[27]
    optional    = line2[28:42]
    optional_cd_char = line2[42]
    final_cd_char    = line2[43]

    # Convertir les chars de checksum en entiers (avec protection si OCR a produit un non-chiffre)
    def safe_int(c: str) -> int:
        return int(c) if c.isdigit() else -1

    doc_cd      = safe_int(doc_cd_char)
    dob_cd      = safe_int(dob_cd_char)
    expiry_cd   = safe_int(expiry_cd_char)
    optional_cd = safe_int(optional_cd_char)
    final_cd    = safe_int(final_cd_char)

    # Stocker les champs lisibles
    fields['doc_number']  = doc_number.replace('<', '')
    fields['nationality'] = nationality.replace('<', '')
    fields['sex']         = sex

    # --- Vérification 1 : checksum numéro de document ---
    expected_doc_cd = mrz_check_digit(doc_number)
    if doc_cd != expected_doc_cd:
        flags.append(Flag(
            severity="critical",
            code="MRZ_DOC_NUMBER_CHECK_FAIL",
            message=(
                f"MRZ : chiffre de contrôle du numéro de document invalide "
                f"(attendu {expected_doc_cd}, trouvé {doc_cd})"
            ),
            details={"doc_number": doc_number, "expected": expected_doc_cd, "found": doc_cd},
        ))

    # --- Vérification 2 : checksum date de naissance ---
    expected_dob_cd = mrz_check_digit(dob_raw)
    if dob_cd != expected_dob_cd:
        flags.append(Flag(
            severity="critical",
            code="MRZ_DOB_CHECK_FAIL",
            message=(
                f"MRZ : chiffre de contrôle de la date de naissance invalide "
                f"(attendu {expected_dob_cd}, trouvé {dob_cd})"
            ),
            details={"dob_raw": dob_raw, "expected": expected_dob_cd, "found": dob_cd},
        ))
    else:
        # Checksum OK → parser la date et vérifier l'âge
        dob = parse_mrz_date(dob_raw)
        if dob:
            fields['date_of_birth'] = dob.isoformat()
            age = (date.today() - dob).days // 365
            if age < 0 or age > 130:
                flags.append(Flag(
                    severity="high",
                    code="MRZ_DOB_IMPOSSIBLE",
                    message=f"MRZ : âge calculé impossible ({age} ans selon la DDN)",
                    details={"dob": dob.isoformat(), "age_calculated": age},
                ))

    # --- Vérification 3 : checksum date d'expiration ---
    expected_expiry_cd = mrz_check_digit(expiry_raw)
    if expiry_cd != expected_expiry_cd:
        flags.append(Flag(
            severity="critical",
            code="MRZ_EXPIRY_CHECK_FAIL",
            message=(
                f"MRZ : chiffre de contrôle de la date d'expiration invalide "
                f"(attendu {expected_expiry_cd}, trouvé {expiry_cd})"
            ),
            details={"expiry_raw": expiry_raw, "expected": expected_expiry_cd, "found": expiry_cd},
        ))
    else:
        # Checksum OK → vérifier si le document est expiré
        expiry = parse_mrz_date(expiry_raw, is_expiry=True)
        if expiry:
            fields['expiry_date'] = expiry.isoformat()
            if expiry < date.today():
                days_expired = (date.today() - expiry).days
                flags.append(Flag(
                    severity="medium",
                    code="MRZ_DOCUMENT_EXPIRED",
                    message=f"Document expiré depuis {days_expired} jours (expiration : {expiry.isoformat()})",
                    details={"expiry": expiry.isoformat(), "days_expired": days_expired},
                ))

    # --- Vérification 4 : checksum données optionnelles ---
    expected_optional_cd = mrz_check_digit(optional)
    if optional_cd != expected_optional_cd:
        flags.append(Flag(
            severity="high",
            code="MRZ_OPTIONAL_CHECK_FAIL",
            message=(
                f"MRZ : chiffre de contrôle des données optionnelles invalide "
                f"(attendu {expected_optional_cd}, trouvé {optional_cd})"
            ),
            details={"optional": optional, "expected": expected_optional_cd, "found": optional_cd},
        ))

    # --- Vérification 5 : checksum composite final ---
    # Le checksum final couvre : n° doc (0-9) + DDN (13-19) + expiration (21-27) + optionnel (28-42)
    # = line2[0:10] + line2[13:20] + line2[21:43]
    composite = line2[0:10] + line2[13:20] + line2[21:43]
    expected_final_cd = mrz_check_digit(composite)
    if final_cd != expected_final_cd:
        flags.append(Flag(
            severity="critical",
            code="MRZ_FINAL_CHECK_FAIL",
            message=(
                "MRZ : checksum composite final invalide — "
                "signe fort que le document a été modifié après émission "
                f"(attendu {expected_final_cd}, trouvé {final_cd})"
            ),
            details={"expected": expected_final_cd, "found": final_cd},
        ))

    return flags, fields


def validate_td1(line1: str, line2: str, line3: str) -> tuple[list[Flag], dict]:
    """
    Valide les chiffres de contrôle d'une MRZ format TD1 (CNI, permis).

    Champs vérifiés :
      Ligne 1 :
        [0-1]  : type de document (ex: 'ID')
        [2-4]  : état émetteur
        [5-13] : numéro de document (9 chars)
        [14]   : checksum numéro de document
        [15-29]: données optionnelles 1

      Ligne 2 :
        [0-5]  : date de naissance YYMMDD
        [6]    : checksum DDN
        [7]    : sexe (M/F/<)
        [8-13] : date d'expiration YYMMDD
        [14]   : checksum expiration
        [15-17]: nationalité
        [18-28]: données optionnelles 2
        [29]   : checksum composite final
                  (couvre line1[5:30] + line2[0:7] + line2[8:15])

      Ligne 3 : nom et prénom (nom en majuscules, séparateur <<)

    Args:
        line1: Première ligne MRZ (30 chars)
        line2: Deuxième ligne MRZ (30 chars)
        line3: Troisième ligne MRZ (30 chars)

    Returns:
        Tuple (liste de flags, dict de champs extraits)
    """
    flags: list[Flag] = []
    fields: dict = {"mrz_format": "TD1"}

    # --- Extraction des champs ---
    doc_type    = line1[0:2]
    issuer      = line1[2:5]
    doc_number  = line1[5:14]
    doc_cd_char = line1[14]
    optional1   = line1[15:30]

    dob_raw        = line2[0:6]
    dob_cd_char    = line2[6]
    sex            = line2[7]
    expiry_raw     = line2[8:14]
    expiry_cd_char = line2[14]
    nationality    = line2[15:18]
    optional2      = line2[18:29]
    final_cd_char  = line2[29]

    name_field = line3  # "NOM<<PRÉNOM<<<"

    def safe_int(c: str) -> int:
        return int(c) if c.isdigit() else -1

    doc_cd    = safe_int(doc_cd_char)
    dob_cd    = safe_int(dob_cd_char)
    expiry_cd = safe_int(expiry_cd_char)
    final_cd  = safe_int(final_cd_char)

    # Stocker les champs lisibles
    fields['doc_number']  = doc_number.replace('<', '')
    fields['nationality'] = nationality.replace('<', '')
    fields['sex']         = sex
    fields['issuer']      = issuer.replace('<', '')

    # Parser le nom : "NOM<<PRÉNOM<..." → "NOM, PRÉNOM"
    if '<<' in name_field:
        parts = name_field.split('<<')
        surname  = parts[0].replace('<', ' ').strip()
        given    = parts[1].replace('<', ' ').strip() if len(parts) > 1 else ''
        fields['name'] = f"{surname}, {given}".strip(', ')

    # --- Vérification 1 : checksum numéro de document ---
    expected_doc_cd = mrz_check_digit(doc_number)
    if doc_cd != expected_doc_cd:
        flags.append(Flag(
            severity="critical",
            code="MRZ_DOC_NUMBER_CHECK_FAIL",
            message=(
                f"MRZ : chiffre de contrôle du numéro de document invalide "
                f"(attendu {expected_doc_cd}, trouvé {doc_cd})"
            ),
            details={"doc_number": doc_number, "expected": expected_doc_cd, "found": doc_cd},
        ))

    # --- Vérification 2 : checksum date de naissance ---
    expected_dob_cd = mrz_check_digit(dob_raw)
    if dob_cd != expected_dob_cd:
        flags.append(Flag(
            severity="critical",
            code="MRZ_DOB_CHECK_FAIL",
            message=(
                f"MRZ : chiffre de contrôle de la date de naissance invalide "
                f"(attendu {expected_dob_cd}, trouvé {dob_cd})"
            ),
            details={"dob_raw": dob_raw, "expected": expected_dob_cd, "found": dob_cd},
        ))
    else:
        dob = parse_mrz_date(dob_raw)
        if dob:
            fields['date_of_birth'] = dob.isoformat()
            age = (date.today() - dob).days // 365
            if age < 0 or age > 130:
                flags.append(Flag(
                    severity="high",
                    code="MRZ_DOB_IMPOSSIBLE",
                    message=f"MRZ : âge calculé impossible ({age} ans selon la DDN)",
                    details={"dob": dob.isoformat(), "age_calculated": age},
                ))

    # --- Vérification 3 : checksum date d'expiration ---
    expected_expiry_cd = mrz_check_digit(expiry_raw)
    if expiry_cd != expected_expiry_cd:
        flags.append(Flag(
            severity="critical",
            code="MRZ_EXPIRY_CHECK_FAIL",
            message=(
                f"MRZ : chiffre de contrôle de la date d'expiration invalide "
                f"(attendu {expected_expiry_cd}, trouvé {expiry_cd})"
            ),
            details={"expiry_raw": expiry_raw, "expected": expected_expiry_cd, "found": expiry_cd},
        ))
    else:
        expiry = parse_mrz_date(expiry_raw, is_expiry=True)
        if expiry:
            fields['expiry_date'] = expiry.isoformat()
            if expiry < date.today():
                days_expired = (date.today() - expiry).days
                flags.append(Flag(
                    severity="medium",
                    code="MRZ_DOCUMENT_EXPIRED",
                    message=f"Document expiré depuis {days_expired} jours (expiration : {expiry.isoformat()})",
                    details={"expiry": expiry.isoformat(), "days_expired": days_expired},
                ))

    # --- Vérification 4 : checksum composite final ---
    # Pour TD1 : composite = line1[5:30] + line2[0:7] + line2[8:15]
    composite = line1[5:30] + line2[0:7] + line2[8:15]
    expected_final_cd = mrz_check_digit(composite)
    if final_cd != expected_final_cd:
        flags.append(Flag(
            severity="critical",
            code="MRZ_FINAL_CHECK_FAIL",
            message=(
                "MRZ : checksum composite final invalide — "
                "signe fort que le document a été modifié après émission "
                f"(attendu {expected_final_cd}, trouvé {final_cd})"
            ),
            details={"expected": expected_final_cd, "found": final_cd},
        ))

    return flags, fields
