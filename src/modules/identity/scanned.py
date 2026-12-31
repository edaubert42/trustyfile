"""
An MRZ read by OCR: its fields and its dates, without the check digits.
"""

import logging
from datetime import date

from src.models import Flag
from src.modules.identity.formats import parse_mrz_date

logger = logging.getLogger(__name__)


def _validate_mrz_structure_only(mrz_lines: list[str]) -> tuple[list[Flag], dict]:
    """
    Valide la structure d'une MRZ sans vérifier les checksums.

    Pourquoi pas de checksums ?
    Une pièce d'identité est TOUJOURS un document physique scanné ou photographié.
    L'OCR introduit des erreurs aléatoires (ex: '9' lu comme 'Z', '0' comme 'O').
    Un seul caractère mal lu invalide le checksum ICAO → faux CRITICAL garanti
    sur un document authentique.

    Ce qu'on vérifie à la place (robuste aux petites erreurs OCR) :
    - Le champ sexe est M, F, ou < (valeurs MRZ légales)
    - La date de naissance est parsable et donne un âge humain (0-120 ans)
    - La date d'expiration est parsable
    - Si le document est expiré, le signaler (MEDIUM)

    Ce qu'on NE vérifie PAS (nécessite la couche texte propre) :
    - Checksums ICAO 9303
    - Cohérence entre champs et leurs chiffres de contrôle

    Args:
        mrz_lines: 2 lignes (TD3) ou 3 lignes (TD1)

    Returns:
        Tuple (liste de flags, dict de champs extraits)
    """
    flags: list[Flag] = []
    fields: dict = {}

    if len(mrz_lines) == 2:
        # --- Format TD3 : passeport ---
        line1, line2 = mrz_lines
        fields["mrz_format"] = "TD3"

        # Extraire les champs clés depuis les positions connues
        sex       = line2[20] if len(line2) > 20 else "<"
        dob_raw   = line2[13:19] if len(line2) >= 19 else ""
        expiry_raw = line2[21:27] if len(line2) >= 27 else ""
        nationality = line2[10:13].replace("<", "") if len(line2) >= 13 else ""

        fields["nationality"] = nationality
        fields["sex"] = sex

        # Extraire le nom depuis la ligne 1 (après l'état émetteur : positions 5-43)
        name_part = line1[5:] if len(line1) >= 5 else ""
        if "<<" in name_part:
            parts = name_part.split("<<")
            surname = parts[0].replace("<", " ").strip()
            given   = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
            fields["name"] = f"{surname}, {given}".strip(", ")

    else:
        # --- Format TD1 : carte d'identité, permis ---
        line1, line2, line3 = mrz_lines
        fields["mrz_format"] = "TD1"

        sex        = line2[7]  if len(line2) > 7  else "<"
        dob_raw    = line2[0:6] if len(line2) >= 6  else ""
        expiry_raw = line2[8:14] if len(line2) >= 14 else ""
        nationality = line2[15:18].replace("<", "") if len(line2) >= 18 else ""

        fields["nationality"] = nationality
        fields["sex"] = sex

        # Nom sur la ligne 3
        if "<<" in line3:
            parts = line3.split("<<")
            surname = parts[0].replace("<", " ").strip()
            given   = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
            fields["name"] = f"{surname}, {given}".strip(", ")

    # --- Vérification 1 : champ sexe ---
    if sex not in ("M", "F", "<"):
        flags.append(Flag(
            severity="medium",
            code="MRZ_INVALID_SEX",
            message=f"MRZ : champ sexe invalide ('{sex}' — attendu M, F ou <) — possible erreur OCR",
            details={"sex_found": sex},
        ))

    # --- Vérification 2 : date de naissance ---
    if dob_raw and dob_raw.isdigit():
        dob = parse_mrz_date(dob_raw)
        if dob:
            fields["date_of_birth"] = dob.isoformat()
            age = (date.today() - dob).days // 365
            if age < 0 or age > 120:
                flags.append(Flag(
                    severity="high",
                    code="MRZ_DOB_IMPOSSIBLE",
                    message=f"MRZ : âge calculé impossible ({age} ans) selon la date de naissance",
                    details={"dob": dob.isoformat(), "age_calculated": age},
                ))
    elif dob_raw:
        # Contient des caractères non-numériques → probable erreur OCR
        logger.debug(f"DDN MRZ non numérique (OCR) : '{dob_raw}'")

    # --- Vérification 3 : date d'expiration ---
    if expiry_raw and expiry_raw.isdigit():
        expiry = parse_mrz_date(expiry_raw, is_expiry=True)
        if expiry:
            fields["expiry_date"] = expiry.isoformat()
            if expiry < date.today():
                days_expired = (date.today() - expiry).days
                flags.append(Flag(
                    severity="medium",
                    code="MRZ_DOCUMENT_EXPIRED",
                    message=f"Document expiré depuis {days_expired} jours (expiration : {expiry.isoformat()})",
                    details={"expiry": expiry.isoformat(), "days_expired": days_expired},
                ))
    elif expiry_raw:
        logger.debug(f"Expiration MRZ non numérique (OCR) : '{expiry_raw}'")

    return flags, fields
