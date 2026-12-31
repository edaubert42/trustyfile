"""
Module Identity : Analyse des pièces d'identité (CNI, passeports).

Ce module est dédié aux documents d'identité. Il vérifie :

1. **Extraction MRZ** : repérer les 2-3 lignes de caractères MRZ dans le texte
2. **Parsing MRZ** : identifier le format TD1 (CNI) vs TD3 (passeport)
3. **Chiffres de contrôle** : valider les checksums ICAO 9303 sur :
   - numéro de document
   - date de naissance
   - date d'expiration
   - checksum composite final
4. **Cohérence des dates** : document expiré ? âge plausible ?
5. **Score et flags** : bonus si MRZ valide, flag CRITICAL si checksum échoue

--- POURQUOI LA MRZ EST FIABLE ? ---

La MRZ a été conçue exprès pour être difficile à falsifier à la main :
- Chaque chiffre de contrôle dépend de TOUS les caractères du champ concerné
- Modifier un seul chiffre (ex: changer l'année d'expiration) invalide automatiquement
  le checksum du champ ET le checksum composite final
- Un fraudeur doit recalculer les checksums manuellement, ce qui laisse souvent
  des erreurs détectables

--- FORMAT ICAO 9303 ---

TD3 (passeport) - 2 lignes × 44 caractères :
  Ligne 1 : type document (P), état émetteur, nom
  Ligne 2 : n° doc (9) + CD, nationalité, DDN (6) + CD, sexe,
            date expiration (6) + CD, données optionnelles (14) + CD, CD final

TD1 (carte d'identité) - 3 lignes × 30 caractères :
  Ligne 1 : type (I), état, n° doc (9) + CD, données optionnelles
  Ligne 2 : DDN (6) + CD, sexe, date expiration (6) + CD, nationalité,
            données optionnelles, CD final
  Ligne 3 : nom (30 chars)

--- EXEMPLE DE MRZ TD3 (passeport fictif) ---

  P<FRAUNTEL<<JEAN<PIERRE<<<<<<<<<<<<<<<<<<<<
  AB1234567<8FRA8501013M2601016<<<<<<<<<<<<4

  Décomposition ligne 2 :
  AB1234567 = numéro passeport (9 chars)
  8         = checksum du numéro (à vérifier)
  FRA       = nationalité
  850101    = date naissance (1985-01-01)
  3         = checksum DDN
  M         = sexe
  260101    = date expiration (2026-01-01)
  6         = checksum expiration
  <<<<<<<<<<<<<<  = données optionnelles (14 chars)
  4         = checksum composite final

--- DOCUMENTS AMÉRICAINS SUPPORTÉS ---

US Passport (passeport standard) :
  Format TD3 standard (2×44 chars), préfixe "P<", émetteur "USA"
  → Pris en charge sans modification (validation ICAO complète)

US Passport Card :
  Format TD1 (3×30 chars), mais préfixe "IP" au lieu de "IR" (France) ou "ID"
  → "I" = Identity document, "P" = Passport (convention US)
  → Émetteur attendu : "USA"
  → Durée de validité : 10 ans (adultes ≥16 ans) ou 5 ans (mineurs <16 ans)

Nouveaux codes de flag :
  MRZ_US_PASSPORT_CARD_ISSUER_MISMATCH (HIGH) :
    Préfixe "IP" détecté mais émetteur ≠ "USA" → incohérence suspecte
  MRZ_US_VALIDITY_PERIOD_UNEXPECTED (LOW) :
    Durée de validité d'un document US ne correspond pas aux normes
    (10 ans adulte / 5 ans mineur) — nécessite la date de délivrance
"""

import logging

from src.extractors.pdf_extractor import PDFData
from src.models import ModuleResult
from src.modules.identity.coherence import _check_mrz_coherence
from src.modules.identity.formats import validate_td1, validate_td3
from src.modules.identity.mrz_lines import extract_mrz_lines
from src.modules.identity.scanned import _validate_mrz_structure_only
from src.modules.shared.digital_page import _is_digital_native_page

logger = logging.getLogger(__name__)

# Il n'y a volontairement AUCUN contrôle d'uniformité du bruit dans ce module.
#
# L'ancienne fonction morte `_analyze_scan_authenticity` (jamais appelée)
# proposait une grille 8×8 de variances du Laplacien avec un seuil sur le
# coefficient de variation. Elle a été supprimée — et le détecteur n'a PAS
# été recâblé — après vérification adversariale (2026-08-13) : sur une
# capture légitime par défaut (carte d'identité photographiée sur un bureau,
# ou scannée sur un plateau A4 qu'elle ne remplit pas), le contraste naturel
# entre la carte (photo, hologramme, micro-texte) et le fond uni fait
# dépasser le seuil SANS aucune retouche. L'audit du 2026-07-04
# (docs/superpowers/research/2026-07-04-audit-and-research-findings.md)
# avait déjà jugé la métrique non fondée conceptuellement. Un détecteur de
# collage sur scan devra travailler sur la région de la carte, pas sur la
# page entière — et être validé sur un vrai corpus de pièces d'identité,
# qui n'existe pas encore dans ce projet.


def analyze_identity(pdf_data: PDFData) -> ModuleResult:
    """
    Analyse une pièce d'identité : détection et validation de la MRZ.

    Principe fondamental :
    Une pièce d'identité est TOUJOURS un document physique (passeport, CNI,
    permis). L'État ne délivre jamais un PDF natif. Ce que l'on reçoit est
    donc systématiquement un scan ou une photo du document convertie en PDF.

    Conséquences architecturales :
    - La couche texte du PDF sera toujours vide (image sans texte)
    - On va directement à l'OCR sans chercher de texte
    - Les checksums ICAO sont inutilisables (l'OCR introduit des erreurs)
    - On fait une validation structurelle : dates, sexe, format

    Flux :
    1. OCR sur le bas de la page (zone MRZ)
    2. Recherche de 2 × 44 chars (TD3/passeport) ou 3 × 30 chars (TD1/CNI)
    3. Validation structurelle des champs (pas de checksums)
    4. Score + flags

    Args:
        pdf_data: Données extraites du PDF

    Returns:
        ModuleResult avec le nom "identity", des flags et un score 0-100
    """
    details: dict = {"mrz_found": False}

    mrz_lines = None
    mrz_page = 0
    mrz_source = None
    use_checksums = False

    # --- Path 1: clean embedded MRZ on a digital-native page -----------------
    # A digitally-typeset page (no full-page scan image behind the text) yields
    # a deterministic MRZ: ICAO checksums are trustworthy and a failure is real
    # tamper evidence. This is also the shape of a fabricated ID PDF — the case
    # the checksum path exists to catch.
    text_layer = extract_mrz_lines(pdf_data)
    if text_layer is not None:
        candidate_lines, candidate_page = text_layer
        if _is_digital_native_page(pdf_data.file_path, candidate_page):
            mrz_lines, mrz_page = candidate_lines, candidate_page
            mrz_source = "text_layer"
            use_checksums = True
            logger.info("Module identity : MRZ couche-texte, page digital-native "
                        "→ validation checksums ICAO")

    # --- Path 2: OCR fallback (real scan/photo, or MRZ over a scan image) -----
    if mrz_lines is None:
        logger.info("Module identity : lancement OCR pour détection MRZ...")
        try:
            from src.extractors.ocr import ocr_extract_mrz
            mrz_result = ocr_extract_mrz(pdf_data.file_path, pdf_data.page_count)
            if mrz_result is not None:
                mrz_lines, mrz_page = mrz_result
                mrz_source = "ocr"
        except Exception as e:
            logger.warning(f"Module identity : OCR échoué ({e})")

    if mrz_lines is None:
        logger.info("Module identity : aucune MRZ détectée")
        return ModuleResult(
            module="identity",
            flags=[],
            score=100,
            confidence=0.4,
            details={
                "mrz_found": False,
                "note": "Aucune MRZ détectée. Le document est peut-être une photo partielle ou la résolution est insuffisante.",
            },
        )

    # MRZ trouvée
    details["mrz_found"] = True
    details["mrz_source"] = mrz_source
    details["mrz_format"] = "TD3" if len(mrz_lines) == 2 else "TD1"
    details["mrz_lines"] = mrz_lines
    details["mrz_page"] = mrz_page

    if use_checksums:
        # Digital-native MRZ → full ICAO checksum validation (deterministic).
        details["note"] = ("MRZ en couche texte (document digital-native) — "
                           "validation complète des checksums ICAO 9303.")
        if len(mrz_lines) == 2:
            flags, mrz_fields = validate_td3(mrz_lines[0], mrz_lines[1])
        else:
            flags, mrz_fields = validate_td1(mrz_lines[0], mrz_lines[1], mrz_lines[2])
        confidence = 0.9
    else:
        # OCR path → structure-only (OCR errors make raw checksums unreliable).
        details["note"] = "MRZ détectée par OCR — validation structurelle (dates, sexe). Checksums non vérifiables sur scan."
        flags, mrz_fields = _validate_mrz_structure_only(mrz_lines)
        confidence = 0.65
    details.update(mrz_fields)

    logger.info(f"Module identity : MRZ {details['mrz_format']} détectée "
                f"(page {mrz_page + 1}, source {mrz_source})")

    # La date de délivrance (hors MRZ) nécessiterait un OCR pleine page (~5s/page).
    # Supprimée du flux principal pour rester dans le budget de 3-4s.
    # Les dates importantes (naissance, expiration) sont déjà dans la MRZ.
    issuance_date = None
    details["issuance_date"] = issuance_date

    # --- Cohérence cross-champs MRZ ---
    # On passe issuance_date pour corriger le calcul de durée de validité.
    # Sans issuance_date, la vérification de durée est désactivée (pas de faux positif).
    coherence_flags, coherence = _check_mrz_coherence(mrz_lines, details, issuance_date)
    details["mrz_coherence"] = coherence
    flags.extend(coherence_flags)

    # L'ELA est gérée par le module forensics (évite un doublon à 8s).
    details["photo_analysis"] = {"ela_run": False}

    score = 100
    for flag in flags:
        if flag.severity == "critical":
            score -= 50
        elif flag.severity == "high":
            score -= 25
        elif flag.severity == "medium":
            score -= 10
        elif flag.severity == "low":
            score -= 5
    score = max(0, score)

    if not flags:
        details["mrz_valid"] = True

    return ModuleResult(
        module="identity",
        flags=flags,
        score=score,
        # 0.9 when checksums validated the MRZ (deterministic), else 0.65 (OCR).
        confidence=confidence,
        details=details,
    )
