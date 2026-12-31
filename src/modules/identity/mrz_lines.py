"""
Finding the lines of an MRZ in the text of a PDF.
"""

import logging
import re

from src.extractors.ocr import is_plausible_mrz
from src.extractors.pdf_extractor import PDFData

logger = logging.getLogger(__name__)

# Longueurs officielles des lignes MRZ selon ICAO 9303
TD3_LINE_LENGTH = 44  # Passeports : 2 lignes de 44 caractères
TD1_LINE_LENGTH = 30  # CNI/permis : 3 lignes de 30 caractères

# Une ligne MRZ ne contient que : majuscules A-Z, chiffres 0-9, et '<'
# Le regex permet aussi des longueurs légèrement hors-norme à cause d'OCR imparfait
# (on autorise 29-45 et 43-45 pour absorber une erreur de 1 char)
MRZ_LINE_PATTERN = re.compile(r'^[A-Z0-9<]{29,45}$')


def extract_mrz_lines(pdf_data: PDFData) -> tuple[list[str], int] | None:
    """
    Cherche des lignes MRZ dans le texte extrait du PDF.

    Stratégie :
    1. Découper chaque page en lignes
    2. Chercher 2 lignes consécutives de 44 chars (TD3 = passeport)
    3. Sinon, chercher 3 lignes consécutives de 30 chars (TD1 = CNI)

    Chaque ligne candidate est validée par regex : uniquement [A-Z0-9<].
    Le groupe de lignes doit en plus ressembler à une vraie MRZ
    (is_plausible_mrz : une suite '<<', un code pays en lettres) — sinon trois
    lignes de texte en majuscules de 30 chars passeraient pour une CNI.

    Limite : si le PDF est une image scannée sans couche texte, PyMuPDF
    retourne du texte vide → MRZ non détectable sans OCR.
    Une amélioration future consisterait à activer pytesseract en fallback.

    Args:
        pdf_data: Données extraites du PDF (text_by_page est utilisé)

    Returns:
        Tuple (lines, page_index) — 2 lignes (TD3) ou 3 lignes (TD1) plus the
        0-based page they were found on — or None if nothing matched.

    Example:
        # Si un passeport a du texte extractible :
        >>> lines, page = extract_mrz_lines(pdf_data)
        >>> lines
        ['P<FRAUNTEL<<JEAN<PIERRE<<<<<<<<<<<<<<<<<<<<',
         'AB1234567<8FRA8501013M2601016<<<<<<<<<<<<4']
    """
    for page_num, page_text in enumerate(pdf_data.text_by_page):
        # Découper la page en lignes individuelles et supprimer les espaces
        lines = [line.strip() for line in page_text.split('\n')]

        # --- Chercher un format TD3 (2 lignes × 44 chars) ---
        for i in range(len(lines) - 1):
            line_a = lines[i]
            line_b = lines[i + 1]

            # Les deux lignes doivent faire exactement 44 chars et être des lignes MRZ valides
            if (len(line_a) == TD3_LINE_LENGTH and
                    len(line_b) == TD3_LINE_LENGTH and
                    MRZ_LINE_PATTERN.match(line_a) and
                    MRZ_LINE_PATTERN.match(line_b) and
                    is_plausible_mrz([line_a, line_b])):
                logger.debug(f"MRZ TD3 détectée page {page_num + 1}, ligne {i + 1}")
                return [line_a, line_b], page_num

        # --- Chercher un format TD1 (3 lignes × 30 chars) ---
        for i in range(len(lines) - 2):
            line_a = lines[i]
            line_b = lines[i + 1]
            line_c = lines[i + 2]

            if (len(line_a) == TD1_LINE_LENGTH and
                    len(line_b) == TD1_LINE_LENGTH and
                    len(line_c) == TD1_LINE_LENGTH and
                    MRZ_LINE_PATTERN.match(line_a) and
                    MRZ_LINE_PATTERN.match(line_b) and
                    MRZ_LINE_PATTERN.match(line_c) and
                    is_plausible_mrz([line_a, line_b, line_c])):
                logger.debug(f"MRZ TD1 détectée page {page_num + 1}, ligne {i + 1}")
                return [line_a, line_b, line_c], page_num

    logger.debug("Aucune MRZ détectée dans le texte extrait")
    return None
