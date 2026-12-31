"""
Is this file likely to be an identity document? Its words, or the photo of a face.
"""

import logging

from src.extractors.pdf_extractor import PDFData
from src.render_safety import safe_zoom

logger = logging.getLogger(__name__)

# Mots-clés spécifiques aux pièces d'identité.
# Règle : 1 seul match suffit comme indice (contrairement au classifieur principal
# qui exige 3 matches pour être sûr). Ici, on veut juste décider si ça VAUT LA PEINE
# de lancer l'OCR — un faux positif coûte peu (OCR rapide), un faux négatif fait
# rater la détection de fraude sur un vrai document d'identité.
_IDENTITY_KEYWORDS = [
    # Français — termes uniques aux pièces d'identité officielles
    "carte nationale d'identité", "carte nationale", "passeport",
    "permis de conduire", "titre de séjour",
    # Anglais — idem
    "passport", "national identity card", "national id card",
    "driving licence", "driving license",
    # Marqueurs MRZ (présents dans certains PDF électroniques)
    # "<<<<<" = séquence de remplissage MRZ, impossible dans un autre contexte
    "machine readable zone", "<<<<<",
]


def _has_identity_keywords(pdf_data: PDFData) -> bool:
    """
    Vérifie si le texte du PDF contient au moins un mot-clé d'identité.

    Rapide (quelques microsecondes) : simple recherche de chaîne dans le texte
    déjà extrait. Aucune I/O disque supplémentaire.

    Retourne False si le PDF n'a pas de couche texte (scanné).

    Args:
        pdf_data: Données extraites du PDF

    Returns:
        True si au moins un mot-clé correspond
    """
    full_text = " ".join(pdf_data.text_by_page).lower()
    if not full_text.strip():
        return False  # Pas de texte → on ne peut pas décider par mots-clés
    return any(kw in full_text for kw in _IDENTITY_KEYWORDS)


def _has_face_photo(pdf_data: PDFData) -> bool:
    """
    Détecte si le document contient une photo de visage via OpenCV Haar cascade.

    Utilisé pour identifier les PDFs scannés (pas de texte) qui sont
    probablement des pièces d'identité.

    Stratégie :
    - Rendre la page à 100 DPI (résolution minimale pour la détection)
      → beaucoup plus rapide qu'un rendu haute qualité
    - Convertir en niveaux de gris (Haar fonctionne sur grayscale)
    - Passer le Haar cascade frontal
    - Si détection : document probablement une pièce d'identité

    Faux positifs possibles : brochure avec photos, article avec portrait...
    → impact limité car le module identity retournera score=100 si pas de MRZ.

    Args:
        pdf_data: Données extraites du PDF (file_path utilisé pour le rendu)

    Returns:
        True si au moins un visage est détecté
    """
    try:
        import cv2
        import numpy as np
        import fitz
    except ImportError as e:
        logger.debug(f"_has_face_photo : dépendance manquante ({e})")
        return False

    # Charger le Haar cascade (fourni avec OpenCV, pas de téléchargement nécessaire).
    # Certaines distributions n'exposent PAS cv2.CascadeClassifier / cv2.data :
    # opencv-python-headless allégé, ou les builds preview OpenCV 5 (module
    # objdetect retiré). L'accès à l'attribut lève alors AttributeError (pas
    # ImportError) — on dégrade proprement en "détection indisponible" au lieu
    # de faire planter analyze() sur tout PDF sans couche texte (scan/image).
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
    except Exception as e:
        logger.warning(f"Détection de visage indisponible ({e}) — désactivée")
        return False

    if face_cascade.empty():
        logger.warning("Haar cascade introuvable — détection de visage désactivée")
        return False

    # 72 DPI = résolution native PDF : image la plus petite possible
    # Une CNI (85×54mm) → ~240×152 pixels, suffisant pour Haar
    # (on cherche juste un visage, pas à le reconnaître)
    try:
        with fitz.open(pdf_data.file_path) as doc:
            pages_to_check = range(min(len(doc), 2))  # Max 2 pages
            for page_num in pages_to_check:
                page = doc[page_num]
                # safe_zoom : même à 72 DPI, une page aux dimensions
                # aberrantes doit être plafonnée (entrée hostile).
                scale = safe_zoom(page, dpi=72)
                mat = fitz.Matrix(scale, scale)

                # Rendu en niveaux de gris directement (plus rapide que RGB + conversion)
                pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY)

                # Convertir les bytes raw en tableau numpy 2D (height × width)
                # pix.samples = bytes, 1 octet par pixel en grayscale
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width
                )

                # Paramètres Haar cascade :
                # scaleFactor=1.3  : défaut OpenCV — 14 passes au lieu de 71 (1.05)
                #                    → ~5× plus rapide, suffisant pour détecter un visage
                # minNeighbors=3   : légèrement plus permissif (on veut éviter les faux négatifs)
                # minSize=(20,20)  : seuil plus bas car image plus petite (72 DPI)
                faces = face_cascade.detectMultiScale(
                    img,
                    scaleFactor=1.3,
                    minNeighbors=3,
                    minSize=(20, 20),
                )

                if len(faces) > 0:
                    logger.debug(
                        f"Visage(s) détecté(s) page {page_num + 1} : {len(faces)} face(s)"
                    )
                    return True

    except Exception as e:
        logger.debug(f"_has_face_photo erreur : {e}")
        return False

    return False


def is_likely_identity_doc(pdf_data: PDFData) -> bool:
    """
    Détermine rapidement si un document est probablement une pièce d'identité.

    Appelé depuis l'analyzer pour décider si le module identity doit tourner
    sur un document classifié "unknown" (typiquement : scan sans texte).

    Ordre des vérifications (du plus rapide au plus lent) :
    1. Mots-clés dans le texte  → µs, zéro I/O
    2. Détection de visage      → ~50-200ms, rendu 72 DPI + Haar cascade
       UNIQUEMENT si le PDF n'a pas de couche texte.
       Raisonnement : une vraie pièce d'identité numérisée est un scan (pas de texte).
       Si le PDF a du texte mais aucun mot-clé identité → c'est un CV, une facture, etc.
       On évite ainsi de lancer le Haar cascade sur des CVs avec photo de profil.

    Si l'une des deux vérifications passe → True.

    Args:
        pdf_data: Données extraites du PDF

    Returns:
        True si le document ressemble à une pièce d'identité

    Example:
        >>> is_likely_identity_doc(pdf_data)
        True  # si "passport" trouvé dans le texte, ou si scan sans texte avec visage
    """
    # 1. Vérification rapide : mots-clés dans le texte
    if _has_identity_keywords(pdf_data):
        logger.debug("is_likely_identity_doc : mots-clés identité trouvés")
        return True

    # 2. Vérification visuelle : SEULEMENT si le PDF n'a pas de couche texte.
    # Un CV, un rapport ou une facture peut avoir une photo de visage — ce n'est
    # pas pour autant une pièce d'identité. La détection de visage est réservée
    # aux PDFs scannés (pas de texte extractible), qui sont les seuls cas où
    # une pièce d'identité peut exister sans mots-clés.
    full_text = " ".join(pdf_data.text_by_page).strip()
    if not full_text:
        if _has_face_photo(pdf_data):
            logger.debug("is_likely_identity_doc : scan sans texte + visage détecté")
            return True

    return False
