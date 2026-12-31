"""
French sentences: an analysis that could not run.
"""

SENTENCES: dict[str, callable] = {
    "EXTRACTION_FAILED": lambda f: (
        "Le fichier est protégé par mot de passe et n'a pas pu être lu. "
        "Envoyez une copie sans mot de passe."
        if (f.details or {}).get("encrypted")
        else "Le fichier n'a pas pu être lu comme un PDF valide et ne peut "
             "donc pas être vérifié."),
    "MODULE_ERROR": lambda f: (
        f"Une analyse ({f.details.get('module', '?')}) a échoué sur ce "
        "document et a été ignorée."
        if f.details else "Une analyse a échoué sur ce document et a été ignorée."),
    "COVERAGE_NO_TEXT_LAYER": lambda f: (
        "Le document contient trop peu de texte : les vérifications de contenu "
        "n'ont pas pu être effectuées."
        if not (f.details or {}).get("scan", True) else
        "Le document est un scan. Le texte que lisent les logiciels est une copie "
        "cachée de l'image, et rien ne prouve que les deux disent la même chose."
        if (f.details or {}).get("ocr_layer") else
        "Le document ne contient aucune couche de texte exploitable (scan ou "
        "photo) ; les vérifications de contenu n'ont pas pu être effectuées."),
}
