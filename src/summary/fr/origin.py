"""
French sentences: the software that wrote the file, and its metadata.
"""

from src.models import Flag
from src.summary.fr.formats import _decimal_fr
from src.summary.wording import _count, _get_converter_name, _rewrite_names


def _writer_unverified_fr(flag: Flag) -> str:
    """French sentence for PROVENANCE_WRITER_UNVERIFIED, one per reason."""
    engine, stated = _rewrite_names(flag)
    if engine == "a PDF library":
        engine = "une bibliothèque PDF"
    reason = (flag.details or {}).get("reason")
    if reason == "rewritten" and stated:
        return (f"Ce fichier a été réenregistré par {engine} après sa création par "
                f"{stated}. Des outils légitimes le font, une personne qui masque "
                f"une retouche aussi : son origine ne peut pas être vérifiée.")
    if reason == "unknown_name" and stated:
        return (f"Ce fichier a été écrit par {engine}, un outil PDF "
                f"généraliste, sous le nom {stated} : son origine ne peut pas "
                f"être vérifiée.")
    return (f"Ce fichier a été écrit par {engine}, un outil PDF "
            f"généraliste, et ne nomme aucun logiciel : son origine ne peut pas "
            f"être vérifiée.")


SENTENCES: dict[str, callable] = {
    "META_AI_GENERATED": lambda f: (
        f"Le document a été généré par {_get_converter_name(f)}, un outil IA."
    ),
    "META_ONLINE_CONVERTER": lambda f: (
        f"Traité par {_get_converter_name(f)}, un éditeur en ligne : un document "
        f"sort normalement du logiciel de son émetteur, pas d'un éditeur web."
    ),
    "CONTENT_REMADE_AFTER_ISSUE": lambda f: (
        f"Le fichier a été écrit {f.details['gap_days']} jours après la date du document, "
        f"par {f.details['producer']}, un programme qui transforme un PDF en un autre."
    ),
    "META_REOPENED_IN_DRAW": lambda f: (
        f"Le document a été exporté par {_get_converter_name(f)}, qui ouvre un PDF pour le modifier."
    ),
    "PROVENANCE_PDF_CONVERTED": lambda f: (
        "L'espace entre les lettres ressemble à celui d'un PDF transformé en document modifiable, puis exporté de nouveau par OnlyOffice."
    ),
    "META_PDF_EDITOR": lambda f: (
        f"Le document a été enregistré par {_get_converter_name(f)}, un logiciel fait pour modifier des PDF."
    ),
    "META_SUSPICIOUS_PRODUCER": lambda f: (
        f"Le document a été créé avec {_get_converter_name(f)}, "
        f"ce qui est inhabituel pour un document professionnel."
    ),
    "META_NO_METADATA": lambda f: (
        "Les métadonnées du document ont été entièrement supprimées, "
        "ce qui peut indiquer une tentative de masquer son origine."
    ),
    "META_NO_PRODUCER": lambda f: (
        "Aucune information logicielle n'est présente dans les métadonnées du document."
    ),
    "META_VIRTUAL_PRINTER": lambda f: (
        "Le fichier a été imprimé en PDF par une imprimante virtuelle : c'est une "
        "réimpression, pas le fichier produit par le logiciel de l'émetteur, donc "
        "son origine ne peut pas être vérifiée."
    ),
    "META_DOCUMENT_REPAIRED": lambda f: (
        "La structure interne du fichier était cassée et a dû être réparée pour "
        "l'ouvrir : un générateur peu soigneux, ou des octets modifiés à la main."
    ),
    "META_MALFORMED_DATE": lambda f: (
        f"Une date des propriétés du fichier n'est pas une date "
        f"({(f.details or {}).get('value', '')}) : aucun logiciel n'écrit ça, "
        "une retouche à la main oui."
    ),
    "META_NO_CREATION_DATE": lambda f: (
        "Le fichier garde une date de modification mais sa date de création a "
        "été supprimée : un autre outil l'a reconstruit."
        if f.severity == "high" else
        "Le fichier n'indique aucune date de création."
    ),
    "META_IMAGE_EDITOR": lambda f: (
        "Le document a été produit avec un éditeur d'images "
        f"({f.details.get('producer') or f.details.get('creator') or 'outil inconnu'}) "
        "plutôt qu'un outil bureautique ou métier."
        if f.details else
        "Le document a été produit avec un éditeur d'images plutôt qu'un "
        "outil bureautique ou métier."),
    "META_IMAGE_CONVERSION": lambda f: (
        "Le document a été converti depuis une image, ce qui efface la couche "
        "texte d'origine et son historique."),
    "PROVENANCE_PRODUCER_MISMATCH": lambda f: (
        f"La structure interne du PDF correspond à "
        f"{(f.details or {}).get('structural_tool', 'un outil de conversion').replace('_', ' ')}, "
        f"ce qui contredit le logiciel indiqué dans ses métadonnées."
    ),
    "PROVENANCE_LAUNDERED": lambda f: (
        f"La structure interne du PDF montre qu'il a été réécrit par "
        f"{(f.details or {}).get('structural_tool', 'un outil de conversion').replace('_', ' ')}, "
        f"mais les métadonnées Producer ont été supprimées."
    ),
    "PROVENANCE_FILE_REWRITTEN": lambda f: (
        f"Les métadonnées donnent {_rewrite_names(f)[1] or 'un autre logiciel'} "
        f"comme logiciel d'origine, mais le fichier a été écrit par "
        f"{_rewrite_names(f)[0] if (f.details or {}).get('engine') else 'une bibliothèque PDF'} : "
        f"il a été réenregistré après son émission, ce qui efface les traces "
        f"que laisse une retouche."
    ),
    "PROVENANCE_WRITER_UNVERIFIED": _writer_unverified_fr,
    "META_FUTURE_CREATION_DATE": lambda f: (
        "La date de création du PDF est définie dans le futur, "
        "ce qui est impossible pour un document légitime."
    ),
    "META_DOCUMENT_MODIFIED": lambda f: (
        "Les informations du fichier ont été mises à jour après sa création, "
        "mais ses pages sont identiques à l'original."
        if f.details and f.details.get('visible_content_changed') is False
        else f"Le fichier a été réenregistré par {f.details['delivered_by']}, un outil de serveur. "
        "Il n'a rien ajouté aux pages."
        if f.details and f.details.get('delivered_by')
        else "Le fichier a été produit en une fois à partir d'un document Word, dont il reprend les dates."
        if f.details and f.details.get('word_dates')
        else f"Le document a été modifié "
        f"{_count(int(f.details['time_difference_hours'] // 24), 'jour')} après sa création."
        if f.details and f.details.get('time_difference_hours', 0) >= 24
        else f"Le document a été modifié "
        f"{_decimal_fr(f.details['time_difference_hours'])} h après sa création."
        if f.details and f.details.get('time_difference_hours', 0) >= 1
        else f"Le document a été modifié "
        f"{_count(int(f.details['time_difference_hours'] * 60), 'minute')} après sa création."
        if f.details and f.details.get('time_difference_hours')
        else "Le document a été modifié après sa création initiale."
    ),
    "META_IMPOSSIBLE_DATES": lambda f: (
        "La date de modification est antérieure à la date de création, "
        "ce qui indique une anomalie dans les métadonnées."
    ),
}
