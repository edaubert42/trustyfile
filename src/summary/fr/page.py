"""
French sentences: what the page shows: covered or hidden text, fonts, images, QR codes.
"""

from src.summary.fr.formats import _eur_fr
from src.summary.wording import _count

SENTENCES: dict[str, callable] = {
    "FONTS_NOT_EMBEDDED": lambda f: (
        "Certaines polices ne sont pas intégrées au fichier "
        f"({', '.join((f.details or {}).get('non_embedded_fonts', []))}) : courant "
        "avec les logiciels de bureautique."
    ),
    "FONTS_SYSTEM_FONTS": lambda f: (
        "Le document utilise des polices système courantes "
        f"({', '.join((f.details or {}).get('system_fonts', []))}), comme la plupart "
        "des logiciels de bureautique."
    ),
    "IMAGES_EXCESSIVE_COUNT": lambda f: (
        f"Le document contient beaucoup d'images ({(f.details or {}).get('image_count', '?')} "
        f"pour {_count((f.details or {}).get('page_count', '?'), 'page')})."
    ),
    "OVERLAY_DUPLICATED_TEXT": lambda f: (
        "Une ligne de texte a été collée une seconde fois par-dessus elle-même."
    ),
    "OVERLAY_FREEHAND_DRAWING": lambda f: (
        "Un trait dessiné à la main a été intégré à la page."
    ),
    "FONTS_EXCESSIVE_DIVERSITY": lambda f: (
        f"Le document utilise {f.details.get('font_count', 'beaucoup de')} polices différentes, "
        f"ce qui est inhabituel pour un document professionnel."
        if f.details else "Le document utilise un nombre excessif de polices."
    ),
    "FONTS_HIGH_DIVERSITY": lambda f: (
        f"Le document utilise {f.details.get('font_count', 'plusieurs')} polices différentes, "
        f"plus que la normale pour un document professionnel."
        if f.details else "Le document utilise plus de polices que la normale."
    ),
    "FONTS_MIXED_SUBSETS": lambda f: (
        f"La police \"{f.details.get('font_name', 'inconnue')}\" apparaît en formes "
        f"sous-ensemble et complète, ce qui peut indiquer une modification de texte."
        if f.details else "Une police apparaît sous formes mixtes, suggérant une modification."
    ),
    "FONTS_MIDLINE_CHANGE": lambda f: (
        "Un changement de police a été détecté en milieu de ligne, "
        "suggérant que le texte a été modifié après sa création."
    ),
    "FONTS_MIDWORD_CHANGE": lambda f: (
        "Une partie d'un mot est écrite dans une autre police, comme si ces "
        "caractères avaient été retapés par-dessus l'original."
    ),
    "FONTS_TOUNICODE_DIGIT_COLLISION": lambda f: (
        "Le modèle du courrier contient encore une ancienne version, qui n'est pas "
        "visible. Les valeurs signées par son 2D-Doc correspondent à la page."
        if f.details and f.details.get('letter_template')
        else f"La page montre un {f.details['hits'][0]['shown']}, mais le fichier déclare un "
        f"{f.details['hits'][0]['read']} : ce que vous voyez n'est pas ce que lisent les logiciels."
        if f.details and f.details.get('hits')
        else "Certains chiffres de la page ne sont pas ceux que les logiciels lisent dans le fichier."
    ),
    "FONTS_DUPLICATE_MICRO_SUBSET": lambda f: (
        f"« {f.details['hits'][0]['text']} » est écrit avec sa propre copie de la police, "
        f"comme si on l'avait retapé."
        if f.details and f.details.get('hits')
        else "Un montant est écrit avec sa propre copie de la police, comme s'il avait été retapé."
    ),
    "FONTS_CROSSLINE_RARE_VALUE_FAMILY": lambda f: (
        f"« {f.details['hits'][0]['text']} » n'est pas dans la même police que son libellé "
        f"« {f.details['hits'][0]['label']} », comme si la valeur avait été retapée."
        if f.details and f.details.get('hits')
        else "Une valeur n'est pas dans la même police que son libellé, comme si elle avait été retapée."
    ),
    "IMAGES_PASTE_NOISE_ANOMALY": lambda f: (
        "Une zone du document présente des patterns de bruit anormaux "
        "cohérents avec une opération de copier-coller."
    ),
    "OVERLAY_COVER_AND_RETYPE": lambda f: (
        f"Une valeur semble avoir été masquée puis remplacée : "
        f"« {f.details.get('covered', '')} » a été cachée et "
        f"« {f.details.get('replacement', '')} » placée par-dessus."
        if f.details and f.details.get('covered') is not None
        else "Une valeur semble avoir été masquée par un rectangle puis ressaisie par-dessus."
    ),
    "OVERLAY_COVER_AND_RETYPE_CONFIRMED": lambda f: (
        f"Une valeur a été masquée puis remplacée : "
        f"« {f.details.get('covered', '')} » a été cachée et "
        f"« {f.details.get('replacement', '')} » placée par-dessus. Ceci est "
        f"corroboré par les métadonnées Producer/Creator du document, qui "
        f"indiquent qu'il a été enregistré par un outil d'édition interactif."
        if f.details and f.details.get('covered') is not None
        else ("Une valeur a été masquée par un rectangle puis ressaisie "
              "par-dessus, corroboré par les métadonnées Producer/Creator du "
              "document indiquant l'usage d'un outil d'édition interactif.")
    ),
    "OVERLAY_OPAQUE_FILL_OVER_TEXT": lambda f: (
        f"Un rectangle opaque recouvre du texte toujours présent "
        f"(« {f.details.get('hidden', '')} »), qui reste récupérable en dessous."
        if f.details and f.details.get('hidden')
        else "Un rectangle opaque recouvre du texte encore récupérable en dessous."
    ),
    "OVERLAY_CONFLICTING_TEXT": lambda f: (
        "Le modèle du courrier contient encore une ancienne version, qui n'est pas "
        "visible. Les valeurs signées par son 2D-Doc correspondent à la page."
        if f.details and f.details.get('letter_template')
        else "Deux valeurs contradictoires se superposent au même endroit, "
        "suggérant que la valeur d'origine a été ressaisie."
    ),
    "OVERLAY_REVISION_VALUE_CHANGED": lambda f: (
        f"Une valeur a changé entre deux versions : "
        f"« {f.details.get('old_value', '')} » est devenue "
        f"« {f.details.get('new_value', '')} »."
        if f.details and f.details.get('old_value') is not None
        else "Une valeur a changé entre deux versions."
    ),
    "OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED": lambda f: (
        f"Une valeur a changé entre deux versions : "
        f"« {f.details.get('old_value', '')} » est devenue "
        f"« {f.details.get('new_value', '')} ». Ceci est corroboré par le fait "
        f"que la version ayant introduit ce changement a été enregistrée par "
        f"un outil d'édition interactif."
        if f.details and f.details.get('old_value') is not None
        else ("Une valeur a changé entre deux versions, "
              "corroboré par le fait que la version ayant introduit "
              "ce changement a été enregistrée par un outil d'édition "
              "interactif.")
    ),
    "OVERLAY_REVISION_TEXT_CHANGED": lambda f: (
        f"La mention « {f.details['old_value']} » a été retirée entre deux versions "
        f"enregistrées de ce document."
        if f.details and f.details.get('old_value') and not f.details.get('new_value') else
        f"Un texte a été réécrit entre deux versions enregistrées de ce "
        f"document : « {f.details.get('old_value', '')} » est devenu "
        f"« {f.details.get('new_value', '')} »."
        if f.details and f.details.get('old_value') is not None
        else "Un texte a été réécrit entre deux versions enregistrées de ce document."
    ),
    "OVERLAY_ANNOTATION_OVER_VALUE": lambda f: (
        f"Quelqu'un a saisi « {f.details['new_value']} » par-dessus "
        f"« {f.details['old_value']} », que la page contient encore dessous."
    ),
    "OVERLAY_VECTOR_OUTLINED_TOTAL": lambda f: (
        "Le total à payer est dessiné, pas écrit : aucun texte ne se trouve derrière "
        "ses chiffres, contrairement au reste de la page."
    ),
    "OVERLAY_IMAGE_SHOWS_OTHER_VALUE": lambda f: (
        f"Une image montre « {f.details['new_value']} » par-dessus "
        f"« {f.details['old_value']} », que la page contient encore dessous."
    ),
    "OVERLAY_IMAGE_OVER_VALUE": lambda f: (
        f"Une image est placée sur une valeur toujours présente "
        f"(« {f.details.get('covered', '')} »), qui reste récupérable en dessous."
        if f.details and f.details.get('covered')
        else "Une image est placée sur une valeur encore récupérable en dessous."
    ),
    "OVERLAY_IMAGE_OVER_TEXT": lambda f: (
        f"Une image est placée sur du texte toujours présent "
        f"(« {f.details.get('covered', '')} »), qui reste récupérable en dessous."
        if f.details and f.details.get('covered')
        else "Une image est placée sur du texte encore récupérable en dessous."
    ),
    "INVISIBLE_TEXT_VALUE_CONFLICT": lambda f: (
        f"Une copie invisible d'une valeur ne correspond pas à ce qui est "
        f"affiché sur la page : le texte caché indique "
        f"« {f.details.get('instances', [{}])[0].get('hidden', '')} » alors que le "
        f"texte visible indique "
        f"« {f.details.get('instances', [{}])[0].get('visible', '')} ». Un lecteur "
        f"extrayant le texte obtiendrait une valeur différente de celle vue par "
        f"un humain."
        if f.details and f.details.get('instances')
        else ("Une copie invisible d'une valeur ne correspond pas à ce qui est "
              "affiché sur la page.")
    ),
    "INVISIBLE_TEXT_VALUE_CONFLICT_CONFIRMED": lambda f: (
        f"Une copie invisible d'une valeur ne correspond pas à ce qui est "
        f"affiché sur la page : le texte caché indique "
        f"« {f.details.get('instances', [{}])[0].get('hidden', '')} » alors que le "
        f"texte visible indique "
        f"« {f.details.get('instances', [{}])[0].get('visible', '')} ». Ceci est "
        f"corroboré par les métadonnées Producer/Creator du document, qui "
        f"indiquent qu'il a été enregistré par un outil d'édition interactif."
        if f.details and f.details.get('instances')
        else ("Une copie invisible d'une valeur ne correspond pas à ce qui est "
              "affiché sur la page, corroboré par les métadonnées "
              "Producer/Creator du document indiquant l'usage d'un outil "
              "d'édition interactif.")
    ),
    "INVISIBLE_TEXT_INJECTION": lambda f: (
        f"Du texte invisible porteur d'une valeur "
        f"(« {f.details.get('instances', [{}])[0].get('hidden', '')} ») est "
        f"caché dans une zone vide de la page."
        if f.details and f.details.get('instances')
        else "Du texte invisible porteur d'une valeur est caché dans une zone vide de la page."
    ),
    "FORENSICS_ELA_MAJOR_EDIT": lambda f: (
        "L'analyse des niveaux d'erreur révèle une zone dont l'historique de "
        "compression diffère nettement du reste de la page, ce qui est compatible avec "
        "un collage ou une retouche."),
    "FORENSICS_ELA_MINOR_EDIT": lambda f: (
        "L'analyse des niveaux d'erreur révèle une petite zone à l'historique "
        "de compression différent : retouche possible."),
    "VISUAL_QR_URL_SHORTENER": lambda f: (
        f"Un QR code utilise un raccourcisseur d'URL ({f.details.get('domain', 'inconnu')}), "
        f"ce qui peut masquer la vraie destination."
        if f.details else "Un QR code utilise un raccourcisseur d'URL."
    ),
    "VISUAL_QR_SUSPICIOUS_TLD": lambda f: (
        f"Un QR code pointe vers un domaine suspect "
        f"({f.details.get('domain', 'inconnu')})."
        if f.details else "Un QR code pointe vers un domaine suspect."
    ),
    "VISUAL_QR_EPC_IBAN_MISMATCH": lambda f: (
        f"Le QR code de paiement crédite le compte {(f.details or {}).get('qr_iban', '')}, "
        f"mais la page affiche {(f.details or {}).get('iban', 'un autre compte')}."
    ),
    "VISUAL_QR_EPC_KEPT_MISMATCH": lambda f: (
        "Une image du fichier est un QR code de paiement qui ne correspond pas à la page : il "
        + (f"paie sur le compte {f.details['qr_iban']}, alors que la page affiche {f.details['iban']}"
           if "qr_iban" in (f.details or {}) else
           f"demande {_eur_fr((f.details or {}).get('qr_amount', 0))} EUR, un montant absent du document")
        + ". Soit le document a été modifié, soit l'image vient d'un ancien document qui a servi de modèle."
    ),
    "VISUAL_QR_AMOUNT_MISMATCH": lambda f: (
        f"Le QR code du document indique {f.details['amount']}, ce n'est pas le total imprimé."
    ),
    "VISUAL_QR_EPC_AMOUNT_MISMATCH": lambda f: (
        f"Le QR code de paiement demande {(f.details or {}).get('qr_amount', 0):.2f} EUR, "
        "un montant qui n'est imprimé nulle part dans le document."
    ),
    "VISUAL_QR_DOMAIN_MISMATCH": lambda f: (
        f"Un QR code pointe vers {f.details.get('qr_domain', 'un domaine inattendu')}, "
        f"qui ne correspond pas aux domaines attendus."
        if f.details else "Un domaine de QR code ne correspond pas au domaine attendu."
    ),
    "VISUAL_CONVERTER_WATERMARK": lambda f: (
        f"Un filigrane de convertisseur/éditeur a été détecté "
        f"(\"{f.details.get('matched_text', '')}\")."
        if f.details and f.details.get('matched_text')
        else "Un filigrane de convertisseur/éditeur a été détecté."
    ),
    "IMAGES_SCREENSHOT_DETECTED": lambda f: (
        "Une image aux dimensions typiques d'un écran a été détectée, "
        "suggérant que le document est peut-être une capture d'écran."
    ),
    "IMAGES_IMAGE_ONLY_PDF": lambda f: (
        "Le document n'est fait que d'images, sans texte : scan, photo ou capture d'écran."
    ),
    "IMAGES_MOSTLY_IMAGE_PDF": lambda f: (
        "Le document est principalement composé d'images avec très peu de texte."
    ),
    "IMAGES_NO_IMAGES": lambda f: (
        "Le document ne contient aucune image (pas de logo ni d'en-tête), ce qui est "
        "inhabituel pour un document professionnel."
    ),
    "IMAGES_EXIF_DATE_AFTER_DOC": lambda f: (
        "Une image intégrée porte une date EXIF POSTÉRIEURE à la date de "
        "création du document : elle a été créée après le document lui-même."),
    "IMAGES_EXIF_EDITOR_SOFTWARE": lambda f: (
        "Une image intégrée a été enregistrée par un éditeur d'images (selon "
        "ses données EXIF). Courant pour un logo ; significatif seulement "
        "avec d'autres indices."),
}
