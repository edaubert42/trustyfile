"""
French sentences: what the PDF file holds: versions, forms, attachments, signatures.
"""

from src.summary.fr.formats import _date_fr
from src.summary.wording import _count, _first, _named, _revisions_sentence

_LATER_FR = {
    "font": "une police qu'il contient{name} a été fabriquée plus tard",
    "colour profile": "le profil de couleur qu'il contient a été fabriqué plus tard",
    "toolkit": "l'outil qui a écrit ses propriétés{name} a été fabriqué plus tard",
    "software": "le logiciel qu'il nomme{name} est sorti plus tard",
}
_KEPT_TEXT_FR = {
    "drawing": "une ligne de texte désactivée dans ses instructions de dessin",
    "screen reader text": "un texte destiné aux lecteurs d'écran",
    "form data": "un total dans les données de son formulaire",
    "property": "un total dans ses propriétés",
    "earlier title": "un ancien titre",
}

SENTENCES: dict[str, callable] = {
    "STRUCT_ACROFORM_DETECTED": lambda f: (
        f"Le PDF contient {_count((f.details or {}).get('total_count', '?'), 'champ')} de "
        "formulaire : toute personne qui l'ouvre peut en changer la valeur."
    ),
    "STRUCT_SIGNATURE_ISSUER_VERIFIED": lambda f: (
        "Le document est signé par l'entreprise qu'il nomme, avec un certificat "
        f"reconnu par l'UE ({(f.details or {}).get('signer', 'signataire inconnu')}), "
        "et rien n'a changé depuis la signature."
    ),
    "STRUCT_SIGNATURE_TRUSTED": lambda f: (
        "Le document porte une signature numérique valide reconnue par l'UE "
        f"({(f.details or {}).get('signer', 'signataire inconnu')})."
    ),
    "STRUCT_SIGNATURE_TRUSTED_EXPIRED": lambda f: (
        "Le document porte une signature numérique reconnue par l'UE "
        f"({(f.details or {}).get('signer', 'signataire inconnu')}) ; son certificat "
        "a peut-être expiré depuis."
    ),
    "STRUCT_SIGNATURE_UNVERIFIED": lambda f: (
        "Le document porte une signature numérique, mais elle n'a pas pu être vérifiée ici."
    ),
    "STRUCT_MARKUP_ANNOTATIONS": lambda f: (
        "Quelqu'un a dessiné, surligné ou écrit sur le document après son émission."
    ),
    "STRUCT_ACROBAT_TEXT_EDIT": lambda f: (
        "Du texte de ce document a été modifié avec l'outil d'édition de texte "
        "d'Adobe Acrobat."
    ),
    "STRUCT_EDITOR_MARKER": lambda f: (
        f"Du contenu a été ajouté ou modifié sur ce document avec "
        f"{', '.join(sorted((f.details or {}).get('editors') or [])) or 'un éditeur PDF'}, "
        f"qui a laissé sa marque dans la page."
    ),
    "STRUCT_EMPTY_TEXT_OPERATOR": lambda f: (
        "Du texte a été supprimé de ce document avec un éditeur PDF : "
        "l'instruction qui le dessinait est encore dans la page, vidée."
    ),
    "STRUCT_OTHER_PAGE_VERSION": lambda f: (
        f"Le fichier contient encore une autre version de la page, qu'aucun lecteur n'affiche : "
        f"elle indique « {_first(f)['old']} » là où la page indique « {_first(f)['new']} »."
    ),
    "STRUCT_HIDDEN_PAGE": lambda f: (
        f"Le fichier contient une page qu'aucun lecteur n'affiche plus. Elle commence par : "
        f"« {f.details['text']} »."
    ),
    "STRUCT_ATTACHED_OTHER_VERSION": lambda f: (
        f"Un PDF joint à ce fichier est le même document avec d'autres valeurs : il indique "
        f"« {_first(f)['old']} » là où la page indique « {_first(f)['new']} »."
    ),
    "STRUCT_FORM_VALUE_MISMATCH": lambda f: (
        f"Le champ « {_first(f)['name']} » du formulaire affiche « {_first(f)['shown']} », "
        f"mais le fichier enregistre « {_first(f)['stored']} »."
    ),
    "STRUCT_FORM_BOX_MISMATCH": lambda f: (
        f"La case « {_first(f)['name']} » est cochée sur la page, mais le fichier "
        f"l'enregistre comme non cochée."
    ),
    "STRUCT_FORM_TOTAL_MISMATCH": lambda f: (
        f"Le formulaire calcule lui-même le champ « {_first(f)['name']} » : ses champs font "
        f"{_first(f)['stored']}, mais il contient {_first(f)['shown']}."
    ),
    "STRUCT_FORM_VALUE_TOO_LONG": lambda f: (
        f"Le champ « {_first(f)['name']} » du formulaire contient « {_first(f)['shown']} », plus "
        f"long que les {_first(f)['stored']} caractères qu'il accepte : la valeur n'a pas été "
        f"saisie dans le formulaire."
    ),
    "STRUCT_INCREMENTAL_UPDATES": lambda f: (
        "Le PDF a été réenregistré après sa création, mais ses pages sont "
        "identiques à l'original : seules des métadonnées ou pièces jointes ont changé."
        if f.details and f.details.get('visible_content_changed') is False
        else "Le PDF a été écrit en plusieurs enregistrements, à partir d'une page blanche."
        if f.details and f.details.get('original_blank')
        else _revisions_sentence(f.details.get('edit_count'), "fr")
        if f.details else "Le PDF a été modifié après sa création initiale."
    ),
    "STRUCT_DELETED_OBJECTS": lambda f: (
        "Le PDF contient des objets supprimés (données fantômes), "
        "suggérant que du contenu a été retiré mais des traces subsistent."
    ),
    "STRUCT_HIDDEN_MODIFICATION": lambda f: (
        "Le fichier a été réenregistré sans mettre à jour sa date de "
        "modification, mais aucun contenu existant n'a été modifié."
        if f.details and f.details.get('nothing_altered')
        else "Le fichier a été modifié après sa création, mais sa date de "
             "modification n'a pas été mise à jour — comme pour cacher la retouche."),
    "STRUCT_JAVASCRIPT_DETECTED": lambda f: (
        "Le PDF contient du code JavaScript, ce qui est suspect "
        "et potentiellement dangereux."
    ),
    "STRUCT_EMBEDDED_FILES": lambda f: (
        f"Le PDF contient {_count(f.details.get('file_count', '?'), 'fichier embarqué', 'fichiers embarqués')}, "
        + ("qui pourrait être malveillant." if f.details.get('file_count') == 1
           else "qui pourraient être malveillants.")
        if f.details else "Le PDF contient des fichiers embarqués."
    ),
    "STRUCT_ATTACHMENT_REPLACED": lambda f: (
        "Un fichier joint au document n'a pas l'empreinte ou la taille notée à côté de lui : "
        "il a sans doute été remplacé."
    ),
    "STRUCT_EINVOICE_XML_MISSING": lambda f: (
        "Le document se dit facture électronique, mais son fichier de données a disparu "
        "(certains outils qui compressent les PDF le perdent aussi) : les montants imprimés ne peuvent "
        "pas lui être comparés."
    ),
    "STRUCT_HIDDEN_ANNOTATIONS": lambda f: (
        "Des annotations cachées ont été trouvées dans le PDF."
    ),
    "STRUCT_SUSPICIOUS_ANNOTATIONS": lambda f: (
        "Des types d'annotations suspects ont été trouvés dans le PDF "
        "(pièces jointes, multimédia, etc.)."
    ),
    "STRUCT_XMP_EDITOR_MISMATCH": lambda f: (
        f"Le scan porte la trace d'un passage par {(f.details or {}).get('detected_editor', 'un autre outil')}."
        if (f.details or {}).get("is_scanned") else
        f"Créé avec {(f.details or {}).get('original_producer') or 'un outil'}, "
        f"puis enregistré avec {(f.details or {}).get('detected_editor', 'un autre outil')}."
    ),
    "STRUCT_XMP_DATE_MISMATCH": lambda f: (
        f"Les métadonnées XMP du fichier gardent la trace d'un changement "
        f"{f.details['difference_days']} jours après la date de modification "
        f"affichée."
        if f.details and f.details.get("date_field") == "ModifyDate" else
        f"La date de création affichée est antérieure de "
        f"{f.details['difference_days']} jours à celle enregistrée dans les "
        f"métadonnées XMP du fichier — signe d'une date antidatée."
        if f.details and f.details.get("difference_days")
        else "La date de création affichée ne correspond pas à celle "
        "enregistrée dans les métadonnées XMP du fichier."
    ),
    "STRUCT_PAGE_TWO_WRITERS": lambda f: (
        f"Deux programmes ont écrit la page {f.details['page_number']} : un dessin posé sur la ligne "
        f"« {f.details['text']} » ne vient pas du même que le reste de la page. C'est ce que laisse une "
        "valeur cachée ou redessinée, ou une petite image ajoutée par un logiciel."
        if f.details.get("drawn") else
        f"Deux programmes ont écrit la page {f.details['page_number']} : « {f.details['text']} » ne vient "
        "pas du même que le reste de la page. C'est ce que laisse un texte retapé sur un document, "
        "ou une mention ajoutée par un logiciel."
    ),
    "STRUCT_KEPT_TEXT_DIFFERS": lambda f: (
        f"Le fichier garde {_KEPT_TEXT_FR[f.details['place']]}"
        + (f" qui ne correspond pas à la page (« {f.details['text']} »)" if f.details["text"] else "")
        + " : soit la page a été modifiée depuis, soit cela vient d'un ancien document qui a servi de modèle."
        if f.details else "Le fichier garde un texte qui ne correspond pas à la page."
    ),
    "STRUCT_DATE_AFTER_LAST_SAVE": lambda f: (
        f"Le fichier indique un dernier enregistrement le {_date_fr(f.details['last_save'])}, mais "
        f"{_LATER_FR.get(f.details['place'], 'il contient une date postérieure').format(name=_named(f, ', « ', ' »,'))} "
        f"({_date_fr(f.details['date'])}) : il a sans doute été créé ou modifié "
        f"depuis (certains outils régénèrent aussi un ancien document en gardant ses dates)."
        if f.details else "Le fichier contient une date postérieure à son dernier enregistrement."
    ),
    "STRUCT_SIGNATURE_MODIFIED_AFTER_SIGNING": lambda f: (
        "Le document a été modifié après avoir été signé : sa signature "
        "numérique ne couvre plus ce que la page affiche."
    ),
    "STRUCT_SIGNATURE_REMOVED": lambda f: (
        "Le document contient une signature numérique vide, qui ne protège rien : soit elle a été "
        "effacée, soit le document a été envoyé avant d'être signé."
        if (f.details or {}).get("trace") == "emptied"
        else "Le document a été signé, puis sa signature a été retirée : le fichier en garde "
             "des traces (certains outils qui compressent ou fusionnent des PDF la perdent aussi)."
    ),
    "STRUCT_CLAIMED_SIG_MISSING": lambda f: (
        "La page affirme porter une signature électronique certifiée, mais le fichier n'en contient "
        "aucune (un document signé puis réimprimé en PDF la perd aussi)."
    ),
    "STRUCT_SIGNATURE_INVALID": lambda f: (
        "La signature numérique du document a échoué à la vérification "
        "cryptographique : elle n'a pas été faite avec la clé du certificat "
        "qu'elle porte."
    ),
    "STRUCT_SIGNATURE_SELF_SIGNED": lambda f: (
        "Le document est signé avec un certificat fait par le signataire : on peut y écrire n'importe quel nom."
    ),
    "STRUCT_SIGNATURE_NOT_TRUSTED": lambda f: (
        "Le document est signé, mais le certificat ne figure pas sur la liste "
        "de confiance de l'UE."
    ),
    "STRUCT_SIGNATURE_UNVERIFIABLE": lambda f: (
        "Le document porte une signature dans un format qui n'a pas pu être vérifié."
    ),
}
