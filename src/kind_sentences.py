"""
Sentences of the findings that come in several kinds.

One code covers a family ("a value written apart"), and details["kind"] says
which check found it. Each kind has its own sentence, English then French.
{found} is quoted from the document, or names a program; {declared} is the
software the file names. src/summary/ shows them like any other.
"""

from src.models import Flag

# code -> theme of the summary (src/summary/themes.py)
THEMES: dict[str, str] = {
    "LAYOUT_VALUE_APART": "tampering",
    "READINGS_DIFFER": "tampering",
    "COHERENCE_IDENTIFIER": "identity",
    "COHERENCE_BANK_DETAILS": "identity",
    "COHERENCE_SUM": "tampering",
    "COHERENCE_DATE": "tampering",
    "COHERENCE_CALENDAR": "tampering",
    "TWOD_DOC_OTHER_DOCUMENT": "tampering",
    "VISUAL_GENERATOR_LEFTOVER": "visual",
    "STRUCT_ACROBAT_MARK": "tampering",
    "PROVENANCE_PAGE_OTHER_WRITER": "origin",
    "PROVENANCE_PAGE_APART": "origin",
    "META_NAMES_ERASED": "origin",
}

SENTENCES: dict[str, dict[str, tuple[str, str]]] = {
    "LAYOUT_VALUE_APART": {
        "order": ("The page is written from top to bottom, except \"{found}\", added separately.",
                  "La page est écrite de haut en bas, sauf « {found} », ajouté à part."),
        "pieces": ("The IBAN {found} is written in several pieces, each other line in one.",
                   "L'IBAN {found} est écrit en plusieurs morceaux, les autres lignes en un seul."),
        "ink": ("\"{found}\" is not in quite the same black as its line: the eye cannot see it, another program may have written it.",
                "« {found} » n'est pas tout à fait du même noir que sa ligne : c'est invisible à l'œil, un autre logiciel a pu l'écrire."),
        "setting": ("\"{found}\" is the only text of the page written this way in the file: another program may have added it.",
                    "« {found} » est le seul texte de la page écrit de cette façon dans le fichier : un autre logiciel a pu l'ajouter."),
        "font": ("\"{found}\" is not in the font of the texts around it, and the file says nothing of its own: it may have been retyped.",
                 "« {found} » n'est pas dans la police des textes voisins, et le fichier ne dit rien de la sienne : il a pu être retapé."),
        "added": ("\"{found}\" is written after the rest of the page, in a font added to the file after the others: it may have been retyped or added.",
                  "« {found} » est écrit après le reste de la page, dans une police ajoutée au fichier après les autres : il a pu être retapé ou ajouté."),
        "letters": ("A font of the file keeps characters that no text uses any more ({found}): a text was changed or removed, or pages were taken out.",
                    "Une police du fichier garde des caractères qu'aucun texte n'utilise plus ({found}) : un texte a été changé ou retiré, ou des pages ont été enlevées."),
    },
    "READINGS_DIFFER": {
        "seen": ("The page shows {found}, a value that is nowhere in its text: it was drawn separately.",
                 "La page montre {found}, une valeur absente de son texte : elle a été dessinée à part."),
        "kept": ("The file keeps {found} out of sight, while the page prints another value.",
                 "Le fichier garde {found} hors de vue, alors que la page imprime une autre valeur."),
    },
    "COHERENCE_IDENTIFIER": {
        "check_digit": ("The number {found} is not valid: its check digits do not follow from the others.",
                        "Le numéro {found} n'est pas valide : sa clé de contrôle ne correspond pas à ses autres chiffres."),
    },
    "COHERENCE_BANK_DETAILS": {
        "rib_iban": ("The bank details {found} and the IBAN are two different accounts.",
                     "Le RIB {found} et l'IBAN désignent deux comptes différents."),
        "rib_key": ("The bank details {found} are not valid: the key does not follow from the account.",
                    "Le RIB {found} n'est pas valide : sa clé ne correspond pas au compte."),
        "bic_bank": ("The BIC {found} is not the one of the bank of the IBAN.",
                     "Le BIC {found} n'est pas celui de la banque de l'IBAN."),
        "bic_country": ("The BIC {found} and the IBAN are not of the same country.",
                        "Le BIC {found} et l'IBAN ne sont pas du même pays."),
        "iban_letters": ("The IBAN {found} has letters O in place of zeros.",
                         "L'IBAN {found} contient des lettres O à la place de zéros."),
    },
    "COHERENCE_SUM": {
        "list_total": ("The lines of the list do not make its total, {found}.",
                       "Les lignes de la liste ne donnent pas son total, {found}."),
        "balance": ("The balance {found} does not follow from the one above it, unlike all the others.",
                    "Le solde {found} ne découle pas du précédent, contrairement à tous les autres."),
        "product": ("A calculation printed on the page is wrong: {found}.",
                    "Un calcul imprimé sur la page est faux : {found}."),
    },
    "COHERENCE_DATE": {                 # {found}: the thing, then the day of the document
        "not_yet": ("The page prints something that did not exist yet on the day of the document: {found}.",
                    "La page imprime quelque chose qui n'existait pas encore à la date du document : {found}."),
        "no_longer": ("The page prints something abolished long before the day of the document: {found}.",
                      "La page imprime quelque chose qui n'existait plus depuis longtemps à la date du document : {found}."),
        "never": ("The page charges a VAT rate that has never existed in France: {found}.",
                  "La page applique un taux de TVA qui n'a jamais existé en France : {found}."),
        "ceiling": ("The social security ceiling of the pay slip is the one of another year: {found}.",
                    "Le plafond de la sécurité sociale du bulletin est celui d'une autre année : {found}."),
    },
    "COHERENCE_CALENDAR": {
        "no_such_day": ("The page prints a date that does not exist: {found}.",
                        "La page imprime une date qui n'existe pas : {found}."),
        "weekday": ("The page prints \"{found}\", but that date is not that day of the week.",
                    "La page imprime « {found} », mais cette date ne tombe pas ce jour de la semaine."),
        "duration": ("The page prints a duration that its two dates do not make: {found}.",
                     "La page imprime une durée qui ne correspond pas à ses deux dates : {found}."),
    },
    "TWOD_DOC_OTHER_DOCUMENT": {        # the kind of document the code was issued for
        "invoice": ("The 2D-Doc barcode on this page was issued for an invoice: it is not the one of this document.",
                    "Le code 2D-Doc de cette page a été émis pour une facture : ce n'est pas celui de ce document."),
        "tax_document": ("The 2D-Doc barcode on this page was issued for a tax notice: it is not the one of this document.",
                         "Le code 2D-Doc de cette page a été émis pour un avis d'impôt : ce n'est pas celui de ce document."),
        "payslip": ("The 2D-Doc barcode on this page was issued for a payslip: it is not the one of this document.",
                    "Le code 2D-Doc de cette page a été émis pour un bulletin de paie : ce n'est pas celui de ce document."),
        "bank_statement": ("The 2D-Doc barcode on this page was issued for a bank statement: it is not the one of this document.",
                           "Le code 2D-Doc de cette page a été émis pour un relevé de compte : ce n'est pas celui de ce document."),
    },
    "VISUAL_GENERATOR_LEFTOVER": {
        "empty_value": ("The page prints \"{found}\": a program writes it when a value is missing.",
                        "La page imprime « {found} » : un programme l'écrit quand une valeur manque."),
        "narrow_column": ("The page prints {found} in place of a value: a spreadsheet does it when the column is too narrow.",
                          "La page imprime {found} à la place d'une valeur : un tableur le fait quand la colonne est trop étroite."),
        "template_field": ("The page comes from a template whose field \"{found}\" was never filled in.",
                           "La page vient d'un modèle dont le champ « {found} » n'a pas été rempli."),
        "filler": ("The page still holds the filler text of a template: \"{found}\".",
                   "La page garde le faux texte d'un modèle : « {found} »."),
        "missing_image": ("The page prints an error message in place of an image: \"{found}\".",
                          "La page imprime un message d'erreur à la place d'une image : « {found} »."),
        "lost_euro": ("The page prints a question mark in place of the euro sign: {found}",
                      "La page imprime un point d'interrogation à la place du signe euro : {found}"),
        "draft_number": ("{found} is the number of a draft: an issued invoice has another one.",
                         "{found} est le numéro d'un brouillon : une facture émise en a un autre."),
        "broken_accents": ("The accents of ordinary words are broken (\"{found}\"): a program misread its own text.",
                           "Les accents de mots courants sont abîmés (« {found} ») : un programme a mal relu son propre texte."),
    },
    "STRUCT_ACROBAT_MARK": {
        "copy_mark": ("The mark \"{found}\" was laid over the page in Acrobat after the file was created: compare with the original.",
                      "La mention « {found} » a été posée sur la page dans Acrobat après la création du fichier : comparez avec l'original."),
        "blackout": ("Part of the page was blacked out in Acrobat: the file no longer holds what was there. Ask for the original.",
                     "Une partie de la page a été noircie dans Acrobat : le fichier ne contient plus ce qui s'y trouvait. Demandez l'original."),
    },
    "META_NAMES_ERASED": {
        "erased": ("The name of the software was erased from the file, but an earlier version still in it says {found}.",
                   "Le nom du logiciel a été effacé du fichier, mais une version précédente, encore dedans, indique {found}."),
        "replaced": ("The file names {declared}, but an earlier version still in it says {found}: the name was changed.",
                     "Le fichier indique {declared}, mais une version précédente, encore dedans, indique {found} : le nom a été changé."),
    },
    "PROVENANCE_PAGE_APART": {
        "recompressed": ("One page was saved again by another program than the rest of the file, made by {declared}: its text may have been changed.",
                         "Une page a été réenregistrée par un autre logiciel que le reste du fichier, créé par {declared} : son texte a pu être modifié."),
    },
    "PROVENANCE_PAGE_OTHER_WRITER": {
        "generator": ("The file says it comes from {declared}, but its page was written by {found}: that name is false, or the page was made again.",
                      "Le fichier dit venir de {declared}, mais sa page a été écrite par {found} : ce nom est faux, ou la page a été refaite."),
        "rewritten": ("The page was written again by other software after {declared} made it, as an editing tool does.",
                      "La page a été réécrite par un autre logiciel après sa création par {declared}, comme le fait un outil de retouche."),
    },
}


def kind_sentence(flag: Flag, lang: str) -> str:
    """The sentence of a finding, in English or French.

    Example:
        >>> flag = Flag("high", "LAYOUT_VALUE_APART", "", {"kind": "order", "found": "4 800,00"})
        >>> kind_sentence(flag, "en")
        'The page is written from top to bottom, except "4 800,00", added separately.'
    """
    details = flag.details or {}
    return SENTENCES[flag.code][details["kind"]][lang == "fr"].format(**details)
