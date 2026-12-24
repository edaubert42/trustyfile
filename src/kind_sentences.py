"""
Sentences of the findings that come in several kinds.

One code covers a family ("a value written apart"), and details["kind"] says
which check found it. Each kind has its own sentence, English then French.
{found} is quoted from the document. src/summary.py shows them like any other.
"""

from src.models import Flag

# code -> theme of the summary (src/summary.py)
THEMES: dict[str, str] = {
    "LAYOUT_VALUE_APART": "tampering",
    "READINGS_DIFFER": "tampering",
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
    },
    "READINGS_DIFFER": {
        "seen": ("The page shows {found}, a value that is nowhere in its text: it was drawn separately.",
                 "La page montre {found}, une valeur absente de son texte : elle a été dessinée à part."),
        "kept": ("The file keeps {found} out of sight, while the page prints another value.",
                 "Le fichier garde {found} hors de vue, alors que la page imprime une autre valeur."),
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
