"""
The French sentence of each finding, one file per family of codes.

Each code maps to a function that takes the Flag and returns its sentence.
"""

from src import kind_sentences
from src.kind_sentences import kind_sentence
from src.summary.fr import content, figures, origin, page, status, structure

SENTENCE_TEMPLATES_FR: dict[str, callable] = {
    **{code: lambda f: kind_sentence(f, "fr") for code in kind_sentences.SENTENCES},
    **origin.SENTENCES,
    **structure.SENTENCES,
    **page.SENTENCES,
    **figures.SENTENCES,
    **content.SENTENCES,
    **status.SENTENCES,
}
