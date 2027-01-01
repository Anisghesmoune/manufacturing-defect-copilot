"""Contrôle de chaque phrase rédigée par le LLM contre l'étape de SOP qu'elle cite.

La présence d'une citation ne prouve rien : le modèle peut citer l'étape 3.1 en recopiant la 3.2.
On vérifie donc que les mots et les nombres de la phrase viennent bien du passage cité.
Ce contrôle est lexical : il suppose que le rapport et les SOP sont dans la même langue, et il ne
détecte pas une négation ajoutée. La validation humaine reste obligatoire.
"""

from __future__ import annotations

import re
import unicodedata

MIN_WORD_SUPPORT = 0.6

_WORD = re.compile(r"[a-z]{4,}")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_STOPWORDS = frozenset(
    "avec dans pour cette cela elle elles leur leurs entre sous avant apres puis ainsi tout tous toute toutes "
    "etre sont soit doit doivent afin selon chez plus moins comme that this with from before after then must "
    "should shall have been into when where which cause causee probable due".split()
)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


def content_stems(text: str) -> set[str]:
    """Débuts de mots (5 lettres), pour tolérer les accords et les conjugaisons."""
    return {w[:5] for w in _WORD.findall(_fold(text)) if w not in _STOPWORDS}


def numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(re.sub(r"(\d),(\d)", r"\1.\2", text)))


def word_support(statement: str, source: str) -> float:
    """Part des mots porteurs de sens de `statement` présents dans `source`."""
    stems = content_stems(statement)
    return len(stems & content_stems(source)) / len(stems) if stems else 0.0


def is_supported(statement: str, source: str) -> bool:
    return numbers(statement) <= numbers(source) and word_support(statement, source) >= MIN_WORD_SUPPORT
