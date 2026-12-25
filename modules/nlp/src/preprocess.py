"""Module 2 (NLP) — Partie 1 : Nettoyage, RegEx et normalisation des tickets PCB.

Applique directement les notions du Chapitre 7 (Text Mining, RegEx, Prétraitement)
au contexte industriel d'une ligne de fabrication de cartes électroniques (PCB) :
1. Mise en minuscules (uniformisation du vocabulaire)
2. Expansion d'abréviations d'atelier avec frontières de mots RegEx (`\\b...\\b`)
3. Nettoyage de la ponctuation bruitée tout en préservant les codes machines (`cnc-03`, `l2`)
   et les accents français
4. Tokenisation + filtrage des stop words pour la Baseline TF-IDF, en préservant
   STRICTEMENT les mots de négation (`pas`, `non`, `sans`, `not`, `no`, ...).
"""

from __future__ import annotations

import re


# Abréviations courantes dans les journaux de poste / tickets de maintenance PCB (FR + EN)
INDUSTRIAL_ABBREVIATIONS: dict[str, str] = {
    "cc": "court-circuit",
    "co": "circuit ouvert",
    "def": "defaut",
    "déf": "defaut",
    "temp": "temperature",
    "maint": "maintenance",
    "ctrl": "controle",
    "op": "operateur",
    "pb": "probleme",
    "verif": "verification",
    "vérif": "verification",
    "chgt": "changement",
    "pcs": "pieces",
    "urg": "urgent",
    "err": "erreur",
    "dmg": "damaged",
    "insp": "inspection",
}

# Mots de négation critiques : NE JAMAIS les supprimer !
# Sinon "pas de court-circuit" deviendrait "court-circuit" (inversion totale du sens).
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "pas",
        "non",
        "sans",
        "jamais",
        "aucun",
        "aucune",
        "rien",
        "plus",
        "not",
        "no",
        "never",
        "without",
        "none",
    }
)

# Stop words FR + EN (mots outils fréquents qui n'apportent pas de signal métier en TF-IDF)
_RAW_STOP_WORDS: frozenset[str] = frozenset(
    {
        # Français
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l",
        "au", "aux", "ce", "cet", "cette", "ces", "et", "ou", "en", "dans",
        "sur", "sous", "pour", "par", "avec", "est", "sont", "été", "être",
        "avoir", "a", "ont", "il", "elle", "ils", "elles", "on", "nous",
        "vous", "je", "tu", "se", "sa", "son", "ses", "leur", "leurs",
        "qui", "que", "quoi", "dont", "où", "mais", "donc", "car", "ni",
        "si", "très", "tout", "tous", "toute", "toutes", "fait", "faire",
        "vers", "chez", "entre", "depuis", "pendant", "avant", "après",
        # Anglais
        "the", "a", "an", "and", "or", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be",
        "been", "being", "has", "have", "had", "it", "its", "this", "that",
        "these", "those", "we", "they", "he", "she", "as", "but", "if",
        "into", "about", "after", "before", "during", "very", "also",
    }
)

# Garantie de sécurité : aucune négation ne peut être dans STOP_WORDS_FR_EN
STOP_WORDS_FR_EN: frozenset[str] = _RAW_STOP_WORDS - NEGATION_WORDS


def clean_ticket(text: str) -> str:
    """Nettoie et normalise un ticket de maintenance brut (pour Baseline & Transformer).

    Étapes à implémenter :
        1. Passer le texte en minuscules (`text.lower()`).
        2. Remplacer chaque abréviation de `INDUSTRIAL_ABBREVIATIONS` par sa forme
           complète en utilisant les frontières de mots RegEx `\\b` pour éviter
           de casser un mot qui contient ces lettres (ex: ne PAS transformer `"cc"`
           à l'intérieur de `"succès"` ou `"accès"`).
           Astuce :
               for abbr, full in INDUSTRIAL_ABBREVIATIONS.items():
                   pattern = rf"\\b{re.escape(abbr)}\\b"
                   cleaned = re.sub(pattern, full, cleaned)
        3. Remplacer toute ponctuation bruitée (tout ce qui n'est ni lettre/chiffre
           `\\w`, ni espace `\\s`, ni tiret `-`) par un espace `" "` :
               cleaned = re.sub(r"[^\\w\\s-]", " ", cleaned)
        4. Compresser les espaces multiples en un seul espace et retirer les
           espaces en début/fin de chaîne :
               cleaned = re.sub(r"\\s+", " ", cleaned).strip()
        5. Retourner `cleaned`.

    Args:
        text: Texte brut saisi par l'opérateur (FR, EN ou franglais).

    Returns:
        Texte normalisé, propre et prêt pour la vectorisation ou un Transformer.
    """
    if not isinstance(text, str):
        raise TypeError(f"Attendu une chaîne str, reçu {type(text).__name__}")
    cleaned = text.lower()
    for abbr, full in INDUSTRIAL_ABBREVIATIONS.items():
        pattern = rf"\b{re.escape(abbr)}\b"
        cleaned = re.sub(pattern, full, cleaned)
    cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize_for_baseline(text: str) -> list[str]:
    """Découpe un ticket nettoyé en liste de mots utiles pour la Baseline TF-IDF.

    Pourquoi cette fonction existe UNIQUEMENT pour la Baseline (BoW / TF-IDF)
    et PAS pour le Transformer ?
    - En TF-IDF, chaque mot devient une colonne : enlever "le", "la", "de", "the"
      réduit le bruit.
    - Un Transformer (XLM-RoBERTa / DistilBERT) a besoin de la phrase complète
      avec sa grammaire : il reçoit donc uniquement `clean_ticket(text)`.

    Étapes à implémenter :
        1. Nettoyer le texte avec `cleaned = clean_ticket(text)`.
        2. Découper en mots avec `tokens = cleaned.split()`.
        3. Filtrer `tokens` en gardant un mot `tok` SI :
           - il est dans `NEGATION_WORDS`, OU
           - il n'est PAS dans `STOP_WORDS_FR_EN` ET sa longueur est > 1 (`len(tok) > 1`).
        4. Retourner la liste filtrée.

    Args:
        text: Texte brut (ou déjà nettoyé) du ticket de maintenance.

    Returns:
        Liste ordonnée de tokens pertinents (négations préservées).
    """
    cleaned = clean_ticket(text)
    tokens = cleaned.split()
    filtered_tokens = [token for token in tokens if token in NEGATION_WORDS or (token not in STOP_WORDS_FR_EN and len(token) > 1)]
    return filtered_tokens

def main() -> None:
    """Petite démo CLI sur 3 tickets réalistes d'usine PCB."""
    samples = [
        "URGENT!! CC détecté sur CNC-03 : pas de trou (lot #42), arrêt ligne!",
        "Vérif AOI : succès du test, pas de pb sur gravure L2 (temp OK).",
        "Reflow oven temp spike! Possible open circuit (CO) & dmg pads on L1.",
    ]
    print("=== Démo Prétraitement NLP (Inspectra PCB) ===\n")
    for idx, raw in enumerate(samples, start=1):
        cleaned = clean_ticket(raw)
        tokens = tokenize_for_baseline(raw)
        print(f"[Ticket {idx}]")
        print(f"  Brut    : {raw}")
        print(f"  Nettoyé : {cleaned}")
        print(f"  Tokens  : {tokens}\n")


if __name__ == "__main__":
    main()
