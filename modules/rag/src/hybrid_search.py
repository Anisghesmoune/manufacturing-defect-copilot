"""Module 3 (RAG) — Partie 2 : Recherche Hybride (Similarité Cosinus + BM25 + Fusion RRF).

Implémente les 3 briques mathématiques au cœur d'un moteur RAG industriel :
1. **Recherche Dense (Similarité Cosinus)** : compare le vecteur de la requête aux vecteurs
   d'embeddings des chunks SOP (comprend les synonymes et le bilingue FR↔EN).
2. **Recherche Lexicale (BM25 — Best Matching 25)** : version moderne de TF-IDF avec
   saturation de fréquence (`k1=1.5`) et normalisation de longueur (`b=0.75`). Ne rate
   jamais un code exact (`CNC-03`, `SOP-PCB-001`, `IPC-A-610`, `SAC305`).
3. **Fusion Hybride par RRF (Reciprocal Rank Fusion)** : fusionne les RANGS de la recherche
   dense et de BM25 sans problème d'échelle (`score(d) = sum(1 / (k + rank))`, `k=60`).
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_RAG_STOP_WORDS: frozenset[str] = frozenset(
    {
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l",
        "au", "aux", "et", "ou", "en", "dans", "sur", "pour", "par",
        "avec", "est", "sont", "ce", "cette", "ces", "se", "sa", "son",
        "the", "a", "an", "and", "or", "in", "on", "of", "to", "for", "with", "is", "are",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenisation légère pour BM25 (préserve codes machines, tirets et underscores)."""
    cleaned = re.sub(r"[^\w\s-]", " ", text.lower())
    return [tok for tok in cleaned.split() if len(tok) > 1 and tok not in _RAG_STOP_WORDS]


class BM25Index:
    """Index lexical Okapi BM25 léger en pur Python (zéro dépendance externe)."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        if not documents:
            raise ValueError("La liste de documents BM25 ne peut pas être vide.")
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs = len(documents)
        self.tokenized_docs: list[list[str]] = [tokenize_for_bm25(doc) for doc in documents]
        self.doc_lens: list[int] = [len(doc) for doc in self.tokenized_docs]
        self.avg_dl: float = sum(self.doc_lens) / max(self.n_docs, 1)

        # Term frequency par document + Document frequency globale
        self.tf_per_doc: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        for doc in self.tokenized_docs:
            counts: dict[str, int] = {}
            for tok in doc:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf_per_doc.append(counts)
            for tok in counts:
                self.df[tok] = self.df.get(tok, 0) + 1

        # IDF de Robertson-Sparck Jones (positif avec lissage +1)
        self.idf: dict[str, float] = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in self.df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        """Retourne le score BM25 de la requête contre chacun des `N` documents."""
        q_tokens = tokenize_for_bm25(query)
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if not q_tokens or self.avg_dl == 0.0:
            return scores

        for doc_idx in range(self.n_docs):
            tf_map = self.tf_per_doc[doc_idx]
            dl = self.doc_lens[doc_idx]
            norm_len = 1.0 - self.b + self.b * (dl / self.avg_dl)
            score = 0.0
            for tok in q_tokens:
                tf = tf_map.get(tok, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(tok, 0.0)
                score += idf * ((tf * (self.k1 + 1.0)) / (tf + self.k1 * norm_len))
            scores[doc_idx] = score
        return scores

    def rank(self, query: str) -> list[int]:
        """Retourne les indices de documents triés par score BM25 décroissant."""
        scores = self.score_all(query)
        return sorted(range(self.n_docs), key=lambda i: (-float(scores[i]), i))



def cosine_similarity_matrix(
    query_vec: np.ndarray,
    doc_matrix: np.ndarray
) -> np.ndarray:
    """
    Calcule la similarité cosinus entre une requête (D,)
    et N chunks représentés par une matrice (N, D).

    Returns:
        np.ndarray de forme (N,) contenant les scores.
    """

    # 1. Vérifier les dimensions des entrées
    if np.asarray(query_vec).ndim != 1 or np.asarray(doc_matrix).ndim != 2:
        raise ValueError(
            "Attendu query_vec 1D (D,) et doc_matrix 2D (N, D)."
        )

    if np.asarray(doc_matrix).shape[1] != np.asarray(query_vec).shape[0]:
        raise ValueError(
            "Les dimensions D de query_vec et doc_matrix doivent correspondre."
        )

    # 2. Convertir les données en float64
    q = np.asarray(query_vec, dtype=np.float64)
    docs = np.asarray(doc_matrix, dtype=np.float64)

    # 3. Normaliser le vecteur de la requête
    q_norm = max(float(np.linalg.norm(q)), 1e-12)
    q_unit = q / q_norm

    # 4. Normaliser chaque vecteur de document
    d_norms = np.maximum(
        np.linalg.norm(docs, axis=1, keepdims=True),
        1e-12
    )
    docs_unit = docs / d_norms

    # 5. Calculer les similarités cosinus
    similarities = docs_unit @ q_unit

    return similarities


def reciprocal_rank_fusion(
    dense_ranking: list[int],
    bm25_ranking: list[int],
    k: int = 60,
) -> list[tuple[int, float]]:

    if k <= 0:
        raise ValueError("La constante RRF k doit être strictement positive.")

    # 1. Dictionnaire pour stocker le score RRF de chaque document
    rrf_scores: dict[int, float] = {}

    # 2. Parcourir les deux classements
    for ranking in (dense_ranking, bm25_ranking):

        # 3. Parcourir chaque document avec son rang (à partir de 1)
        for rank, doc_idx in enumerate(ranking, start=1):

            # 4. Ajouter la contribution RRF du document
            rrf_scores[doc_idx] = (
                rrf_scores.get(doc_idx, 0.0)
                + 1.0 / (k + rank)
            )

    # 5. Trier par score décroissant,
    # puis par indice croissant en cas d'égalité
    return sorted(
        rrf_scores.items(),
        key=lambda kv: (-kv[1], kv[0])
    )


def main() -> None:
    """Démo CLI : teste BM25 en direct sur nos 23 chunks SOP PCB."""
    from modules.rag.src.chunker import load_all_sop_chunks

    chunks = load_all_sop_chunks("data/knowledge_base/sops")
    bm25 = BM25Index([c.enriched_text for c in chunks])

    queries = [
        "PCB defect: missing_hole (Trou manquant) | subsystem: cnc_drilling",
        "PCB defect: short (Court-circuit) | subsystem: reflow_oven, failure_mode: short_circuit",
        "Surchauffe four de refusion thermocouple PID 285°C",
    ]
    print("=== Démo BM25 sur les 23 chunks SOP PCB ===\n")
    for q in queries:
        scores = bm25.score_all(q)
        top3 = bm25.rank(q)[:3]
        print(f"Requête : {q}")
        for r, idx in enumerate(top3, start=1):
            ch = chunks[idx]
            print(f"  #{r} [{scores[idx]:5.2f}] {ch.step_ref} — {ch.source_title}")
        print()


if __name__ == "__main__":
    main()

