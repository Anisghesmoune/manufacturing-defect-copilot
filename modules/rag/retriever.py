"""RAG retriever interface: Mock retriever + local Hybrid (ONNX Embeddings + FAISS/NumPy + BM25 + RRF).

Autonome pour l'inférence locale légère (`.venv`) : zéro PyTorch, zéro `transformers`,
zéro `pandas` — uniquement `numpy`, `onnxruntime` et `tokenizers` (et `faiss` en option).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.config import PROJECT_ROOT
from core.schemas import RAGOutput, RetrievedChunk
from modules.rag.src.chunker import SOPChunk
from modules.rag.src.hybrid_search import (
    BM25Index,
    cosine_similarity_matrix,
    reciprocal_rank_fusion,
)


def build_rag_output_with_abstention(
    query: str,
    chunks: list[SOPChunk],
    dense_scores: np.ndarray,
    fused_ranking: list[tuple[int, float]],
    top_k: int = 4,
    min_relevance_score: float = 0.45,
) -> RAGOutput:
    """Assemble les `top_k` meilleurs chunks en `RAGOutput` avec garde-fou anti-hallucination.

    Étapes à implémenter :
        1. Prendre les `top_k` premiers `(doc_idx, _rrf)` de `fused_ranking[:top_k]`.
        2. Pour chaque `doc_idx` :
           - Récupérer `ch = chunks[doc_idx]`.
           - Calculer `score = round(float(np.clip(dense_scores[doc_idx], 0.0, 1.0)), 4)`.
           - Créer `RetrievedChunk(doc_id=ch.doc_id, source_title=ch.source_title, step_ref=ch.step_ref, content=ch.content, score=score)`
             et l'ajouter à `retrieved`.
        3. Calculer le meilleur score : `best_score = max((c.score for c in retrieved), default=0.0)`.
        4. Appliquer le seuil d'abstention :
           `has_sufficient_context = bool(retrieved) and (best_score >= min_relevance_score)`.
        5. Retourner `RAGOutput(query=query, chunks=retrieved, has_sufficient_context=has_sufficient_context)`.

    Args:
        query:               Requête textuelle issue de Vision + NLP ou de l'utilisateur.
        chunks:              Liste complète des `SOPChunk` indexés.
        dense_scores:        Tableau 1D `(N,)` des similarités cosinus pour chaque chunk.
        fused_ranking:       Sortie triée `(doc_idx, rrf_score)` de `reciprocal_rank_fusion`.
        top_k:               Nombre max de chunks à retourner au LLM.
        min_relevance_score: Seuil minimal de pertinence en dessous duquel le RAG s'abstient.

    Returns:
        Contrat Pydantic `RAGOutput` prêt pour FastAPI et le Module 4 (LLM).
    """
    retrieved: list[RetrievedChunk] = []
    for doc_idx, _ in fused_ranking[:top_k]:
        ch = chunks[doc_idx]
        score = round(float(np.clip(dense_scores[doc_idx], 0.0, 1.0)), 4)
        retrieved.append(
            RetrievedChunk(
                doc_id=ch.doc_id,
                source_title=ch.source_title,
                step_ref=ch.step_ref,
                content=ch.content,
                score=score,
            )
        )

    best_score = max((c.score for c in retrieved), default=0.0)
    has_sufficient_context = bool(retrieved) and (best_score >= min_relevance_score)
    return RAGOutput(
        query=query,
        chunks=retrieved,
        has_sufficient_context=has_sufficient_context,
    )


class BaseRAGRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 4) -> RAGOutput:
        """Retrieve relevant PCB SOP steps and past repairs with citations."""


class MockRAGRetriever(BaseRAGRetriever):
    def retrieve(self, query: str, top_k: int = 4) -> RAGOutput:
        chunks = [
            RetrievedChunk(
                doc_id="SOP-PCB-014",
                source_title="SOP Inspection & Rework Pistes Cuivre PCB",
                step_ref="SOP-PCB-014 · Étape 3.2",
                content=(
                    "Isoler le lot suspect sur le poste AOI, vérifier les paramètres de gravure chimique "
                    "(concentration, température, vitesse convoyeur) et contrôler la carte au microscope."
                ),
                score=0.89,
            ),
            RetrievedChunk(
                doc_id="SAFE-ESD-002",
                source_title="Consignes Sécurité ESD & Chimie Gravure",
                step_ref="SAFE-ESD-002 · Section 2",
                content=(
                    "Porter un bracelet antistatique (ESD) avant toute manipulation de carte PCB. "
                    "Ne jamais intervenir sur le bain de gravure sans EPI (gants nitrile, lunettes) et consignation."
                ),
                score=0.82,
            ),
        ][:top_k]

        return RAGOutput(
            query=query,
            chunks=chunks,
            has_sufficient_context=len(chunks) > 0,
        )


class HybridRAGRetriever(BaseRAGRetriever):
    """Moteur RAG Hybride local : ONNX Embeddings (CPU) + FAISS/NumPy + BM25 + RRF."""

    def __init__(
        self,
        index_dir: str | Path,
        min_relevance_score: float = 0.45,
        rrf_k: int = 60,
    ) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        self.index_dir = Path(index_dir)
        meta_path = self.index_dir / "index_meta.json"
        chunks_path = self.index_dir / "chunks.jsonl"
        emb_path = self.index_dir / "embeddings.npy"
        tok_path = self.index_dir / "tokenizer" / "tokenizer.json"

        for required in (meta_path, chunks_path, emb_path, tok_path):
            if not required.exists():
                raise FileNotFoundError(f"Artefact RAG manquant : {required}")

        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        onnx_path = self.index_dir / str(self.meta["onnx_file"])
        if not onnx_path.exists():
            raise FileNotFoundError(f"Modèle ONNX embedder introuvable : {onnx_path}")

        self.max_length = int(self.meta.get("max_length", 256))
        self.query_prefix = str(self.meta.get("query_prefix", ""))
        self.min_relevance_score = float(min_relevance_score)
        self.rrf_k = int(rrf_k)

        # Chargement des chunks structurés + index lexical BM25
        self.chunks: list[SOPChunk] = []
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.chunks.append(SOPChunk(**json.loads(line)))
        self.bm25 = BM25Index([c.enriched_text for c in self.chunks])

        # Chargement des embeddings + FAISS (optionnel si installé)
        self.doc_embeddings: np.ndarray = np.load(emb_path).astype(np.float32)
        self.faiss_index: Any = None
        faiss_path = self.index_dir / "sop_index.faiss"
        if faiss_path.exists():
            try:
                import faiss  # type: ignore[import-not-found]

                self.faiss_index = faiss.read_index(str(faiss_path))
            except ImportError:
                self.faiss_index = None

        # Chargement ONNX Runtime + Tokenizer Rust (compatible tokenizers 0.x et 1.0+)
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        raw_tok = Tokenizer.from_file(str(tok_path))
        if hasattr(raw_tok, "enable_truncation"):
            raw_tok.enable_truncation(max_length=self.max_length)
            self.tokenizer = raw_tok
        elif hasattr(raw_tok, "compile"):
            self.tokenizer = raw_tok.compile()
        else:
            self.tokenizer = raw_tok

    def _encode_query(self, query: str) -> np.ndarray:
        enc = self.tokenizer.encode(f"{self.query_prefix}{query}")
        ids = list(enc.ids)
        mask = list(enc.attention_mask)
        if len(ids) > self.max_length:
            ids = ids[: self.max_length - 1] + [ids[-1]]
            mask = mask[: self.max_length]
        vec = self.session.run(
            ["embedding"],
            {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.array([mask], dtype=np.int64),
            },
        )[0][0].astype(np.float32)
        # Re-normalisation L2 après INT8 pour garantir parité exacte FAISS IndexFlatIP == Cosinus NumPy
        norm = max(float(np.linalg.norm(vec)), 1e-12)
        return (vec / norm).astype(np.float32)

    def retrieve(self, query: str, top_k: int = 4) -> RAGOutput:
        q_vec = self._encode_query(query)
        n_docs = len(self.chunks)

        if self.faiss_index is not None:
            scores_arr, idx_arr = self.faiss_index.search(q_vec[np.newaxis, :], n_docs)
            dense_scores = np.zeros(n_docs, dtype=np.float64)
            for s, i in zip(scores_arr[0].tolist(), idx_arr[0].tolist()):
                if 0 <= i < n_docs:
                    dense_scores[i] = float(s)
            dense_ranking = [int(i) for i in idx_arr[0].tolist() if 0 <= int(i) < n_docs]
        else:
            dense_scores = cosine_similarity_matrix(q_vec, self.doc_embeddings)
            dense_ranking = sorted(range(n_docs), key=lambda i: (-float(dense_scores[i]), i))

        bm25_ranking = self.bm25.rank(query)
        fused = reciprocal_rank_fusion(dense_ranking, bm25_ranking, k=self.rrf_k)

        return build_rag_output_with_abstention(
            query=query,
            chunks=self.chunks,
            dense_scores=dense_scores,
            fused_ranking=fused,
            top_k=top_k,
            min_relevance_score=self.min_relevance_score,
        )


def build_rag_retriever(config: dict[str, Any]) -> BaseRAGRetriever:
    """Charge `HybridRAGRetriever` si l'index local existe, sinon bascule sur `MockRAGRetriever`."""
    rag_cfg = config.get("rag", {})
    index_rel: Optional[str] = rag_cfg.get("index_path")
    min_score = float(rag_cfg.get("min_relevance_score", 0.45))

    if not index_rel:
        return MockRAGRetriever()

    index_dir = PROJECT_ROOT / str(index_rel)
    if (index_dir / "index_meta.json").exists() and (index_dir / "embeddings.npy").exists():
        try:
            return HybridRAGRetriever(index_dir=index_dir, min_relevance_score=min_score)
        except (ImportError, FileNotFoundError):
            return MockRAGRetriever()

    return MockRAGRetriever()
