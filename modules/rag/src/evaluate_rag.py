"""Module 3 (RAG) — Partie 3 : Benchmark & Métriques scientifiques d'évaluation RAG.

Compare objectivement 3 moteurs sur 16 requêtes PCB réalistes (FR, EN, synonymes,
format exact de `core/pipeline.py`, et sécurité) :
1. **BM25 seul** (lexical)
2. **Dense seul** (Embeddings multilingues + FAISS / Cosinus)
3. **Hybride (Dense + BM25 + RRF)**

Métriques standard en Information Retrieval / RAG :
- **Recall@K** : proportion des procédures SOP attendues retrouvées dans le Top-K.
- **MRR (Mean Reciprocal Rank)** : `1 / rang_du_premier_bon_doc` (mesure si la bonne
  procédure est bien classée **en tête**, pas perdue en 4e position !).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.rag.src.chunker import SOPChunk, load_all_sop_chunks
from modules.rag.src.hybrid_search import (
    BM25Index,
    cosine_similarity_matrix,
    reciprocal_rank_fusion,
)

# 16 requêtes d'évaluation réalistes (FR, EN, codes exacts, synonymes sans mots communs)
RAG_EVAL_BENCHMARK: list[dict[str, Any]] = [
    {
        "query": "PCB defect: missing_hole (Trou manquant) | subsystem: cnc_drilling",
        "relevant_docs": ["SOP-PCB-001"],
        "category": "pipeline_fr_en",
    },
    {
        "query": "Broken drill bit on spindle Z-axis skipped vias",
        "relevant_docs": ["SOP-PCB-001"],
        "category": "en_synonym",
    },
    {
        "query": "PCB defect: mouse_bite (Morsure de souris) | subsystem: etching_line, failure_mode: copper_etching_defect",
        "relevant_docs": ["SOP-PCB-002"],
        "category": "pipeline_fr_en",
    },
    {
        "query": "Buses de pulvérisation bouchées créant des bavures et éperons métalliques",
        "relevant_docs": ["SOP-PCB-002"],
        "category": "fr_symptom",
    },
    {
        "query": "Residual copper islands after chemical bath under-etching",
        "relevant_docs": ["SOP-PCB-002"],
        "category": "en_synonym",
    },
    {
        "query": "PCB defect: short (Court-circuit) | subsystem: reflow_oven, failure_mode: short_circuit",
        "relevant_docs": ["SOP-PCB-003"],
        "category": "pipeline_fr_en",
    },
    {
        "query": "Solder bridge between QFN leads, how to rework safely?",
        "relevant_docs": ["SOP-PCB-003"],
        "category": "en_synonym",
    },
    {
        "query": "PCB defect: open_circuit (Circuit ouvert) | subsystem: etching_line, failure_mode: open_circuit",
        "relevant_docs": ["SOP-PCB-004"],
        "category": "pipeline_fr_en",
    },
    {
        "query": "Cold solder joint and broken continuity on flying probe test",
        "relevant_docs": ["SOP-PCB-004"],
        "category": "en_synonym",
    },
    {
        "query": "Surchauffe four de refusion thermocouple PID 285°C",
        "relevant_docs": ["SOP-PCB-005"],
        "category": "fr_symptom",
    },
    {
        "query": "Reflow peak temperature too hot, boards scorching and delaminating",
        "relevant_docs": ["SOP-PCB-005"],
        "category": "en_synonym",
    },
    {
        "query": "Vernis épargne décollé avec bulles après exposition UV",
        "relevant_docs": ["SOP-PCB-006"],
        "category": "fr_symptom",
    },
    {
        "query": "AOI camera blurred lens causing false calls, Golden Board check",
        "relevant_docs": ["SOP-PCB-006"],
        "category": "en_synonym",
    },
    {
        "query": "PCB defect: normal_ok (Conforme) | subsystem: general_pcb_line, failure_mode: no_fault_routine",
        "relevant_docs": ["SOP-PCB-007"],
        "category": "pipeline_fr_en",
    },
    {
        "query": "Quels EPI et gants porter avant d'intervenir sur le bain acide de gravure ?",
        "relevant_docs": ["SAFE-PCB-001"],
        "category": "safety_fr",
    },
    {
        "query": "ESD wrist strap and lockout tagout LOTO rules before changing CNC tool",
        "relevant_docs": ["SAFE-PCB-001"],
        "category": "safety_en",
    },
]



def compute_recall_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """
    Calcule le Recall@K : fraction des documents pertinents
    retrouvés parmi les K premiers résultats.
    """

    # 1. Vérifier que K est positif
    if k <= 0:
        raise ValueError("k doit être strictement positif.")

    # 2. Vérifier qu'il existe au moins un document pertinent
    if not relevant_doc_ids:
        raise ValueError("relevant_doc_ids ne peut pas être vide.")

    # 3. Récupérer les K premiers documents sans doublons
    top_k_docs = set(retrieved_doc_ids[:k])

    # 4. Compter les documents pertinents retrouvés
    hits = len(top_k_docs & relevant_doc_ids)

    # 5. Calculer le Recall@K
    return hits / len(relevant_doc_ids)



def compute_mrr(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
) -> float:
    """
    Calcule le Reciprocal Rank du premier document pertinent.
    """

    # 1. Vérifier qu'il existe au moins un document pertinent
    if not relevant_doc_ids:
        raise ValueError("relevant_doc_ids ne peut pas être vide.")

    # 2. Parcourir les documents selon leur position
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):

        # 3. Vérifier si le document est pertinent
        if doc_id in relevant_doc_ids:

            # 4. Retourner l'inverse de son rang
            return 1.0 / rank

    # 5. Aucun document pertinent n'a été retrouvé
    return 0.0


def evaluate_retriever_fn(
    chunks: list[SOPChunk],
    rank_fn: Callable[[str], list[int]],
    benchmark: list[dict[str, Any]] = RAG_EVAL_BENCHMARK,
) -> dict[str, Any]:
    """Évalue une fonction de classement `query -> list[chunk_idx]` sur tout le benchmark."""
    r1_list, r3_list, r4_list, mrr_list = [], [], [], []
    per_query: list[dict[str, Any]] = []

    for item in benchmark:
        q = str(item["query"])
        rel = set(item["relevant_docs"])
        ranked_indices = rank_fn(q)
        # Déduplique les doc_id dans l'ordre d'apparition pour évaluer au niveau document
        seen_docs: list[str] = []
        for idx in ranked_indices:
            did = chunks[idx].doc_id
            if did not in seen_docs:
                seen_docs.append(did)

        r1 = compute_recall_at_k(seen_docs, rel, k=1)
        r3 = compute_recall_at_k(seen_docs, rel, k=3)
        r4 = compute_recall_at_k(seen_docs, rel, k=4)
        mrr = compute_mrr(seen_docs, rel)

        r1_list.append(r1)
        r3_list.append(r3)
        r4_list.append(r4)
        mrr_list.append(mrr)
        per_query.append(
            {
                "query": q,
                "expected": sorted(rel),
                "top3_docs": seen_docs[:3],
                "recall@1": r1,
                "mrr": round(mrr, 4),
            }
        )

    return {
        "n_queries": len(benchmark),
        "recall@1": round(float(np.mean(r1_list)), 4),
        "recall@3": round(float(np.mean(r3_list)), 4),
        "recall@4": round(float(np.mean(r4_list)), 4),
        "mrr": round(float(np.mean(mrr_list)), 4),
        "details": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Évalue BM25 seul (ou Dense/Hybride si index fourni).")
    parser.add_argument("--sops_dir", type=str, default="data/knowledge_base/sops")
    parser.add_argument("--index_dir", type=str, default=None, help="Dossier contenant embeddings.npy + embedder_int8.onnx")
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    chunks = load_all_sop_chunks(args.sops_dir)
    bm25 = BM25Index([c.enriched_text for c in chunks])
    bm25_report = evaluate_retriever_fn(chunks, bm25.rank)

    results: dict[str, Any] = {"bm25_only": bm25_report}
    print(
        f"[BM25 seul]    Recall@1={bm25_report['recall@1']:.2%} | "
        f"Recall@3={bm25_report['recall@3']:.2%} | Recall@4={bm25_report['recall@4']:.2%} | "
        f"MRR={bm25_report['mrr']:.4f}"
    )

    if args.index_dir:
        from modules.rag.src.build_index import load_query_encoder

        idx_dir = Path(args.index_dir)
        doc_emb = np.load(idx_dir / "embeddings.npy")
        encode_query = load_query_encoder(idx_dir)

        def dense_rank(q: str) -> list[int]:
            q_vec = encode_query(q)
            sims = cosine_similarity_matrix(q_vec, doc_emb)
            return sorted(range(len(chunks)), key=lambda i: (-float(sims[i]), i))

        def hybrid_rank(q: str) -> list[int]:
            fused = reciprocal_rank_fusion(dense_rank(q), bm25.rank(q), k=60)
            return [doc_idx for doc_idx, _ in fused]

        dense_report = evaluate_retriever_fn(chunks, dense_rank)
        hybrid_report = evaluate_retriever_fn(chunks, hybrid_rank)
        results["dense_only"] = dense_report
        results["hybrid_rrf"] = hybrid_report

        print(
            f"[Dense seul]   Recall@1={dense_report['recall@1']:.2%} | "
            f"Recall@3={dense_report['recall@3']:.2%} | Recall@4={dense_report['recall@4']:.2%} | "
            f"MRR={dense_report['mrr']:.4f}"
        )
        print(
            f"[Hybride RRF]  Recall@1={hybrid_report['recall@1']:.2%} | "
            f"Recall@3={hybrid_report['recall@3']:.2%} | Recall@4={hybrid_report['recall@4']:.2%} | "
            f"MRR={hybrid_report['mrr']:.4f}"
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

