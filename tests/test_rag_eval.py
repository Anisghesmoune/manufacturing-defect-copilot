"""Tests unitaires — Module 3 (RAG) Partie 3 : Métriques Recall@K et MRR."""

import math

import pytest

from modules.rag.src.chunker import load_all_sop_chunks
from modules.rag.src.evaluate_rag import (
    compute_mrr,
    compute_recall_at_k,
    evaluate_retriever_fn,
)
from modules.rag.src.hybrid_search import BM25Index


def test_compute_recall_at_k_single_and_multi_relevant() -> None:
    retrieved = ["SOP-PCB-007", "SOP-PCB-001", "SAFE-PCB-001", "SOP-PCB-002"]

    assert math.isclose(compute_recall_at_k(retrieved, {"SOP-PCB-001"}, k=1), 0.0)
    assert math.isclose(compute_recall_at_k(retrieved, {"SOP-PCB-001"}, k=2), 1.0)
    assert math.isclose(compute_recall_at_k(retrieved, {"SOP-PCB-001", "SAFE-PCB-001"}, k=2), 0.5)
    assert math.isclose(compute_recall_at_k(retrieved, {"SOP-PCB-001", "SAFE-PCB-001"}, k=3), 1.0)

    with pytest.raises(ValueError):
        compute_recall_at_k(retrieved, {"SOP-PCB-001"}, k=0)


def test_compute_mrr_positions_and_miss() -> None:
    assert math.isclose(compute_mrr(["SOP-PCB-001", "SOP-PCB-002"], {"SOP-PCB-001"}), 1.0)
    assert math.isclose(compute_mrr(["SOP-PCB-007", "SOP-PCB-001"], {"SOP-PCB-001"}), 0.5)
    assert math.isclose(compute_mrr(["A", "B", "C", "SOP-PCB-001"], {"SOP-PCB-001"}), 0.25)
    assert math.isclose(compute_mrr(["A", "B", "C"], {"SOP-PCB-001"}), 0.0)


def test_evaluate_bm25_on_16_pcb_queries_runs_cleanly() -> None:
    chunks = load_all_sop_chunks("data/knowledge_base/sops")
    bm25 = BM25Index([c.enriched_text for c in chunks])
    report = evaluate_retriever_fn(chunks, bm25.rank)

    assert report["n_queries"] == 16
    assert 0.0 <= report["recall@1"] <= report["recall@3"] <= report["recall@4"] <= 1.0
    assert 0.0 <= report["mrr"] <= 1.0

