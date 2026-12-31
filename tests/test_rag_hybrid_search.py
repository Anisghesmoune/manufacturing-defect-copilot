"""Tests unitaires — Module 3 (RAG) Partie 2 : Cosinus, BM25 & Fusion RRF."""

import math

import numpy as np
import pytest

from modules.rag.src.chunker import load_all_sop_chunks
from modules.rag.src.hybrid_search import (
    BM25Index,
    cosine_similarity_matrix,
    reciprocal_rank_fusion,
)


def test_cosine_similarity_matrix_identical_orthogonal_opposite() -> None:
    q = np.array([1.0, 0.0], dtype=np.float32)
    docs = np.array(
        [
            [5.0, 0.0],    # même direction (malgré norme 5× plus grande) -> cos = +1.0
            [0.0, 3.0],    # orthogonal -> cos = 0.0
            [-2.0, 0.0],   # opposé -> cos = -1.0
            [1.0, 1.0],    # 45° -> cos = 1/sqrt(2)
        ],
        dtype=np.float32,
    )
    sims = cosine_similarity_matrix(q, docs)
    assert sims.shape == (4,)
    np.testing.assert_allclose(
        sims,
        np.array([1.0, 0.0, -1.0, 1.0 / math.sqrt(2.0)]),
        atol=1e-6,
    )


def test_cosine_similarity_matrix_handles_zero_vector_without_nan() -> None:
    sims = cosine_similarity_matrix(np.zeros(3), np.ones((2, 3)))
    assert not np.isnan(sims).any()
    np.testing.assert_allclose(sims, np.zeros(2))


def test_reciprocal_rank_fusion_rewards_consensus_document() -> None:
    # Doc 2 est 1er en Dense et 2e en BM25 -> doit gagner devant Doc 0 (1er BM25, 4e Dense)
    dense = [2, 1, 3, 0]
    bm25 = [0, 2, 1, 3]
    fused = reciprocal_rank_fusion(dense, bm25, k=60)

    assert fused[0][0] == 2
    expected_doc2 = 1.0 / 61.0 + 1.0 / 62.0
    assert math.isclose(fused[0][1], expected_doc2, rel_tol=1e-6)
    # Tous les scores doivent être triés par ordre décroissant
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


def test_bm25_index_retrieves_right_sop_on_real_pcb_chunks() -> None:
    chunks = load_all_sop_chunks("data/knowledge_base/sops")
    bm25 = BM25Index([c.enriched_text for c in chunks])

    top_idx = bm25.rank("PCB defect: missing_hole | subsystem: cnc_drilling foret cassé")[0]
    assert chunks[top_idx].doc_id == "SOP-PCB-001"

    top_reflow = bm25.rank("Surchauffe four de refusion thermocouple PID SAC305")[0]
    assert chunks[top_reflow].doc_id == "SOP-PCB-005"

    with pytest.raises(ValueError):
        BM25Index([])

