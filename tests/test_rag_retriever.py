"""Tests unitaires — Module 3 (RAG) Partie 4 : Assemblage RAGOutput, Abstention & FastAPI."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, config
from core.schemas import RAGOutput
from modules.rag.retriever import (
    MockRAGRetriever,
    build_rag_output_with_abstention,
    build_rag_retriever,
)
from modules.rag.src.chunker import SOPChunk


def _sample_chunks() -> list[SOPChunk]:
    return [
        SOPChunk(
            chunk_id="SOP-PCB-001__01",
            doc_id="SOP-PCB-001",
            source_title="SOP Perçage CNC",
            step_ref="SOP-PCB-001 · Étape 1.1",
            subsystem="cnc_drilling",
            defect_tags=["missing_hole"],
            content="Arrêter la broche CNC et isoler le lot.",
            enriched_text="[SOP-PCB-001] Arrêter la broche CNC.",
        ),
        SOPChunk(
            chunk_id="SAFE-PCB-001__01",
            doc_id="SAFE-PCB-001",
            source_title="Sécurité ESD",
            step_ref="SAFE-PCB-001 · Section 1",
            subsystem="general_pcb_line",
            defect_tags=["esd"],
            content="Porter bracelet antistatique ESD.",
            enriched_text="[SAFE-PCB-001] Porter bracelet ESD.",
        ),
    ]


def test_build_rag_output_with_abstention_accepts_above_threshold() -> None:
    chunks = _sample_chunks()
    dense_scores = np.array([0.88, 0.72], dtype=np.float32)
    fused = [(0, 0.032), (1, 0.028)]

    out = build_rag_output_with_abstention(
        query="Trou manquant sur CNC-03",
        chunks=chunks,
        dense_scores=dense_scores,
        fused_ranking=fused,
        top_k=2,
        min_relevance_score=0.75,
    )
    assert isinstance(out, RAGOutput)
    assert out.has_sufficient_context is True
    assert len(out.chunks) == 2
    assert out.chunks[0].doc_id == "SOP-PCB-001"
    assert out.chunks[0].score == 0.88


def test_build_rag_output_with_abstention_rejects_off_topic_query() -> None:
    chunks = _sample_chunks()
    dense_scores = np.array([0.41, 0.35], dtype=np.float32)
    fused = [(0, 0.032), (1, 0.028)]

    out = build_rag_output_with_abstention(
        query="Recette de pizza quatre fromages",
        chunks=chunks,
        dense_scores=dense_scores,
        fused_ranking=fused,
        top_k=2,
        min_relevance_score=0.75,
    )
    assert out.has_sufficient_context is False


def test_build_rag_retriever_falls_back_to_mock_when_index_missing() -> None:
    ret = build_rag_retriever({"rag": {"index_path": "models_artifacts/rag/does_not_exist"}})
    assert isinstance(ret, MockRAGRetriever)


@pytest.fixture
def client(monkeypatch):
    # Le pipeline est construit au démarrage de l'API : `with` le déclenche, et les briques simulées suffisent ici.
    monkeypatch.setenv("INSPECTRA_DEMO", "1")
    monkeypatch.setitem(config["llm"], "ollama_url", "http://127.0.0.1:1")
    with TestClient(app) as test_client:
        yield test_client


def test_fastapi_health_and_rag_retrieve_endpoint(client) -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert "vision_backend" in body
    assert "nlp_backend" in body
    assert "rag_backend" in body

    r_rag = client.post("/rag/retrieve", json={"query": "Court-circuit sur four reflow", "top_k": 2})
    assert r_rag.status_code == 200
    data = r_rag.json()
    assert "chunks" in data and len(data["chunks"]) <= 2
    assert isinstance(data["has_sufficient_context"], bool)



def test_a_missing_index_stops_the_api_unless_simulation_is_allowed(monkeypatch) -> None:
    from core.config import load_config
    from core.factory import MissingModelError, build_rag_retriever as build
    from modules.rag.demo_retriever import DemoSOPRetriever

    cfg = load_config()
    cfg["rag"]["index_path"] = "models_artifacts/rag/does_not_exist"
    monkeypatch.delenv("INSPECTRA_DEMO", raising=False)
    with pytest.raises(MissingModelError, match="download_models"):
        build(cfg)
    monkeypatch.setenv("INSPECTRA_DEMO", "1")
    assert type(build(cfg)) is DemoSOPRetriever
