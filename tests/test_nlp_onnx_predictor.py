"""Tests unitaires — Module 2 (NLP) Partie 5 : Décodage ONNX calibré & endpoint FastAPI."""

from collections.abc import Iterator
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from core.schemas import NLPOutput, UrgencyLevel
from modules.nlp.predictor import (
    MockNLPPredictor,
    build_nlp_predictor,
    clean_ticket_for_inference,
    decode_calibrated_nlp_logits,
)


def test_clean_ticket_for_inference_matches_preprocess_rules() -> None:
    assert clean_ticket_for_inference("URG!! CC sur CNC-03 : succès.") == "urgent court-circuit sur cnc-03 succès"


def test_decode_calibrated_nlp_logits_applies_temperatures_and_min_confidence() -> None:
    # urgency: index 3 ("critical"), subsystem: index 4 ("reflow_oven"), failure_mode: index 4 ("thermal_reflow_fault")
    lu = np.array([0.0, 0.0, 0.0, 3.0], dtype=np.float32)
    ls = np.array([0.0, 0.0, 0.0, 0.0, 4.0, 0.0], dtype=np.float32)
    lf = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0], dtype=np.float32)

    out_t1 = decode_calibrated_nlp_logits("Surchauffe FOUR-01", lu, ls, lf, temperatures=None)
    assert isinstance(out_t1, NLPOutput)
    assert out_t1.urgency == UrgencyLevel.CRITICAL
    assert out_t1.subsystem == "reflow_oven"
    assert out_t1.failure_mode == "thermal_reflow_fault"
    assert 0.0 < out_t1.confidence <= 1.0

    # Avec T > 1 sur failure_mode (plus prudent), la confiance globale (min) doit baisser !
    out_prudent = decode_calibrated_nlp_logits(
        "Surchauffe FOUR-01",
        lu,
        ls,
        lf,
        temperatures={"urgency": 1.0, "subsystem": 1.0, "failure_mode": 2.0},
    )
    assert out_prudent.urgency == out_t1.urgency
    assert out_prudent.subsystem == out_t1.subsystem
    assert out_prudent.failure_mode == out_t1.failure_mode
    assert out_prudent.confidence < out_t1.confidence


def test_build_nlp_predictor_falls_back_to_mock_when_missing() -> None:
    pred = build_nlp_predictor({"nlp": {"onnx_path": "missing.onnx", "tokenizer_path": "missing.json"}})
    assert isinstance(pred, MockNLPPredictor)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("INSPECTRA_DEMO", "1")  # sans poids, l'API ne démarre qu'en mode démo explicite
    with TestClient(app) as test_client:
        yield test_client


def test_fastapi_health_and_nlp_predict_endpoint(client: TestClient) -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert "vision_backend" in body
    assert "nlp_backend" in body

    r_pred = client.post("/nlp/predict", json={"ticket_text": "Foret cassé sur CNC-03 : trous manquants, arrêt immédiat"})
    assert r_pred.status_code == 200
    data = r_pred.json()
    assert data["urgency"] in {"low", "medium", "high", "critical"}
    assert "subsystem" in data and "failure_mode" in data
    assert math.isfinite(data["confidence"])

