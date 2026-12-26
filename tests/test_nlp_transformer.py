"""Tests unitaires — Module 2 (NLP) Partie 4 : Masked Mean Pooling & Décodage Multi-Têtes."""

import math

import numpy as np
import pandas as pd
import pytest

from modules.nlp.src.model import decode_multitask_logits, masked_mean_pooling_np
from modules.nlp.src.train_transformer import IGNORE_INDEX, _encode_target_column, prepare_aux_dataframe


def test_masked_mean_pooling_ignores_padding_tokens() -> None:
    # Batch=2, Seq=3, Dim=2
    # Ticket 0 : 2 vrais tokens ([2, 4] et [6, 8]) + 1 token [PAD] gigantesque ([999, 999])
    # Ticket 1 : 1 seul vrai token ([10, 20]) + 2 tokens [PAD]
    embeddings = np.array(
        [
            [[2.0, 4.0], [6.0, 8.0], [999.0, 999.0]],
            [[10.0, 20.0], [-500.0, -500.0], [123.0, 456.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array(
        [
            [1, 1, 0],
            [1, 0, 0],
        ],
        dtype=np.int64,
    )

    pooled = masked_mean_pooling_np(embeddings, mask)
    assert pooled.shape == (2, 2)
    assert pooled.dtype == np.float32
    # Ticket 0 : moyenne de [2, 4] et [6, 8] = [4, 6] (le [PAD] 999 doit être ignoré !)
    np.testing.assert_allclose(pooled[0], np.array([4.0, 6.0], dtype=np.float32), atol=1e-5)
    # Ticket 1 : moyenne d'un seul token = [10, 20]
    np.testing.assert_allclose(pooled[1], np.array([10.0, 20.0], dtype=np.float32), atol=1e-5)


def test_masked_mean_pooling_all_zero_mask_no_nan() -> None:
    embeddings = np.ones((1, 4, 3), dtype=np.float32)
    mask = np.zeros((1, 4), dtype=np.int64)
    pooled = masked_mean_pooling_np(embeddings, mask)
    assert not np.isnan(pooled).any()
    np.testing.assert_allclose(pooled, np.zeros((1, 3), dtype=np.float32))


def test_decode_multitask_logits_returns_winners_and_min_confidence() -> None:
    # urgency (4): index 3 ("critical") très confiant
    lu = np.array([-2.0, -1.0, 0.0, 6.0], dtype=np.float32)
    # subsystem (6): index 4 ("reflow_oven") très confiant
    ls = np.array([-3.0, -3.0, -3.0, -3.0, 5.0, -3.0], dtype=np.float32)
    # failure_mode (7): index 4 ("thermal_reflow_fault") hésitant (peu au-dessus des autres)
    lf = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    out = decode_multitask_logits(lu, ls, lf)
    assert out["urgency"] == "critical"
    assert out["subsystem"] == "reflow_oven"
    assert out["failure_mode"] == "thermal_reflow_fault"

    # La confiance globale doit être le minimum des 3 confiances (donc celle de failure_mode)
    assert out["urgency_confidence"] > 0.99
    assert out["subsystem_confidence"] > 0.99
    assert out["failure_mode_confidence"] < 0.40
    assert math.isclose(out["confidence"], out["failure_mode_confidence"], rel_tol=1e-6)


def test_decode_multitask_logits_rejects_wrong_sizes() -> None:
    with pytest.raises(ValueError):
        decode_multitask_logits(np.zeros(3), np.zeros(6), np.zeros(7))


def test_prepare_aux_dataframe_maps_priority_and_masks_pcb_targets() -> None:
    raw = pd.DataFrame(
        [
            {"text": "Replace burnt motor", "priority": "STOP_NOW", "source": "real"},
            {"text": "Cracked cooling bracket", "priority": "TODAY", "source": "real"},
            {"text": "Schedule belt check", "priority": "PLAN", "source": "synthetic"},
            {"text": "Monitor bearing temp", "priority": "MONITOR", "source": "real"},
        ]
    )
    aux = prepare_aux_dataframe(raw, max_samples=4, seed=42)
    assert set(aux["urgency"]) == {"critical", "high", "medium", "low"}
    assert aux["subsystem"].isna().all()
    assert aux["failure_mode"].isna().all()
    assert _encode_target_column(aux["subsystem"], {"cnc_drilling": 0}) == [IGNORE_INDEX] * 4

