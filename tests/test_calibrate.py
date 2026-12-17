"""Tests unitaires pour tes 2 TODO de l'Étape 6 (calibrate.py).

Lance simplement :
    pytest tests/test_calibrate.py -v
"""

import numpy as np

from modules.vision.src.calibrate import (
    compute_coverage_and_accuracy,
    fit_temperature,
    softmax_with_temperature,
)
from modules.vision.src.train_baseline import compute_ece


def test_todo1a_softmax_with_temperature_properties() -> None:
    logits = np.array([[4.0, 1.0, 0.0], [1000.0, 999.0, 998.0]])
    p_t1 = softmax_with_temperature(logits, temperature=1.0)
    p_t2 = softmax_with_temperature(logits, temperature=2.0)

    # Chaque ligne doit sommer à 1 et rester finie (pas de NaN même pour logits=1000 !)
    assert np.all(np.isfinite(p_t1))
    assert np.allclose(p_t1.sum(axis=1), 1.0)
    assert np.allclose(p_t2.sum(axis=1), 1.0)

    # Quand T > 1, le modèle devient moins extrême (confiance max plus douce)
    assert p_t2[0].max() < p_t1[0].max()
    # L'argmax (la prédiction) ne change JAMAIS avec T > 0
    assert np.array_equal(p_t1.argmax(axis=1), p_t2.argmax(axis=1))


def test_todo1b_fit_temperature_improves_overconfident_model() -> None:
    # Simule un CNN trop confiant (logits x5) avec ~80% de précision réelle
    rng = np.random.default_rng(42)
    n = 400
    y_true = rng.integers(0, 3, size=n)
    logits = rng.normal(0.0, 1.0, size=(n, 3))
    correct_mask = rng.random(n) < 0.80
    for i in range(n):
        if correct_mask[i]:
            logits[i, y_true[i]] += 6.0  # très surconfiant !
        else:
            wrong_cls = (y_true[i] + 1) % 3
            logits[i, wrong_cls] += 6.0  # très surconfiant même quand il a tort !

    raw_probs = softmax_with_temperature(logits, 1.0)
    best_t = fit_temperature(logits, y_true)
    cal_probs = softmax_with_temperature(logits, best_t)

    assert best_t > 1.2, f"Attendu T > 1.2 pour calmer un modèle surconfiant, reçu T={best_t}"
    assert compute_ece(y_true, cal_probs) < compute_ece(y_true, raw_probs)


def test_todo2_compute_coverage_and_accuracy() -> None:
    y_true = np.array([0, 1, 2, 0])
    probs = np.array(
        [
            [0.95, 0.03, 0.02],  # correct, conf=0.95
            [0.05, 0.90, 0.05],  # correct, conf=0.90
            [0.60, 0.30, 0.10],  # ERREUR (prédit 0 au lieu de 2), conf=0.60
            [0.55, 0.35, 0.10],  # correct, conf=0.55
        ]
    )

    # À tau = 0.80 : seules les 2 premières passent (50% couverture) et 2/2 sont justes (100% précision)
    cov, sel_acc = compute_coverage_and_accuracy(y_true, probs, threshold=0.80)
    assert np.isclose(cov, 0.50)
    assert np.isclose(sel_acc, 1.00)

    # À tau = 0.99 : aucune image ne passe -> couverture 0.0, selective_acc 1.0 (sécurité division par 0)
    cov0, sel_acc0 = compute_coverage_and_accuracy(y_true, probs, threshold=0.99)
    assert cov0 == 0.0
    assert sel_acc0 == 1.0

