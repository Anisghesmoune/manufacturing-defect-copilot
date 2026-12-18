"""Tests unitaires pour ton TODO Robustesse (modules/vision/src/evaluate.py).

Lance simplement :
    pytest tests/test_evaluate.py -v
"""

from pathlib import Path
import numpy as np
from PIL import Image

from modules.vision.src.evaluate import (
    PERTURBATION_MODES,
    apply_perturbation,
    save_robustness_plot,
)


def _sample_pcb_image() -> Image.Image:
    # Image texturée avec une bande claire au milieu (pour tester luminosité, flou et bruit)
    arr = np.full((64, 64, 3), 100, dtype=np.uint8)
    arr[:, 28:36, :] = 200
    return Image.fromarray(arr, mode="RGB")


def test_apply_perturbation_all_five_modes() -> None:
    img = _sample_pcb_image()
    base_arr = np.asarray(img, dtype=np.float32)

    clean = apply_perturbation(img, "clean")
    assert np.array_equal(np.asarray(clean), np.asarray(img))

    dark = np.asarray(apply_perturbation(img, "low_light"), dtype=np.float32)
    assert dark.mean() < base_arr.mean() * 0.70

    bright = np.asarray(apply_perturbation(img, "overexposed"), dtype=np.float32)
    assert bright.mean() > base_arr.mean() * 1.25

    blurred = np.asarray(apply_perturbation(img, "gaussian_blur"), dtype=np.float32)
    # Le flou adoucit le bord net (donc l'écart-type diminue)
    assert blurred.std() < base_arr.std()

    noisy1 = np.asarray(apply_perturbation(img, "sensor_noise", seed=42), dtype=np.float32)
    noisy2 = np.asarray(apply_perturbation(img, "sensor_noise", seed=42), dtype=np.float32)
    assert np.array_equal(noisy1, noisy2)  # Reproductible avec la même graine !
    assert np.abs(noisy1 - base_arr).mean() > 5.0


def test_save_robustness_plot_creates_png(tmp_path: Path) -> None:
    fake = {
        m: {"f1_macro": 0.95, "selective_accuracy_at_tau": 0.98, "human_review_rate_at_tau": 0.05}
        for m in PERTURBATION_MODES
    }
    out = save_robustness_plot(fake, tmp_path / "rob.png", model_name="efficientnet_b0")
    assert out.exists()

