"""Tests unitaires pour ton TODO Grad-CAM (modules/vision/src/gradcam.py).

Lance simplement :
    pytest tests/test_gradcam.py -v
"""

import numpy as np
from PIL import Image

from modules.vision.src.gradcam import (
    compute_gradcam_heatmap,
    overlay_heatmap_on_image,
)


def test_gradcam_highlights_high_gradient_region_and_normalizes() -> None:
    # 2 canaux, grille spatiale 4x4
    # Canal 0 : fort gradient (+3.0), activé uniquement au coin bas-droit (y>=2, x>=2)
    # Canal 1 : gradient négatif (-2.0), activé au coin haut-gauche -> doit être coupé par ReLU !
    activations = np.zeros((2, 4, 4), dtype=np.float32)
    activations[0, 2:, 2:] = 5.0
    activations[1, :2, :2] = 5.0

    gradients = np.zeros((2, 4, 4), dtype=np.float32)
    gradients[0, :, :] = 3.0
    gradients[1, :, :] = -2.0

    cam = compute_gradcam_heatmap(activations, gradients)

    assert cam.shape == (4, 4)
    assert cam.min() >= 0.0 and cam.max() <= 1.0
    assert np.isclose(cam.max(), 1.0)
    # Le coin bas-droit (canal 0 positif) doit être chaud (= 1.0)
    assert np.allclose(cam[2:, 2:], 1.0)
    # Le coin haut-gauche (contribution négative -> ReLU) doit être à 0.0
    assert np.allclose(cam[:2, :2], 0.0)


def test_gradcam_handles_all_negative_without_nan() -> None:
    activations = np.ones((3, 5, 5), dtype=np.float32)
    gradients = -np.ones((3, 5, 5), dtype=np.float32)

    cam = compute_gradcam_heatmap(activations, gradients)
    assert cam.shape == (5, 5)
    assert np.all(np.isfinite(cam))
    assert np.allclose(cam, 0.0)


def test_overlay_heatmap_returns_same_size_rgb() -> None:
    rgb = Image.new("RGB", (224, 224), color=(20, 120, 40))
    heatmap = np.linspace(0.0, 1.0, 49, dtype=np.float32).reshape(7, 7)
    out = overlay_heatmap_on_image(rgb, heatmap)
    assert out.size == (224, 224)
    assert out.mode == "RGB"

