"""Unit tests for Étape 5 CNN helpers (model registry, class weights, training curves)."""

from pathlib import Path
import numpy as np
from PIL import Image

from modules.vision.src.model import SUPPORTED_MODELS
from modules.vision.src.train_cnn import (
    compute_class_weights_array,
    save_training_curves_plot,
)


def test_supported_models_include_resnet_and_efficientnet() -> None:
    assert "resnet18" in SUPPORTED_MODELS
    assert "resnet50" in SUPPORTED_MODELS
    assert "efficientnet_b0" in SUPPORTED_MODELS
    assert "efficientnet_b2" in SUPPORTED_MODELS


def test_class_weights_prioritize_rare_class_and_have_unit_mean() -> None:
    # Classe 0 rare (2 exemples), classe 1 fréquente (20 exemples)
    labels = [0] * 2 + [1] * 20 + [2] * 10 + [3] * 10 + [4] * 10 + [5] * 10 + [6] * 10
    w = compute_class_weights_array(labels, num_classes=7)
    assert len(w) == 7
    assert np.isclose(w.mean(), 1.0, atol=1e-5)
    assert w[0] > w[2] > w[1]


def test_save_training_curves_plot_creates_png(tmp_path: Path) -> None:
    history = [
        {"epoch": 1, "phase": "warmup", "train_loss": 1.6, "val_loss": 1.4, "train_f1_macro": 0.45, "val_f1_macro": 0.50},
        {"epoch": 2, "phase": "warmup", "train_loss": 1.2, "val_loss": 1.1, "train_f1_macro": 0.62, "val_f1_macro": 0.65},
        {"epoch": 3, "phase": "finetune", "train_loss": 0.7, "val_loss": 0.6, "train_f1_macro": 0.80, "val_f1_macro": 0.83},
        {"epoch": 4, "phase": "finetune", "train_loss": 0.4, "val_loss": 0.45, "train_f1_macro": 0.90, "val_f1_macro": 0.89},
    ]
    out_png = save_training_curves_plot(history, tmp_path / "curves.png", model_name="efficientnet_b0", warmup_epochs=2)
    assert out_png.exists()
    with Image.open(out_png) as im:
        assert im.size[0] > 200 and im.size[1] > 100

