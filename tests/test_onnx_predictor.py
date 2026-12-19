"""Tests unitaires pour l'Étape 7 (ONNXVisionPredictor + ton TODO preprocess_pcb_image).

Lance simplement :
    pytest tests/test_onnx_predictor.py -v
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from core.schemas import PCBDefectClass
from modules.vision.predictor import (
    MockVisionPredictor,
    ONNXVisionPredictor,
    build_vision_predictor,
    logits_to_vision_output,
    preprocess_pcb_image,
)
from modules.vision.src.data.dataset import IMAGENET_MEAN, IMAGENET_STD


class _FakeONNXSession:
    """Simule une session onnxruntime.InferenceSession pour tester en local sans fichier .onnx."""

    def __init__(self, fake_logits: np.ndarray) -> None:
        self.fake_logits = fake_logits
        self.last_input_shape: tuple[int, ...] | None = None

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_outputs(self):
        return [SimpleNamespace(name="logits")]

    def run(self, output_names, feed_dict):
        arr = feed_dict["input"]
        self.last_input_shape = arr.shape
        return [self.fake_logits]


def test_todo_preprocess_pcb_image_shape_dtype_and_normalization(tmp_path: Path) -> None:
    # Image unie (R=255, G=0, B=128) redimensionnée depuis 100x80 -> 224x224
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 80), color=(255, 0, 128)).save(img_path, quality=100)

    tensor = preprocess_pcb_image(img_path, image_size=224)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    # Vérifie que la normalisation ImageNet a bien été appliquée sur le canal R (~1.0) et G (~0.0)
    expected_r = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    expected_g = (0.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]
    assert np.isclose(tensor[0, 0].mean(), expected_r, atol=0.05)
    assert np.isclose(tensor[0, 1].mean(), expected_g, atol=0.05)


def test_logits_to_vision_output_calibration_and_review_flag() -> None:
    # Classe 4 = "short" gagne mais faiblement -> sous τ=0.71 => needs_human_review = True
    ambiguous_logits = np.array([[0.2, 0.3, 0.1, 0.2, 0.7, 0.1, 0.1]], dtype=np.float32)
    out = logits_to_vision_output(
        logits=ambiguous_logits,
        image_id="patch_01.jpg",
        model_version="efficientnet_b0_pcb_v2",
        temperature=0.64,
        review_threshold=0.71,
    )
    assert out.defect_class == PCBDefectClass.SHORT
    assert out.is_defective is True
    assert out.confidence_calibrated is True
    assert out.needs_human_review is True
    assert len(out.top_k) == 3

    # Classe 2 = "normal_ok" très forte -> is_defective = False, needs_human_review = False
    ok_logits = np.array([[-2.0, -2.0, 5.0, -2.0, -2.0, -2.0, -2.0]], dtype=np.float32)
    out_ok = logits_to_vision_output(
        logits=ok_logits,
        image_id="patch_ok.jpg",
        model_version="efficientnet_b0_pcb_v2",
        temperature=0.64,
        review_threshold=0.71,
    )
    assert out_ok.defect_class == PCBDefectClass.NORMAL_OK
    assert out_ok.is_defective is False
    assert out_ok.needs_human_review is False


def test_onnx_predictor_end_to_end_with_calibration_json(tmp_path: Path) -> None:
    img_path = tmp_path / "pcb_short.png"
    Image.new("RGB", (224, 224), color=(30, 140, 50)).save(img_path)

    cal_path = tmp_path / "calibration.json"
    cal_path.write_text(json.dumps({"temperature": 0.64, "review_threshold": 0.71}), encoding="utf-8")

    # Logits favorisant nettement la classe 4 ("short")
    fake_session = _FakeONNXSession(np.array([[-1.0, -1.0, -1.0, -1.0, 4.5, -1.0, -1.0]], dtype=np.float32))
    predictor = ONNXVisionPredictor(
        onnx_path=tmp_path / "dummy.onnx",
        calibration_path=cal_path,
        session=fake_session,
    )

    out = predictor.predict(img_path)
    assert fake_session.last_input_shape == (1, 3, 224, 224)
    assert out.defect_class == PCBDefectClass.SHORT
    assert out.confidence > 0.95
    assert out.review_threshold == 0.71
    assert out.needs_human_review is False
    assert out.inference_time_ms >= 0.0


def test_build_vision_predictor_falls_back_to_mock_when_onnx_missing(tmp_path: Path) -> None:
    cfg = {
        "vision": {
            "onnx_path": str(tmp_path / "nonexistent.onnx"),
            "calibration_path": str(tmp_path / "nonexistent.json"),
            "review_threshold": 0.71,
        }
    }
    pred = build_vision_predictor(cfg)
    assert isinstance(pred, MockVisionPredictor)

