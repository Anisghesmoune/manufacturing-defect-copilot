"""Vision inference interfaces: production ONNXVisionPredictor + MockVisionPredictor."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
from PIL import Image

from core.config import PROJECT_ROOT
from core.schemas import (
    PCBDefectClass,
    PCB_DEFECT_LABELS_FR,
    TopKPrediction,
    VisionOutput,
)

# Constantes d'inférence autonomes (zéro dépendance aux scripts d'entraînement / pandas / torch)
CLASS_NAMES: tuple[str, ...] = tuple(sorted(c.value for c in PCBDefectClass))
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / exp_vals.sum(axis=1, keepdims=True)


# ==============================================================================
# TODO (Mode Coach — Étape 7) : PRÉTRAITEMENT NUMPY SANS PYTORCH (~6 lignes !)
# ==============================================================================
def preprocess_pcb_image(image_path: str | Path, image_size: int = 224) -> np.ndarray:
    """Prétraite un patch PCB exactement comme torchvision, mais en pur NumPy (pour ONNX).

    Étapes à reproduire à l'identique de `dataset.py` :
        1. Ouvrir l'image en RGB et la redimensionner en (image_size, image_size) :
           with Image.open(image_path) as im:
               rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
               arr = np.asarray(rgb, dtype=np.float32) / 255.0   # pixels dans [0.0, 1.0], forme (H, W, 3)
        2. Normaliser avec IMAGENET_MEAN et IMAGENET_STD (forme (1, 1, 3) pour le broadcasting) :
           mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
           std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
           norm = (arr - mean) / std
        3. Réordonner les axes (H, W, C) -> (C, H, W) et ajouter l'axe batch -> (1, C, H, W) :
           return np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    """
    with Image.open(image_path) as im:
     rgb = im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0   # pixels dans [0.0, 1.0], forme (H, W, 3)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean) / std
    return np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


def logits_to_vision_output(
    logits: np.ndarray,
    image_id: str,
    model_version: str,
    temperature: float = 1.0,
    review_threshold: float = 0.71,
    top_k: int = 3,
    classes: tuple[str, ...] = CLASS_NAMES,
    inference_time_ms: float = 0.0,
    gradcam_overlay_path: Optional[str] = None,
) -> VisionOutput:
    """Convertit un vecteur de logits (1, C) ou (C,) en contrat Pydantic VisionOutput calibré."""
    logits_2d = logits.reshape(1, -1) if logits.ndim == 1 else logits
    probs = _softmax_with_temperature(logits_2d, temperature=temperature)[0]

    order = np.argsort(probs)[::-1]
    best_idx = int(order[0])
    best_cls = PCBDefectClass(classes[best_idx])
    best_conf = round(float(probs[best_idx]), 4)

    top_preds = [
        TopKPrediction(**{"class": PCBDefectClass(classes[int(i)]), "confidence": round(float(probs[int(i)]), 4)})
        for i in order[: min(top_k, len(classes))]
    ]

    return VisionOutput(
        image_id=image_id,
        model_version=model_version,
        defect_class=best_cls,
        defect_label_fr=PCB_DEFECT_LABELS_FR[best_cls],
        is_defective=best_cls != PCBDefectClass.NORMAL_OK,
        confidence=best_conf,
        confidence_calibrated=abs(temperature - 1.0) > 1e-6,
        review_threshold=review_threshold,
        needs_human_review=best_conf < review_threshold,
        top_k=top_preds,
        gradcam_overlay_path=gradcam_overlay_path,
        inference_time_ms=round(float(inference_time_ms), 2),
    )


class BaseVisionPredictor(ABC):
    @abstractmethod
    def predict(self, image_path: str | Path) -> VisionOutput:
        """Classify a PCB patch/image and return a calibrated VisionOutput."""


class ONNXVisionPredictor(BaseVisionPredictor):
    """Prédicteur Vision de production sur CPU via ONNX Runtime (~20-40 ms, sans PyTorch)."""

    def __init__(
        self,
        onnx_path: str | Path,
        calibration_path: Optional[str | Path] = None,
        model_version: str = "efficientnet_b0_pcb_v2",
        image_size: int = 224,
        top_k: int = 3,
        default_threshold: float = 0.71,
        session: Any = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.model_version = model_version
        self.image_size = image_size
        self.top_k = top_k
        self.temperature = 1.0
        self.review_threshold = default_threshold
        self.classes: tuple[str, ...] = CLASS_NAMES

        if calibration_path is not None:
            cal_file = Path(calibration_path)
            if cal_file.exists():
                cal = json.loads(cal_file.read_text(encoding="utf-8"))
                self.temperature = float(cal.get("temperature", 1.0))
                self.review_threshold = float(cal.get("review_threshold", default_threshold))
                if "classes" in cal:
                    self.classes = tuple(cal["classes"])

        if session is not None:
            self.session = session
        else:
            if not self.onnx_path.exists():
                raise FileNotFoundError(f"Modèle ONNX introuvable : {self.onnx_path}")
            import onnxruntime as ort  # type: ignore[import-not-found]

            self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, image_path: str | Path) -> VisionOutput:
        t0 = time.perf_counter()
        path = Path(image_path)
        tensor = preprocess_pcb_image(path, image_size=self.image_size)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return logits_to_vision_output(
            logits=np.asarray(logits, dtype=np.float32),
            image_id=path.name,
            model_version=self.model_version,
            temperature=self.temperature,
            review_threshold=self.review_threshold,
            top_k=self.top_k,
            classes=self.classes,
            inference_time_ms=elapsed_ms,
        )


class MockVisionPredictor(BaseVisionPredictor):
    """Deterministic mock allowing NLP/RAG/LLM/API teams to work without model weights."""

    def __init__(self, review_threshold: float = 0.80) -> None:
        self.review_threshold = review_threshold

    def predict(self, image_path: str | Path) -> VisionOutput:
        t0 = time.perf_counter()
        path = Path(image_path)
        name = path.name.lower()

        if "ok" in name or "normal" in name:
            pred = PCBDefectClass.NORMAL_OK
            conf = 0.94
        elif "short" in name:
            pred = PCBDefectClass.SHORT
            conf = 0.91
        elif "open" in name:
            pred = PCBDefectClass.OPEN_CIRCUIT
            conf = 0.88
        elif "ambiguous" in name or "blur" in name:
            pred = PCBDefectClass.MOUSE_BITE
            conf = 0.62
        else:
            pred = PCBDefectClass.MOUSE_BITE
            conf = 0.91

        top_k = [
            TopKPrediction(**{"class": pred, "confidence": conf}),
            TopKPrediction(
                **{
                    "class": PCBDefectClass.OPEN_CIRCUIT
                    if pred != PCBDefectClass.OPEN_CIRCUIT
                    else PCBDefectClass.SPUR,
                    "confidence": round(max(0.0, (1.0 - conf) * 0.7), 3),
                }
            ),
            TopKPrediction(
                **{
                    "class": PCBDefectClass.NORMAL_OK
                    if pred != PCBDefectClass.NORMAL_OK
                    else PCBDefectClass.SPURIOUS_COPPER,
                    "confidence": round(max(0.0, (1.0 - conf) * 0.3), 3),
                }
            ),
        ]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return VisionOutput(
            image_id=path.name,
            model_version="efficientnet_b0_pcb_v0_mock",
            defect_class=pred,
            defect_label_fr=PCB_DEFECT_LABELS_FR[pred],
            is_defective=pred != PCBDefectClass.NORMAL_OK,
            confidence=conf,
            confidence_calibrated=True,
            review_threshold=self.review_threshold,
            needs_human_review=conf < self.review_threshold,
            top_k=top_k,
            gradcam_overlay_path=None,
            inference_time_ms=elapsed_ms,
        )


def build_vision_predictor(config: dict[str, Any]) -> BaseVisionPredictor:
    """Charge automatiquement ONNXVisionPredictor si le .onnx existe, sinon MockVisionPredictor."""
    vcfg = config.get("vision", {})
    onnx_rel = vcfg.get("onnx_path", "models_artifacts/vision/efficientnet_b0_v2/efficientnet_b0.onnx")
    cal_rel = vcfg.get("calibration_path", "models_artifacts/vision/efficientnet_b0_v2/calibration.json")

    onnx_path = Path(onnx_rel) if Path(onnx_rel).is_absolute() else PROJECT_ROOT / onnx_rel
    cal_path = Path(cal_rel) if Path(cal_rel).is_absolute() else PROJECT_ROOT / cal_rel

    if onnx_path.exists():
        try:
            return ONNXVisionPredictor(
                onnx_path=onnx_path,
                calibration_path=cal_path if cal_path.exists() else None,
                model_version=str(vcfg.get("model_version", "efficientnet_b0_pcb_v2")),
                image_size=int(vcfg.get("input_size", 224)),
                top_k=int(vcfg.get("top_k", 3)),
                default_threshold=float(vcfg.get("review_threshold", 0.71)),
            )
        except ImportError:
            pass

    return MockVisionPredictor(review_threshold=float(vcfg.get("review_threshold", 0.80)))
