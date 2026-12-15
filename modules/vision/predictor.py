"""Vision inference interface (real CNN predictor stub + deterministic Mock)."""

from abc import ABC, abstractmethod
from pathlib import Path
import time

from core.schemas import (
    PCBDefectClass,
    PCB_DEFECT_LABELS_FR,
    TopKPrediction,
    VisionOutput,
)


class BaseVisionPredictor(ABC):
    @abstractmethod
    def predict(self, image_path: str | Path) -> VisionOutput:
        """Classify a PCB patch/image and return a calibrated VisionOutput."""


class MockVisionPredictor(BaseVisionPredictor):
    """Deterministic mock allowing NLP/RAG/LLM/API teams to work from Day 1."""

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

