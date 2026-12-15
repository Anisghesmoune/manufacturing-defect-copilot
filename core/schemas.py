"""Shared Pydantic contracts between Vision, NLP, RAG, and LLM modules.

Freezing these schemas in Week 1 lets every sub-team build and test in parallel.
"""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class PCBDefectClass(str, Enum):
    MISSING_HOLE = "missing_hole"
    MOUSE_BITE = "mouse_bite"
    OPEN_CIRCUIT = "open_circuit"
    SHORT = "short"
    SPUR = "spur"
    SPURIOUS_COPPER = "spurious_copper"
    NORMAL_OK = "normal_ok"


PCB_DEFECT_LABELS_FR: dict[PCBDefectClass, str] = {
    PCBDefectClass.MISSING_HOLE: "Trou manquant",
    PCBDefectClass.MOUSE_BITE: "Morsure de souris",
    PCBDefectClass.OPEN_CIRCUIT: "Circuit ouvert",
    PCBDefectClass.SHORT: "Court-circuit",
    PCBDefectClass.SPUR: "Éperon",
    PCBDefectClass.SPURIOUS_COPPER: "Cuivre parasite",
    PCBDefectClass.NORMAL_OK: "Conforme (Sans défaut)",
}


class TopKPrediction(BaseModel):
    defect_class: PCBDefectClass = Field(..., alias="class")
    confidence: float = Field(..., ge=0.0, le=1.0)

    model_config = {"populate_by_name": True}


class VisionOutput(BaseModel):
    image_id: str
    model_version: str
    defect_class: PCBDefectClass
    defect_label_fr: str
    is_defective: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_calibrated: bool = False
    review_threshold: float = Field(0.80, ge=0.0, le=1.0)
    needs_human_review: bool
    top_k: list[TopKPrediction] = Field(default_factory=list)
    gradcam_overlay_path: Optional[str] = None
    inference_time_ms: float = Field(..., ge=0.0)


class UrgencyLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class NLPOutput(BaseModel):
    raw_text: str
    urgency: UrgencyLevel
    failure_mode: str
    subsystem: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class RetrievedChunk(BaseModel):
    doc_id: str
    source_title: str
    step_ref: str
    content: str
    score: float = Field(..., ge=0.0, le=1.0)


class RAGOutput(BaseModel):
    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    has_sufficient_context: bool = True


class FinalReport(BaseModel):
    event_summary: str
    detected_defect: str
    probable_root_cause: str
    corrective_actions: list[str]
    safety_measures: list[str]
    citations: list[str]
    requires_human_validation: bool = True


class PipelineResponse(BaseModel):
    vision: Optional[VisionOutput] = None
    nlp: Optional[NLPOutput] = None
    rag: RAGOutput
    report: FinalReport

