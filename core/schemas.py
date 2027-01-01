"""Shared Pydantic contracts between Vision, NLP, RAG, and LLM modules.

Freezing these schemas in Week 1 lets every sub-team build and test in parallel.
"""

from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field


class PCBDefectClass(str, Enum):
    MISSING_PAD = "missing_pad"
    MOUSE_BITE = "mouse_bite"
    OPEN_CIRCUIT = "open_circuit"
    SHORT = "short"
    SPUR = "spur"
    SPURIOUS_COPPER = "spurious_copper"
    NORMAL_OK = "normal_ok"
    # Ancienne classe : le CNN ne la donne plus, mais les 420 exemples du LLM la contiennent.
    MISSING_HOLE = "missing_hole"


PCB_DEFECT_LABELS_FR: dict[PCBDefectClass, str] = {
    PCBDefectClass.MISSING_PAD: "Pastille absente",
    PCBDefectClass.MISSING_HOLE: "Trou manquant",
    PCBDefectClass.MOUSE_BITE: "Morsure de souris",
    PCBDefectClass.OPEN_CIRCUIT: "Circuit ouvert",
    PCBDefectClass.SHORT: "Court-circuit",
    PCBDefectClass.SPUR: "Éperon",
    PCBDefectClass.SPURIOUS_COPPER: "Cuivre parasite",
    PCBDefectClass.NORMAL_OK: "Conforme (Sans défaut)",
}


Severity = Literal["fatal", "potential"]

# Du plus grave au moins grave. Les deux groupes viennent de Leta, Feliciano et Martins (2008), « Computer Vision
# System for Printed Circuit Board Inspection », ABCM Symposium Series in Mechatronics, vol. 3, tableau 1 :
# `fatal` empêche la carte de fonctionner, `potential` peut provoquer une panne à l'usage.
# La source ne nomme ni la pastille absente ni le cuivre parasite : l'équipe les a rapprochés de
# « missing conductor » et de « excessive spurious ». L'ordre à l'intérieur de chaque groupe est aussi un choix de l'équipe.
DEFECT_SEVERITY: dict[PCBDefectClass, Severity] = {
    PCBDefectClass.SHORT: "fatal",
    PCBDefectClass.OPEN_CIRCUIT: "fatal",
    PCBDefectClass.MISSING_PAD: "fatal",
    PCBDefectClass.MISSING_HOLE: "fatal",
    PCBDefectClass.MOUSE_BITE: "potential",
    PCBDefectClass.SPUR: "potential",
    PCBDefectClass.SPURIOUS_COPPER: "potential",
}


def severity_rank(defect_class: PCBDefectClass) -> int:
    """0 pour le plus grave. Une zone jugée normale passe après tous les défauts."""
    order = list(DEFECT_SEVERITY)
    return order.index(defect_class) if defect_class in DEFECT_SEVERITY else len(order)


PCB_DEFECT_LABELS_EN: dict[PCBDefectClass, str] = {
    PCBDefectClass.MISSING_PAD: "Missing pad",
    PCBDefectClass.MISSING_HOLE: "Missing hole",
    PCBDefectClass.MOUSE_BITE: "Mouse bite",
    PCBDefectClass.OPEN_CIRCUIT: "Open circuit",
    PCBDefectClass.SHORT: "Short circuit",
    PCBDefectClass.SPUR: "Spur",
    PCBDefectClass.SPURIOUS_COPPER: "Spurious copper",
    PCBDefectClass.NORMAL_OK: "No defect",
}


class TopKPrediction(BaseModel):
    defect_class: PCBDefectClass = Field(..., alias="class")
    confidence: float = Field(..., ge=0.0, le=1.0)

    model_config = {"populate_by_name": True}


class DefectRegion(BaseModel):
    """Une zone d'une carte entière, trouvée avant le CNN puis nommée par lui."""

    box: tuple[int, int, int, int]  # gros plan donné au CNN : x0, y0, x1, y1 en pixels de la carte
    defect_class: PCBDefectClass
    defect_label_fr: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_human_review: bool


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
    # Carte entière seulement : façon de trouver les zones, modèle reconnu, taille en pixels et zones examinées.
    # Les champs au-dessus décrivent alors la zone principale.
    # `reference` : comparaison à la photo saine du même modèle. `yolo` : pas de photo saine, donc pas de modèle reconnu.
    located_by: Optional[Literal["reference", "yolo"]] = None
    board_model: Optional[str] = None
    image_size: Optional[tuple[int, int]] = None
    regions: list[DefectRegion] = Field(default_factory=list)
    locate_time_ms: Optional[float] = None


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
    confidence: float = Field(..., ge=0.0, le=1.0)  # la plus basse des trois réponses
    # Confiance de chaque réponse : `urgency`, `subsystem`, `failure_mode`. Vide si le modèle ne la donne pas.
    confidences: dict[str, float] = Field(default_factory=dict)

    def confidence_of(self, field: str) -> float:
        return self.confidences.get(field, self.confidence)


class SourceRef(BaseModel):
    """Document public sur lequel s'appuie une étape de SOP."""

    organisation: str
    title: str
    date: Optional[str] = None
    url: str


class RetrievedChunk(BaseModel):
    doc_id: str
    source_title: str
    step_ref: str
    content: str
    score: float = Field(..., ge=0.0, le=1.0)
    # `source` : dit par la source. `inferred` : la source parle d'un défaut voisin. `team_rule` : règle sans source.
    support: Optional[Literal["source", "inferred", "team_rule"]] = None
    # Défaut pour lequel ce passage a été cherché, quand la carte en porte plusieurs types.
    for_defect: Optional[PCBDefectClass] = None
    sources: list[SourceRef] = Field(default_factory=list)


class RAGOutput(BaseModel):
    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    has_sufficient_context: bool = True


class DefectSection(BaseModel):
    """Partie du rapport consacrée à un type de défaut, quand la carte en porte plusieurs."""

    defect_class: PCBDefectClass
    defect_label_fr: str
    severity: Severity
    zones: list[int]  # numéros affichés sur la photo, à partir de 1
    confidence: float = Field(..., ge=0.0, le=1.0)  # celle de la zone la plus sûre de ce type
    # Vrai si aucune zone de ce type n'est sûre : le défaut lui-même est à confirmer.
    needs_human_review: bool
    probable_root_cause: str
    corrective_actions: list[str]


class FinalReport(BaseModel):
    event_summary: str
    detected_defect: str
    probable_root_cause: str
    corrective_actions: list[str]
    safety_measures: list[str]
    citations: list[str]
    requires_human_validation: bool = True
    # Rempli à partir de deux types de défauts, du plus grave au moins grave. Les champs au-dessus reprennent alors tout.
    sections: list[DefectSection] = Field(default_factory=list)


class BrickStatus(BaseModel):
    """Ce qui tourne réellement derrière une brique : à afficher, jamais à deviner."""

    name: Literal["vision", "nlp", "rag", "llm"]
    backend: str
    simulated: bool
    detail: str


PipelineRoute = Literal["report", "conform", "no_sop"]
ReportSource = Literal["llm", "quotes", "rules"]


class PipelineResponse(BaseModel):
    vision: Optional[VisionOutput] = None
    nlp: Optional[NLPOutput] = None
    rag: RAGOutput
    report: FinalReport
    # `report` : RAG + LLM. `conform` : carte conforme, ni RAG ni LLM. `no_sop` : refus, pas de LLM.
    route: PipelineRoute = "report"
    # `llm` : rédigé par le modèle. `quotes` : passages SOP recopiés. `rules` : texte fixé par le code.
    report_source: ReportSource = "rules"
    notices: list[str] = Field(default_factory=list)
    # Pourquoi une revue humaine attentive est demandée, au-delà de la validation habituelle.
    review_reasons: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    bricks: list[BrickStatus] = Field(default_factory=list)
