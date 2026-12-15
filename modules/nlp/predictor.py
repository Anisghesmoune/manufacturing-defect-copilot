"""NLP ticket classification interface + Mock predictor."""

from abc import ABC, abstractmethod
from core.schemas import NLPOutput, UrgencyLevel


class BaseNLPPredictor(ABC):
    @abstractmethod
    def predict(self, ticket_text: str) -> NLPOutput:
        """Classify urgency, failure mode, and subsystem from raw ticket text."""


class MockNLPPredictor(BaseNLPPredictor):
    def predict(self, ticket_text: str) -> NLPOutput:
        low = ticket_text.lower()
        if any(w in low for w in ("urgent", "arrêt", "arret", "court-circuit", "short", "critique")):
            urgency = UrgencyLevel.HIGH
        else:
            urgency = UrgencyLevel.MEDIUM

        if any(w in low for w in ("perçage", "percage", "foret", "trou", "cnc")):
            subsystem = "cnc_drilling"
            failure_mode = "mechanical_drilling_fault"
        elif any(w in low for w in ("gravure", "cuivre", "etch", "piste")):
            subsystem = "etching_line"
            failure_mode = "copper_etching_anomaly"
        else:
            subsystem = "aoi_inspection"
            failure_mode = "pcb_surface_defect"

        return NLPOutput(
            raw_text=ticket_text,
            urgency=urgency,
            failure_mode=failure_mode,
            subsystem=subsystem,
            confidence=0.87,
        )

