"""Report generator interface + grounded Mock generator."""

from abc import ABC, abstractmethod
from typing import Optional

from core.schemas import FinalReport, NLPOutput, RAGOutput, VisionOutput


class BaseReportGenerator(ABC):
    @abstractmethod
    def generate(
        self,
        vision: Optional[VisionOutput],
        nlp: Optional[NLPOutput],
        rag: RAGOutput,
    ) -> FinalReport:
        """Generate a strict root-cause and safety report grounded only in retrieved context."""


class MockReportGenerator(BaseReportGenerator):
    def generate(
        self,
        vision: Optional[VisionOutput],
        nlp: Optional[NLPOutput],
        rag: RAGOutput,
    ) -> FinalReport:
        defect_desc = (
            f"{vision.defect_label_fr} ({vision.defect_class.value}, confiance {vision.confidence:.0%})"
            if vision
            else "Non fourni (analyse texte uniquement)"
        )
        subsystem = nlp.subsystem if nlp else "ligne PCB"
        citations = [c.step_ref for c in rag.chunks]

        if not rag.has_sufficient_context:
            return FinalReport(
                event_summary=f"Incident détecté sur {subsystem}. Contexte documentaire insuffisant.",
                detected_defect=defect_desc,
                probable_root_cause="Indéterminée — aucune procédure SOP correspondante trouvée.",
                corrective_actions=["Escalader à l'ingénieur qualité pour inspection manuelle."],
                safety_measures=["Appliquer les consignes de sécurité standard du poste avant intervention."],
                citations=[],
                requires_human_validation=True,
            )

        return FinalReport(
            event_summary=(
                f"Défaut détecté sur {subsystem} : {defect_desc}."
                + (" [Revue humaine requise : confiance sous le seuil]" if vision and vision.needs_human_review else "")
            ),
            detected_defect=defect_desc,
            probable_root_cause=(
                "Anomalie probable sur les paramètres du procédé (gravure / perçage) selon les SOP récupérées."
            ),
            corrective_actions=[c.content for c in rag.chunks[:1]],
            safety_measures=[c.content for c in rag.chunks[1:2]]
            or ["Respecter les consignes ESD et EPI du poste."],
            citations=citations,
            requires_human_validation=True,
        )

