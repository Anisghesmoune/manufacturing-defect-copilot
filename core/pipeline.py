"""Deterministic end-to-end pipeline chaining Vision -> NLP -> RAG -> LLM."""

from pathlib import Path
from typing import Optional

from core.schemas import PipelineResponse
from modules.vision.predictor import BaseVisionPredictor, MockVisionPredictor
from modules.nlp.predictor import BaseNLPPredictor, MockNLPPredictor
from modules.rag.retriever import BaseRAGRetriever, MockRAGRetriever
from modules.llm.generator import BaseReportGenerator, MockReportGenerator


class ManufacturingCopilotPipeline:
    """Single deterministic script chaining the 4 AI modules without heavy orchestration."""

    def __init__(
        self,
        vision: Optional[BaseVisionPredictor] = None,
        nlp: Optional[BaseNLPPredictor] = None,
        rag: Optional[BaseRAGRetriever] = None,
        llm: Optional[BaseReportGenerator] = None,
    ) -> None:
        self.vision = vision or MockVisionPredictor()
        self.nlp = nlp or MockNLPPredictor()
        self.rag = rag or MockRAGRetriever()
        self.llm = llm or MockReportGenerator()

    def run(
        self,
        image_path: Optional[str | Path] = None,
        ticket_text: Optional[str] = None,
    ) -> PipelineResponse:
        if not image_path and not ticket_text:
            raise ValueError("Au moins une entrée (image_path ou ticket_text) est requise.")

        vision_out = self.vision.predict(image_path) if image_path else None
        nlp_out = self.nlp.predict(ticket_text) if ticket_text else None

        query_parts: list[str] = []
        if vision_out:
            query_parts.append(f"PCB defect: {vision_out.defect_class.value} ({vision_out.defect_label_fr})")
        if nlp_out:
            query_parts.append(f"subsystem: {nlp_out.subsystem}, failure_mode: {nlp_out.failure_mode}")
        query = " | ".join(query_parts)

        rag_out = self.rag.retrieve(query)
        report = self.llm.generate(vision=vision_out, nlp=nlp_out, rag=rag_out)

        return PipelineResponse(
            vision=vision_out,
            nlp=nlp_out,
            rag=rag_out,
            report=report,
        )

