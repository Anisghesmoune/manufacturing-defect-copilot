"""Pipeline déterministe Vision -> NLP -> RAG -> LLM, avec ses règles de sécurité."""

from __future__ import annotations

from collections.abc import Generator, Iterator
import logging
from pathlib import Path
import time
from typing import Any, Optional

from core.schemas import (
    DEFECT_SEVERITY,
    PCB_DEFECT_LABELS_EN,
    BrickStatus,
    DefectSection,
    NLPOutput,
    PCBDefectClass,
    PipelineResponse,
    RAGOutput,
    VisionOutput,
    severity_rank,
)
from modules.llm.generator import (
    BaseReportGenerator,
    GeneratedReport,
    LLMUnavailable,
    MockReportGenerator,
    OllamaReportGenerator,
    QuotedReportGenerator,
    conform_report,
    merge_sections,
    refusal_report,
)
from modules.llm.prompts import canonical_chunk_citation, chunk_has_safety_guidance
from modules.nlp.predictor import BaseNLPPredictor, MockNLPPredictor
from modules.rag.demo_retriever import DemoSOPRetriever
from modules.rag.retriever import BaseRAGRetriever, MockRAGRetriever
from modules.vision.predictor import BaseVisionPredictor, MockVisionPredictor

logger = logging.getLogger(__name__)

NO_FAULT = "no_fault_routine"

# Pannes de ticket compatibles avec chaque défaut vu (taxonomie de modules/nlp/DATA_REGISTRY.md).
# Un pont ou une coupure de cuivre peut aussi être décrit comme un défaut de gravure.
COMPATIBLE_FAULTS: dict[PCBDefectClass, frozenset[str]] = {
    PCBDefectClass.MISSING_PAD: frozenset({"copper_etching_defect"}),
    PCBDefectClass.MOUSE_BITE: frozenset({"copper_etching_defect"}),
    PCBDefectClass.SPUR: frozenset({"copper_etching_defect"}),
    PCBDefectClass.SPURIOUS_COPPER: frozenset({"copper_etching_defect"}),
    PCBDefectClass.SHORT: frozenset({"short_circuit", "copper_etching_defect"}),
    PCBDefectClass.OPEN_CIRCUIT: frozenset({"open_circuit", "copper_etching_defect"}),
    PCBDefectClass.NORMAL_OK: frozenset({NO_FAULT}),
}
LOW_CONFIDENCE = "Confiance de l'image sous le seuil"
DOUBTFUL_ZONES = "Au moins une zone de la carte est douteuse"
NOTHING_FOUND = "YOLO n'a rien signalé, mais il peut manquer un défaut : toute la carte est à inspecter"
MISMATCH = "L'image et le ticket ne décrivent pas la même panne"
MISMATCH_ACTION = "Image et ticket en désaccord : vérifier la carte avant toute retouche."
UNSURE_FAULT = "Panne du ticket peu sûre"
UNSURE_URGENCY = "Urgence du ticket peu sûre"
TICKET_ONLY = "Procédure choisie d'après les mots du ticket, sans défaut vu sur une image"
NOT_CONFIRMED = "L'image paraît conforme, mais le ticket ne le confirme pas : carte à vérifier."
NO_WRITER = "Modèle de rédaction indisponible : les passages SOP sont recopiés tels quels."

# Les mêmes messages quand la démo est en anglais.
ENGLISH: dict[str, str] = {
    LOW_CONFIDENCE: "Image confidence below the threshold",
    DOUBTFUL_ZONES: "At least one zone of the board is doubtful",
    NOTHING_FOUND: "YOLO flagged nothing, but it can miss a defect: the whole board must be inspected",
    MISMATCH: "The image and the ticket do not describe the same fault",
    MISMATCH_ACTION: "Image and ticket disagree: check the board before any rework.",
    UNSURE_FAULT: "Fault read from the ticket is uncertain",
    UNSURE_URGENCY: "Urgency read from the ticket is uncertain",
    TICKET_ONLY: "Procedure chosen from the words of the ticket, with no defect seen on an image",
    NOT_CONFIRMED: "The image looks fine, but the ticket does not confirm it: board to be checked.",
    NO_WRITER: "Writing model unavailable: the SOP passages are copied as they are.",
    "Aucune procédure trouvée pour : {}.": "No procedure found for: {}.",
    "Défaut lu dans le nom du fichier": "Defect read from the file name",
    "Modèle vision": "Vision model",
    "Quelques mots-clés": "A few keywords",
    "XLM-RoBERTa, processeur": "XLM-RoBERTa, CPU",
    "Deux passages fixes": "Two fixed passages",
    "Index des SOP": "SOP index",
    "Qwen indisponible : passages SOP recopiés": "Qwen unavailable: SOP passages copied",
    "Passages SOP recopiés, sans modèle": "SOP passages copied, no model",
}


def _views_by_defect(vision: Optional[VisionOutput]) -> list[Optional[VisionOutput]]:
    """La même carte, vue une fois par type de défaut trouvé, du plus grave au moins grave.

    Une seule vue, inchangée, s'il n'y a pas au moins deux types : gros plan, carte sans défaut, ticket seul.
    """
    regions = vision.regions if vision is not None else []
    classes = sorted({r.defect_class for r in regions if r.defect_class in DEFECT_SEVERITY}, key=severity_rank)
    if len(classes) < 2:
        return [vision]
    views = []
    for defect_class in classes:
        zones = [r for r in regions if r.defect_class == defect_class]
        best = max(zones, key=lambda r: r.confidence)
        # Les zones douteuses sont signalées une seule fois, en tête du rapport entier.
        views.append(
            vision.model_copy(
                update={
                    "defect_class": defect_class, "defect_label_fr": best.defect_label_fr, "confidence": best.confidence,
                    "is_defective": True, "regions": zones, "needs_human_review": False,
                }
            )
        )
    return views


def _merge_passages(views: list[VisionOutput], found: list[RAGOutput]) -> RAGOutput:
    """Passages de chaque défaut à la suite, puis les consignes de sécurité, sans doublon."""
    technical, safety = [], {}
    for view, rag in zip(views, found):
        for chunk in rag.chunks:
            if chunk_has_safety_guidance(chunk):
                safety.setdefault(canonical_chunk_citation(chunk), chunk)
            else:
                technical.append(chunk.model_copy(update={"for_defect": view.defect_class}))
    return RAGOutput(
        query=" || ".join(rag.query for rag in found),
        chunks=technical + list(safety.values()),
        has_sufficient_context=any(rag.has_sufficient_context for rag in found),
    )


class ManufacturingCopilotPipeline:
    """Enchaîne les 4 briques. Les règles critiques sont ici, pas dans le prompt :

    - carte conforme et ticket sans panne : ni RAG ni LLM ;
    - aucune SOP trouvée : refus, le LLM n'est pas appelé ;
    - image et ticket en désaccord : signalé, avec un contrôle de la carte en première action ;
    - plusieurs types de défauts : une partie du rapport par type, le plus grave d'abord ;
    - tout défaut ou refus exige une validation humaine.
    """

    def __init__(
        self,
        vision: Optional[BaseVisionPredictor] = None,
        nlp: Optional[BaseNLPPredictor] = None,
        rag: Optional[BaseRAGRetriever] = None,
        llm: Optional[BaseReportGenerator] = None,
        language: str = "fr",
        nlp_min_confidence: float = 0.0,
        rag_top_k: int = 5,
        nlp_confirm_below: Optional[float] = None,
    ) -> None:
        self.vision = vision or MockVisionPredictor()
        self.nlp = nlp or MockNLPPredictor()
        self.rag = rag or MockRAGRetriever()
        self.llm = llm or MockReportGenerator()
        self.language = language
        self.nlp_min_confidence = nlp_min_confidence
        # Limite d'affichage seulement : elle ne change ni la recherche, ni la carte conforme, ni le désaccord.
        self.nlp_confirm_below = nlp_min_confidence if nlp_confirm_below is None else float(nlp_confirm_below)
        self.rag_top_k = rag_top_k

    def _say(self, message: str) -> str:
        return ENGLISH.get(message, message) if self.language == "en" else message

    def run(
        self,
        image_path: Optional[str | Path] = None,
        ticket_text: Optional[str] = None,
        image_id: Optional[str] = None,
    ) -> PipelineResponse:
        for step, value in self.run_steps(image_path, ticket_text, image_id):
            if step == "done":
                return value
        raise RuntimeError("Le pipeline s'est arrêté sans résultat.")

    def run_steps(
        self,
        image_path: Optional[str | Path] = None,
        ticket_text: Optional[str] = None,
        image_id: Optional[str] = None,
    ) -> Iterator[tuple[str, Any]]:
        """Livre chaque résultat dès qu'il existe : `vision`, `nlp`, `rag`, puis `done`.

        Avec plusieurs types de défauts, chaque partie du rapport est livrée dès qu'elle est écrite : `section`.
        """
        ticket_text = (ticket_text or "").strip() or None
        if not image_path and not ticket_text:
            raise ValueError("Au moins une entrée (image_path ou ticket_text) est requise.")

        started = time.perf_counter()
        timings: dict[str, float] = {}

        def record(name: str, since: float) -> None:
            timings[name] = round((time.perf_counter() - since) * 1000.0, 1)

        vision_out: Optional[VisionOutput] = None
        nlp_out: Optional[NLPOutput] = None
        if image_path:
            t0 = time.perf_counter()
            vision_out = self.vision.predict(image_path)
            if image_id:
                vision_out = vision_out.model_copy(update={"image_id": image_id})
            record("vision", t0)
            yield "vision", vision_out
        if ticket_text:
            t0 = time.perf_counter()
            nlp_out = self.nlp.predict(ticket_text)
            record("nlp", t0)
            yield "nlp", nlp_out

        notices: list[str] = []
        reasons: list[str] = []
        if self._is_conform(vision_out, nlp_out):
            route = "conform"
            rag_out = RAGOutput(query="", chunks=[], has_sufficient_context=False)
            result = GeneratedReport(conform_report(vision_out, self.language), source="rules")
        else:
            if vision_out is not None and not vision_out.is_defective and not vision_out.needs_human_review:
                notices.append(self._say(NOT_CONFIRMED))
            t0 = time.perf_counter()
            views = _views_by_defect(vision_out)
            found = [self.rag.retrieve(self._build_query(v, nlp_out), top_k=self.rag_top_k) for v in views]
            rag_out = found[0] if len(views) == 1 else _merge_passages(views, found)
            record("rag", t0)
            yield "rag", rag_out

            t0 = time.perf_counter()
            if not rag_out.has_sufficient_context or not rag_out.chunks:
                route = "no_sop"
                result = GeneratedReport(refusal_report(vision_out, nlp_out, self.language), source="rules")
            elif len(views) > 1:
                route = "report"
                result = yield from self._write_sections(vision_out, views, nlp_out, found)
                record("llm", t0)
            else:
                route = "report"
                result = self._write_report(vision_out, nlp_out, rag_out)
                record("llm", t0)
            update: dict[str, Any] = {"requires_human_validation": True}
            reasons = self._review_reasons(vision_out, nlp_out)
            if route == "report" and (vision_out is None or not vision_out.is_defective):
                reasons.append(TICKET_ONLY)
            if MISMATCH in reasons:
                update["corrective_actions"] = [self._say(MISMATCH_ACTION), *result.report.corrective_actions]
            result.report = result.report.model_copy(update=update)

        record("total", started)
        yield "done", PipelineResponse(
            vision=vision_out,
            nlp=nlp_out,
            rag=rag_out,
            report=result.report,
            route=route,
            report_source=result.source,
            notices=notices + result.notices,
            review_reasons=[self._say(r) for r in reasons],
            timings_ms=timings,
            bricks=self.brick_status(),
        )

    def _write_report(
        self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput], rag: RAGOutput
    ) -> GeneratedReport:
        try:
            return self.llm.generate_with_trace(vision, nlp, rag)
        except LLMUnavailable as exc:
            logger.warning("%s", exc)
            result = QuotedReportGenerator(self.language).generate_with_trace(vision, nlp, rag)
            result.notices.append(self._say(NO_WRITER))
            return result

    def _write_sections(
        self,
        vision: VisionOutput,
        views: list[VisionOutput],
        nlp: Optional[NLPOutput],
        found: list[RAGOutput],
    ) -> Generator[tuple[str, Any], None, GeneratedReport]:
        """Une rédaction par type de défaut. Livre chaque partie, puis retourne le rapport entier."""
        sections: list[DefectSection] = []
        measures: list[str] = []
        notices: list[str] = []
        sources: list[str] = []
        written: set[str] = set()
        for view, rag in zip(views, found):
            # Une consigne de sécurité commune à deux défauts n'est écrite qu'une fois.
            chunks = [c for c in rag.chunks if canonical_chunk_citation(c) not in written or not chunk_has_safety_guidance(c)]
            safety = {canonical_chunk_citation(c) for c in chunks if chunk_has_safety_guidance(c)}
            written |= safety
            if rag.has_sufficient_context and rag.chunks:
                part = self._write_report(view, nlp, rag.model_copy(update={"chunks": chunks}))
                sources.append(part.source)
            else:
                part = GeneratedReport(refusal_report(view, nlp, self.language), source="rules")
                name = view.defect_label_fr if self.language == "fr" else PCB_DEFECT_LABELS_EN[view.defect_class]
                notices.append(self._say("Aucune procédure trouvée pour : {}.").format(name))
            if safety:
                measures += part.report.safety_measures
            notices += [n for n in part.notices if n not in notices]
            sections.append(
                DefectSection(
                    defect_class=view.defect_class,
                    defect_label_fr=view.defect_label_fr,
                    severity=DEFECT_SEVERITY[view.defect_class],
                    zones=[i for i, r in enumerate(vision.regions, start=1) if r.defect_class == view.defect_class],
                    confidence=view.confidence,
                    needs_human_review=all(r.needs_human_review for r in view.regions),
                    probable_root_cause=part.report.probable_root_cause,
                    corrective_actions=part.report.corrective_actions,
                )
            )
            yield "section", sections[-1]
        # Le rapport n'est annoncé comme rédigé par le modèle que si toutes ses parties le sont.
        source = "llm" if set(sources) == {"llm"} else "quotes"
        return GeneratedReport(merge_sections(sections, measures, vision, nlp, self.language), source, notices)

    def _review_reasons(self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput]) -> list[str]:
        reasons = []
        if vision is not None and vision.needs_human_review:
            reasons.append(DOUBTFUL_ZONES if vision.regions else NOTHING_FOUND if vision.located_by else LOW_CONFIDENCE)
        if nlp is not None and nlp.confidence_of("failure_mode") < self.nlp_confirm_below:
            reasons.append(UNSURE_FAULT)
        if (
            vision is not None
            and nlp is not None
            and nlp.confidence_of("failure_mode") >= self.nlp_min_confidence
            and not any(nlp.failure_mode in COMPATIBLE_FAULTS[v.defect_class] for v in _views_by_defect(vision))
        ):
            reasons.append(MISMATCH)
        if nlp is not None and nlp.confidence_of("urgency") < self.nlp_confirm_below:
            reasons.append(UNSURE_URGENCY)
        return reasons

    def _is_conform(self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput]) -> bool:
        return (
            vision is not None
            and not vision.is_defective
            and not vision.needs_human_review
            and (
                nlp is None
                or (nlp.failure_mode == NO_FAULT and nlp.confidence_of("failure_mode") >= self.nlp_min_confidence)
            )
        )

    def _build_query(self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput]) -> str:
        parts: list[str] = []
        if vision is not None and vision.defect_class != PCBDefectClass.NORMAL_OK:
            parts.append(f"PCB defect: {vision.defect_class.value} ({vision.defect_label_fr})")
        if nlp is not None:
            if min(nlp.confidence_of("subsystem"), nlp.confidence_of("failure_mode")) >= self.nlp_min_confidence:
                parts.append(f"subsystem: {nlp.subsystem}, failure_mode: {nlp.failure_mode}")
            parts.append(f"ticket: {nlp.raw_text}")
        return " | ".join(parts)

    def brick_status(self) -> list[BrickStatus]:
        """État réel de chaque brique, montré à l'écran et dans `/health`."""
        vision_mock = isinstance(self.vision, MockVisionPredictor)
        nlp_mock = isinstance(self.nlp, MockNLPPredictor)
        if isinstance(self.llm, OllamaReportGenerator):
            try:
                llm_ready, llm_detail = True, self.llm.installed_model()
            except LLMUnavailable:
                llm_ready, llm_detail = False, "Qwen indisponible : passages SOP recopiés"
        else:
            llm_ready, llm_detail = False, "Passages SOP recopiés, sans modèle"
        if isinstance(self.rag, DemoSOPRetriever):
            rag_simulated, rag_detail = self.rag.simulated, self.rag.summary
        else:
            rag_simulated = isinstance(self.rag, MockRAGRetriever)
            rag_detail = "Deux passages fixes" if rag_simulated else "Index des SOP"

        def status(name: str, backend: object, simulated: bool, detail: str) -> BrickStatus:
            return BrickStatus(name=name, backend=type(backend).__name__, simulated=simulated, detail=self._say(detail))

        return [
            status(
                "vision", self.vision, vision_mock,
                "Défaut lu dans le nom du fichier" if vision_mock else getattr(self.vision, "model_version", "Modèle vision"),
            ),
            status("nlp", self.nlp, nlp_mock, "Quelques mots-clés" if nlp_mock else "XLM-RoBERTa, processeur"),
            status("rag", self.rag, rag_simulated, rag_detail),
            status("llm", self.llm, not llm_ready, llm_detail),
        ]
