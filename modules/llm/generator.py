"""Rédaction du rapport : Qwen en local par Ollama, ou passages SOP recopiés si le modèle manque.

Le LLM ne décide ni du défaut, ni du résumé des faits, ni des citations, ni de la validation humaine :
il reformule des passages numérotés, puis le code assemble le rapport et contrôle chaque phrase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any, Optional
import urllib.error
import urllib.request

from pydantic import BaseModel, Field, ValidationError

from core.schemas import (
    PCB_DEFECT_LABELS_EN,
    DefectSection,
    FinalReport,
    NLPOutput,
    RAGOutput,
    ReportSource,
    RetrievedChunk,
    VisionOutput,
)
from modules.llm.grounding import is_supported, numbers
from modules.llm.prompts import canonical_chunk_citation, chunk_has_safety_guidance, extract_inline_citations

logger = logging.getLogger(__name__)

TEXTS: dict[str, dict[str, str]] = {
    "fr": {
        "no_image": "Aucune image fournie : analyse du ticket seul",
        "defect": "{label} ({cls}), confiance {conf} %",
        "summary_vision": "Défaut vu sur l'image : {label}, avec une confiance de {conf} %.",
        "summary_board": "Carte modèle {model}, zones différentes de la carte saine : {count}. Zone principale : {label}, avec une confiance de {conf} %.",
        "summary_yolo": "Carte entière sans photo saine, zones signalées par YOLO : {count}. Zone principale : {label}, avec une confiance de {conf} %.",
        "unnamed_board": "Carte modèle {model}, zones différentes de la carte saine : {count}. Le CNN n'y reconnaît aucun défaut.",
        "unnamed_yolo": "Carte entière sans photo saine, zones signalées par YOLO : {count}. Le CNN n'y reconnaît aucun défaut.",
        "unnamed_defect": "Aucun défaut reconnu dans les zones signalées, à confirmer par une personne",
        "several_board": "Carte modèle {model}, zones différentes de la carte saine : {count}. Types de défauts, du plus grave au moins grave : {labels}.",
        "several_yolo": "Carte entière sans photo saine, zones signalées par YOLO : {count}. Types de défauts, du plus grave au moins grave : {labels}.",
        "several_defects": "{count} types de défauts : {labels}",
        "several_causes": "Les causes ci-dessous sont des hypothèses séparées : contrôler avant de changer un réglage.",
        "empty_yolo": "Carte entière sans photo saine : YOLO n'a signalé aucune zone.",
        "empty_yolo_defect": "Aucune zone signalée, à confirmer par une personne",
        "empty_yolo_cause": "Aucune cause proposée : aucun défaut n'a été vu sur l'image.",
        "empty_yolo_action": "Inspecter toute la carte avant de la libérer : YOLO peut manquer un défaut.",
        "conform_board": "Aucune différence trouvée avec la carte saine du modèle {model}.",
        "conform_defect_board": "Aucun défaut trouvé",
        "summary_ticket": "Incident signalé par ticket : {ticket}",
        "low_confidence": "Confiance sous le seuil : vérifier la carte au microscope avant toute retouche.",
        "doubtful_zones": "Vérifier au microscope avant toute retouche : {zones}.",
        "zone_unsure": "zone {index} (confiance {conf} %, sous le seuil de {threshold} %)",
        "zone_normal": "zone {index} (différente de la carte saine, mais jugée sans défaut)",
        "zone_normal_yolo": "zone {index} (signalée par YOLO, mais jugée sans défaut par le CNN)",
        "no_sop_cause": "Cause refusée : aucune procédure SOP ne correspond à cet incident.",
        "no_sop_action": "Retenir la carte et le lot, puis transmettre à l'ingénieur qualité.",
        "no_sop_safety": "Aucune consigne de sécurité trouvée : consulter le responsable EHS avant d'intervenir.",
        "unreadable": "Réponse du modèle illisible : les passages SOP sont recopiés.",
        "replaced": "Phrase du modèle non conforme à sa SOP, remplacée par le texte exact : {tag}",
        "conform_summary": "Aucun défaut vu sur l'image, avec une confiance de {conf} %.",
        "conform_defect": "Aucun défaut, confiance {conf} %",
        "conform_cause": "Sans objet : la carte est conforme.",
        "conform_action": "Enregistrer le contrôle et laisser la carte continuer sur la ligne.",
        "conform_safety": "Aucune intervention demandée.",
    },
    "en": {
        "no_image": "No image provided: ticket analysis only",
        "defect": "{label} ({cls}), confidence {conf}%",
        "summary_vision": "Defect seen on the image: {label}, with a confidence of {conf}%.",
        "summary_board": "Board model {model}, zones that differ from the healthy board: {count}. Main zone: {label}, with a confidence of {conf}%.",
        "summary_yolo": "Whole board without a healthy photo, zones flagged by YOLO: {count}. Main zone: {label}, with a confidence of {conf}%.",
        "unnamed_board": "Board model {model}, zones that differ from the healthy board: {count}. The CNN recognizes no defect in them.",
        "unnamed_yolo": "Whole board without a healthy photo, zones flagged by YOLO: {count}. The CNN recognizes no defect in them.",
        "unnamed_defect": "No defect recognized in the flagged zones, to be confirmed by a person",
        "several_board": "Board model {model}, zones that differ from the healthy board: {count}. Defect types, most serious first: {labels}.",
        "several_yolo": "Whole board without a healthy photo, zones flagged by YOLO: {count}. Defect types, most serious first: {labels}.",
        "several_defects": "{count} defect types: {labels}",
        "several_causes": "The causes below are separate hypotheses: check before changing a setting.",
        "empty_yolo": "Whole board without a healthy photo: YOLO flagged no zone.",
        "empty_yolo_defect": "No zone flagged, to be confirmed by a person",
        "empty_yolo_cause": "No cause proposed: no defect was seen on the image.",
        "empty_yolo_action": "Inspect the whole board before releasing it: YOLO can miss a defect.",
        "conform_board": "No difference found with the healthy board of model {model}.",
        "conform_defect_board": "No defect found",
        "summary_ticket": "Incident reported by ticket: {ticket}",
        "low_confidence": "Confidence below the threshold: check the board under a microscope before any rework.",
        "doubtful_zones": "Check under a microscope before any rework: {zones}.",
        "zone_unsure": "zone {index} (confidence {conf}%, below the {threshold}% threshold)",
        "zone_normal": "zone {index} (differs from the healthy board, but judged free of defects)",
        "zone_normal_yolo": "zone {index} (flagged by YOLO, but judged free of defects by the CNN)",
        "no_sop_cause": "Cause refused: no SOP procedure matches this incident.",
        "no_sop_action": "Hold the board and its lot, then escalate to the quality engineer.",
        "no_sop_safety": "No safety procedure was found in the retrieved SOPs: consult EHS before intervention.",
        "unreadable": "Unreadable answer from the model: the SOP passages are copied.",
        "replaced": "Model sentence did not match its SOP, replaced by the exact text: {tag}",
        "conform_summary": "No defect seen on the image, with a confidence of {conf}%.",
        "conform_defect": "No defect, confidence {conf}%",
        "conform_cause": "Not applicable: the board is conforming.",
        "conform_action": "Log the inspection and let the board continue on the line.",
        "conform_safety": "No intervention required.",
    },
}


class LLMUnavailable(RuntimeError):
    """Le service local ne répond pas, ou aucun des modèles configurés n'est installé."""


@dataclass
class GeneratedReport:
    report: FinalReport
    source: ReportSource
    notices: list[str] = field(default_factory=list)


class BaseReportGenerator(ABC):
    @abstractmethod
    def generate(
        self,
        vision: Optional[VisionOutput],
        nlp: Optional[NLPOutput],
        rag: RAGOutput,
    ) -> FinalReport:
        """Generate a strict root-cause and safety report grounded only in retrieved context."""

    def generate_with_trace(
        self,
        vision: Optional[VisionOutput],
        nlp: Optional[NLPOutput],
        rag: RAGOutput,
    ) -> GeneratedReport:
        """Comme `generate`, avec l'origine du texte et les corrections faites par le code."""
        return GeneratedReport(self.generate(vision, nlp, rag), source="rules")


def _percent(confidence: float, language: str = "en") -> str:
    """Une décimale, sans jamais arrondir à 100 % une confiance qui n'y est pas."""
    value = 100.0 if confidence >= 1.0 else min(round(confidence * 100, 1), 99.9)
    text = f"{value:.1f}".removesuffix(".0")
    return text.replace(".", ",") if language == "fr" else text


def _defect_label(vision: VisionOutput, language: str) -> str:
    return vision.defect_label_fr if language == "fr" else PCB_DEFECT_LABELS_EN[vision.defect_class]


def _only_normal_zones(vision: Optional[VisionOutput]) -> bool:
    """Des zones signalées, toutes jugées normales par le CNN : ce n'est pas une carte conforme."""
    return vision is not None and bool(vision.regions) and not vision.is_defective


def _yolo_found_nothing(vision: Optional[VisionOutput]) -> bool:
    return vision is not None and vision.located_by == "yolo" and not vision.regions


def _doubt(vision: VisionOutput, language: str) -> str:
    """Nomme les zones douteuses par leur numéro à l'écran : la zone principale peut être sûre."""
    texts = TEXTS[language]
    if _yolo_found_nothing(vision):
        return texts["empty_yolo_action"]
    normal = "zone_normal_yolo" if vision.located_by == "yolo" else "zone_normal"
    zones = [
        texts["zone_unsure" if r.confidence < vision.review_threshold else normal].format(
            index=i, conf=_percent(r.confidence, language), threshold=_percent(vision.review_threshold, language)
        )
        for i, r in enumerate(vision.regions, start=1)
        if r.needs_human_review
    ]
    if not zones:
        return texts["low_confidence"]
    return texts["doubtful_zones"].format(zones=", ".join(zones))


def describe_defect(vision: Optional[VisionOutput], language: str) -> str:
    texts = TEXTS[language]
    if vision is None:
        return texts["no_image"]
    if _yolo_found_nothing(vision):
        return texts["empty_yolo_defect"]
    if _only_normal_zones(vision):
        return texts["unnamed_defect"]
    return texts["defect"].format(
        label=_defect_label(vision, language), cls=vision.defect_class.value, conf=_percent(vision.confidence, language)
    )


def _plain_summary(vision: Optional[VisionOutput], nlp: Optional[NLPOutput], language: str) -> str:
    texts = TEXTS[language]
    parts = []
    if _yolo_found_nothing(vision):
        parts.append(texts["empty_yolo"])
    elif _only_normal_zones(vision):
        unnamed = "unnamed_yolo" if vision.located_by == "yolo" else "unnamed_board"
        parts.append(texts[unnamed].format(model=vision.board_model, count=len(vision.regions)))
    elif vision is not None:
        board = "summary_yolo" if vision.located_by == "yolo" else "summary_board"
        parts.append(
            texts[board if vision.regions else "summary_vision"].format(
                model=vision.board_model, count=len(vision.regions),
                label=_defect_label(vision, language).lower(), conf=_percent(vision.confidence, language)
            )
        )
    if nlp is not None:
        parts.append(texts["summary_ticket"].format(ticket=nlp.raw_text.strip()))
    return " ".join(parts)


def _zones_word(zones: list[int], language: str) -> str:
    """« zone 2 » ou « zones 1, 4 et 5 »."""
    if len(zones) == 1:
        return f"zone {zones[0]}"
    return f"zones {', '.join(map(str, zones[:-1]))} {'et' if language == 'fr' else 'and'} {zones[-1]}"


def merge_sections(
    sections: list[DefectSection],
    safety_measures: list[str],
    vision: VisionOutput,
    nlp: Optional[NLPOutput],
    language: str,
) -> FinalReport:
    """Rapport d'une carte qui porte plusieurs types de défauts. Les champs plats reprennent toutes les parties."""
    texts = TEXTS[language]

    def label(section: DefectSection) -> str:
        return section.defect_label_fr if language == "fr" else PCB_DEFECT_LABELS_EN[section.defect_class]

    colon = " : " if language == "fr" else ": "
    named = ", ".join(f"{label(s).lower()} ({_zones_word(s.zones, language)})" for s in sections)
    several = "several_yolo" if vision.located_by == "yolo" else "several_board"
    summary = [texts[several].format(model=vision.board_model, count=len(vision.regions), labels=named)]
    if nlp is not None:
        summary.append(texts["summary_ticket"].format(ticket=nlp.raw_text.strip()))
    # Un court-circuit évoque une gravure insuffisante, une pastille absente une surgravure : deux réglages opposés.
    summary.append(texts["several_causes"])
    actions = [f"{label(s)}{colon}{a}" for s in sections for a in s.corrective_actions]
    if vision.needs_human_review:
        actions.insert(0, _doubt(vision, language))
    cause = "\n".join(f"{label(s)}{colon}{s.probable_root_cause}" for s in sections)
    measures = list(dict.fromkeys(safety_measures)) or [texts["no_sop_safety"]]
    return FinalReport(
        event_summary=" ".join(summary),
        detected_defect=texts["several_defects"].format(count=len(sections), labels=named),
        probable_root_cause=cause,
        corrective_actions=actions,
        safety_measures=measures,
        citations=list(dict.fromkeys(extract_inline_citations("\n".join([cause, *actions, *measures])))),
        requires_human_validation=True,
        sections=sections,
    )


def conform_report(vision: VisionOutput, language: str = "fr") -> FinalReport:
    texts = TEXTS[language]
    # Carte entière sans écart : le CNN n'a rien eu à classer, il n'y a donc pas de confiance à afficher.
    unread = vision.board_model is not None and not vision.regions
    summary = texts["conform_board"].format(model=vision.board_model) if unread else texts["conform_summary"]
    defect = texts["conform_defect_board"] if unread else texts["conform_defect"]
    return FinalReport(
        event_summary=summary if unread else summary.format(conf=_percent(vision.confidence, language)),
        detected_defect=defect if unread else defect.format(conf=_percent(vision.confidence, language)),
        probable_root_cause=texts["conform_cause"],
        corrective_actions=[texts["conform_action"]],
        safety_measures=[texts["conform_safety"]],
        citations=[],
        requires_human_validation=False,
    )


def refusal_report(
    vision: Optional[VisionOutput], nlp: Optional[NLPOutput], language: str = "fr"
) -> FinalReport:
    texts = TEXTS[language]
    empty = _yolo_found_nothing(vision) and nlp is None
    return FinalReport(
        event_summary=_plain_summary(vision, nlp, language),
        detected_defect=describe_defect(vision, language),
        probable_root_cause=texts["empty_yolo_cause" if empty else "no_sop_cause"],
        corrective_actions=[texts["empty_yolo_action" if empty else "no_sop_action"]],
        safety_measures=[texts["no_sop_safety"]],
        citations=[],
        requires_human_validation=True,
    )


class CitedText(BaseModel):
    source: str
    text: str = Field(min_length=1)


class ReportDraft(BaseModel):
    """Ce que le LLM rédige : une phrase par passage. Le reste du rapport vient du code."""

    probable_root_cause: CitedText
    corrective_actions: dict[str, str]
    safety_measures: dict[str, str] = Field(default_factory=dict)


_CAUSE_PREFIX = re.compile(r"^\s*(?:Cause probable|Probable cause)\s*:\s*", flags=re.IGNORECASE)


def _max_length(chunk: RetrievedChunk) -> int:
    """Reformuler un passage ne demande guère plus de place que lui. Au-delà, le modèle se répète sans fin."""
    return len(chunk.content) + 20


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:]


def _split_cause(content: str) -> tuple[Optional[str], str]:
    """Sépare « Cause probable : ... » de la consigne qui la suit dans le même passage."""
    match = re.match(r"\s*(?:Cause probable|Probable cause)\s*:\s*(.+?\.)\s+(?=[A-ZÀ-Ý])(.+)", content, flags=re.DOTALL)
    return (match.group(1), match.group(2)) if match else (None, content)


class QuotedReportGenerator(BaseReportGenerator):
    """Rapport sans LLM : recopie les passages retrouvés, chacun avec sa citation."""

    def __init__(self, language: str = "fr") -> None:
        self.language = language

    def generate(
        self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput], rag: RAGOutput
    ) -> FinalReport:
        return self.generate_with_trace(vision, nlp, rag).report

    def generate_with_trace(
        self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput], rag: RAGOutput
    ) -> GeneratedReport:
        return GeneratedReport(assemble_report(None, vision, nlp, rag, self.language)[0], source="quotes")


def assemble_report(
    draft: Optional[ReportDraft],
    vision: Optional[VisionOutput],
    nlp: Optional[NLPOutput],
    rag: RAGOutput,
    language: str,
) -> tuple[FinalReport, list[str]]:
    """Construit le `FinalReport` cité. Toute phrase non soutenue par sa SOP est remplacée par la SOP.

    Retourne aussi les références des passages où la phrase du LLM a été remplacée.
    """
    texts = TEXTS[language]
    keyed = passage_keys(rag)
    technical = {k: c for k, c in keyed.items() if not chunk_has_safety_guidance(c)}
    safety = {k: c for k, c in keyed.items() if k not in technical}
    replaced: list[str] = []

    def cite(text: str, chunk: RetrievedChunk) -> str:
        return f"{text.strip()} {canonical_chunk_citation(chunk)}"

    def checked(written: Optional[str], quote: str, chunk: RetrievedChunk) -> str:
        # Une phrase arrêtée par la limite de longueur est coupée : on prend le texte exact.
        # Une valeur oubliée aussi : « ne pas dépasser 600 mV » ne doit pas disparaître du rapport.
        whole = bool(written) and len(written) < _max_length(chunk) and numbers(quote) <= numbers(written)
        if whole and is_supported(written, chunk.content):
            return cite(written, chunk)
        if draft is not None:
            replaced.append(canonical_chunk_citation(chunk))
        return cite(quote, chunk)

    cause_key = next((k for k, c in technical.items() if _split_cause(c.content)[0]), None)
    if cause_key is not None:
        chunk = technical[cause_key]
        cause_quote = _split_cause(chunk.content)[0] or chunk.content
        written_cause = _CAUSE_PREFIX.sub("", draft.probable_root_cause.text) if draft else None
        # La cause doit venir de la partie « cause » du passage, pas de sa consigne.
        if written_cause and is_supported(written_cause, cause_quote):
            cause = cite(_capitalize(written_cause), chunk)
        else:
            cause = checked(None, _capitalize(cause_quote), chunk)
    else:
        cause = texts["no_sop_cause"]

    actions = [
        checked(draft.corrective_actions.get(key) if draft else None, _split_cause(chunk.content)[1], chunk)
        for key, chunk in technical.items()
    ] or [texts["no_sop_action"]]
    if vision is not None and vision.needs_human_review:
        actions.insert(0, _doubt(vision, language))
    measures = [
        checked(draft.safety_measures.get(key) if draft else None, chunk.content, chunk)
        for key, chunk in safety.items()
    ] or [texts["no_sop_safety"]]

    used = [
        canonical_chunk_citation(c)
        for c in keyed.values()
        if canonical_chunk_citation(c) in " ".join([cause, *actions, *measures])
    ]
    report = FinalReport(
        event_summary=_plain_summary(vision, nlp, language),
        detected_defect=describe_defect(vision, language),
        probable_root_cause=cause,
        corrective_actions=actions,
        safety_measures=measures,
        citations=list(dict.fromkeys(used)),
        requires_human_validation=True,
    )
    return report, list(dict.fromkeys(replaced))


def passage_keys(rag: RAGOutput) -> dict[str, RetrievedChunk]:
    return {f"P{i}": chunk for i, chunk in enumerate(rag.chunks, start=1)}


_LANGUAGE_NAMES = {"fr": "French", "en": "English"}


def build_draft_request(
    vision: Optional[VisionOutput], nlp: Optional[NLPOutput], rag: RAGOutput, language: str
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Messages et schéma JSON. Les clés P1, P2... sont imposées : aucune SOP inventée n'est possible."""
    keyed = passage_keys(rag)
    technical = [k for k, c in keyed.items() if not chunk_has_safety_guidance(c)]
    safety = [k for k in keyed if k not in technical]

    def sentence(chunks: list[RetrievedChunk]) -> dict[str, Any]:
        return {"type": "string", "minLength": 20, "maxLength": max(map(_max_length, chunks))}

    def one_sentence_per(keys: list[str]) -> dict[str, Any]:
        return {"type": "object", "properties": {k: sentence([keyed[k]]) for k in keys}, "required": keys}

    properties: dict[str, Any] = {
        "probable_root_cause": {
            "type": "object",
            "properties": {"source": {"type": "string", "enum": technical or list(keyed)}, "text": sentence([keyed[k] for k in technical or keyed])},
            "required": ["source", "text"],
        },
        "corrective_actions": one_sentence_per(technical),
    }
    if safety:
        properties["safety_measures"] = one_sentence_per(safety)
    schema = {"type": "object", "properties": properties, "required": list(properties)}

    system = (
        "You write the root-cause and safety report of a printed circuit board inspection, for a quality engineer.\n"
        "Rules:\n"
        "- Use only the facts in INSPECTION and PASSAGES. Never add a cause, a setting, a number or a protective item.\n"
        "- probable_root_cause: the probable cause stated in the passage you give as source, and nothing else.\n"
        "- corrective_actions: for each passage key, one clear instruction that restates that passage only. "
        "Leave out its probable cause. Keep its numbers and units.\n"
        "- safety_measures: for each passage key, one clear instruction that restates that passage only.\n"
        "- Reuse the technical words of the passages.\n"
        f"- Write in {_LANGUAGE_NAMES[language]}."
    )
    lines = ["INSPECTION"]
    if vision is not None:
        seen = f"{_defect_label(vision, language)}, confidence {_percent(vision.confidence, language)} %"
        lines.append(f"Defect seen on the image: {'none' if _yolo_found_nothing(vision) or _only_normal_zones(vision) else seen}")
    if nlp is not None:
        lines.append(f"Operator ticket: {nlp.raw_text.strip()}")
        lines.append(f"Ticket urgency: {nlp.urgency.value}")
    lines += ["", "PASSAGES"]
    for key, chunk in keyed.items():
        # Cause et consigne séparées : sinon le modèle décale ses phrases d'un passage quand la consigne est courte.
        cause, instruction = _split_cause(chunk.content)
        stated = f"probable cause: {cause}\n  instruction: " if cause else ""
        lines.append(f"{key} ({chunk.source_title}): {stated}{instruction}")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}], schema


class OllamaReportGenerator(BaseReportGenerator):
    """Qwen2.5-3B servi en local par Ollama, avec sortie JSON contrainte par schéma."""

    def __init__(
        self,
        url: str,
        models: list[str],
        language: str = "fr",
        temperature: float = 0.0,
        max_new_tokens: int = 900,
        context_tokens: int = 4096,
        timeout_s: float = 120.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.models = models
        self.language = language
        self.timeout_s = timeout_s
        self.options = {
            "temperature": temperature,
            "seed": 42,
            "num_predict": max_new_tokens,
            "num_ctx": context_tokens,
        }

    def _call(self, path: str, body: Optional[dict[str, Any]] = None, timeout: Optional[float] = None) -> dict[str, Any]:
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        # Sans proxy : le service est sur cette machine.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout or self.timeout_s) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise LLMUnavailable(f"Ollama ne répond pas correctement sur {self.url} : {exc}") from exc

    def installed_model(self) -> str:
        installed = {m["name"] for m in self._call("/api/tags", timeout=3).get("models", [])}
        for model in self.models:
            if model in installed:
                return model
        raise LLMUnavailable(f"Aucun modèle installé parmi : {', '.join(self.models)}")

    def is_loaded(self) -> bool:
        """Vrai si le modèle est déjà en mémoire : la prochaine rédaction ne paiera pas son chargement."""
        model = self.installed_model()
        return any(m.get("name") == model for m in self._call("/api/ps", timeout=3).get("models", []))

    def warm_up(self) -> None:
        """Charge le modèle en mémoire, pour que la première analyse ne paie pas ce délai."""
        self._call(
            "/api/generate",
            {"model": self.installed_model(), "keep_alive": "2h", "options": {"num_ctx": self.options["num_ctx"]}},
        )

    def generate(
        self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput], rag: RAGOutput
    ) -> FinalReport:
        return self.generate_with_trace(vision, nlp, rag).report

    def generate_with_trace(
        self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput], rag: RAGOutput
    ) -> GeneratedReport:
        messages, schema = build_draft_request(vision, nlp, rag, self.language)
        answer = self._call(
            "/api/chat",
            {
                "model": self.installed_model(),
                "messages": messages,
                "format": schema,
                "stream": False,
                "keep_alive": "2h",
                "options": self.options,
            },
        )
        try:
            draft = ReportDraft.model_validate_json(answer["message"]["content"])
        except (KeyError, ValidationError) as exc:
            logger.warning("Réponse du LLM illisible, passages SOP recopiés : %s", exc)
            report, _ = assemble_report(None, vision, nlp, rag, self.language)
            return GeneratedReport(
                report, source="quotes", notices=[TEXTS[self.language]["unreadable"]]
            )
        report, replaced = assemble_report(draft, vision, nlp, rag, self.language)
        notices = [TEXTS[self.language]["replaced"].format(tag=tag) for tag in replaced]
        return GeneratedReport(report, source="llm", notices=notices)


class MockReportGenerator(QuotedReportGenerator):
    """Nom historique, gardé pour les tests et le pipeline sans configuration."""

    def generate_with_trace(
        self, vision: Optional[VisionOutput], nlp: Optional[NLPOutput], rag: RAGOutput
    ) -> GeneratedReport:
        if not rag.has_sufficient_context or not rag.chunks:
            return GeneratedReport(refusal_report(vision, nlp, self.language), source="rules")
        return super().generate_with_trace(vision, nlp, rag)


def build_report_generator(config: dict[str, Any]) -> OllamaReportGenerator:
    cfg = config["llm"]
    return OllamaReportGenerator(
        url=cfg["ollama_url"],
        models=list(cfg["ollama_models"]),
        language=cfg.get("report_language", "fr"),
        temperature=float(cfg["temperature"]),
        max_new_tokens=int(cfg["max_new_tokens"]),
        context_tokens=int(cfg["context_tokens"]),
        timeout_s=float(cfg["timeout_s"]),
    )
