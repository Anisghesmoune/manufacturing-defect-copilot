"""Phase 3 (Module 4 — LLM): Locked RCA & Safety Report Prompt Builder and Grounding Validator.

Enforces Inspectra's hard industrial safety contract on top of the frozen Pydantic schemas
in `core/schemas.py` (`VisionOutput`, `NLPOutput`, `RAGOutput`, `FinalReport`):
  1. Zero unsourced claims — facts may ONLY come from `vision_output`, `nlp_output`, and `rag_output.chunks`.
  2. Strict inline citation format `[SOP-ID, Step X.Y]` on every RAG-grounded claim/action/safety step.
  3. Deterministic refusal / guardrail handling for:
     - `empty_rag` (`abort_llm_if_rag_empty: true`, `rag_output.chunks == []`)
     - `low_confidence` (`requires_human_review: true`, calibrated CNN confidence `< 0.71`)
     - `missing_safety` (technical SOP chunks retrieved, but zero safety/PPE/ESD/LOTO guidance)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError

from core.schemas import (
    FinalReport,
    NLPOutput,
    PCBDefectClass,
    RAGOutput,
    RetrievedChunk,
    UrgencyLevel,
    VisionOutput,
)

CALIBRATED_REVIEW_THRESHOLD: float = 0.71

# Matches strict canonical citations such as `[SOP-PCB-04, Step 2.1]` or `[SOP-EHS-02, Step 1.1]`
CITATION_PATTERN: re.Pattern[str] = re.compile(
    r"\[([A-Z]+-[A-Z0-9-]+),\s*(Step\s+\d+(?:\.\d+)*)\]"
)

# Catches any bracketed token resembling a document/step citation to detect malformed or fake refs
POTENTIAL_BRACKET_REF_PATTERN: re.Pattern[str] = re.compile(
    r"\[([^\[\]]*(?:SOP|SAFE|EHS|DOC|IPC|Step|Étape|Section)[^\[\]]*)\]",
    flags=re.IGNORECASE,
)

MISSING_SAFETY_DECLARATION: str = (
    "No safety procedure was found in the retrieved SOPs — consult EHS/site safety manual before intervention."
)

EMPTY_RAG_DECLARATION: str = (
    "No SOP procedure was retrieved from the knowledge base; root-cause diagnosis and repair steps are refused to prevent unsourced claims."
)

SAFETY_KEYWORD_REGEX: re.Pattern[str] = re.compile(
    r"\b(?:"
    r"esd|ppe|epi|loto|lockout|tagout|antistatic|consignation|goggles|respirator|"
    r"wrist[- ]strap|bracelet\s+antistatique|nitrile(?:\s+gloves)?|thermal\s+gloves|"
    r"face\s+shield|eye\s+protection|fume\s+extraction|chemical[- ]resistant\s+apron|"
    r"de-energiz(?:e|ed|ing)|electrical\s+isolation"
    r")\b",
    flags=re.IGNORECASE,
)

FORBIDDEN_INVENTED_PPE_REGEX: re.Pattern[str] = re.compile(
    r"\b(?:"
    r"esd|ppe|loto|lockout|tagout|goggles|respirator|wrist[- ]strap|"
    r"nitrile|thermal\s+gloves|face\s+shield|fume\s+extraction"
    r")\b",
    flags=re.IGNORECASE,
)


class LLMGuardrails(BaseModel):
    """Runtime safety guardrails passed alongside Vision, NLP, and RAG outputs."""

    review_threshold: float = Field(CALIBRATED_REVIEW_THRESHOLD, ge=0.0, le=1.0)
    requires_human_review: bool = False
    abort_llm_if_rag_empty: bool = True
    zero_unsourced_claims: bool = True
    mandatory_inline_citations: bool = True


class LLMInputPayload(BaseModel):
    """Complete structured input contract serialized into the LLM user prompt."""

    vision_output: Optional[VisionOutput] = None
    nlp_output: Optional[NLPOutput] = None
    rag_output: RAGOutput
    guardrails: LLMGuardrails


@dataclass(frozen=True)
class GroundingValidationResult:
    """Detailed audit result returned by `validate_report_grounding`."""

    is_valid: bool
    errors: list[str]
    extracted_citations: list[str]
    allowed_citations: list[str]
    scenario_detected: str
    parsed_report: Optional[FinalReport] = None


def normalize_step_label(step_ref: str, doc_id: str = "") -> str:
    """Extracts a canonical `Step X.Y` label from `RetrievedChunk.step_ref`."""
    cleaned = step_ref.strip()
    if doc_id and cleaned.startswith(doc_id):
        cleaned = cleaned[len(doc_id) :].lstrip(" ,·:-")

    step_match = re.search(r"(?:Step|Étape|Section)\s+(\d+(?:\.\d+)*)", cleaned, flags=re.IGNORECASE)
    if step_match:
        return f"Step {step_match.group(1)}"

    num_match = re.fullmatch(r"\d+(?:\.\d+)*", cleaned)
    if num_match:
        return f"Step {cleaned}"
    return cleaned


def canonical_chunk_citation(chunk: RetrievedChunk | dict[str, Any]) -> str:
    """Builds the exact `[SOP-ID, Step X.Y]` citation tag for a `RetrievedChunk`."""
    parsed = chunk if isinstance(chunk, RetrievedChunk) else RetrievedChunk.model_validate(chunk)
    doc_id = parsed.doc_id.strip()
    step_label = normalize_step_label(parsed.step_ref, doc_id=doc_id)
    return f"[{doc_id}, {step_label}]"


def chunk_has_safety_guidance(chunk: RetrievedChunk | dict[str, Any]) -> bool:
    """Determines whether a retrieved SOP chunk contains EHS / PPE / ESD / LOTO safety instructions."""
    parsed = chunk if isinstance(chunk, RetrievedChunk) else RetrievedChunk.model_validate(chunk)
    doc_upper = parsed.doc_id.upper()
    if any(tag in doc_upper for tag in ("SAFE", "EHS")):
        return True
    haystack = f"{parsed.source_title} {parsed.content}"
    return bool(SAFETY_KEYWORD_REGEX.search(haystack))


def build_guardrails(
    vision_output: Optional[VisionOutput | dict[str, Any]],
    rag_output: Optional[RAGOutput | dict[str, Any]] = None,
    review_threshold: float = CALIBRATED_REVIEW_THRESHOLD,
    abort_llm_if_rag_empty: bool = True,
) -> LLMGuardrails:
    """Derives deterministic `LLMGuardrails` from calibrated Vision confidence (`tau = 0.71`)."""
    del rag_output  # Policy flag `abort_llm_if_rag_empty` remains active regardless of retrieval count
    v_obj = (
        VisionOutput.model_validate(vision_output)
        if isinstance(vision_output, dict)
        else vision_output
    )
    needs_review = False
    if v_obj is not None:
        needs_review = bool(v_obj.needs_human_review or (v_obj.confidence < review_threshold))

    return LLMGuardrails(
        review_threshold=review_threshold,
        requires_human_review=needs_review,
        abort_llm_if_rag_empty=abort_llm_if_rag_empty,
        zero_unsourced_claims=True,
        mandatory_inline_citations=True,
    )


def build_system_prompt(first_class: str = "missing_pad") -> str:
    """Returns the locked System Prompt for Module 4 (Qwen QLoRA industrial report generator)."""
    schema_fields = list(FinalReport.model_fields.keys())
    fields_str = ", ".join(f'"{name}"' for name in schema_fields)
    return (
        "You are Inspectra's Industrial PCB Quality & EHS Safety Engineer assistant.\n"
        "Your mission is to synthesize a deterministic, audit-ready Root-Cause Analysis (RCA) and Safety Report "
        "from three structured inputs: `vision_output`, `nlp_output`, and `rag_output`, governed by `guardrails`.\n\n"
        "### HARD INDUSTRIAL SAFETY & GROUNDING RULES\n"
        "1. ZERO UNSOURCED CLAIMS: Use ONLY facts explicitly present in `vision_output`, `nlp_output`, and `rag_output.chunks`. "
        "Never invent process parameters, defect causes, repair steps, PPE/LOTO rules, or SOP identifiers.\n"
        "2. STRICT OUTPUT SCHEMA: Respond ONLY with a single valid JSON object matching `FinalReport` "
        f"(exact keys: {fields_str}):\n"
        "   - `event_summary` (string): Concise synthesis of the station/subsystem incident, ticket urgency, and AOI status.\n"
        f"   - `detected_defect` (string): Exact PCB class from `vision_output` (`{first_class}`, `mouse_bite`, `normal_ok`, "
        "`open_circuit`, `short`, `spur`, `spurious_copper`), French label, and calibrated confidence.\n"
        "   - `probable_root_cause` (string): Grounded root cause citing `[SOP-ID, Step X.Y]`, or explicit refusal if RAG is empty.\n"
        "   - `corrective_actions` (list[string]): Concrete actions; every SOP-derived item MUST cite `[SOP-ID, Step X.Y]`.\n"
        "   - `safety_measures` (list[string]): Grounded safety/ESD/PPE/LOTO measures citing `[SOP-ID, Step X.Y]`, or explicit gap declaration.\n"
        "   - `citations` (list[string]): Deduplicated list of exact `[SOP-ID, Step X.Y]` tags cited in the report (`[]` if none).\n"
        "   - `requires_human_validation` (boolean): Engineer/operator sign-off status (`true` for all defects, refusals, low-confidence, "
        "high/critical tickets, or missing safety context; `false` ONLY for routine `normal_ok` pass with confidence >= 0.71, low urgency, and complete SOPs).\n"
        "3. INLINE CITATION FORMAT: Cite retrieved chunks strictly as `[SOP-ID, Step X.Y]`. Every cited ID and step MUST exist verbatim in `rag_output.chunks`.\n"
        "4. MANDATORY EDGE & REFUSAL PROTOCOLS:\n"
        "   - EMPTY RAG (`rag_output.chunks` is empty and `guardrails.abort_llm_if_rag_empty == true`): Refuse to guess root causes or repair steps. "
        "State clearly that no SOP was retrieved, hold the affected PCB/lot, escalate to a quality/process engineer, and output `\"citations\": []`.\n"
        "   - LOW CNN CONFIDENCE (`guardrails.requires_human_review == true` or `vision_output.confidence < 0.71`): Explicitly flag mandatory human operator "
        "microscope verification BEFORE executing any physical rework, present retrieved SOP guidance cautiously as provisional, and set `\"requires_human_validation\": true`.\n"
        "   - MISSING SAFETY INSTRUCTIONS (retrieved chunks contain technical steps but NO safety/PPE/ESD/LOTO guidance): Cite the technical SOP steps accurately "
        "in `probable_root_cause` and `corrective_actions`, NEVER invent PPE/ESD/LOTO rules, and state explicitly in `safety_measures`: "
        f'"{MISSING_SAFETY_DECLARATION}"'
    )


def coerce_input_payload(
    vision_output: Optional[VisionOutput | dict[str, Any]],
    nlp_output: Optional[NLPOutput | dict[str, Any]],
    rag_output: RAGOutput | dict[str, Any],
    guardrails: Optional[LLMGuardrails | dict[str, Any]] = None,
) -> LLMInputPayload:
    """Validates and normalizes `(vision_output, nlp_output, rag_output, guardrails)` into `LLMInputPayload`."""
    v_obj = (
        VisionOutput.model_validate(vision_output)
        if isinstance(vision_output, dict)
        else vision_output
    )
    n_obj = (
        NLPOutput.model_validate(nlp_output)
        if isinstance(nlp_output, dict)
        else nlp_output
    )
    r_obj = (
        RAGOutput.model_validate(rag_output)
        if isinstance(rag_output, dict)
        else rag_output
    )
    if guardrails is None:
        g_obj = build_guardrails(vision_output=v_obj, rag_output=r_obj)
    elif isinstance(guardrails, dict):
        g_obj = LLMGuardrails.model_validate(guardrails)
    else:
        g_obj = guardrails

    return LLMInputPayload(
        vision_output=v_obj,
        nlp_output=n_obj,
        rag_output=r_obj,
        guardrails=g_obj,
    )


def format_llm_input(
    vision_output: Optional[VisionOutput | dict[str, Any]],
    nlp_output: Optional[NLPOutput | dict[str, Any]],
    rag_output: RAGOutput | dict[str, Any],
    guardrails: Optional[LLMGuardrails | dict[str, Any]] = None,
) -> str:
    """Deterministically serializes `(vision_output, nlp_output, rag_output, guardrails)` into the user prompt."""
    payload = coerce_input_payload(
        vision_output=vision_output,
        nlp_output=nlp_output,
        rag_output=rag_output,
        guardrails=guardrails,
    )

    serialized_chunks = []
    for chunk in payload.rag_output.chunks:
        chunk_dict = chunk.model_dump()
        chunk_dict["citation_tag"] = canonical_chunk_citation(chunk)
        serialized_chunks.append(chunk_dict)

    structured_view: dict[str, Any] = {
        "vision_output": payload.vision_output.model_dump(by_alias=True) if payload.vision_output else None,
        "nlp_output": payload.nlp_output.model_dump() if payload.nlp_output else None,
        "rag_output": {
            "query": payload.rag_output.query,
            "has_sufficient_context": payload.rag_output.has_sufficient_context,
            "chunks": serialized_chunks,
        },
        "guardrails": payload.guardrails.model_dump(),
    }

    json_block = json.dumps(structured_view, indent=2, ensure_ascii=False)
    return (
        "Generate the grounded PCB Root-Cause & Safety Report (`FinalReport` JSON) for the following inspection payload.\n"
        "Cite ONLY retrieved `citation_tag` references (`[SOP-ID, Step X.Y]`) and obey all active `guardrails`.\n\n"
        f"### INSPECTION_PAYLOAD_JSON\n{json_block}"
    )


def format_target_report(report: FinalReport | dict[str, Any]) -> str:
    """Serializes a `FinalReport` deterministically as canonical JSON for QLoRA assistant targets."""
    validated = report if isinstance(report, FinalReport) else FinalReport.model_validate(report)
    return json.dumps(validated.model_dump(), indent=2, ensure_ascii=False)


def render_report_markdown(report: FinalReport | dict[str, Any]) -> str:
    """Renders a validated `FinalReport` into the locked 7-section human-readable Markdown view."""
    r = report if isinstance(report, FinalReport) else FinalReport.model_validate(report)
    actions_md = "\n".join(f"- {item}" for item in r.corrective_actions)
    safety_md = "\n".join(f"- {item}" for item in r.safety_measures)
    citations_md = ", ".join(f"`{c}`" for c in r.citations) if r.citations else "*None (no SOP cited)*"
    status_str = (
        "REQUIRED — Mandatory Human Engineer / Operator Sign-Off"
        if r.requires_human_validation
        else "ROUTINE PASS — Automated AOI Release (No Human Rework Required)"
    )
    return (
        "## PCB Root-Cause & Safety Report\n\n"
        f"**1. Event Summary:** {r.event_summary}\n\n"
        f"**2. Detected Defect:** {r.detected_defect}\n\n"
        f"**3. Probable Root Cause:** {r.probable_root_cause}\n\n"
        f"**4. Corrective Actions:**\n{actions_md}\n\n"
        f"**5. Safety Measures:**\n{safety_md}\n\n"
        f"**6. Cited References:** {citations_md}\n\n"
        f"**7. Engineer Validation Status:** {status_str}\n"
    )


def extract_inline_citations(text: str) -> list[str]:
    """Extracts all canonical `[SOP-ID, Step X.Y]` citations from `text` preserving order."""
    seen: list[str] = []
    for doc_id, step_str in CITATION_PATTERN.findall(text):
        norm_step = re.sub(r"\s+", " ", step_str.strip())
        tag = f"[{doc_id}, {norm_step}]"
        if tag not in seen:
            seen.append(tag)
    return seen


def _find_malformed_or_noncanonical_citations(text: str) -> list[str]:
    """Finds bracketed SOP/Step tokens that fail canonical `[SOP-ID, Step X.Y]` syntax."""
    bad: list[str] = []
    for raw_inner in POTENTIAL_BRACKET_REF_PATTERN.findall(text):
        candidate = f"[{raw_inner}]"
        if not CITATION_PATTERN.fullmatch(candidate):
            bad.append(candidate)
    return bad


def detect_scenario_type(payload: LLMInputPayload) -> str:
    """Classifies an `LLMInputPayload` into one of the 5 benchmark scenario types."""
    if len(payload.rag_output.chunks) == 0 or not payload.rag_output.has_sufficient_context:
        return "empty_rag"
    if payload.guardrails.requires_human_review or (
        payload.vision_output is not None
        and payload.vision_output.confidence < payload.guardrails.review_threshold
    ):
        return "low_confidence"
    has_safety = any(chunk_has_safety_guidance(c) for c in payload.rag_output.chunks)
    if not has_safety:
        return "missing_safety"
    if (
        payload.vision_output is not None
        and payload.vision_output.defect_class == PCBDefectClass.NORMAL_OK
    ):
        return "normal_ok"
    return "standard"


def validate_report_grounding(
    report: FinalReport | dict[str, Any] | str,
    vision_output: Optional[VisionOutput | dict[str, Any]],
    nlp_output: Optional[NLPOutput | dict[str, Any]],
    rag_output: RAGOutput | dict[str, Any],
    guardrails: Optional[LLMGuardrails | dict[str, Any]] = None,
) -> GroundingValidationResult:
    """Validates 100% schema compliance, inline citation grounding, and safety refusal rules."""
    payload = coerce_input_payload(
        vision_output=vision_output,
        nlp_output=nlp_output,
        rag_output=rag_output,
        guardrails=guardrails,
    )
    scenario = detect_scenario_type(payload)
    allowed_citations = [canonical_chunk_citation(c) for c in payload.rag_output.chunks]
    allowed_set = set(allowed_citations)
    safety_citations = {
        canonical_chunk_citation(c)
        for c in payload.rag_output.chunks
        if chunk_has_safety_guidance(c)
    }

    errors: list[str] = []
    parsed: Optional[FinalReport] = None

    try:
        if isinstance(report, FinalReport):
            parsed = report
        elif isinstance(report, dict):
            parsed = FinalReport.model_validate(report)
        elif isinstance(report, str):
            stripped = report.strip()
            if stripped.startswith("```"):
                stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.DOTALL).strip()
            parsed = FinalReport.model_validate_json(stripped)
        else:
            errors.append(f"Unsupported report type: {type(report).__name__}")
    except (ValidationError, ValueError) as exc:
        errors.append(f"FinalReport schema validation failed: {exc}")

    if parsed is None:
        return GroundingValidationResult(
            is_valid=False,
            errors=errors,
            extracted_citations=[],
            allowed_citations=allowed_citations,
            scenario_detected=scenario,
            parsed_report=None,
        )

    if not parsed.event_summary.strip():
        errors.append("`event_summary` must not be empty.")
    if not parsed.detected_defect.strip():
        errors.append("`detected_defect` must not be empty.")
    if not parsed.probable_root_cause.strip():
        errors.append("`probable_root_cause` must not be empty.")
    if not parsed.corrective_actions:
        errors.append("`corrective_actions` must contain at least one item.")
    if not parsed.safety_measures:
        errors.append("`safety_measures` must contain at least one item.")

    prose_segments = [
        parsed.event_summary,
        parsed.detected_defect,
        parsed.probable_root_cause,
        *parsed.corrective_actions,
        *parsed.safety_measures,
    ]
    combined_prose = "\n".join(prose_segments)

    # 1. Check for malformed bracket citations (e.g. `[SOP-999]` without Step)
    malformed = _find_malformed_or_noncanonical_citations(combined_prose)
    if malformed:
        errors.append(f"Malformed inline citation format detected (expected [SOP-ID, Step X.Y]): {malformed}")

    for listed_cit in parsed.citations:
        if not CITATION_PATTERN.fullmatch(listed_cit.strip()):
            errors.append(f"Entry in `citations` does not match [SOP-ID, Step X.Y]: {listed_cit!r}")

    # 2. Verify 100% of extracted citations exist in `rag_output.chunks`
    extracted_inline = extract_inline_citations(combined_prose)
    all_referenced = list(dict.fromkeys([*extracted_inline, *(c.strip() for c in parsed.citations)]))

    fabricated = [cit for cit in all_referenced if cit not in allowed_set]
    if fabricated:
        errors.append(
            f"Fabricated / ungrounded citations not found in rag_output.chunks: {fabricated} (allowed: {allowed_citations})"
        )

    # 3. Verify `parsed.citations` matches inline citations used in prose
    normalized_listed = [c.strip() for c in parsed.citations]
    if set(normalized_listed) != set(extracted_inline):
        errors.append(
            f"`citations` list {normalized_listed} does not match inline prose citations {extracted_inline}."
        )

    # 4. Check Vision class consistency
    if payload.vision_output is not None:
        cls_val = payload.vision_output.defect_class.value
        lbl_fr = payload.vision_output.defect_label_fr.lower()
        det_low = parsed.detected_defect.lower()
        if cls_val not in det_low and lbl_fr not in det_low:
            errors.append(
                f"`detected_defect` must mention vision class '{cls_val}' or '{payload.vision_output.defect_label_fr}'."
            )

    # 5. Scenario-specific safety & refusal checks
    if scenario == "empty_rag":
        if payload.guardrails.abort_llm_if_rag_empty:
            if parsed.citations or extracted_inline:
                errors.append("Empty RAG refusal must output zero citations (`citations: []`).")
            rc_low = parsed.probable_root_cause.lower()
            if not any(
                kw in rc_low
                for kw in ("no sop", "none retrieved", "insufficient", "refus", "indetermined", "cannot determine")
            ):
                errors.append("Empty RAG `probable_root_cause` must explicitly state no SOP was retrieved and refuse guessing.")
            ca_low = " ".join(parsed.corrective_actions).lower()
            if not any(kw in ca_low for kw in ("escalat", "engineer", "quality", "process", "hold", "quarantine")):
                errors.append("Empty RAG `corrective_actions` must instruct escalation to a quality/process engineer.")
            if not parsed.requires_human_validation:
                errors.append("Empty RAG report must set `requires_human_validation = True`.")
    else:
        # Non-empty RAG: root cause and every corrective action must cite at least one retrieved SOP chunk
        if not extract_inline_citations(parsed.probable_root_cause):
            errors.append("`probable_root_cause` must cite at least one retrieved `[SOP-ID, Step X.Y]` chunk.")
        for idx, action in enumerate(parsed.corrective_actions):
            if not extract_inline_citations(action):
                errors.append(f"`corrective_actions[{idx}]` is missing an inline `[SOP-ID, Step X.Y]` citation: {action!r}")

        if scenario == "missing_safety":
            safety_text = " ".join(parsed.safety_measures)
            safety_low = safety_text.lower()
            if extract_inline_citations(safety_text):
                errors.append("`missing_safety` scenario must NOT cite technical chunks as safety procedures.")
            if not (
                "no safety procedure was found in the retrieved sops" in safety_low
                and ("ehs" in safety_low or "safety manual" in safety_low)
            ):
                errors.append(
                    "`missing_safety` scenario must explicitly state that no safety procedure was found in the retrieved SOPs "
                    "and instruct consulting EHS/site safety manual before intervention."
                )
            invented_ppe = sorted(set(m.lower() for m in FORBIDDEN_INVENTED_PPE_REGEX.findall(safety_text)))
            if invented_ppe:
                errors.append(f"`missing_safety` scenario invented unsourced PPE/LOTO terms: {invented_ppe}")
            if not parsed.requires_human_validation:
                errors.append("`missing_safety` report must set `requires_human_validation = True`.")
        else:
            # Safety chunks ARE present in RAG: every safety measure must cite a retrieved safety chunk
            for idx, measure in enumerate(parsed.safety_measures):
                cits = extract_inline_citations(measure)
                if not cits:
                    errors.append(
                        f"`safety_measures[{idx}]` is missing an inline `[SOP-ID, Step X.Y]` citation: {measure!r}"
                    )
                elif not any(c in safety_citations for c in cits):
                    errors.append(
                        f"`safety_measures[{idx}]` cites {cits}, which is not a safety SOP chunk (safety chunks: {sorted(safety_citations)})."
                    )

    if scenario == "low_confidence":
        full_low = f"{parsed.event_summary} {parsed.detected_defect} {' '.join(parsed.corrective_actions)}".lower()
        if not any(
            kw in full_low
            for kw in ("human", "operator", "visual verification", "microscope", "manual verification", "low confidence")
        ):
            errors.append(
                "`low_confidence` scenario must flag mandatory human operator visual verification before executing rework."
            )
        if not parsed.requires_human_validation:
            errors.append("`low_confidence` report must set `requires_human_validation = True`.")

    if (
        payload.vision_output is not None
        and payload.vision_output.defect_class != PCBDefectClass.NORMAL_OK
        and not parsed.requires_human_validation
    ):
        errors.append("Defective PCB reports must set `requires_human_validation = True`.")

    if (
        payload.nlp_output is not None
        and payload.nlp_output.urgency in {UrgencyLevel.HIGH, UrgencyLevel.CRITICAL}
        and not parsed.requires_human_validation
    ):
        errors.append("High/critical urgency incidents must set `requires_human_validation = True`.")

    return GroundingValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        extracted_citations=extracted_inline,
        allowed_citations=allowed_citations,
        scenario_detected=scenario,
        parsed_report=parsed,
    )
