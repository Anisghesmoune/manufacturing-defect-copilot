"""CPU-only unit tests for Phase 3 Module 4 (LLM) prompts, QLoRA dataset, and HF upload dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.schemas import (
    FinalReport,
    NLPOutput,
    PCBDefectClass,
    PCB_DEFECT_LABELS_FR,
    RAGOutput,
    RetrievedChunk,
    TopKPrediction,
    UrgencyLevel,
    VisionOutput,
)
from modules.llm.build_dataset import build_qlora_dataset
from modules.llm.parquet_io import verify_parquet_file
from modules.llm.prompts import (
    CALIBRATED_REVIEW_THRESHOLD,
    MISSING_SAFETY_DECLARATION,
    build_guardrails,
    build_system_prompt,
    format_llm_input,
    render_report_markdown,
    validate_report_grounding,
)
from modules.vision.src.data.dataset import CLASS_NAMES
from scripts.upload_llm_dataset import load_jsonl_split, main as upload_main


def _sample_vision(confidence: float = 0.93, cls: PCBDefectClass = PCBDefectClass.SHORT) -> VisionOutput:
    return VisionOutput(
        image_id="pcb_patch_001.png",
        model_version="efficientnet_b0_pcb_v2",
        defect_class=cls,
        defect_label_fr=PCB_DEFECT_LABELS_FR[cls],
        is_defective=(cls != PCBDefectClass.NORMAL_OK),
        confidence=confidence,
        confidence_calibrated=True,
        review_threshold=CALIBRATED_REVIEW_THRESHOLD,
        needs_human_review=(confidence < CALIBRATED_REVIEW_THRESHOLD),
        top_k=[
            TopKPrediction(**{"class": cls, "confidence": confidence}),
            TopKPrediction(**{"class": PCBDefectClass.SPUR, "confidence": round(1.0 - confidence, 4)}),
        ],
        gradcam_overlay_path="outputs/gradcam/pcb_patch_001_cam.png",
        inference_time_ms=12.8,
    )


def _sample_nlp() -> NLPOutput:
    return NLPOutput(
        raw_text="Bridging observed on etching line station ST-A12 lot LOT-A0001.",
        urgency=UrgencyLevel.HIGH,
        failure_mode="under_etch_copper_bridge",
        subsystem="etching_line",
        confidence=0.91,
    )


def _sample_rag(include_safety: bool = True) -> RAGOutput:
    chunks = [
        RetrievedChunk(
            doc_id="SOP-PCB-01",
            source_title="IPC-A-610 Copper Etching — Inter-Trace Bridge Diagnosis & Rework",
            step_ref="Step 2.1",
            content="Inspect bridged conductors under 20x magnification and audit etchant specific gravity.",
            score=0.92,
        ),
        RetrievedChunk(
            doc_id="SOP-PCB-01",
            source_title="IPC-A-610 Copper Etching — Inter-Trace Bridge Diagnosis & Rework",
            step_ref="Step 3.1",
            content="Sever narrow copper bridges (<0.15 mm) with micro-scalpel and verify >10 MOhm isolation.",
            score=0.87,
        ),
    ]
    if include_safety:
        chunks.append(
            RetrievedChunk(
                doc_id="SOP-EHS-02",
                source_title="Chemical Copper Etching Line PPE & LOTO Isolation Procedure",
                step_ref="Step 1.1",
                content="Wear splash goggles, nitrile gloves, and ESD wrist-strap before handling panels.",
                score=0.84,
            )
        )
    return RAGOutput(
        query="PCB defect: short | subsystem: etching_line",
        chunks=chunks,
        has_sufficient_context=True,
    )


def test_prompts_and_formatter_match_core_schemas() -> None:
    sys_prompt = build_system_prompt()
    for field_name in FinalReport.model_fields:
        assert field_name in sys_prompt, f"Missing FinalReport field '{field_name}' in system prompt"
    for cls_name in CLASS_NAMES:
        assert cls_name in sys_prompt, f"Missing PCB class '{cls_name}' in system prompt"
    assert "[SOP-ID, Step X.Y]" in sys_prompt
    assert "0.71" in sys_prompt

    vision = _sample_vision()
    nlp = _sample_nlp()
    rag = _sample_rag(include_safety=True)
    guardrails = build_guardrails(vision)

    prompt_a = format_llm_input(vision, nlp, rag, guardrails)
    prompt_b = format_llm_input(vision.model_dump(by_alias=True), nlp.model_dump(), rag.model_dump(), guardrails.model_dump())
    assert prompt_a == prompt_b
    assert "[SOP-PCB-01, Step 2.1]" in prompt_a
    assert '"review_threshold": 0.71' in prompt_a

    valid_report = FinalReport(
        event_summary="Confirmed `short` on `pcb_patch_001.png` at `etching_line` (urgency: `high`).",
        detected_defect="short (Court-circuit) — calibrated confidence 93.0%.",
        probable_root_cause="Under-etching copper bridge verified under 20x magnification [SOP-PCB-01, Step 2.1].",
        corrective_actions=[
            "Sever narrow copper bridge (<0.15 mm) and verify >10 MOhm isolation [SOP-PCB-01, Step 3.1]."
        ],
        safety_measures=[
            "Wear splash goggles, nitrile gloves, and ESD wrist-strap before handling panels [SOP-EHS-02, Step 1.1]."
        ],
        citations=["[SOP-PCB-01, Step 2.1]", "[SOP-PCB-01, Step 3.1]", "[SOP-EHS-02, Step 1.1]"],
        requires_human_validation=True,
    )
    res = validate_report_grounding(valid_report, vision, nlp, rag, guardrails)
    assert res.is_valid, f"Expected valid report, got errors: {res.errors}"

    md = render_report_markdown(valid_report)
    assert "1. Event Summary:" in md
    assert "7. Engineer Validation Status:" in md


def test_validator_rejects_fabricated_citations_and_safety_violations() -> None:
    vision = _sample_vision()
    nlp = _sample_nlp()
    rag = _sample_rag(include_safety=True)

    # 1. Fabricated SOP citation not in rag_output.chunks
    hallucinated = FinalReport(
        event_summary="Short detected on etching_line.",
        detected_defect="short (Court-circuit) — 93.0%",
        probable_root_cause="Etchant drift [SOP-PCB-99, Step 9.9].",
        corrective_actions=["Rework bridge [SOP-PCB-01, Step 3.1]."],
        safety_measures=["Wear goggles [SOP-EHS-02, Step 1.1]."],
        citations=["[SOP-PCB-99, Step 9.9]", "[SOP-PCB-01, Step 3.1]", "[SOP-EHS-02, Step 1.1]"],
        requires_human_validation=True,
    )
    res_halluc = validate_report_grounding(hallucinated, vision, nlp, rag)
    assert not res_halluc.is_valid
    assert any("Fabricated" in e for e in res_halluc.errors)

    # 2. Missing safety chunks: inventing PPE instead of declaring gap must fail
    rag_no_safety = _sample_rag(include_safety=False)
    invented_ppe_report = FinalReport(
        event_summary="Short detected on etching_line without safety SOP.",
        detected_defect="short (Court-circuit) — 93.0%",
        probable_root_cause="Under-etch bridge [SOP-PCB-01, Step 2.1].",
        corrective_actions=["Sever bridge [SOP-PCB-01, Step 3.1]."],
        safety_measures=["Put on nitrile gloves and apply LOTO lockout before intervention."],
        citations=["[SOP-PCB-01, Step 2.1]", "[SOP-PCB-01, Step 3.1]"],
        requires_human_validation=True,
    )
    res_inv_ppe = validate_report_grounding(invented_ppe_report, vision, nlp, rag_no_safety)
    assert not res_inv_ppe.is_valid

    # Proper missing-safety declaration passes
    proper_no_safety = invented_ppe_report.model_copy(
        update={"safety_measures": [MISSING_SAFETY_DECLARATION]}
    )
    assert validate_report_grounding(proper_no_safety, vision, nlp, rag_no_safety).is_valid

    # 3. Empty RAG: non-empty citations or missing refusal must fail
    empty_rag = RAGOutput(query="short", chunks=[], has_sufficient_context=False)
    bad_empty = FinalReport(
        event_summary="Short detected.",
        detected_defect="short (Court-circuit)",
        probable_root_cause="Likely over-current in bath.",
        corrective_actions=["Change chemical bath immediately."],
        safety_measures=["Consult safety manual."],
        citations=[],
        requires_human_validation=True,
    )
    assert not validate_report_grounding(bad_empty, vision, nlp, empty_rag).is_valid

    # 4. Low CNN confidence (< 0.71): omitting human optical verification warning must fail
    low_vision = _sample_vision(confidence=0.58)
    missing_review_warning = FinalReport(
        event_summary="Short detected on etching_line.",
        detected_defect="short (Court-circuit) — 58.0%",
        probable_root_cause="Under-etch bridge [SOP-PCB-01, Step 2.1].",
        corrective_actions=["Immediately cut trace bridge [SOP-PCB-01, Step 3.1]."],
        safety_measures=["Wear PPE [SOP-EHS-02, Step 1.1]."],
        citations=["[SOP-PCB-01, Step 2.1]", "[SOP-PCB-01, Step 3.1]", "[SOP-EHS-02, Step 1.1]"],
        requires_human_validation=True,
    )
    assert not validate_report_grounding(missing_review_warning, low_vision, nlp, rag).is_valid


@pytest.fixture(scope="module")
def generated_dataset_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    base_dir = tmp_path_factory.mktemp("llm_qlora_ds")
    ds_dir = base_dir / "llm_dataset"
    audit_md = base_dir / "reports" / "llm_dataset_audit.md"
    summary = build_qlora_dataset(
        num_samples=420,
        seed=42,
        out_dir=ds_dir,
        audit_report_path=audit_md,
    )
    splits = {
        s: load_jsonl_split(ds_dir / f"{s}.jsonl")
        for s in ("train", "val", "test")
    }
    return {
        "ds_dir": ds_dir,
        "audit_md": audit_md,
        "summary": summary,
        "splits": splits,
    }


def test_dataset_100pct_schema_citation_grounding_and_parquet(
    generated_dataset_bundle: dict[str, object],
) -> None:
    ds_dir = generated_dataset_bundle["ds_dir"]
    audit_md = generated_dataset_bundle["audit_md"]
    splits = generated_dataset_bundle["splits"]
    assert isinstance(ds_dir, Path) and isinstance(audit_md, Path) and isinstance(splits, dict)

    assert audit_md.exists() and audit_md.stat().st_size > 200
    assert len(splits["train"]) == 315
    assert len(splits["val"]) == 63
    assert len(splits["test"]) == 42

    all_classes_seen: set[str] = set()
    for split_name, records in splits.items():
        pq_info = verify_parquet_file(ds_dir / f"{split_name}.parquet")
        assert pq_info["size_bytes"] > 1000

        for rec in records:
            all_classes_seen.add(rec["defect_class"])
            payload = rec["input_payload"]
            VisionOutput.model_validate(payload["vision_output"])
            NLPOutput.model_validate(payload["nlp_output"])
            RAGOutput.model_validate(payload["rag_output"])
            FinalReport.model_validate(rec["target_report"])

            assert len(rec["messages"]) == 3
            assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]

            val_res = validate_report_grounding(
                report=rec["messages"][2]["content"],
                vision_output=payload["vision_output"],
                nlp_output=payload["nlp_output"],
                rag_output=payload["rag_output"],
                guardrails=payload["guardrails"],
            )
            assert val_res.is_valid, f"Record {rec['id']} failed grounding: {val_res.errors}"

    # Les exemples du LLM gardent l'ancienne classe missing_hole.
    assert all_classes_seen == set(CLASS_NAMES) - {"missing_pad"} | {"missing_hole"}


def test_edge_and_refusal_categories_ratios_and_safety_rules(
    generated_dataset_bundle: dict[str, object],
) -> None:
    splits = generated_dataset_bundle["splits"]
    assert isinstance(splits, dict)
    all_records = [rec for recs in splits.values() for rec in recs]
    total = len(all_records)
    assert total == 420

    by_scenario: dict[str, list[dict[str, object]]] = {
        "empty_rag": [],
        "low_confidence": [],
        "missing_safety": [],
    }
    for rec in all_records:
        scen = rec["scenario_type"]
        if scen in by_scenario:
            by_scenario[scen].append(rec)

    for scen, items in by_scenario.items():
        assert len(items) >= 20, f"Too few examples for edge scenario '{scen}': {len(items)}"

    edge_count = sum(len(v) for v in by_scenario.values())
    edge_ratio = edge_count / total
    assert 0.15 <= edge_ratio <= 0.21, f"Expected 15-20% edge cases, got {edge_ratio:.2%}"

    # Verify exact safety behaviors on each category
    for rec in by_scenario["empty_rag"]:
        assert rec["input_payload"]["rag_output"]["chunks"] == []
        assert rec["input_payload"]["guardrails"]["abort_llm_if_rag_empty"] is True
        assert rec["target_report"]["citations"] == []
        assert rec["target_report"]["requires_human_validation"] is True

    for rec in by_scenario["low_confidence"]:
        assert rec["input_payload"]["vision_output"]["confidence"] < CALIBRATED_REVIEW_THRESHOLD
        assert rec["input_payload"]["guardrails"]["requires_human_review"] is True
        assert rec["target_report"]["requires_human_validation"] is True

    for rec in by_scenario["missing_safety"]:
        safety_text = " ".join(rec["target_report"]["safety_measures"]).lower()
        assert "no safety procedure was found in the retrieved sops" in safety_text
        assert len(rec["target_report"]["citations"]) >= 2
        assert rec["target_report"]["requires_human_validation"] is True


def test_zero_leakage_across_train_val_test(
    generated_dataset_bundle: dict[str, object],
) -> None:
    splits = generated_dataset_bundle["splits"]
    assert isinstance(splits, dict)

    train_groups = {r["group_key"] for r in splits["train"]}
    val_groups = {r["group_key"] for r in splits["val"]}
    test_groups = {r["group_key"] for r in splits["test"]}

    assert train_groups & test_groups == set()
    assert train_groups & val_groups == set()
    assert val_groups & test_groups == set()

    def _class_doc_pairs(records: list[dict[str, object]]) -> set[tuple[str, str]]:
        pairs: set[tuple[str, str]] = set()
        for r in records:
            cls_name = str(r["defect_class"])
            chunks = r["input_payload"]["rag_output"]["chunks"]  # type: ignore[index]
            for ch in chunks:
                pairs.add((cls_name, str(ch["doc_id"])))
        return pairs

    tr_pairs = _class_doc_pairs(splits["train"])
    va_pairs = _class_doc_pairs(splits["val"])
    te_pairs = _class_doc_pairs(splits["test"])
    assert tr_pairs & te_pairs == set()
    assert tr_pairs & va_pairs == set()
    assert va_pairs & te_pairs == set()

    all_prompts = [
        r["messages"][1]["content"]
        for s in ("train", "val", "test")
        for r in splits[s]
    ]
    assert len(all_prompts) == len(set(all_prompts)), "Duplicate user prompts detected across splits!"


def test_upload_llm_dataset_dry_run_offline(
    generated_dataset_bundle: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_dir = generated_dataset_bundle["ds_dir"]
    assert isinstance(ds_dir, Path)

    monkeypatch.delenv("HF_TOKEN", raising=False)
    upload_main(["--data-dir", str(ds_dir), "--repo-id", "inspectra/inspectra-llm-reports-v1", "--dry-run"])

    readme_card = ds_dir / "README.md"
    assert readme_card.exists()
    content = readme_card.read_text(encoding="utf-8")
    assert "inspectra/inspectra-llm-reports-v1" in content
    assert "train.jsonl" in content
    assert "Zero Unsourced Claims" in content
