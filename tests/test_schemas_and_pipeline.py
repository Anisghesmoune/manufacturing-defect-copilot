"""Unit tests verifying shared Pydantic contracts, Vision review logic, and end-to-end pipeline."""

from pathlib import Path

from core.config import load_config
from core.pipeline import ManufacturingCopilotPipeline
from core.schemas import PCBDefectClass


def test_config_loads_seven_pcb_classes() -> None:
    cfg = load_config()
    classes = cfg["pcb_classes"]
    assert len(classes) == 7
    assert "normal_ok" in classes
    assert "mouse_bite" in classes


def test_vision_mock_triggers_human_review_below_threshold() -> None:
    pipeline = ManufacturingCopilotPipeline()
    out = pipeline.vision.predict(Path("pcb_ambiguous_001.jpg"))
    assert out.confidence < out.review_threshold
    assert out.needs_human_review is True
    assert out.is_defective is True


def test_vision_mock_handles_normal_ok_board() -> None:
    pipeline = ManufacturingCopilotPipeline()
    out = pipeline.vision.predict(Path("pcb_normal_ok_002.jpg"))
    assert out.defect_class == PCBDefectClass.NORMAL_OK
    assert out.is_defective is False
    assert out.needs_human_review is False


def test_end_to_end_pipeline_with_image_and_ticket() -> None:
    pipeline = ManufacturingCopilotPipeline()
    res = pipeline.run(
        image_path=Path("pcb_short_lineA.jpg"),
        ticket_text="Arrêt ligne gravure cuivre, court-circuit observé sur 3 cartes",
    )
    assert res.vision is not None
    assert res.vision.defect_class == PCBDefectClass.SHORT
    assert res.nlp is not None
    assert res.nlp.subsystem == "etching_line"
    assert res.rag.has_sufficient_context is True
    assert len(res.report.citations) > 0
    assert res.report.requires_human_validation is True

