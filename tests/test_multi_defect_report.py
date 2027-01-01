"""Carte avec plusieurs types de défauts : une partie de rapport par type, et le ticket comparé à tous."""

import pytest

from core.pipeline import MISMATCH, ManufacturingCopilotPipeline
from core.schemas import DEFECT_SEVERITY, PCB_DEFECT_LABELS_FR, DefectRegion, NLPOutput, PCBDefectClass, VisionOutput, severity_rank
from modules.llm.generator import LLMUnavailable, QuotedReportGenerator
from modules.llm.prompts import extract_inline_citations
from modules.rag.demo_retriever import DemoSOPRetriever

PASSAGES = "data/sop/sop_passages_v2.json"


def board(*zones: tuple[str, float]) -> VisionOutput:
    regions = [
        DefectRegion(
            box=(0, 0, 10, 10), defect_class=c, defect_label_fr=PCB_DEFECT_LABELS_FR[PCBDefectClass(c)],
            confidence=p, needs_human_review=p < 0.92 or c == "normal_ok",
        )
        for c, p in zones
    ]
    main = min(regions, key=lambda r: (severity_rank(r.defect_class), -r.confidence))
    return VisionOutput(
        image_id="carte.jpg", model_version="t", defect_class=main.defect_class, defect_label_fr=main.defect_label_fr,
        is_defective=main.defect_class != "normal_ok", confidence=main.confidence, review_threshold=0.92,
        needs_human_review=any(r.needs_human_review for r in regions), inference_time_ms=1, located_by="yolo",
        image_size=(100, 100), regions=regions,
    )


def pipeline(vision: VisionOutput, fault: str = "short_circuit", llm=None) -> ManufacturingCopilotPipeline:
    built = ManufacturingCopilotPipeline(rag=DemoSOPRetriever(PASSAGES), llm=llm or QuotedReportGenerator("fr"))
    built.vision.predict = lambda path: vision
    built.nlp.predict = lambda text: NLPOutput(
        raw_text=text, urgency="high", failure_mode=fault, subsystem="etching_line", confidence=0.9
    )
    return built


BOARD = board(("mouse_bite", 0.99), ("short", 0.95), ("spurious_copper", 0.6), ("mouse_bite", 0.97), ("normal_ok", 0.9))


def test_every_type_is_treated_from_the_most_to_the_least_serious() -> None:
    result = pipeline(BOARD).run("carte.jpg", "Pont entre deux pistes")
    report = result.report
    assert [(s.defect_class.value, s.severity, s.zones, s.needs_human_review) for s in report.sections] == [
        ("short", "fatal", [2], False), ("mouse_bite", "potential", [1, 4], False), ("spurious_copper", "potential", [3], True),
    ]
    # Chaque partie ne cite que la procédure cherchée pour son défaut.
    for section in report.sections:
        own = {c.doc_id for c in result.rag.chunks if c.for_defect == section.defect_class}
        cited = extract_inline_citations("\n".join([section.probable_root_cause, *section.corrective_actions]))
        assert cited and {c[1:].split(",")[0] for c in cited} == own
    # Les champs plats reprennent tout : historique, contrôles et anciennes lectures du rapport restent justes.
    assert all(any(a in flat for flat in report.corrective_actions) for s in report.sections for a in s.corrective_actions)
    assert "zone 3" in report.corrective_actions[0] and "zone 5" in report.corrective_actions[0]
    assert len(report.safety_measures) == len(set(report.safety_measures)) >= 1
    assert not any("Aucune consigne" in m for m in report.safety_measures)
    assert not any("non traitées" in n for n in result.notices)


def test_parts_are_delivered_one_by_one_before_the_whole_report() -> None:
    steps = list(pipeline(BOARD).run_steps("carte.jpg", "Pont entre deux pistes"))
    assert [s for s, _ in steps] == ["vision", "nlp", "rag", "section", "section", "section", "done"]
    assert [v for s, v in steps if s == "section"] == steps[-1][1].report.sections


@pytest.mark.parametrize("fault, disagrees", [
    ("copper_etching_defect", False), ("short_circuit", False), ("open_circuit", True), ("no_fault_routine", True),
])
def test_ticket_is_compared_with_every_defect(fault, disagrees) -> None:
    assert (MISMATCH in pipeline(BOARD, fault).run("carte.jpg", "t").review_reasons) == disagrees


def test_ticket_that_matches_a_less_serious_defect_is_not_a_disagreement() -> None:
    both = board(("short", 0.99), ("open_circuit", 0.99))
    assert MISMATCH not in pipeline(both, "open_circuit").run("carte.jpg", "t").review_reasons


def test_one_type_keeps_the_simple_report() -> None:
    result = pipeline(board(("short", 0.99), ("short", 0.98))).run("carte.jpg", "t")
    assert result.report.sections == [] and all(c.for_defect is None for c in result.rag.chunks)


def test_report_is_not_called_written_by_the_model_if_one_part_is_copied() -> None:
    class Flaky(QuotedReportGenerator):
        calls = 0

        def generate_with_trace(self, vision, nlp, rag):
            self.calls += 1
            if self.calls == 2:
                raise LLMUnavailable("coupé")
            result = super().generate_with_trace(vision, nlp, rag)
            result.source = "llm"
            return result

    result = pipeline(BOARD, llm=Flaky("fr")).run("carte.jpg", "t")
    assert result.report_source == "quotes" and len(result.report.sections) == 3
    assert sum("indisponible" in n for n in result.notices) == 1


def test_severity_covers_every_defect_and_short_comes_first() -> None:
    assert set(DEFECT_SEVERITY) == set(PCBDefectClass) - {PCBDefectClass.NORMAL_OK}
    assert min(DEFECT_SEVERITY, key=severity_rank) == PCBDefectClass.SHORT


def test_the_surface_checks_of_the_procedures_agree() -> None:
    """Un rapport qui cite plusieurs procédures ne doit pas donner deux durées pour le même essai."""
    import json
    import re
    from pathlib import Path

    passages = json.loads(Path("data/sop/sop_passages_v2.json").read_text(encoding="utf-8"))
    values = {m for p in passages for m in re.findall(r"water break test of ([\d to]+ s)\b", p["content"])}
    assert values == {"30 s"}
