"""Démo en anglais : aucun texte français ne doit arriver à l'écran, et le français reste la langue par défaut."""

import re

import pytest

import core.pipeline as pipeline_module
from core.config import load_config
from core.pipeline import ENGLISH, ManufacturingCopilotPipeline
from modules.llm.generator import TEXTS, QuotedReportGenerator, ReportDraft, assemble_report, build_draft_request
from modules.rag.demo_retriever import _ASSEMBLY_WORDS, DemoSOPRetriever
from tests.test_multi_defect_report import BOARD, PASSAGES, board, pipeline

FRENCH = re.compile(r"[éèêàùçœ]|\b(?:le|la|les|une|des|est|sont|avec|pour|dans|zone principale|carte)\b", re.IGNORECASE)


def english(vision, fault="short_circuit"):
    built = pipeline(vision, fault, QuotedReportGenerator("en"))
    built.language = "en"
    built.rag = DemoSOPRetriever(PASSAGES, language="en")
    return built.run("board.jpg", "Copper burr after etching, please check")


@pytest.mark.parametrize("vision, fault", [
    (BOARD, "short_circuit"), (BOARD, "open_circuit"), (board(("short", 0.99)), "no_fault_routine"),
    (board(("spur", 0.5)), "copper_etching_defect"), (board(("normal_ok", 0.99)), "no_fault_routine"),
])
def test_nothing_french_reaches_the_english_screen(vision, fault) -> None:
    result = english(vision, fault)
    report = result.report
    shown = [
        report.event_summary, report.detected_defect, report.probable_root_cause, *report.corrective_actions,
        *report.safety_measures, *result.notices, *result.review_reasons, *[b.detail for b in result.bricks],
        *[c.content + c.source_title for c in result.rag.chunks],
    ]
    assert [t for t in shown if FRENCH.search(t)] == []


def test_every_fixed_message_has_an_english_version() -> None:
    fixed = ("LOW_CONFIDENCE", "DOUBTFUL_ZONES", "NOTHING_FOUND", "MISMATCH", "MISMATCH_ACTION", "UNSURE_FAULT",
             "UNSURE_URGENCY", "TICKET_ONLY", "NOT_CONFIRMED", "NO_WRITER")
    assert all(getattr(pipeline_module, name) in ENGLISH for name in fixed)
    assert TEXTS["fr"].keys() == TEXTS["en"].keys()
    assert ManufacturingCopilotPipeline()._say(pipeline_module.MISMATCH) == pipeline_module.MISMATCH


def test_language_is_french_unless_asked(monkeypatch) -> None:
    monkeypatch.delenv("INSPECTRA_LANG", raising=False)
    assert load_config()["llm"]["report_language"] == "fr"
    monkeypatch.setenv("INSPECTRA_LANG", "en")
    assert load_config()["llm"]["report_language"] == "en"
    monkeypatch.setenv("INSPECTRA_LANG", "de")
    with pytest.raises(ValueError):
        load_config()


def test_solder_mask_is_not_an_assembled_board() -> None:
    assert not _ASSEMBLY_WORDS.search("scratch in the solder mask")
    assert _ASSEMBLY_WORDS.search("solder bridge between two pins")


def test_a_sentence_cut_by_the_length_limit_is_replaced_by_the_exact_text() -> None:
    rag = DemoSOPRetriever(PASSAGES, language="en").retrieve("PCB defect: short | ticket: t")
    messages, schema = build_draft_request(None, None, rag, "en")
    actions = schema["properties"]["corrective_actions"]["properties"]
    limit = actions["P2"]["maxLength"]
    assert len(rag.chunks[1].content) < limit < 2 * len(rag.chunks[1].content)
    looping = (rag.chunks[1].content + " ") * 3
    draft = ReportDraft(probable_root_cause={"source": "P1", "text": "x"}, corrective_actions={"P2": looping[:limit]})
    report, replaced = assemble_report(draft, None, None, rag, "en")
    assert report.corrective_actions[1].startswith(rag.chunks[1].content + " [")
    assert "[SOP-PCB-101, Step 3.1]" in replaced


def test_a_forgotten_limit_value_brings_back_the_exact_text() -> None:
    rag = DemoSOPRetriever(PASSAGES, language="en").retrieve("PCB defect: short | ticket: t")
    exact = rag.chunks[1].content
    forgotten = exact.split(" Do not exceed 600 mV")[0]
    assert forgotten != exact
    draft = ReportDraft(probable_root_cause={"source": "P1", "text": "x"}, corrective_actions={"P2": forgotten})
    report, _ = assemble_report(draft, None, None, rag, "en")
    assert report.corrective_actions[1].startswith(exact)
