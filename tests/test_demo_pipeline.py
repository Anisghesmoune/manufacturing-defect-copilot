"""Règles de sécurité du pipeline, contrôle des phrases du LLM, RAG provisoire, API et journal."""

from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from core.config import load_config
from core.factory import MissingModelError, build_pipeline
from core.pipeline import MISMATCH, MISMATCH_ACTION, TICKET_ONLY, UNSURE_FAULT, UNSURE_URGENCY, ManufacturingCopilotPipeline
from core.review_store import AlreadyDecided, ReviewStore
from core.schemas import NLPOutput, RAGOutput
from modules.llm.generator import (
    LLMUnavailable,
    OllamaReportGenerator,
    QuotedReportGenerator,
    ReportDraft,
    _percent,
    assemble_report,
    build_draft_request,
)
from modules.llm.grounding import is_supported
from modules.llm.prompts import validate_report_grounding
from modules.rag.demo_retriever import DemoSOPRetriever

ROOT = Path(__file__).resolve().parent.parent
PASSAGES = ROOT / "data" / "sop" / "sop_passages_v2.json"
OLD_PASSAGES = ROOT / "data" / "sop" / "sop_passages.json"
BITE_TICKET = "Défaut bord de piste (mouse bite) relevé en sortie gravure ETCH-L2. Lot à isoler."


class FakeOllama(OllamaReportGenerator):
    """Remplace le réseau : répond avec un brouillon fixé, ou échoue."""

    def __init__(self, draft: dict | None = None, language: str = "fr", raw: str | None = None) -> None:
        super().__init__("http://127.0.0.1:1", ["m"], language=language)
        self.raw = raw if raw is not None else (json.dumps(draft) if draft else None)
        self.chats = 0

    def _call(self, path, body=None, timeout=None):
        if path == "/api/tags" and self.raw is not None:
            return {"models": [{"name": "m"}]}
        if path == "/api/chat" and self.raw is not None:
            self.chats += 1
            return {"message": {"content": self.raw}}
        raise LLMUnavailable("absent")


class SpyRAG(DemoSOPRetriever):
    calls = 0

    def retrieve(self, query, top_k=5):
        self.calls += 1
        return super().retrieve(query, top_k)


def make_pipeline(llm=None, language: str = "fr") -> ManufacturingCopilotPipeline:
    return ManufacturingCopilotPipeline(
        rag=SpyRAG(PASSAGES, language=language), llm=llm or FakeOllama(language=language),
        language=language, nlp_min_confidence=0.5,
    )


def test_conform_board_calls_neither_rag_nor_llm() -> None:
    llm = FakeOllama({"probable_root_cause": {"source": "P1", "text": "x"}, "corrective_actions": {}})
    pipeline = make_pipeline(llm)
    result = pipeline.run("carte_normal_ok.jpg", "Contrôle périodique du lot, rien à signaler.")
    assert result.route == "conform"
    assert pipeline.rag.calls == 0 and llm.chats == 0
    assert result.report.requires_human_validation is False


def test_conform_image_with_faulty_ticket_is_not_released() -> None:
    result = make_pipeline().run("carte_normal_ok.jpg", "Court-circuit constaté en sortie gravure")
    assert result.route != "conform"
    assert result.report.requires_human_validation is True
    assert any("paraît conforme" in n for n in result.notices)


def test_no_sop_refuses_without_calling_the_llm() -> None:
    llm = FakeOllama({"probable_root_cause": {"source": "P1", "text": "x"}, "corrective_actions": {}})
    result = make_pipeline(llm).run(ticket_text="La machine à café du couloir fuit")
    assert result.route == "no_sop"
    assert llm.chats == 0
    assert result.report.citations == []
    assert result.report.requires_human_validation is True


@pytest.mark.parametrize(
    ("image", "ticket", "expected"),
    [
        ("carte_mouse_bite.jpg", BITE_TICKET, {"SOP-PCB-141"}),
        ("carte_short.jpg", "Court-circuit, cuivrage trop épais et résine piégée entre les pistes", {"SOP-PCB-103"}),
        ("carte_short.jpg", "Court-circuit après la soudure à la vague, toile de brasure", {"SOP-PCB-106"}),
        ("carte_mouse_bite.jpg", "Bord de carte entaillé au détourage, morsure en bordure", {"SOP-PCB-144"}),
        ("carte_short.jpg", "Bavure gravure ETCH-L2 provoquant un court-circuit entre rail 5V et masse.", {"SOP-PCB-101"}),
    ],
)
def test_retriever_picks_a_procedure_for_the_defect_and_the_line(image, ticket, expected) -> None:
    chunks = make_pipeline().run(image, ticket).rag.chunks
    assert chunks[0].doc_id in expected
    assert chunks[0].content.startswith("Cause probable :")
    assert any(c.doc_id.startswith("SOP-EHS") for c in chunks)


@pytest.mark.parametrize(
    ("ticket", "expected"),
    [
        ("Composant dressé sur R12 après refusion", "SOP-PCB-213"),
        ("Board is warped after the reflow oven", "SOP-PCB-211"),
        ("Le condensateur est dressé sur une extrémité depuis la refusion", "SOP-PCB-213"),
    ],
)
def test_ticket_reaches_defects_the_cnn_does_not_know(ticket, expected) -> None:
    result = make_pipeline().run(ticket_text=ticket)
    assert result.rag.chunks[0].doc_id == expected
    assert TICKET_ONLY in result.review_reasons


def test_image_defect_wins_over_the_ticket_words() -> None:
    result = make_pipeline().run("carte_mouse_bite.jpg", "Composant dressé sur R12 après refusion")
    assert result.rag.chunks[0].doc_id.startswith("SOP-PCB-14")
    assert TICKET_ONLY not in result.review_reasons


@pytest.mark.parametrize("ticket", ["Problème sur la carte, à voir", "Fuite d'eau au plafond des toilettes", "Défaut constaté, lot à isoler"])
def test_vague_or_unrelated_ticket_is_refused(ticket) -> None:
    assert make_pipeline().run(ticket_text=ticket).route == "no_sop"


def test_cutting_a_bridge_brings_the_blade_safety_step() -> None:
    chunks = make_pipeline().run("carte_short.jpg", "Court-circuit en sortie gravure ETCH-L2").rag.chunks
    assert "lame" in chunks[2].content
    assert [(c.doc_id, c.step_ref) for c in chunks[3:]] == [("SOP-EHS-102", "Step 1.1"), ("SOP-EHS-108", "Step 1.1")]


def test_badly_etched_pad_gets_the_etching_procedure() -> None:
    rag = make_pipeline().rag
    ticket = "Pastille absente relevée en sortie gravure ETCH-L2, cuivre mal gravé. Lot à isoler."
    query = "PCB defect: missing_pad (Pastille absente) | subsystem: etching_line, failure_mode: copper_etching_defect | ticket: "
    assert rag.retrieve(query + ticket).chunks[0].doc_id == "SOP-PCB-121"
    assert rag.retrieve(query.replace("etching_line", "reflow_oven") + ticket).chunks[0].doc_id == "SOP-PCB-121"
    assert rag.retrieve(query + "Pastille arrachée au dessoudage du composant").chunks[0].doc_id == "SOP-PCB-123"


def test_each_step_says_where_it_comes_from() -> None:
    chunks = make_pipeline().run("carte_mouse_bite.jpg", BITE_TICKET).rag.chunks
    assert all(c.support in {"source", "inferred", "team_rule"} for c in chunks)
    assert all(bool(c.sources) == (c.support != "team_rule") for c in chunks)
    assert all(s.url.startswith("https://") for c in chunks for s in c.sources)


def test_misattributed_and_invented_sentences_are_replaced_by_the_sop() -> None:
    pipeline = make_pipeline()
    base = pipeline.run("carte_mouse_bite.jpg", BITE_TICKET)
    chunks = base.rag.chunks
    draft = ReportDraft(
        probable_root_cause={"source": "P1", "text": "Un café renversé sur le clavier de l'opérateur."},
        corrective_actions={"P1": "Repeindre la porte de l'atelier en bleu.", "P2": chunks[2].content, "P3": chunks[2].content},
        safety_measures={"P4": chunks[3].content.replace("gants", "gants 42"), "P5": chunks[4].content},
    )
    report, replaced = assemble_report(draft, base.vision, base.nlp, base.rag, "fr")
    text = report.model_dump_json()
    assert "café" not in text and "porte de l'atelier" not in text and "gants 42" not in text
    assert len(replaced) == 3  # P1 (cause et action), P2 et P4 ; P3 et P5 sont fidèles
    assert report.corrective_actions[1].startswith(chunks[1].content[:40])


def test_faithful_sentences_from_the_llm_are_kept() -> None:
    base = make_pipeline().run("carte_mouse_bite.jpg", BITE_TICKET)
    kept = base.rag.chunks[2].content.rstrip(".") + " sans attendre."
    draft = ReportDraft(probable_root_cause={"source": "P1", "text": "x"}, corrective_actions={"P3": kept})
    report, _ = assemble_report(draft, base.vision, base.nlp, base.rag, "fr")
    assert any(a.startswith(kept) for a in report.corrective_actions)


def test_number_change_is_never_supported() -> None:
    assert is_supported("Contrôler la pression (cible 1,6 bar)", "Contrôler la pression du bain (cible 1,6 bar)")
    assert not is_supported("Contrôler la pression (cible 2,6 bar)", "Contrôler la pression du bain (cible 1,6 bar)")


def test_schema_only_offers_retrieved_passages() -> None:
    base = make_pipeline().run("carte_mouse_bite.jpg", BITE_TICKET)
    _, schema = build_draft_request(base.vision, base.nlp, base.rag, "fr")
    assert schema["properties"]["probable_root_cause"]["properties"]["source"]["enum"] == ["P1", "P2", "P3"]
    assert schema["properties"]["safety_measures"]["required"] == ["P4", "P5"]


@pytest.mark.parametrize("llm", [FakeOllama(), FakeOllama(raw="pas du JSON")])
def test_llm_failure_falls_back_to_quotes_and_says_so(llm) -> None:
    result = make_pipeline(llm).run("carte_mouse_bite.jpg", BITE_TICKET)
    assert result.report_source == "quotes"
    assert result.notices
    assert result.report.citations


@pytest.mark.parametrize("image", ["carte_short.jpg", "carte_ambiguous.jpg", "carte_open.jpg"])
def test_english_report_passes_the_team_validator(image) -> None:
    result = make_pipeline(QuotedReportGenerator("en"), "en").run(image, "Etching line ETCH-L2, defect on copper trace")
    check = validate_report_grounding(result.report, result.vision, result.nlp, result.rag)
    errors = [e for e in check.errors if "corrective_actions[0]" not in e or image != "carte_ambiguous.jpg"]
    assert errors == []


def test_low_confidence_puts_microscope_check_first() -> None:
    result = make_pipeline().run("carte_ambiguous.jpg", "Trace floue sur une piste en sortie gravure ETCH-L2")
    assert result.vision.needs_human_review
    assert "microscope" in result.report.corrective_actions[0]


def nlp_answer(fault: str, sure: float = 0.9, urgency_sure: float = 0.9) -> NLPOutput:
    return NLPOutput(
        raw_text="t", urgency="high", failure_mode=fault, subsystem="etching_line", confidence=min(sure, urgency_sure),
        confidences={"urgency": urgency_sure, "subsystem": 0.95, "failure_mode": sure},
    )


def run_with(image: str, nlp: NLPOutput):
    pipeline = make_pipeline()
    pipeline.nlp.predict = lambda text: nlp
    return pipeline.run(image, "t")


@pytest.mark.parametrize("image, nlp, reasons", [
    ("carte_mouse_bite.jpg", nlp_answer("copper_etching_defect"), []),
    ("carte_short.jpg", nlp_answer("short_circuit", urgency_sure=0.58), []),
    ("carte_short.jpg", nlp_answer("copper_etching_defect"), []),
    ("carte_mouse_bite.jpg", nlp_answer("open_circuit", 0.79), [MISMATCH]),
    ("carte_mouse_bite.jpg", nlp_answer("no_fault_routine"), [MISMATCH]),
    ("carte_mouse_bite.jpg", nlp_answer("open_circuit", 0.4), [UNSURE_FAULT]),
    ("carte_short.jpg", nlp_answer("short_circuit", urgency_sure=0.45), [UNSURE_URGENCY]),
])
def test_image_and_ticket_disagreement_is_flagged(image, nlp, reasons) -> None:
    result = run_with(image, nlp)
    assert result.review_reasons == reasons
    assert (result.report.corrective_actions[0] == MISMATCH_ACTION) == (MISMATCH in reasons)


@pytest.mark.parametrize("nlp, reasons", [
    (nlp_answer("open_circuit", 0.65), [UNSURE_FAULT, MISMATCH]),
    (nlp_answer("copper_etching_defect", urgency_sure=0.65), [UNSURE_URGENCY]),
    (nlp_answer("copper_etching_defect", 0.75, 0.75), []),
    (nlp_answer("open_circuit", 0.4), [UNSURE_FAULT]),
])
def test_confirmation_limit_only_changes_what_is_flagged(nlp, reasons) -> None:
    config = load_config()["nlp"]
    assert (config["min_confidence"], config["confirm_below"]) == (0.5, 0.7)
    pipeline = make_pipeline()
    query = pipeline._build_query(None, nlp)
    pipeline.nlp_confirm_below = config["confirm_below"]
    pipeline.nlp.predict = lambda text: nlp
    result = pipeline.run("carte_mouse_bite.jpg", "t")
    assert result.review_reasons == reasons
    assert (result.report.corrective_actions[0] == MISMATCH_ACTION) == (MISMATCH in reasons)
    assert pipeline._build_query(None, nlp) == query
    assert (f"failure_mode: {nlp.failure_mode}" in query) == (nlp.confidence_of("failure_mode") >= 0.5)


def test_unsure_routine_ticket_does_not_release_the_board() -> None:
    assert run_with("carte_normal_ok.jpg", nlp_answer("no_fault_routine")).route == "conform"
    unsure = run_with("carte_normal_ok.jpg", nlp_answer("no_fault_routine", 0.4))
    assert unsure.route != "conform" and unsure.report.requires_human_validation


def test_confidence_never_rounds_up_to_certainty() -> None:
    assert [_percent(c, "fr") for c in (0.9987, 0.9999, 1.0, 0.71)] == ["99,9", "99,9", "100", "71"]


def test_uncertain_nlp_does_not_steer_the_search() -> None:
    nlp = NLPOutput(raw_text="t", urgency="low", failure_mode="short_circuit", subsystem="reflow_oven", confidence=0.2)
    assert "reflow_oven" not in make_pipeline()._build_query(None, nlp)


def test_exported_passages_match_the_corpus() -> None:
    from scripts.export_sop_corpus import build_passages

    assert json.loads(OLD_PASSAGES.read_text(encoding="utf-8")) == build_passages()


def test_missing_weights_block_startup_without_demo_mode(monkeypatch) -> None:
    config = load_config()
    config["vision"]["onnx_path"] = "absent.onnx"
    monkeypatch.delenv("INSPECTRA_DEMO", raising=False)
    with pytest.raises(MissingModelError):
        build_pipeline(config)
    monkeypatch.setenv("INSPECTRA_DEMO", "1")
    vision = build_pipeline(config).brick_status()[0]
    assert vision.simulated is True


def test_decision_is_recorded_once(tmp_path) -> None:
    store = ReviewStore(tmp_path / "r.sqlite3")
    result = make_pipeline().run("carte_mouse_bite.jpg", BITE_TICKET)
    analysis_id = store.add(result, "carte.jpg", "abc", BITE_TICKET)
    corrected = result.report.model_copy(update={"event_summary": "Corrigé"})
    saved = store.decide(analysis_id, "corrected", "Reda", corrected_report=corrected)
    assert saved["final_report"]["event_summary"] == "Corrigé"
    assert saved["response"]["report"]["event_summary"] != "Corrigé"
    with pytest.raises(AlreadyDecided):
        store.decide(analysis_id, "validated", "Reda")


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("INSPECTRA_DEMO", "1")
    import api.main as main

    monkeypatch.setitem(main.config["runtime"], "reviews_db", str(tmp_path / "r.sqlite3"))
    monkeypatch.setitem(main.config["llm"], "ollama_url", "http://127.0.0.1:1")
    with TestClient(main.app) as test_client:
        yield test_client


def png(color=(20, 90, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, "PNG")
    return buffer.getvalue()


def test_api_keeps_image_name_and_streams_each_brick(client) -> None:
    files = {"image": ("carte_mouse_bite_42.png", png(), "image/png")}
    response = client.post("/analyze/stream", files=files, data={"ticket_text": BITE_TICKET})
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [e["step"] for e in events] == ["vision", "nlp", "rag", "done"]
    done = events[-1]["data"]
    assert done["vision"]["image_id"] == "carte_mouse_bite_42.png"
    review = client.post(f"/analyses/{done['analysis_id']}/review", json={"decision": "validated", "reviewer": "Reda"})
    assert review.json()["decision"] == "validated"
    again = client.post(f"/analyses/{done['analysis_id']}/review", json={"decision": "rejected", "reviewer": "Reda"})
    assert again.status_code == 409


def test_api_rejects_bad_inputs(client) -> None:
    assert client.post("/analyze", files={"image": ("a.jpg", b"du texte", "image/jpeg")}).status_code == 415
    assert client.post("/analyze", data={"ticket_text": "   "}).status_code == 400
    assert client.post("/analyze", data={"ticket_text": "x" * 3000}).status_code == 413


def test_pages_and_health(client) -> None:
    assert "Inspectra" in client.get("/").text
    bricks = {b["name"]: b for b in client.get("/health").json()["bricks"]}
    # Sans index, INSPECTRA_DEMO=1 passe à la recherche par mots, et la page doit le dire.
    from core.config import PROJECT_ROOT, load_config

    has_index = (PROJECT_ROOT / load_config()["rag"]["index_path"] / "index_meta.json").exists()
    assert bricks["rag"]["simulated"] is not has_index
    assert client.get("/health").json()["llm_state"] in {"ready", "loading", "absent"}
    samples = client.get("/samples").json()
    assert "mouse_bite" in samples[0]["image"]
    assert client.get(f"/samples/files/{samples[0]['image']}").status_code == 200
