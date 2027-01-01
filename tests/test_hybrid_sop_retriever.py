"""RAG hybride sur les SOP réelles. Ignoré si l'index n'a pas été construit ou copié."""
import pytest

from core.config import PROJECT_ROOT

INDEX = PROJECT_ROOT / "models_artifacts/rag/pcb_sop_v2_e5_small"
pytestmark = pytest.mark.skipif(not (INDEX / "index_meta.json").exists(), reason="index RAG absent")


@pytest.fixture(scope="module")
def rag():
    from modules.rag.hybrid_sop_retriever import HybridSOPRetriever

    return HybridSOPRetriever(INDEX, PROJECT_ROOT / "data/sop/sop_passages_v2.json", language="en")


def test_known_defect_gives_one_full_procedure_and_safety(rag) -> None:
    out = rag.retrieve("PCB defect: missing_pad (x) | subsystem: etching_line, failure_mode: y | ticket: Pad missing after etching.")
    assert [c.step_ref for c in out.chunks[:3]] == ["Step 2.1", "Step 3.1", "Step 3.2"]
    assert {c.doc_id for c in out.chunks[:3]} == {"SOP-PCB-121"}
    assert out.chunks[3].doc_id.startswith("SOP-EHS")
    assert out.chunks[0].content.startswith("Probable cause: ") and out.chunks[0].sources


@pytest.mark.parametrize("ticket", ["La machine à café du couloir fuit", "The office printer is out of toner"])
def test_off_topic_ticket_is_refused(rag, ticket) -> None:
    out = rag.retrieve(f"ticket: {ticket}")
    assert not out.chunks and not out.has_sufficient_context


@pytest.mark.parametrize(
    ("defect", "ticket", "expected"),
    [
        ("short", "Pont de brasure entre deux broches à pas fin après refusion", "SOP-PCB-102"),
        ("short", "Solder web between pins after wave soldering", "SOP-PCB-106"),
        ("open_circuit", "Piste amincie puis coupée, panneau resté trop longtemps dans la graveuse", "SOP-PCB-112"),
    ],
)
def test_ticket_decides_between_procedures_of_one_defect(rag, defect, ticket, expected) -> None:
    assert rag.retrieve(f"PCB defect: {defect} (x) | ticket: {ticket}").chunks[0].doc_id == expected
