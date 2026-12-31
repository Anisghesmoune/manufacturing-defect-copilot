"""Tests unitaires — Module 3 (RAG) Partie 1 : Base SOP PCB & Chunking par étape."""

from pathlib import Path

from modules.rag.src.chunker import (
    build_enriched_chunk_text,
    load_all_sop_chunks,
    parse_frontmatter,
    save_chunks_jsonl,
    split_markdown_by_steps,
)


def test_parse_frontmatter_extracts_metadata_and_body() -> None:
    raw = """---
doc_id: SOP-TEST-01
source_title: Test SOP
subsystem: cnc_drilling
defect_tags: missing_hole, via
---

## Étape 1.1 — Contrôle
Vérifier le foret.
"""
    meta, body = parse_frontmatter(raw)
    assert meta["doc_id"] == "SOP-TEST-01"
    assert meta["subsystem"] == "cnc_drilling"
    assert body.startswith("## Étape 1.1")


def test_split_markdown_by_steps_extracts_each_section_cleanly() -> None:
    body = """Texte d'intro ignoré avant le premier titre.

## Étape 1.1 — Arrêt sécurité
Déclencher l'arrêt immédiat.
Isoler le lot suspect.

## Étape 1.2 — Section vide sans contenu

## Étape 1.3 — Reprise
Valider sur carte témoin.
"""
    steps = split_markdown_by_steps(body)
    assert len(steps) == 2
    assert steps[0][0] == "Étape 1.1 — Arrêt sécurité"
    assert "Déclencher l'arrêt immédiat." in steps[0][1]
    assert "Isoler le lot suspect." in steps[0][1]
    assert steps[1] == ("Étape 1.3 — Reprise", "Valider sur carte témoin.")


def test_build_enriched_chunk_text_includes_metadata_and_content() -> None:
    enriched = build_enriched_chunk_text(
        doc_id="SOP-PCB-001",
        source_title="SOP Perçage CNC",
        step_ref="SOP-PCB-001 · Étape 1.2",
        subsystem="cnc_drilling",
        defect_tags=["missing_hole", "via"],
        content="  Remplacer le foret cassé.  ",
    )
    lines = enriched.splitlines()
    assert len(lines) == 2
    assert lines[0] == "[SOP-PCB-001 | SOP Perçage CNC | SOP-PCB-001 · Étape 1.2 | subsystem: cnc_drilling | tags: missing_hole, via]"
    assert lines[1] == "Remplacer le foret cassé."


def test_load_all_sop_chunks_on_real_pcb_knowledge_base(tmp_path: Path) -> None:
    chunks = load_all_sop_chunks("data/knowledge_base/sops")
    # 8 fichiers SOP contenant 23 étapes structurées au total
    assert len(chunks) == 23
    doc_ids = {c.doc_id for c in chunks}
    assert "SOP-PCB-001" in doc_ids
    assert "SAFE-PCB-001" in doc_ids
    assert all(c.step_ref.startswith(c.doc_id) for c in chunks)
    assert all(len(c.content) >= 50 for c in chunks)

    out = save_chunks_jsonl(chunks, tmp_path / "chunks.jsonl")
    assert out.exists()
    assert len(out.read_text(encoding="utf-8").splitlines()) == 23

