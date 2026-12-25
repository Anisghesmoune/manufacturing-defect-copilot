"""Tests unitaires — Module 2 (NLP) Partie 2 : Déduplication, split groupé & anti-fuite."""

from pathlib import Path

import pandas as pd
import pytest

from modules.nlp.src.prepare_data import (
    FAILURE_MODE_LABELS,
    SUBSYSTEM_LABELS,
    URGENCY_LABELS,
    build_nlp_dataset,
    check_no_leakage,
    deduplicate_records,
)


def test_deduplicate_records_removes_normalized_duplicates_and_empty() -> None:
    records = [
        {"ticket_id": "1", "text": "URGENT!! CC sur CNC-03"},
        {"ticket_id": "2", "text": "urgent court-circuit sur cnc-03..."},  # même texte après clean_ticket !
        {"ticket_id": "3", "text": "   !!!   "},  # vide après nettoyage
        {"ticket_id": "4", "text": "Pas de court-circuit sur CNC-03"},
    ]
    unique = deduplicate_records(records)

    assert len(unique) == 2
    assert [r["ticket_id"] for r in unique] == ["1", "4"]
    assert unique[0]["clean_text"] == "urgent court-circuit sur cnc-03"
    assert unique[1]["clean_text"] == "pas de court-circuit sur cnc-03"


def test_check_no_leakage_passes_on_clean_splits() -> None:
    df = pd.DataFrame(
        [
            {"split": "train", "clean_text": "t1", "group_id": "g1"},
            {"split": "val", "clean_text": "t2", "group_id": "g2"},
            {"split": "test", "clean_text": "t3", "group_id": "g3"},
        ]
    )
    check_no_leakage(df)


def test_check_no_leakage_detects_text_overlap() -> None:
    df = pd.DataFrame(
        [
            {"split": "train", "clean_text": "meme ticket", "group_id": "g1"},
            {"split": "test", "clean_text": "meme ticket", "group_id": "g2"},
        ]
    )
    with pytest.raises(ValueError, match="clean_text"):
        check_no_leakage(df)


def test_check_no_leakage_detects_group_overlap() -> None:
    df = pd.DataFrame(
        [
            {"split": "train", "clean_text": "ticket a", "group_id": "same_group"},
            {"split": "val", "clean_text": "ticket b", "group_id": "same_group"},
        ]
    )
    with pytest.raises(ValueError, match="group_id"):
        check_no_leakage(df)


def test_build_nlp_dataset_end_to_end_covers_all_labels_without_leakage(tmp_path: Path) -> None:
    df, summary = build_nlp_dataset(out_dir=tmp_path, samples_per_group=10, seed=42)

    assert summary["leakage_check"] == "PASSED"
    assert (tmp_path / "tickets_manifest.csv").exists()
    assert (tmp_path / "summary.json").exists()
    assert len(df) >= 350

    # Chaque split doit contenir les 7 modes de défaillance et les 4 niveaux d'urgence
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        assert set(sub["failure_mode"].unique()) == set(FAILURE_MODE_LABELS)
        assert set(sub["urgency"].unique()) == set(URGENCY_LABELS)
        assert set(sub["subsystem"].unique()).issubset(set(SUBSYSTEM_LABELS))

