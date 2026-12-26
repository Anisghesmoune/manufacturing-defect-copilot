"""Tests unitaires — Module 2 (NLP) Partie 2 : Déduplication, split groupé & anti-fuite."""

from pathlib import Path

import pandas as pd
import pytest

from modules.nlp.src.prepare_data import (
    FAILURE_MODE_LABELS,
    SUBSYSTEM_LABELS,
    URGENCY_LABELS,
    _URGENCY_TAILS_BY_SPLIT,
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

    # Chaque split doit contenir les 7 modes de défaillance, 6 sous-systèmes et 4 urgences
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        assert set(sub["failure_mode"].unique()) == set(FAILURE_MODE_LABELS)
        assert set(sub["urgency"].unique()) == set(URGENCY_LABELS)
        assert set(sub["subsystem"].unique()) == set(SUBSYSTEM_LABELS)

    # Train doit contenir FR et EN pour chacun des 7 modes de défaillance
    train_df = df[df["split"] == "train"]
    for fm in FAILURE_MODE_LABELS:
        assert set(train_df.loc[train_df["failure_mode"] == fm, "lang"].unique()) == {"fr", "en"}


from modules.nlp.src.preprocess import tokenize_for_baseline


def test_urgency_tails_are_strictly_disjoint_across_splits() -> None:
    def _collect(split_name: str) -> set[str]:
        out: set[str] = set()
        for lang_map in _URGENCY_TAILS_BY_SPLIT[split_name].values():
            for phrases in lang_map.values():
                out.update(phrases)
        return out

    s_train, s_val, s_test = _collect("train"), _collect("val"), _collect("test")
    assert s_train.isdisjoint(s_val)
    assert s_train.isdisjoint(s_test)
    assert s_val.isdisjoint(s_test)

    # Garde-fou anti-raccourci TF-IDF : AUCUN bigramme ne doit être partagé entre
    # les formulations d'urgence de train et celles de val ou test !
    def _bigrams(split_name: str) -> set[tuple[str, str]]:
        bgs: set[tuple[str, str]] = set()
        for lang_map in _URGENCY_TAILS_BY_SPLIT[split_name].values():
            for phrases in lang_map.values():
                for p in phrases:
                    toks = tokenize_for_baseline(p)
                    bgs.update(zip(toks, toks[1:]))
        return bgs

    bg_train, bg_val, bg_test = _bigrams("train"), _bigrams("val"), _bigrams("test")
    assert bg_train.isdisjoint(bg_val), f"Bigrammes partagés train/val : {bg_train & bg_val}"
    assert bg_train.isdisjoint(bg_test), f"Bigrammes partagés train/test : {bg_train & bg_test}"

