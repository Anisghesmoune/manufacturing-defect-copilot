"""Tests unitaires — Module 2 (NLP) Partie 1 : Nettoyage, RegEx et Stop Words."""

import pytest

from modules.nlp.src.preprocess import (
    NEGATION_WORDS,
    STOP_WORDS_FR_EN,
    clean_ticket,
    tokenize_for_baseline,
)


def test_clean_ticket_expands_abbreviations_with_word_boundaries() -> None:
    raw = "URGENT!! CC détecté sur CNC-03 : accès bloqué, succès partiel, pb temp."
    cleaned = clean_ticket(raw)

    # Minuscules + abréviations étendues proprement
    assert "court-circuit" in cleaned
    assert "probleme" in cleaned
    assert "temperature" in cleaned
    # Les frontières de mots \b doivent empêcher de casser "accès" ou "succès" !
    assert "accès" in cleaned
    assert "succès" in cleaned
    assert "acourt-circuit" not in cleaned
    assert "sucourt-circuit" not in cleaned
    # Le code machine avec tiret doit être préservé
    assert "cnc-03" in cleaned
    # Plus de ponctuation bruitée ni d'espaces multiples
    assert "!" not in cleaned
    assert ":" not in cleaned
    assert "  " not in cleaned


def test_clean_ticket_strips_punctuation_and_extra_spaces() -> None:
    raw = "   Défaut (lot #42)   sur   gravure   L2...   "
    cleaned = clean_ticket(raw)
    assert cleaned == "défaut lot 42 sur gravure l2"


def test_clean_ticket_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        clean_ticket(12345)  # type: ignore[arg-type]


def test_tokenize_for_baseline_removes_stopwords_but_keeps_negations() -> None:
    raw_fr = "L'opérateur n'a pas vu de court-circuit sur la carte, sans erreur."
    tokens_fr = tokenize_for_baseline(raw_fr)

    # Stop words et lettres isolées ("l", "n", "a", "de", "sur", "la") retirés
    for sw in ("de", "sur", "la", "l", "n", "a"):
        assert sw not in tokens_fr
    # Mots métier et négations STRICTEMENT préservés
    assert "pas" in tokens_fr
    assert "sans" in tokens_fr
    assert "court-circuit" in tokens_fr
    assert "opérateur" in tokens_fr
    assert "erreur" in tokens_fr


def test_tokenize_for_baseline_bilingual_english_negation() -> None:
    raw_en = "The AOI did not detect any short on the reflow oven, no defect."
    tokens_en = tokenize_for_baseline(raw_en)

    assert "the" not in tokens_en
    assert "on" not in tokens_en
    assert "not" in tokens_en
    assert "no" in tokens_en
    assert "aoi" in tokens_en
    assert "short" in tokens_en
    assert "reflow" in tokens_en


def test_negation_words_never_in_stopwords() -> None:
    assert NEGATION_WORDS.isdisjoint(STOP_WORDS_FR_EN)

