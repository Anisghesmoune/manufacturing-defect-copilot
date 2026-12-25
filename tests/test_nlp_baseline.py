"""Tests unitaires — Module 2 (NLP) Partie 3 : TF-IDF & F1 Macro (pur NumPy)."""

import math
from pathlib import Path

import numpy as np
import pytest

from modules.nlp.src.train_baseline import (
    compute_macro_f1,
    compute_tfidf_matrix,
    save_confusion_matrix_png,
)


def test_compute_tfidf_gives_higher_weight_to_rare_domain_terms() -> None:
    # "carte" apparaît dans les 3 tickets (peu discriminant)
    # "surchauffe" n'apparaît que dans le ticket 0 (très discriminant !)
    docs = [
        ["carte", "surchauffe"],
        ["carte", "foret"],
        ["carte", "gravure"],
    ]
    vocab, mat = compute_tfidf_matrix(docs)

    assert mat.shape == (3, 4)
    assert set(vocab.keys()) == {"carte", "foret", "gravure", "surchauffe"}

    # Dans le doc 0, TF("carte") == TF("surchauffe") == 0.5,
    # mais IDF("surchauffe") > IDF("carte") => poids TF-IDF plus grand !
    w_common = mat[0, vocab["carte"]]
    w_rare = mat[0, vocab["surchauffe"]]
    assert w_rare > w_common

    # Vérification numérique exacte :
    # IDF("carte") = log((3+1)/(3+1)) + 1 = 1.0 => TF-IDF = 0.5 * 1.0 = 0.5
    # IDF("surchauffe") = log((3+1)/(1+1)) + 1 = log(2) + 1
    assert math.isclose(w_common, 0.5, rel_tol=1e-5)
    assert math.isclose(w_rare, 0.5 * (math.log(2.0) + 1.0), rel_tol=1e-5)


def test_compute_tfidf_handles_empty_doc_and_rejects_empty_corpus() -> None:
    vocab, mat = compute_tfidf_matrix([["foret", "foret"], []])
    assert vocab == {"foret": 0}
    assert mat.shape == (2, 1)
    assert mat[0, 0] > 0.0
    assert mat[1, 0] == 0.0

    with pytest.raises(ValueError):
        compute_tfidf_matrix([])


def test_compute_macro_f1_perfect_and_partial() -> None:
    labels = ("low", "high", "critical")
    y_true = ["low", "high", "critical", "low"]
    assert math.isclose(compute_macro_f1(y_true, y_true, labels), 1.0, rel_tol=1e-6)

    # Cas partiel calculé à la main :
    # true = [low, high, critical, critical]
    # pred = [low, low,  critical, high]
    # low      : TP=1, FP=1, FN=0 -> P=1/2, R=1   -> F1 = 2/3
    # high     : TP=0, FP=1, FN=1 -> P=0,   R=0   -> F1 = 0
    # critical : TP=1, FP=0, FN=1 -> P=1,   R=1/2 -> F1 = 2/3
    # macro F1 = (2/3 + 0 + 2/3) / 3 = 4/9
    f1 = compute_macro_f1(
        ["low", "high", "critical", "critical"],
        ["low", "low", "critical", "high"],
        labels,
    )
    assert math.isclose(f1, 4.0 / 9.0, rel_tol=1e-6)


def test_save_confusion_matrix_png_creates_file(tmp_path: Path) -> None:
    out = tmp_path / "cm.png"
    save_confusion_matrix_png(
        y_true=["low", "high", "high"],
        y_pred=["low", "low", "high"],
        labels=("low", "high"),
        title="Test CM",
        out_path=out,
    )
    assert out.exists() and out.stat().st_size > 1000

