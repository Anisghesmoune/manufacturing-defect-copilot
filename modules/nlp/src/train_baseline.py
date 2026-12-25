"""Module 2 (NLP) — Partie 3 : Baseline V0 (TF-IDF + Naive Bayes vs Logistic Regression).

Applique directement les Units 3.2 & 3.3 du Chapitre 7 :
- Vectorisation **TF-IDF** avec unigrammes + bigrammes `(1, 2)` pour capturer
  les négations (`"pas court-circuit"`, `"no short"`).
- Comparaison de 2 classifieurs classiques sur chacune des 3 cibles de `NLPOutput`
  (`urgency`, `subsystem`, `failure_mode`) :
  1. **Multinomial Naive Bayes** (probabiliste, ultra-rapide, hyperparamètre `alpha`)
  2. **Logistic Regression** (linéaire discriminatif, `class_weight="balanced"`, hyperparamètre `C`)
- Règle scientifique stricte : sélection du meilleur modèle & hyperparamètre sur **`val`**,
  évaluation finale unique sur **`test`**.

Inclut aussi deux fonctions pédagogiques en pur NumPy (`compute_tfidf_matrix` et
`compute_macro_f1`) testables localement sans `scikit-learn`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.nlp.src.prepare_data import (
    FAILURE_MODE_LABELS,
    SUBSYSTEM_LABELS,
    URGENCY_LABELS,
)
from modules.nlp.src.preprocess import tokenize_for_baseline

TARGETS: dict[str, tuple[str, ...]] = {
    "urgency": URGENCY_LABELS,
    "subsystem": SUBSYSTEM_LABELS,
    "failure_mode": FAILURE_MODE_LABELS,
}


def compute_tfidf_matrix(tokenized_docs: list[list[str]]) -> tuple[dict[str, int], np.ndarray]:
    """Calcule la matrice TF-IDF (N_docs, V_vocab) en pur Python + NumPy.

    Formules classiques (lissées, identiques à la logique scikit-learn) :
        - Vocabulaire trié : `vocab = {word: idx for idx, word in enumerate(sorted(all_words))}`
        - TF(t, d)  = nombre d'occurrences du mot `t` dans le document `d` / `len(d)`
                      (si le document est vide, la ligne reste à 0.0)
        - DF(t)     = nombre de documents contenant au moins une fois le mot `t`
        - IDF(t)    = `math.log((N + 1) / (df[t] + 1)) + 1.0`   (où `N = len(tokenized_docs)`)
        - TF-IDF    = `TF(t, d) * IDF(t)`

    Indices :
        1. Construire le vocabulaire trié :
               all_words = sorted({tok for doc in tokenized_docs for tok in doc})
               vocab = {word: i for i, word in enumerate(all_words)}
        2. Initialiser `n_docs = len(tokenized_docs)`, `n_vocab = len(vocab)`,
           `matrix = np.zeros((n_docs, n_vocab), dtype=np.float64)`.
        3. Compter `df` pour chaque mot (en utilisant `set(doc)` pour ne compter
           qu'une fois par document !) :
               df_counts = np.zeros(n_vocab, dtype=np.float64)
               for doc in tokenized_docs:
                   for tok in set(doc):
                       df_counts[vocab[tok]] += 1.0
        4. Calculer le vecteur `idf = np.log((n_docs + 1.0) / (df_counts + 1.0)) + 1.0`.
        5. Remplir chaque ligne `i` de `matrix` :
               for i, doc in enumerate(tokenized_docs):
                   if not doc:
                       continue
                   for tok in doc:
                       matrix[i, vocab[tok]] += 1.0 / len(doc)
               matrix *= idf
        6. Retourner `vocab, matrix`.

    Args:
        tokenized_docs: Liste de documents déjà découpés en tokens (ex. via `tokenize_for_baseline`).

    Returns:
        (vocab, matrix) où `vocab` mappe chaque mot vers son indice de colonne et
        `matrix` a la forme `(len(tokenized_docs), len(vocab))`.
    """
    if not tokenized_docs:
        raise ValueError("La liste de documents ne peut pas être vide.")

    # 1. Construire le vocabulaire trié
    all_words = sorted({tok for doc in tokenized_docs for tok in doc})
    vocab = {word: i for i, word in enumerate(all_words)}

    n_docs = len(tokenized_docs)
    n_vocab = len(vocab)
    matrix = np.zeros((n_docs, n_vocab), dtype=np.float64)

    # 3. Compter DF (une seule fois par document)
    df_counts = np.zeros(n_vocab, dtype=np.float64)
    for doc in tokenized_docs:
        for tok in set(doc):
            if tok in vocab:
                df_counts[vocab[tok]] += 1.0

    # 4. Calculer IDF (avec lissage)
    idf = np.log((n_docs + 1.0) / (df_counts + 1.0)) + 1.0

    # 5. Calculer TF-IDF
    for i, doc in enumerate(tokenized_docs):
        if not doc:
            continue
        for tok in doc:
            if tok in vocab:
                matrix[i, vocab[tok]] += 1.0 / len(doc)

        matrix[i, :] *= idf

    return vocab, matrix


def compute_macro_f1(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...],
) -> float:
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true et y_pred doivent être non vides et de même longueur.")
    if not labels:
        raise ValueError("labels ne doit pas être vide.")

    f1_scores: list[float] = []

    for c in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        f1_scores.append(f1)

    return sum(f1_scores) / len(f1_scores)

    
def load_ticket_dataframe(
    manifest_path: str | None = None,
    hf_repo: str | None = None,
    hf_token: str | None = None,
) -> pd.DataFrame:
    """Charge les splits `train`, `val`, `test` depuis un CSV local ou Hugging Face Hub."""
    if manifest_path:
        df = pd.read_csv(manifest_path)
        required = {"text", "split", "urgency", "subsystem", "failure_mode"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes dans {manifest_path} : {missing}")
        return df

    if hf_repo:
        from datasets import load_dataset  # type: ignore[import-not-found]

        token = hf_token or os.getenv("HF_TOKEN")
        ds_dict = load_dataset(hf_repo, token=token)
        frames: list[pd.DataFrame] = []
        for hf_split, local_split in (("train", "train"), ("validation", "val"), ("test", "test")):
            part = ds_dict[hf_split].to_pandas()
            part["split"] = local_split
            frames.append(part)
        return pd.concat(frames, ignore_index=True)

    raise ValueError("Fournir soit `--manifest`, soit `--hf_repo`.")


def save_confusion_matrix_png(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...],
    title: str,
    out_path: Path,
) -> None:
    """Enregistre une matrice de confusion lisible au format PNG."""
    import matplotlib.pyplot as plt

    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        if yt in label_to_idx and yp in label_to_idx:
            cm[label_to_idx[yt], label_to_idx[yp]] += 1

    fig, ax = plt.subplots(figsize=(max(6.0, len(labels) * 1.05), max(5.0, len(labels) * 0.9)))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title, fontsize=11)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate_baseline(
    df: pd.DataFrame,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Entraîne TF-IDF + (Naive Bayes vs Logistic Regression) pour les 3 cibles."""
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-not-found]
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
    from sklearn.metrics import accuracy_score  # type: ignore[import-not-found]
    from sklearn.naive_bayes import MultinomialNB  # type: ignore[import-not-found]
    from sklearn.pipeline import Pipeline  # type: ignore[import-not-found]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    x_train = train_df["text"].astype(str).tolist()
    x_val = val_df["text"].astype(str).tolist()
    x_test = test_df["text"].astype(str).tolist()

    report: dict[str, Any] = {
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "targets": {},
    }

    for target_name, labels in TARGETS.items():
        y_train = train_df[target_name].astype(str).tolist()
        y_val = val_df[target_name].astype(str).tolist()
        y_test = test_df[target_name].astype(str).tolist()

        candidates: list[tuple[str, Any]] = [
            ("nb_alpha_0.1", MultinomialNB(alpha=0.1)),
            ("nb_alpha_0.5", MultinomialNB(alpha=0.5)),
            ("nb_alpha_1.0", MultinomialNB(alpha=1.0)),
            ("logreg_C_0.5", LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)),
            ("logreg_C_2.0", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)),
            ("logreg_C_5.0", LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ]

        best_name = ""
        best_val_f1 = -1.0
        best_pipe: Any = None
        val_leaderboard: dict[str, float] = {}

        for cand_name, clf in candidates:
            pipe = Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            tokenizer=tokenize_for_baseline,
                            token_pattern=None,
                            lowercase=False,
                            ngram_range=(1, 2),
                            sublinear_tf=True,
                        ),
                    ),
                    ("clf", clf),
                ]
            )
            pipe.fit(x_train, y_train)
            val_preds = pipe.predict(x_val).tolist()
            val_f1 = compute_macro_f1(y_val, val_preds, labels)
            val_leaderboard[cand_name] = round(val_f1, 4)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_name = cand_name
                best_pipe = pipe

        # Évaluation finale unique sur test avec le gagnant choisi sur val
        test_preds = best_pipe.predict(x_test).tolist()
        test_f1 = compute_macro_f1(y_test, test_preds, labels)
        test_acc = float(accuracy_score(y_test, test_preds))

        cm_path = out / f"baseline_cm_{target_name}.png"
        save_confusion_matrix_png(
            y_true=y_test,
            y_pred=test_preds,
            labels=labels,
            title=f"Baseline V0 ({best_name}) — {target_name} (Test F1={test_f1:.2%})",
            out_path=cm_path,
        )

        report["targets"][target_name] = {
            "best_model_on_val": best_name,
            "val_f1_macro": round(best_val_f1, 4),
            "test_f1_macro": round(test_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "val_leaderboard": val_leaderboard,
            "confusion_matrix_path": str(cm_path),
        }

    mean_val_f1 = float(np.mean([v["val_f1_macro"] for v in report["targets"].values()]))
    mean_test_f1 = float(np.mean([v["test_f1_macro"] for v in report["targets"].values()]))
    report["mean_val_f1_macro"] = round(mean_val_f1, 4)
    report["mean_test_f1_macro"] = round(mean_test_f1, 4)

    (out / "baseline_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Baseline V0 NLP : TF-IDF + Naive Bayes vs LogReg.")
    parser.add_argument("--manifest", type=str, default=None, help="Chemin local vers tickets_manifest.csv")
    parser.add_argument("--hf_repo", type=str, default=None, help="Ex: inspectra/inspectra-pcb-tickets-v1")
    parser.add_argument("--out_dir", type=str, default="reports/nlp_baseline_v0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_ticket_dataframe(manifest_path=args.manifest, hf_repo=args.hf_repo)
    report = train_and_evaluate_baseline(df=df, out_dir=args.out_dir)

    print("\n=== RÉSUMÉ BASELINE V0 NLP (TF-IDF + NB / LogReg) ===")
    for target, info in report["targets"].items():
        print(
            f"  - {target:13s} | Best(val)={info['best_model_on_val']:13s} | "
            f"Val F1={info['val_f1_macro']:.4f} | Test F1={info['test_f1_macro']:.4f} | "
            f"Test Acc={info['test_accuracy']:.4f}"
        )
    print(
        f"\n  Moyenne 3 cibles | Val F1={report['mean_val_f1_macro']:.4f} | "
        f"Test F1={report['mean_test_f1_macro']:.4f}"
    )
    print(f"  Rapport sauvegardé : {Path(args.out_dir) / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()

