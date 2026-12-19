"""Étape 4 — Baseline simple V0 : ResNet18 gelé (features ImageNet) + LogisticRegression.

Objectif : établir un point de référence honnête (Précision, Rappel, F1 par classe,
F1 macro, matrice de confusion, ECE) sur exactement les mêmes splits que le CNN fine-tuné
de l'Étape 5, afin de mesurer objectivement le gain du fine-tuning.

Exemple sur Kaggle (depuis Hugging Face Hub) :
    python3 modules/vision/src/train_baseline.py \
        --hf_repo inspectra/inspectra-pcb-patches-v1 \
        --out_dir reports/baseline_v0 \
        --save_aug_grid

Exemple avec un manifest.csv local :
    python3 modules/vision/src/train_baseline.py \
        --manifest /kaggle/working/pcb_patches/manifest.csv \
        --out_dir reports/baseline_v0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

# Assure les imports `modules.*` même quand le script est exécuté directement sans PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.vision.src.data.dataset import (  # noqa: E402
    CLASS_NAMES,
    build_dataloaders,
    build_datasets,
    save_augmentation_grid,
)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Calcule l'Expected Calibration Error (ECE) sur des probabilités multi-classes."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: tuple[str, ...],
    out_path: Path,
    title: str = "Baseline V0 (ResNet18 gelé + LogReg) — Matrice de confusion (Test)",
) -> Path:
    """Sauvegarde la matrice de confusion lisible au format PNG."""
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Vraie classe",
        xlabel="Classe prédite",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Calcule toutes les métriques exigées par le cadrage (Précision, Rappel, F1, ECE, CM)."""
    from sklearn.metrics import (  # type: ignore[import-not-found]
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    y_pred = probs.argmax(axis=1)
    labels = list(range(len(CLASS_NAMES)))

    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {
        cls_name: {
            "precision": round(float(prec_c[idx]), 4),
            "recall": round(float(rec_c[idx]), 4),
            "f1": round(float(f1_c[idx]), 4),
            "support": int(sup_c[idx]),
        }
        for idx, cls_name in enumerate(CLASS_NAMES)
    }

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(prec_m), 4),
        "recall_macro": round(float(rec_m), 4),
        "f1_macro": round(float(f1_m), 4),
        "ece": round(compute_ece(y_true, probs), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def extract_resnet18_features(dataloader: Any, device: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extrait des embeddings 512-D avec un ResNet18 pré-entraîné ImageNet totalement gelé."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    from torchvision.models import ResNet18_Weights, resnet18  # type: ignore[import-not-found]

    backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()  # Remplace la tête 1000-classes par la sortie 512-D brute
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval().to(device)

    feats_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            emb = backbone(images).cpu().numpy()
            feats_list.append(emb)
            labels_list.append(labels.numpy())

    return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)


def run_baseline(
    manifest_path: Path | None,
    hf_repo: str | None,
    out_dir: Path,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    save_aug_grid: bool = False,
    save_model_path: Path | None = None,
) -> dict[str, Any]:
    import joblib
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-not-found]
    from sklearn.pipeline import make_pipeline  # type: ignore[import-not-found]
    from sklearn.preprocessing import StandardScaler  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    device = torch.device("cuda" if     torch.cuda.is_available() else "cpu")
    print(f"[Baseline V0] Device : {device}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Optionnel : sauvegarder la grille de 20 patchs augmentés (livrable Étape 3)
    if save_aug_grid:
        aug_ds = build_datasets(
            manifest_path=manifest_path,
            hf_repo=hf_repo,
            augment_train=True,
        )["train"]
        grid_path = save_augmentation_grid(aug_ds, out_dir / "augmentation_grid.png", n_samples=20, seed=seed)
        print(f"[Étape 3] Grille d'augmentations sauvegardée : {grid_path}")

    # Pour la baseline gelée, on extrait des features déterministes (sans augmentation)
    loaders = build_dataloaders(
        manifest_path=manifest_path,
        hf_repo=hf_repo,
        batch_size=batch_size,
        augment_train=False,
        num_workers=num_workers,
        seed=seed,
    )

    print("[Baseline V0] Extraction des embeddings ResNet18 gelé (512-D)...")
    X_train, y_train = extract_resnet18_features(loaders["train"], device)
    X_val, y_val = extract_resnet18_features(loaders["val"], device)
    X_test, y_test = extract_resnet18_features(loaders["test"], device)
    print(f"  Shapes -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

    # Sélection rapide de la régularisation C uniquement sur `val` (jamais sur `test`)
    best_c = 1.0
    best_val_f1 = -1.0
    best_clf = None
    c_grid = [0.01, 0.1, 1.0, 10.0]

    for c_val in c_grid:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c_val,
                max_iter=1000,
                class_weight="balanced",
                random_state=seed,
            ),
        )
        clf.fit(X_train, y_train)
        val_probs = clf.predict_proba(X_val)
        val_res = evaluate_predictions(y_val, val_probs)
        print(f"  [Tuning C={c_val:<4}] val F1 macro = {val_res['f1_macro']:.4f} | acc = {val_res['accuracy']:.4f}")
        if val_res["f1_macro"] > best_val_f1:
            best_val_f1 = val_res["f1_macro"]
            best_c = c_val
            best_clf = clf

    assert best_clf is not None
    val_metrics = evaluate_predictions(y_val, best_clf.predict_proba(X_val))
    test_metrics = evaluate_predictions(y_test, best_clf.predict_proba(X_test))

    cm_path = save_confusion_matrix_plot(
        cm=np.array(test_metrics["confusion_matrix"]),
        class_names=CLASS_NAMES,
        out_path=out_dir / "baseline_confusion_matrix.png",
    )

    report = {
        "model": "baseline_v0_frozen_resnet18_logreg",
        "feature_extractor": "resnet18_imagenet_frozen",
        "classifier": "StandardScaler + LogisticRegression(class_weight='balanced')",
        "best_C": best_c,
        "source": str(manifest_path) if manifest_path else str(hf_repo),
        "classes": list(CLASS_NAMES),
        "seed": seed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "val": val_metrics,
        "test": test_metrics,
    }

    metrics_path = out_dir / "baseline_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if save_model_path is not None:
        save_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": best_clf, "classes": list(CLASS_NAMES)}, save_model_path)
        print(f"[Baseline V0] Modèle sauvegardé : {save_model_path}")

    print("\n=== RÉSUMÉ BASELINE V0 (TEST) ===")
    print(f"Meilleur C (choisi sur val) : {best_c}")
    print(f"Test Accuracy               : {test_metrics['accuracy']:.4f}")
    print(f"Test F1 Macro               : {test_metrics['f1_macro']:.4f}")
    print(f"Test ECE (calibration)      : {test_metrics['ece']:.4f}")
    print(f"Rapport JSON                : {metrics_path}")
    print(f"Matrice de confusion        : {cm_path}")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Baseline V0 (frozen ResNet18 + LogisticRegression).")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="Chemin vers manifest.csv local")
    src.add_argument("--hf_repo", type=str, help="Repo Hugging Face Hub (ex: inspectra/inspectra-pcb-patches-v1)")
    parser.add_argument("--out_dir", type=Path, default=Path("reports/baseline_v0"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_aug_grid", action="store_true", help="Sauvegarder aussi 20 patchs augmentés (Étape 3)")
    parser.add_argument("--save_model", type=Path, default=None, help="Chemin optionnel .joblib pour sauvegarder le classifieur")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_baseline(
        manifest_path=args.manifest,
        hf_repo=args.hf_repo,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        save_aug_grid=args.save_aug_grid,
        save_model_path=args.save_model,
    )


if __name__ == "__main__":
    main()
