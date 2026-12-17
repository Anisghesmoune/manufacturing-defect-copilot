"""Étape 6 — Calibration de confiance (Temperature Scaling) & Seuil de revue humaine (τ).

Plomberie prête (chargement du checkpoint, extraction des logits, graphes & JSON).
À COMPLÉTER PAR TOI (Mode Coach) :
  - TODO 1 : `softmax_with_temperature` et `fit_temperature` (~10 lignes NumPy)
  - TODO 2 : `compute_coverage_and_accuracy` (~6 lignes NumPy)

Vérifie ton code en local en 1 seconde avec :
    pytest tests/test_calibrate.py -v
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.vision.src.data.dataset import CLASS_NAMES, build_dataloaders  # noqa: E402
from modules.vision.src.model import load_checkpoint  # noqa: E402
from modules.vision.src.train_baseline import compute_ece, evaluate_predictions  # noqa: E402


# ==============================================================================
# TODO 1 — TEMPERATURE SCALING (à coder toi-même !)
# ==============================================================================
def softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Divise les logits par T (> 0) puis applique un softmax numériquement stable.

    Args:
        logits: tableau NumPy de forme (N, C) contenant les scores bruts avant softmax.
        temperature: scalaire > 0 (T > 1 calme la confiance ; T < 1 la renforce).

    Returns:
        probs: tableau NumPy de forme (N, C) dont chaque ligne somme à 1.0.

    Indices :
        1. scaled = logits / temperature
        2. Pour éviter un débordement exp(), soustrais le max de chaque ligne :
           shifted = scaled - scaled.max(axis=1, keepdims=True)
        3. exp_vals = np.exp(shifted)
        4. return exp_vals / exp_vals.sum(axis=1, keepdims=True)
    """
    
    if temperature <= 0:
        raise ValueError("temperature doit être strictement positive.")

    # TODO 1A : remplace la ligne suivante par tes 4 lignes NumPy
    scaled=logits/temperature
    shifted=scaled-scaled.max(axis=1,keepdims=True)
    exp_vals=np.exp(shifted)
    return exp_vals/exp_vals.sum(axis=1,keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Trouve la température T ∈ [0.2, 5.0] qui minimise la Cross-Entropy (NLL) sur `val`.

    Rappel formule NLL (Negative Log-Likelihood) :
        probs_true = probs[np.arange(len(val_labels)), val_labels]
        nll = -np.mean(np.log(np.clip(probs_true, 1e-12, 1.0)))

    Indices :
        1. Initialise best_t = 1.0 et best_nll = float("inf")
        2. Boucle : for t in np.linspace(0.2, 5.0, 481):
             - calcule probs = softmax_with_temperature(val_logits, float(t))
             - calcule la NLL sur val_labels
             - si nll < best_nll : mets à jour best_nll et best_t
        3. return round(float(best_t), 4)
    """
    # TODO 1B : remplace la ligne suivante par ta boucle d'optimisation de T
    best_t=1.0
    best_nll=float('inf')
    for t in np.linspace(0.2, 5.0, 481):
        probs=softmax_with_temperature(val_logits,float(t))
        nll=compute_ece(val_labels,probs)
        if nll < best_nll:
            best_nll=nll
            best_t=float(t)
    return round(best_t,4)

# ==============================================================================
# TODO 2 — SEUIL DE REVUE HUMAINE τ (à coder toi-même !)
# ==============================================================================
def compute_coverage_and_accuracy(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """Calcule la couverture (% auto-accepté) et la précision sélective pour un seuil τ.

    Règle métier :
        Une image est acceptée automatiquement si max(probs) >= threshold.
        Sinon (max(probs) < threshold), elle part en revue humaine (`needs_human_review = True`).

    Args:
        y_true: vraies classes, forme (N,)
        probs: probabilités calibrées, forme (N, C)
        threshold: seuil τ ∈ [0, 1]

    Returns:
        (coverage, selective_accuracy) :
            - coverage = proportion d'images avec confiance >= threshold (entre 0.0 et 1.0)
            - selective_accuracy = précision UNIQUEMENT sur ces images acceptées
              (renvoie 1.0 si aucune image n'est acceptée, c.-à-d. accepted.sum() == 0)

    Indices :
        1. confidences = probs.max(axis=1)
        2. preds = probs.argmax(axis=1)
        3. accepted = confidences >= threshold
        4. coverage = float(accepted.mean())
        5. Si accepted.sum() == 0 -> selective_acc = 1.0
           Sinon -> selective_acc = float((preds[accepted] == y_true[accepted]).mean())
        6. return coverage, selective_acc
    """
    # TODO 2 : remplace la ligne suivante par ton calcul (coverage, selective_acc)
    confidences=probs.max(axis=1)
    preds=probs.argmax(axis=1)
    accepted=confidences>=threshold
    coverage=float(accepted.mean())
    if accepted.sum()==0:
        selective_acc=1.0
    else:
        selective_acc=float((preds[accepted]==y_true[accepted]).mean())
    return coverage,selective_acc
       

# ==============================================================================
# PLOMBERIE PRÊTE (extraction logits, choix de τ, graphiques & CLI)
# ==============================================================================
def collect_logits(model: Any, loader: Any, device: Any) -> tuple[np.ndarray, np.ndarray]:
    """Passe un DataLoader dans le CNN et récupère les logits bruts (avant softmax)."""
    import torch  # type: ignore[import-not-found]

    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images).cpu().numpy()
            all_logits.append(logits)
            all_labels.append(labels.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def select_review_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    target_accuracy: float = 0.99,
) -> tuple[float, list[dict[str, float]]]:
    """Balaye τ de 0.50 à 0.98 sur `val` et choisit le plus petit τ atteignant target_accuracy."""
    sweep: list[dict[str, float]] = []
    chosen_tau = 0.80
    found = False

    for tau in np.round(np.linspace(0.50, 0.98, 49), 2):
        cov, sel_acc = compute_coverage_and_accuracy(y_val, val_probs, float(tau))
        sweep.append(
            {
                "threshold": float(tau),
                "coverage": round(cov, 4),
                "selective_accuracy": round(sel_acc, 4),
                "human_review_rate": round(1.0 - cov, 4),
            }
        )
        if not found and sel_acc >= target_accuracy and cov > 0.0:
            chosen_tau = float(tau)
            found = True

    if not found:
        # Si target_accuracy n'est pas atteinte, prend le seuil maximisant la précision sélective
        best_row = max(sweep, key=lambda r: (r["selective_accuracy"], r["coverage"]))
        chosen_tau = best_row["threshold"]

    return chosen_tau, sweep


def save_calibration_plots(
    y_test: np.ndarray,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    sweep: list[dict[str, float]],
    chosen_tau: float,
    temperature: float,
    out_path: Path,
    n_bins: int = 10,
) -> Path:
    """Trace côte à côte : (1) Reliability Diagram avant/après, (2) Courbe Couverture vs Précision."""
    import matplotlib.pyplot as plt

    def _bin_stats(y: np.ndarray, p: np.ndarray) -> tuple[list[float], list[float]]:
        conf = p.max(axis=1)
        acc = (p.argmax(axis=1) == y).astype(float)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        xs, ys = [], []
        for i in range(n_bins):
            m = (conf >= edges[i]) & (conf <= edges[i + 1]) if i == 0 else (conf > edges[i]) & (conf <= edges[i + 1])
            if m.sum() > 0:
                xs.append(float(conf[m].mean()))
                ys.append(float(acc[m].mean()))
        return xs, ys

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Subplot 1 : Reliability Diagram
    x_raw, y_raw = _bin_stats(y_test, raw_probs)
    x_cal, y_cal = _bin_stats(y_test, cal_probs)
    ece_raw = compute_ece(y_test, raw_probs)
    ece_cal = compute_ece(y_test, cal_probs)

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Calibration parfaite")
    axes[0].plot(x_raw, y_raw, "o-", label=f"Avant (T=1.0, ECE={ece_raw:.4f})")
    axes[0].plot(x_cal, y_cal, "s-", label=f"Après (T={temperature:.2f}, ECE={ece_cal:.4f})")
    axes[0].set_title("Diagramme de fiabilité (Test)")
    axes[0].set_xlabel("Confiance moyenne prédite")
    axes[0].set_ylabel("Précision réelle")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Subplot 2 : Courbe Couverture vs Précision sélective (Val)
    taus = [r["threshold"] for r in sweep]
    covs = [r["coverage"] for r in sweep]
    accs = [r["selective_accuracy"] for r in sweep]

    axes[1].plot(taus, covs, label="Couverture (% auto-accepté)")
    axes[1].plot(taus, accs, label="Précision sur les cas auto-acceptés")
    axes[1].axvline(chosen_tau, color="red", linestyle="--", label=f"Seuil retenu τ = {chosen_tau:.2f}")
    axes[1].set_title("Choix du seuil de revue humaine τ (Val)")
    axes[1].set_xlabel("Seuil de confiance τ")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_calibration(
    checkpoint_path: Path,
    manifest_path: Path | None,
    hf_repo: str | None,
    out_dir: Path,
    target_accuracy: float = 0.99,
    batch_size: int = 32,
    num_workers: int = 2,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    print(f"[Calibration] Modèle chargé : {ckpt['model_name']} (best epoch {ckpt['best_epoch']}) sur {device}")

    loaders = build_dataloaders(
        manifest_path=manifest_path,
        hf_repo=hf_repo,
        batch_size=batch_size,
        image_size=int(ckpt.get("image_size", 224)),
        augment_train=False,
        num_workers=num_workers,
    )

    val_logits, y_val = collect_logits(model, loaders["val"], device)
    test_logits, y_test = collect_logits(model, loaders["test"], device)

    # 1. Apprendre T UNIQUEMENT sur `val`
    temperature = fit_temperature(val_logits, y_val)

    val_probs_raw = softmax_with_temperature(val_logits, 1.0)
    val_probs_cal = softmax_with_temperature(val_logits, temperature)
    test_probs_raw = softmax_with_temperature(test_logits, 1.0)
    test_probs_cal = softmax_with_temperature(test_logits, temperature)

    # 2. Choisir le seuil τ UNIQUEMENT sur `val`
    chosen_tau, sweep = select_review_threshold(y_val, val_probs_cal, target_accuracy=target_accuracy)
    test_cov, test_sel_acc = compute_coverage_and_accuracy(y_test, test_probs_cal, chosen_tau)

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = save_calibration_plots(
        y_test=y_test,
        raw_probs=test_probs_raw,
        cal_probs=test_probs_cal,
        sweep=sweep,
        chosen_tau=chosen_tau,
        temperature=temperature,
        out_path=out_dir / f"calibration_{ckpt['model_name']}.png",
    )

    result = {
        "model_name": ckpt["model_name"],
        "checkpoint": str(checkpoint_path),
        "classes": list(CLASS_NAMES),
        "temperature": temperature,
        "review_threshold": chosen_tau,
        "target_selective_accuracy": target_accuracy,
        "val": {
            "ece_before": round(compute_ece(y_val, val_probs_raw), 4),
            "ece_after": round(compute_ece(y_val, val_probs_cal), 4),
            "f1_macro": evaluate_predictions(y_val, val_probs_cal)["f1_macro"],
        },
        "test": {
            "ece_before": round(compute_ece(y_test, test_probs_raw), 4),
            "ece_after": round(compute_ece(y_test, test_probs_cal), 4),
            "f1_macro": evaluate_predictions(y_test, test_probs_cal)["f1_macro"],
            "coverage_at_tau": round(test_cov, 4),
            "human_review_rate_at_tau": round(1.0 - test_cov, 4),
            "selective_accuracy_at_tau": round(test_sel_acc, 4),
        },
    }

    out_json = out_dir / "calibration.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n=== RÉSUMÉ CALIBRATION ===")
    print(f"Température optimale T (apprise sur val) : {temperature:.4f}")
    print(f"Test ECE : {result['test']['ece_before']:.4f}  -->  {result['test']['ece_after']:.4f}")
    print(f"Seuil revue humaine τ (choisi sur val)   : {chosen_tau:.2f}")
    print(f"Sur Test à τ={chosen_tau:.2f} : couverture={test_cov:.1%} | précision auto={test_sel_acc:.1%} | revue humaine={(1 - test_cov):.1%}")
    print(f"Fichiers : {out_json} | {plot_path}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate PCB CNN with Temperature Scaling and select review threshold.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Chemin vers best_<model>.pt")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="Chemin vers manifest.csv local")
    src.add_argument("--hf_repo", type=str, help="Repo Hugging Face Hub (ex: inspectra/inspectra-pcb-patches-v1)")
    parser.add_argument("--out_dir", type=Path, default=Path("models_artifacts/vision"))
    parser.add_argument("--target_accuracy", type=float, default=0.99)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_calibration(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        hf_repo=args.hf_repo,
        out_dir=args.out_dir,
        target_accuracy=args.target_accuracy,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
