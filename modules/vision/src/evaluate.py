"""Étape 6 (Fin) — Évaluation complète & Tests de robustesse industrielle (flou, éclairage, bruit).

Plomberie prête : chargement du modèle + calibration.json (T, τ), évaluation sur les 5
scénarios sur `test`, tableau comparatif, rapport JSON et graphique barres.

À COMPLÉTER PAR TOI (Mode Coach) :
  - TODO : `apply_perturbation(img, mode, seed)` (~12 lignes PIL / NumPy)

Vérifie ton code en local en 1 seconde avec :
    pytest tests/test_evaluate.py -v
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.vision.src.calibrate import (  # noqa: E402
    collect_logits,
    compute_coverage_and_accuracy,
    softmax_with_temperature,
)
from modules.vision.src.data.dataset import build_datasets, build_transforms  # noqa: E402
from modules.vision.src.model import load_checkpoint  # noqa: E402
from modules.vision.src.train_baseline import evaluate_predictions  # noqa: E402

PERTURBATION_MODES: tuple[str, ...] = (
    "clean",
    "low_light",
    "overexposed",
    "gaussian_blur",
    "sensor_noise",
)


# ==============================================================================
# TODO — PERTURBATIONS INDUSTRIELLES (à coder toi-même : ~12 lignes PIL/NumPy !)
# ==============================================================================
def apply_perturbation(img: Image.Image, mode: str, seed: int = 42) -> Image.Image:
    """Applique une dégradation réaliste d'usine sur un patch PCB RGB.

    Args:
        img:  image PIL RGB (224x224)
        mode: l'un des 5 modes dans PERTURBATION_MODES :
              - "clean"         : renvoie l'image telle quelle
              - "low_light"     : baisse la luminosité (facteur 0.55)
              - "overexposed"   : augmente la luminosité (facteur 1.45)
              - "gaussian_blur" : flou gaussien (rayon 1.8)
              - "sensor_noise"  : bruit gaussien capteur (sigma = 18.0 sur pixels 0..255)
        seed: graine aléatoire pour rendre le bruit reproductible

    Indices :
        - Luminosité : ImageEnhance.Brightness(rgb).enhance(0.55)   (ou 1.45)
        - Flou       : rgb.filter(ImageFilter.GaussianBlur(radius=1.8))
        - Bruit      :
            arr = np.asarray(rgb, dtype=np.float32)
            rng = np.random.default_rng(seed)
            noisy = arr + rng.normal(0.0, 18.0, size=arr.shape)
            return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
    """
    rgb = img.convert("RGB")
    if mode not in PERTURBATION_MODES:
        raise ValueError(f"Mode inconnu : '{mode}'. Choix : {PERTURBATION_MODES}")
    if mode =="clean":
        return rgb
    if mode =="low_light":
        return ImageEnhance.Brightness(rgb).enhance(0.55)
    if mode =="overexposed":
        return ImageEnhance.Brightness(rgb).enhance(1.45)
    if mode =="gaussian_blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=1.8))
    if mode =="sensor_noise":
        arr = np.asarray(rgb, dtype=np.float32)
        rng = np.random.default_rng(seed)
        noisy = arr + rng.normal(0.0, 18.0, size=arr.shape)
        return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
    


# ==============================================================================
# PLOMBERIE PRÊTE (wrapper dataset, évaluation calibrée, graphique & CLI)
# ==============================================================================
class PerturbedDatasetWrapper:
    """Applique une perturbation donnée à chaque image PIL avant les transforms PyTorch."""

    def __init__(self, base_dataset: Any, mode: str, transform: Any, seed: int = 42) -> None:
        self.base_dataset = base_dataset
        self.mode = mode
        self.transform = transform
        self.seed = seed

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        rgb, label_idx = self.base_dataset[idx]
        perturbed = apply_perturbation(rgb, mode=self.mode, seed=self.seed + int(idx))
        return self.transform(perturbed), label_idx


def save_robustness_plot(results: dict[str, dict[str, Any]], out_path: Path, model_name: str) -> Path:
    """Trace un graphique comparatif F1 Macro, Précision Auto et Taux de revue humaine."""
    import matplotlib.pyplot as plt

    modes = list(results.keys())
    f1s = [results[m]["f1_macro"] for m in modes]
    sel_accs = [results[m]["selective_accuracy_at_tau"] for m in modes]
    review_rates = [results[m]["human_review_rate_at_tau"] for m in modes]

    x = np.arange(len(modes))
    width = 0.27

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - width, f1s, width, label="F1 Macro global")
    ax.bar(x, sel_accs, width, label="Précision auto (conf ≥ τ)")
    ax.bar(x + width, review_rates, width, label="Taux revue humaine (conf < τ)")

    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score / Proportion")
    ax.set_title(f"Tests de robustesse industrielle — {model_name} (Test calibré)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for i in range(len(modes)):
        ax.text(x[i] - width, f1s[i] + 0.015, f"{f1s[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i], sel_accs[i] + 0.015, f"{sel_accs[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i] + width, review_rates[i] + 0.015, f"{review_rates[i]:.0%}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_robustness_evaluation(
    checkpoint_path: Path,
    manifest_path: Path | None,
    hf_repo: str | None,
    out_dir: Path,
    calibration_path: Path | None = None,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader  # type: ignore[import-not-found]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device=device)

    temperature = 1.0
    threshold = 0.80
    if calibration_path and calibration_path.exists():
        cal = json.loads(calibration_path.read_text(encoding="utf-8"))
        temperature = float(cal.get("temperature", 1.0))
        threshold = float(cal.get("review_threshold", 0.80))

    print(f"[Robustesse] Modèle: {ckpt['model_name']} | T={temperature:.4f} | τ={threshold:.2f} | Device={device}")

    image_size = int(ckpt.get("image_size", 224))
    raw_test_ds = build_datasets(
        manifest_path=manifest_path,
        hf_repo=hf_repo,
        image_size=image_size,
        augment_train=False,
    )["test"]
    raw_test_ds.transform = None
    eval_transform = build_transforms("test", image_size=image_size, use_augmentation=False)

    scenario_results: dict[str, dict[str, Any]] = {}
    print(f"\n{'Scénario':<15} | {'F1 Macro':>8} | {'Acc':>7} | {'ECE':>7} | {'Préc. auto':>10} | {'Revue hum.':>10}")
    print("-" * 74)

    for mode in PERTURBATION_MODES:
        wrapped = PerturbedDatasetWrapper(raw_test_ds, mode=mode, transform=eval_transform, seed=seed)
        loader = DataLoader(
            wrapped,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        logits, y_true = collect_logits(model, loader, device)
        probs = softmax_with_temperature(logits, temperature=temperature)
        metrics = evaluate_predictions(y_true, probs)
        cov, sel_acc = compute_coverage_and_accuracy(y_true, probs, threshold=threshold)

        scenario_results[mode] = {
            "f1_macro": metrics["f1_macro"],
            "accuracy": metrics["accuracy"],
            "ece": metrics["ece"],
            "coverage_at_tau": round(cov, 4),
            "human_review_rate_at_tau": round(1.0 - cov, 4),
            "selective_accuracy_at_tau": round(sel_acc, 4),
        }
        print(
            f"{mode:<15} | {metrics['f1_macro']:>8.4f} | {metrics['accuracy']:>7.4f} | "
            f"{metrics['ece']:>7.4f} | {sel_acc:>9.1%} | {(1.0 - cov):>9.1%}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = save_robustness_plot(
        scenario_results,
        out_path=out_dir / f"robustness_{ckpt['model_name']}.png",
        model_name=ckpt["model_name"],
    )

    report = {
        "model_name": ckpt["model_name"],
        "temperature": temperature,
        "review_threshold": threshold,
        "scenarios": scenario_results,
    }
    json_path = out_dir / f"robustness_{ckpt['model_name']}.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nRapport JSON : {json_path}")
    print(f"Graphique    : {plot_path}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run industrial robustness stress-tests on PCB CNN.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=None)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path)
    src.add_argument("--hf_repo", type=str)
    parser.add_argument("--out_dir", type=Path, default=Path("reports/robustness"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_robustness_evaluation(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        hf_repo=args.hf_repo,
        out_dir=args.out_dir,
        calibration_path=args.calibration,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
