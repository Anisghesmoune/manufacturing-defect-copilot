"""Étape 5 — Entraînement & Fine-tuning CNN (ResNet-18/50, EfficientNet-B0/B2).

À lancer en local avec `--dry_run` pour valider le code, puis sur Kaggle / Colab GPU.
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a CNN on PCB patches.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=str, default="efficientnet_b0", choices=["resnet18", "resnet50", "efficientnet_b0", "efficientnet_b2"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out_dir", type=Path, default=Path("models_artifacts/vision"))
    parser.add_argument("--dry_run", action="store_true", help="Run 1 quick batch on CPU to verify pipeline")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Étape 5 à implémenter : entraînement {args.model} ({args.epochs} epochs)")


if __name__ == "__main__":
    main()

