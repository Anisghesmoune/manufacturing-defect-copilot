"""Étape 6 — Calibration de confiance (Temperature Scaling + ECE + choix du seuil τ)."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit temperature scaling and human-review threshold.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out_json", type=Path, default=Path("models_artifacts/vision/calibration.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Étape 6 à implémenter : calibration Temperature Scaling pour {args.checkpoint}")


if __name__ == "__main__":
    main()

