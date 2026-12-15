"""Étape 4 — Baseline simple V0 (HOG / ResNet18 gelé + LogisticRegression / RandomForest).

Objectif : établir un score de référence (Précision, Rappel, F1 macro, matrice de confusion)
sur les mêmes splits que les CNN fine-tunés.
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train simple V0 baseline on PCB patches.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out_metrics", type=Path, default=Path("reports/baseline_metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Étape 4 à implémenter : baseline V0 sur {args.manifest}")


if __name__ == "__main__":
    main()

