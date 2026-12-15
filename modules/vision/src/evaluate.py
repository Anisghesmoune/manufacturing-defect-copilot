"""Étape 6 — Évaluation complète (F1 par classe, F1 macro, matrice de confusion, robustesse)."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained PCB CNN on test split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--out_dir", type=Path, default=Path("reports/vision_eval"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Étape 6 à implémenter : évaluation de {args.checkpoint} sur {args.split}")


if __name__ == "__main__":
    main()

