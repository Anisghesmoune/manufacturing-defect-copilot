"""Étape 6 — Explicabilité visuelle par cartes Grad-CAM sur patchs PCB."""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM overlay for a PCB patch.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out_path", type=Path, default=Path("outputs/gradcam/sample_cam.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Étape 6 à implémenter : Grad-CAM sur {args.image}")


if __name__ == "__main__":
    main()

