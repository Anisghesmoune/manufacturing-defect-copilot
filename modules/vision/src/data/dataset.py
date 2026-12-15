"""Étape 3 — PyTorch Dataset & Data Augmentations industrielles (PCB).

À implémenter :
- Lecture de `manifest.csv` filtré par split (train / val / test).
- Augmentations train (rotations 0/90/180/270, flips H/V, luminosité/contraste, léger flou/bruit).
- Normalisation ImageNet uniquement sur val/test.
"""

from pathlib import Path


class PCBPatchDataset:
    """Placeholder PyTorch Dataset (hériter de torch.utils.data.Dataset à l'Étape 3)."""

    def __init__(self, manifest_path: Path, split: str = "train", transform=None) -> None:
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.transform = transform
        raise NotImplementedError("Étape 3 à implémenter : chargement manifest.csv + transformations.")

