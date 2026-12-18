"""Étape 3 — PyTorch Dataset, DataLoader & Data Augmentation industrielle (PCB).

Supporte deux sources de données :
1. Un `manifest.csv` local généré par `build_patches.py`
2. Le dataset privé Hugging Face Hub (`inspectra/inspectra-pcb-patches-v1`)

Les augmentations industrielles (rotations orthogonales 0/90/180/270°, flips H/V,
luminosité/contraste, léger flou gaussien) sont appliquées UNIQUEMENT sur `train`.
"""

from __future__ import annotations

import os
from pathlib import Path
import random
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from PIL import Image

# Ordre canonique figé des 7 classes PCB (aligné sur core/schemas.py)
CLASS_NAMES: tuple[str, ...] = (
    "missing_hole",
    "mouse_bite",
    "normal_ok",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
)
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

HF_SPLIT_MAP: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "validation": "validation",
    "test": "test",
}


class RandomOrthogonalRotation:
    """Rotation aléatoire par multiples de 90° (picklable pour DataLoader multi-workers).

    Conserve la netteté des pistes PCB sans introduire de coins noirs artificiels.
    """

    def __call__(self, img: Image.Image) -> Image.Image:
        angle = random.choice((0, 90, 180, 270))
        if angle == 0:
            return img
        return img.rotate(angle)


class RandomGaussianNoise:
    """Ajoute un bruit gaussien capteur réaliste (picklable pour DataLoader multi-workers).

    Corrige la fragilité Out-Of-Distribution détectée lors du stress-test `sensor_noise`.
    """

    def __init__(self, p: float = 0.35, sigma_range: tuple[float, float] = (3.0, 22.0)) -> None:
        self.p = p
        self.sigma_range = sigma_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        sigma = random.uniform(self.sigma_range[0], self.sigma_range[1])
        arr = np.asarray(img, dtype=np.float32)
        noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(noisy)


def build_transforms(split: str, image_size: int = 224, use_augmentation: bool = True) -> Callable:
    """Construit le pipeline torchvision pour `train` (augmenté) ou `val`/`test` (déterministe)."""
    from torchvision import transforms  # type: ignore[import-not-found]

    is_train = split == "train" and use_augmentation
    ops: list[Any] = [transforms.Resize((image_size, image_size))]

    if is_train:
        ops.extend(
            [
                RandomOrthogonalRotation(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.02),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))],
                    p=0.25,
                ),
                RandomGaussianNoise(p=0.35, sigma_range=(3.0, 22.0)),
            ]
        )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class PCBPatchManifestDataset:
    """Dataset PyTorch lisant les patchs PCB depuis un `manifest.csv` local."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.split = "val" if split == "validation" else split
        self.transform = transform

        df = pd.read_csv(self.manifest_path)
        self.df = df[df["split"] == self.split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"Aucune ligne trouvée pour split='{self.split}' dans {self.manifest_path}")

        self.manifest_dir = self.manifest_path.parent
        unknown = set(self.df["label"].unique()) - set(CLASS_TO_IDX.keys())
        if unknown:
            raise ValueError(f"Classes inconnues dans manifest.csv : {unknown}")

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, row: Any) -> Path:
        p = Path(str(row["patch_path"]))
        if p.exists():
            return p
        if "rel_path" in row.index:
            rel = self.manifest_dir / str(row["rel_path"])
            if rel.exists():
                return rel
        raise FileNotFoundError(f"Image introuvable : {row['patch_path']}")

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(row)
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label_idx = CLASS_TO_IDX[str(row["label"])]
        return img, label_idx


class PCBPatchHFDataset:
    """Dataset PyTorch lisant les patchs PCB depuis Hugging Face Hub (`inspectra/inspectra-pcb-patches-v1`)."""

    def __init__(
        self,
        hf_split_dataset: Any,
        transform: Optional[Callable] = None,
    ) -> None:
        self.ds = hf_split_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        item = self.ds[int(idx)]
        img = item["image"].convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label_idx = CLASS_TO_IDX[str(item["label"])]
        return img, label_idx


def build_datasets(
    manifest_path: Optional[str | Path] = None,
    hf_repo: Optional[str] = None,
    image_size: int = 224,
    augment_train: bool = True,
    hf_token: Optional[str] = None,
) -> dict[str, Any]:
    """Construit les datasets `train`, `val` et `test` depuis un manifest local ou Hugging Face."""
    if not manifest_path and not hf_repo:
        raise ValueError("Fournir soit `manifest_path`, soit `hf_repo`.")

    transforms_by_split = {
        "train": build_transforms("train", image_size=image_size, use_augmentation=augment_train),
        "val": build_transforms("val", image_size=image_size, use_augmentation=False),
        "test": build_transforms("test", image_size=image_size, use_augmentation=False),
    }

    if manifest_path:
        return {
            split: PCBPatchManifestDataset(manifest_path=manifest_path, split=split, transform=transforms_by_split[split])
            for split in ("train", "val", "test")
        }

    from datasets import load_dataset  # type: ignore[import-not-found]

    token = hf_token or os.getenv("HF_TOKEN")
    ds_dict = load_dataset(hf_repo, token=token)
    return {
        split: PCBPatchHFDataset(ds_dict[HF_SPLIT_MAP[split]], transform=transforms_by_split[split])
        for split in ("train", "val", "test")
    }


def build_dataloaders(
    manifest_path: Optional[str | Path] = None,
    hf_repo: Optional[str] = None,
    batch_size: int = 32,
    image_size: int = 224,
    augment_train: bool = True,
    num_workers: int = 2,
    seed: int = 42,
    hf_token: Optional[str] = None,
) -> dict[str, Any]:
    """Construit les DataLoaders PyTorch reproductibles (`train`, `val`, `test`)."""
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader  # type: ignore[import-not-found]

    datasets = build_datasets(
        manifest_path=manifest_path,
        hf_repo=hf_repo,
        image_size=image_size,
        augment_train=augment_train,
        hf_token=hf_token,
    )

    pin_memory = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(seed)

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }


def denormalize_tensor(tensor: Any) -> Any:
    """Inverse la normalisation ImageNet pour afficher un tenseur (C, H, W) en RGB [0, 1]."""
    import torch  # type: ignore[import-not-found]

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor.detach().cpu() * std + mean
    return img.clamp(0.0, 1.0).permute(1, 2, 0).numpy()


def save_augmentation_grid(
    train_dataset: Any,
    out_path: str | Path,
    n_samples: int = 20,
    seed: int = 42,
) -> Path:
    """Livrable Étape 3 : génère une grille visuelle de 20 patchs augmentés."""
    import matplotlib.pyplot as plt

    rng = random.Random(seed)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cols = 5
    rows = max(1, (n_samples + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    axes_flat = axes.ravel() if hasattr(axes, "ravel") else [axes]

    indices = [rng.randrange(len(train_dataset)) for _ in range(n_samples)]
    for ax_idx, ax in enumerate(axes_flat):
        if ax_idx >= len(indices):
            ax.axis("off")
            continue
        tensor, label_idx = train_dataset[indices[ax_idx]]
        ax.imshow(denormalize_tensor(tensor))
        ax.set_title(IDX_TO_CLASS[label_idx], fontsize=9)
        ax.axis("off")

    plt.suptitle("Vérification visuelle — Patchs PCB augmentés (Train)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close(fig)
    return out
