"""Étape 2 — Split anti-fuite & génération du dataset de patchs PCB (6 défauts + normal_ok).

Fonctionnalités :
1. Scanne les images + annotations Pascal VOC (.xml) de PKU-Market-PCB (excluant par défaut
   les doublons du dossier `rotation/`).
2. Effectue un split stratifié par groupe (`--group_by image` ou `--group_by template`)
   en train (70%) / val (15%) / test (15%) AVANT tout découpage en patchs (zéro fuite).
3. Extrait des patchs carrés avec marge de contexte (redimensionnés en 224x224 RGB)
   pour les 6 classes de défauts PCB.
4. Génère une classe saine `normal_ok` équilibrée en échantillonnant des zones sans
   défaut vérifiant strictement IoU == 0 avec toutes les boîtes annotées de la carte.
5. Sauvegarde `manifest.csv` + `split_summary.json` (et optionnellement pousse un
   DatasetDict privé vers Hugging Face Hub via `--push_to_hub`).

Exemple d'exécution (local ou Kaggle) :
    python modules/vision/src/data/build_patches.py \\
        --raw_dir data/raw/pku_pcb \\
        --out_dir data/processed/pcb_patches \\
        --group_by template \\
        --patch_size 224 \\
        --seed 42
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
from typing import Iterable
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Mapping normalisé vers les 6 classes canoniques du contrat Pydantic (core/schemas.py)
CLASS_ALIAS_MAP: dict[str, str] = {
    "missing_hole": "missing_hole",
    "missinghole": "missing_hole",
    "mouse_bite": "mouse_bite",
    "mousebite": "mouse_bite",
    "open_circuit": "open_circuit",
    "opencircuit": "open_circuit",
    "short": "short",
    "short_circuit": "short",
    "spur": "spur",
    "spurious_copper": "spurious_copper",
    "spuriouscopper": "spurious_copper",
}

DEFECT_CLASSES = (
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
)
NORMAL_CLASS = "normal_ok"


@dataclass(frozen=True)
class BBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    label: str

    @property
    def width(self) -> int:
        return max(0, self.xmax - self.xmin)

    @property
    def height(self) -> int:
        return max(0, self.ymax - self.ymin)


@dataclass
class BoardRecord:
    image_id: str
    template_id: str
    image_path: Path
    xml_path: Path
    width: int
    height: int
    boxes: list[BBox]


def normalize_label(raw_label: str) -> str | None:
    cleaned = re.sub(r"[\s\-]+", "_", raw_label.strip().lower())
    return CLASS_ALIAS_MAP.get(cleaned)


def extract_template_id(image_stem: str) -> str:
    """Extrait l'ID de carte modèle dans PKU-Market-PCB (ex: '01' depuis '01_missing_hole_03')."""
    match = re.match(r"^([a-zA-Z0-9]+)_", image_stem)
    return match.group(1) if match else image_stem


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def index_images(raw_dir: Path, exclude_rotated: bool = True) -> dict[str, Path]:
    """Indexe toutes les images par stem (insensible à la casse)."""
    img_map: dict[str, Path] = {}
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parts_lower = [p.lower() for p in path.parts]
        if exclude_rotated and any("rotat" in p for p in parts_lower):
            continue
        if any("pcb_used" in p for p in parts_lower):
            continue
        img_map[path.stem.lower()] = path
    return img_map


def parse_voc_xml(xml_path: Path) -> tuple[str | None, list[BBox]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename_el = root.find("filename")
    filename = filename_el.text.strip() if (filename_el is not None and filename_el.text) else None

    boxes: list[BBox] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        bnd = obj.find("bndbox")
        if name_el is None or not name_el.text or bnd is None:
            continue
        norm = normalize_label(name_el.text)
        if norm is None:
            continue
        try:
            xmin = int(round(float(bnd.findtext("xmin", "0"))))
            ymin = int(round(float(bnd.findtext("ymin", "0"))))
            xmax = int(round(float(bnd.findtext("xmax", "0"))))
            ymax = int(round(float(bnd.findtext("ymax", "0"))))
        except ValueError:
            continue
        if xmax > xmin and ymax > ymin:
            boxes.append(BBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax, label=norm))
    return filename, boxes


def discover_boards(raw_dir: Path, exclude_rotated: bool = True) -> list[BoardRecord]:
    """Associe chaque XML Pascal VOC à son image PCB correspondante."""
    img_map = index_images(raw_dir, exclude_rotated=exclude_rotated)
    records: list[BoardRecord] = []

    for xml_path in sorted(raw_dir.rglob("*.xml")):
        parts_lower = [p.lower() for p in xml_path.parts]
        if exclude_rotated and any("rotat" in p for p in parts_lower):
            continue

        filename, boxes = parse_voc_xml(xml_path)
        if not boxes:
            continue

        candidate_stems = [xml_path.stem.lower()]
        if filename:
            candidate_stems.insert(0, Path(filename).stem.lower())

        img_path = None
        for stem in candidate_stems:
            if stem in img_map:
                img_path = img_map[stem]
                break
        if img_path is None:
            continue

        with Image.open(img_path) as im:
            width, height = im.size

        clamped_boxes = [
            BBox(
                xmin=max(0, min(b.xmin, width - 1)),
                ymin=max(0, min(b.ymin, height - 1)),
                xmax=max(1, min(b.xmax, width)),
                ymax=max(1, min(b.ymax, height)),
                label=b.label,
            )
            for b in boxes
            if b.xmax > b.xmin and b.ymax > b.ymin
        ]
        if not clamped_boxes:
            continue

        image_id = img_path.stem
        records.append(
            BoardRecord(
                image_id=image_id,
                template_id=extract_template_id(image_id),
                image_path=img_path,
                xml_path=xml_path,
                width=width,
                height=height,
                boxes=clamped_boxes,
            )
        )

    return records


def assign_stratified_group_splits(
    records: list[BoardRecord],
    group_by: str = "image",
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, str]:
    """Assigne chaque groupe (image_id ou template_id) à train/val/test sans fuite.

    Utilise un algorithme glouton stratifié qui équilibre à la fois les volumes globaux
    et la répartition par classe de défaut.
    """
    if group_by not in {"image", "template"}:
        raise ValueError("group_by doit être 'image' ou 'template'.")

    train_r, val_r, test_r = ratios
    if abs((train_r + val_r + test_r) - 1.0) > 1e-6:
        raise ValueError("La somme des ratios (train, val, test) doit valoir 1.0.")

    split_names = ("train", "val", "test")
    split_ratios = {"train": train_r, "val": val_r, "test": test_r}

    group_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total_per_class: Counter[str] = Counter()
    for rec in records:
        gid = rec.image_id if group_by == "image" else rec.template_id
        for b in rec.boxes:
            group_counts[gid][b.label] += 1
            total_per_class[b.label] += 1

    groups = list(group_counts.keys())
    if len(groups) < 3:
        raise ValueError(
            f"Au moins 3 groupes distincts sont requis pour un split train/val/test (trouvé : {len(groups)})."
        )

    rng = random.Random(seed)
    rng.shuffle(groups)
    # Placer d'abord les groupes les plus gros pour un meilleur équilibre
    groups.sort(key=lambda g: sum(group_counts[g].values()), reverse=True)

    current_counts: dict[str, Counter[str]] = {s: Counter() for s in split_names}
    current_group_counts: dict[str, int] = {s: 0 for s in split_names}
    assignment: dict[str, str] = {}

    for gid in groups:
        g_counter = group_counts[gid]
        best_split = None
        best_score = float("inf")

        # Si un split n'a encore aucun groupe et qu'il reste assez de groupes, le prioriser
        empty_splits = [s for s in split_names if current_group_counts[s] == 0]
        remaining_groups = len(groups) - len(assignment)
        candidate_splits = empty_splits if (empty_splits and remaining_groups <= len(empty_splits)) else list(split_names)

        for s in candidate_splits:
            # Coût L2 normalisé par classe + coût global de volume
            err = 0.0
            for cls, tot in total_per_class.items():
                target = tot * split_ratios[s]
                after = current_counts[s][cls] + g_counter[cls]
                err += ((after - target) / max(1.0, target)) ** 2
            tot_all = sum(total_per_class.values())
            target_all = tot_all * split_ratios[s]
            after_all = sum(current_counts[s].values()) + sum(g_counter.values())
            err += 2.0 * (((after_all - target_all) / max(1.0, target_all)) ** 2)

            if err < best_score:
                best_score = err
                best_split = s

        assert best_split is not None
        assignment[gid] = best_split
        current_counts[best_split].update(g_counter)
        current_group_counts[best_split] += 1

    return assignment


def compute_square_crop(
    bbox: BBox,
    img_w: int,
    img_h: int,
    context_margin: float = 0.4,
    min_crop_size: int = 64,
) -> tuple[int, int, int, int]:
    """Calcule un recadrage carré centré sur le défaut avec marge de contexte."""
    cx = (bbox.xmin + bbox.xmax) / 2.0
    cy = (bbox.ymin + bbox.ymax) / 2.0
    base_side = max(bbox.width, bbox.height)
    side = int(round(max(min_crop_size, base_side * (1.0 + 2.0 * context_margin))))
    side = min(side, img_w, img_h)

    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x1 = max(0, min(x1, img_w - side))
    y1 = max(0, min(y1, img_h - side))
    return (x1, y1, x1 + side, y1 + side)


def sample_normal_crops(
    image: Image.Image,
    defect_boxes: Iterable[BBox],
    n_samples: int,
    candidate_sides: list[int],
    rng: random.Random,
    min_std: float = 8.0,
    max_attempts_per_sample: int = 80,
) -> list[tuple[int, int, int, int]]:
    """Échantillonne des patchs `normal_ok` vérifiant strictement IoU == 0 avec les défauts."""
    img_w, img_h = image.size
    defect_tuples = [(b.xmin, b.ymin, b.xmax, b.ymax) for b in defect_boxes]
    accepted: list[tuple[int, int, int, int]] = []

    if not candidate_sides:
        candidate_sides = [min(128, img_w, img_h)]

    for _ in range(n_samples):
        for _attempt in range(max_attempts_per_sample):
            side = min(rng.choice(candidate_sides), img_w, img_h)
            if side <= 0 or img_w < side or img_h < side:
                continue
            x1 = rng.randint(0, img_w - side)
            y1 = rng.randint(0, img_h - side)
            cand = (x1, y1, x1 + side, y1 + side)

            # Règle stricte : aucun chevauchement avec les défauts
            if any(compute_iou(cand, d) > 0.0 for d in defect_tuples):
                continue
            # Éviter de sélectionner deux fois quasiment le même patch sain
            if any(compute_iou(cand, prev) > 0.15 for prev in accepted):
                continue

            # Rejeter les zones totalement uniformes (ex. bordure noire/blanche hors carte)
            arr = np.asarray(image.crop(cand), dtype=np.float32)
            if arr.std() < min_std:
                continue

            accepted.append(cand)
            break

    return accepted


def verify_no_leakage(df: pd.DataFrame) -> None:
    """Vérifie strictement qu'aucun group_id ni image_id n'apparaît dans plusieurs splits."""
    for col in ("group_id", "image_id"):
        splits_per_item = df.groupby(col)["split"].nunique()
        leaked = splits_per_item[splits_per_item > 1]
        if not leaked.empty:
            raise AssertionError(f"FUITE DE DONNÉES détectée sur '{col}' : {list(leaked.index[:5])}")


def build_patches(
    raw_dir: Path,
    out_dir: Path,
    group_by: str = "image",
    patch_size: int = 224,
    context_margin: float = 0.4,
    min_crop_size: int = 64,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    exclude_rotated: bool = True,
    seed: int = 42,
    image_format: str = "jpg",
) -> tuple[pd.DataFrame, dict]:
    records = discover_boards(raw_dir, exclude_rotated=exclude_rotated)
    if not records:
        raise FileNotFoundError(
            f"Aucune paire image + XML Pascal VOC trouvée dans {raw_dir}. "
            "Vérifiez le chemin du dataset PKU-Market-PCB."
        )

    group_to_split = assign_stratified_group_splits(
        records=records,
        group_by=group_by,
        ratios=ratios,
        seed=seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows: list[dict] = []

    # 1. Extraction des patchs de défauts et suivi des tailles de crop par split
    boards_by_split: dict[str, list[BoardRecord]] = defaultdict(list)
    defect_sides_by_split: dict[str, list[int]] = defaultdict(list)
    defect_counts_by_split: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in records:
        gid = rec.image_id if group_by == "image" else rec.template_id
        split = group_to_split[gid]
        boards_by_split[split].append(rec)

        with Image.open(rec.image_path) as im:
            rgb = im.convert("RGB")
            for idx, box in enumerate(rec.boxes):
                crop_box = compute_square_crop(
                    bbox=box,
                    img_w=rec.width,
                    img_h=rec.height,
                    context_margin=context_margin,
                    min_crop_size=min_crop_size,
                )
                defect_sides_by_split[split].append(crop_box[2] - crop_box[0])
                defect_counts_by_split[split][box.label] += 1

                patch = rgb.crop(crop_box).resize((patch_size, patch_size), Image.Resampling.BICUBIC)
                cls_dir = out_dir / split / box.label
                cls_dir.mkdir(parents=True, exist_ok=True)

                patch_id = f"{rec.image_id}_d{idx:02d}_{box.label}"
                patch_path = cls_dir / f"{patch_id}.{image_format}"
                save_kwargs = {"quality": 95} if image_format.lower() in {"jpg", "jpeg"} else {}
                patch.save(patch_path, **save_kwargs)

                rows.append(
                    {
                        "patch_id": patch_id,
                        "patch_path": str(patch_path.resolve()),
                        "rel_path": str(patch_path.relative_to(out_dir)),
                        "image_id": rec.image_id,
                        "template_id": rec.template_id,
                        "group_id": gid,
                        "split": split,
                        "label": box.label,
                        "xmin": box.xmin,
                        "ymin": box.ymin,
                        "xmax": box.xmax,
                        "ymax": box.ymax,
                        "crop_xmin": crop_box[0],
                        "crop_ymin": crop_box[1],
                        "crop_xmax": crop_box[2],
                        "crop_ymax": crop_box[3],
                    }
                )

    # 2. Génération équilibrée de la classe `normal_ok` (IoU == 0) par split
    for split, split_boards in boards_by_split.items():
        cls_counts = defect_counts_by_split[split]
        if not cls_counts or not split_boards:
            continue
        target_normal = max(1, int(round(sum(cls_counts.values()) / len(cls_counts))))
        per_board_base = target_normal // len(split_boards)
        remainder = target_normal % len(split_boards)

        shuffled_boards = list(split_boards)
        rng.shuffle(shuffled_boards)

        generated_normal = 0
        for b_idx, rec in enumerate(shuffled_boards):
            want = per_board_base + (1 if b_idx < remainder else 0)
            if want == 0:
                continue
            gid = rec.image_id if group_by == "image" else rec.template_id
            with Image.open(rec.image_path) as im:
                rgb = im.convert("RGB")
                normal_crops = sample_normal_crops(
                    image=rgb,
                    defect_boxes=rec.boxes,
                    n_samples=want,
                    candidate_sides=defect_sides_by_split[split],
                    rng=rng,
                )
                cls_dir = out_dir / split / NORMAL_CLASS
                cls_dir.mkdir(parents=True, exist_ok=True)
                for n_idx, crop_box in enumerate(normal_crops):
                    patch = rgb.crop(crop_box).resize((patch_size, patch_size), Image.Resampling.BICUBIC)
                    patch_id = f"{rec.image_id}_ok{n_idx:02d}"
                    patch_path = cls_dir / f"{patch_id}.{image_format}"
                    save_kwargs = {"quality": 95} if image_format.lower() in {"jpg", "jpeg"} else {}
                    patch.save(patch_path, **save_kwargs)
                    generated_normal += 1

                    rows.append(
                        {
                            "patch_id": patch_id,
                            "patch_path": str(patch_path.resolve()),
                            "rel_path": str(patch_path.relative_to(out_dir)),
                            "image_id": rec.image_id,
                            "template_id": rec.template_id,
                            "group_id": gid,
                            "split": split,
                            "label": NORMAL_CLASS,
                            "xmin": -1,
                            "ymin": -1,
                            "xmax": -1,
                            "ymax": -1,
                            "crop_xmin": crop_box[0],
                            "crop_ymin": crop_box[1],
                            "crop_xmax": crop_box[2],
                            "crop_ymax": crop_box[3],
                        }
                    )

    df = pd.DataFrame(rows)
    verify_no_leakage(df)

    manifest_path = out_dir / "manifest.csv"
    df.to_csv(manifest_path, index=False)

    summary = {
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "group_by": group_by,
        "patch_size": patch_size,
        "context_margin": context_margin,
        "seed": seed,
        "total_boards": len(records),
        "total_patches": len(df),
        "leakage_check": "PASSED",
        "splits": {},
    }
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        summary["splits"][split] = {
            "num_patches": int(len(sub)),
            "num_images": int(sub["image_id"].nunique()),
            "num_groups": int(sub["group_id"].nunique()),
            "class_counts": {k: int(v) for k, v in sub["label"].value_counts().sort_index().items()},
        }

    summary_path = out_dir / "split_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return df, summary


def push_dataset_to_huggingface(manifest_path: Path, repo_id: str, private: bool = True) -> None:
    """Pousse les patchs et le manifeste vers un DatasetDict privé Hugging Face Hub."""
    from datasets import Dataset, DatasetDict, Features, Image as HFImage, Value

    token = os.getenv("HF_TOKEN")
    df = pd.read_csv(manifest_path)

    split_map = {"train": "train", "val": "validation", "test": "test"}
    ds_dict = {}
    features = Features(
        {
            "image": HFImage(),
            "patch_id": Value("string"),
            "image_id": Value("string"),
            "template_id": Value("string"),
            "group_id": Value("string"),
            "label": Value("string"),
        }
    )

    for local_split, hf_split in split_map.items():
        sub = df[df["split"] == local_split][["patch_path", "patch_id", "image_id", "template_id", "group_id", "label"]].copy()
        sub = sub.rename(columns={"patch_path": "image"})
        ds_dict[hf_split] = Dataset.from_pandas(sub, features=features, preserve_index=False)

    DatasetDict(ds_dict).push_to_hub(repo_id=repo_id, private=private, token=token)
    print(f"[HF HUB] Dataset poussé avec succès vers {repo_id} (private={private}).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leak-free PCB defect & normal_ok patches.")
    parser.add_argument("--raw_dir", type=Path, required=True, help="Dossier brut PKU-Market-PCB (ex: /kaggle/input/pcb-defects)")
    parser.add_argument("--out_dir", type=Path, required=True, help="Dossier de sortie pour patchs + manifest.csv")
    parser.add_argument(
        "--group_by",
        type=str,
        default="image",
        choices=["image", "template"],
        help="Granularité du split anti-fuite : 'image' (standard) ou 'template' (recommandé sur PKU-Market-PCB)",
    )
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--context_margin", type=float, default=0.4)
    parser.add_argument("--min_crop_size", type=int, default=64)
    parser.add_argument("--include_rotated", action="store_true", help="Inclure les dossiers rotation/ (non recommandé)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image_format", type=str, default="jpg", choices=["jpg", "png"])
    parser.add_argument("--push_to_hub", type=str, default=None, help="Repo Hugging Face (ex: votre-org/inspectra-pcb-patches-v1)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, summary = build_patches(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        group_by=args.group_by,
        patch_size=args.patch_size,
        context_margin=args.context_margin,
        min_crop_size=args.min_crop_size,
        exclude_rotated=not args.include_rotated,
        seed=args.seed,
        image_format=args.image_format,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nManifest sauvegardé : {args.out_dir / 'manifest.csv'} ({len(df)} patchs)")

    if args.push_to_hub:
        push_dataset_to_huggingface(args.out_dir / "manifest.csv", repo_id=args.push_to_hub, private=True)


if __name__ == "__main__":
    main()
