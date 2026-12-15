"""Unit tests for Étape 2: leak-free PCB patch extraction & normal_ok IoU==0 sampling."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pytest

from modules.vision.src.data.build_patches import (
    DEFECT_CLASSES,
    NORMAL_CLASS,
    build_patches,
    compute_iou,
    discover_boards,
)


def _write_voc_xml(xml_path: Path, filename: str, width: int, height: int, boxes: list[tuple[str, int, int, int, int]]) -> None:
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    for label, x1, y1, x2, y2 in boxes:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = label
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(x1)
        ET.SubElement(bnd, "ymin").text = str(y1)
        ET.SubElement(bnd, "xmax").text = str(x2)
        ET.SubElement(bnd, "ymax").text = str(y2)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(xml_path, encoding="utf-8")


def _make_fake_pku_dataset(base_dir: Path) -> Path:
    """Create a realistic synthetic PKU-Market-PCB tree (10 templates x 6 classes + rotation/)."""
    rng = np.random.default_rng(123)
    width, height = 640, 480
    templates = ["01", "04", "05", "06", "07", "08", "09", "10", "11", "12"]

    for tpl in templates:
        for cls in DEFECT_CLASSES:
            folder_cls = cls.capitalize()
            stem = f"{tpl}_{cls}_01"
            img_path = base_dir / "PCB_DATASET" / "images" / folder_cls / f"{stem}.jpg"
            xml_path = base_dir / "PCB_DATASET" / "Annotations" / folder_cls / f"{stem}.xml"
            img_path.parent.mkdir(parents=True, exist_ok=True)

            # Textured synthetic PCB image so std > min_std everywhere
            arr = rng.integers(30, 210, size=(height, width, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_path, quality=92)

            boxes = [
                (cls, 60, 60, 100, 100),
                (cls, 480, 340, 525, 385),
            ]
            _write_voc_xml(xml_path, f"{stem}.jpg", width, height, boxes)

    # Add a rotated duplicate that MUST be excluded by default
    rot_img = base_dir / "PCB_DATASET" / "rotation" / "01_missing_hole_01_rot.jpg"
    rot_xml = base_dir / "PCB_DATASET" / "rotation" / "01_missing_hole_01_rot.xml"
    rot_img.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(30, 210, size=(height, width, 3), dtype=np.uint8)).save(rot_img)
    _write_voc_xml(rot_xml, rot_img.name, width, height, [("missing_hole", 50, 50, 90, 90)])

    return base_dir


def test_build_patches_template_split_no_leakage_and_strict_iou_zero(tmp_path: Path) -> None:
    raw_dir = _make_fake_pku_dataset(tmp_path / "raw")
    out_dir = tmp_path / "processed"

    boards = discover_boards(raw_dir, exclude_rotated=True)
    assert len(boards) == 60  # 10 templates * 6 classes; rotation/ excluded
    boxes_by_image = {b.image_id: [(x.xmin, x.ymin, x.xmax, x.ymax) for x in b.boxes] for b in boards}

    df, summary = build_patches(
        raw_dir=raw_dir,
        out_dir=out_dir,
        group_by="template",
        patch_size=224,
        seed=42,
    )

    assert summary["leakage_check"] == "PASSED"
    assert (out_dir / "manifest.csv").exists()
    assert (out_dir / "split_summary.json").exists()

    # Every split must exist and have all 7 classes (6 defects + normal_ok)
    assert set(df["split"].unique()) == {"train", "val", "test"}
    assert set(df["label"].unique()) == set(DEFECT_CLASSES) | {NORMAL_CLASS}

    # Strict anti-leakage: no template_id or image_id appears in more than 1 split
    assert (df.groupby("template_id")["split"].nunique() == 1).all()
    assert (df.groupby("image_id")["split"].nunique() == 1).all()

    # Check every generated normal_ok patch has strict IoU == 0 with every defect box on its board
    normal_rows = df[df["label"] == NORMAL_CLASS]
    assert len(normal_rows) > 0
    for row in normal_rows.itertuples(index=False):
        cand = (row.crop_xmin, row.crop_ymin, row.crop_xmax, row.crop_ymax)
        for defect_box in boxes_by_image[row.image_id]:
            assert compute_iou(cand, defect_box) == 0.0

    # Verify saved patches are valid 224x224 RGB images
    for sample_path in df["patch_path"].head(10):
        with Image.open(sample_path) as im:
            assert im.size == (224, 224)
            assert im.mode == "RGB"


def test_build_patches_reproducible_with_same_seed(tmp_path: Path) -> None:
    raw_dir = _make_fake_pku_dataset(tmp_path / "raw")
    df1, _ = build_patches(raw_dir=raw_dir, out_dir=tmp_path / "run1", group_by="image", seed=7)
    df2, _ = build_patches(raw_dir=raw_dir, out_dir=tmp_path / "run2", group_by="image", seed=7)

    cols = ["patch_id", "image_id", "split", "label", "crop_xmin", "crop_ymin", "crop_xmax", "crop_ymax"]
    assert df1[cols].equals(df2[cols])

