"""Unit tests for Vision dataset utilities and Baseline V0 metrics/plots."""

from pathlib import Path
import pickle

import numpy as np
from PIL import Image

from core.schemas import PCBDefectClass
from modules.vision.src.data.dataset import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    PCBPatchManifestDataset,
    RandomGaussianNoise,
    RandomOrthogonalRotation,
)
from modules.vision.src.train_baseline import (
    compute_ece,
    save_confusion_matrix_plot,
)


def test_class_mapping_matches_core_schema() -> None:
    schema_classes = tuple(sorted(c.value for c in PCBDefectClass if c is not PCBDefectClass.MISSING_HOLE))
    assert CLASS_NAMES == schema_classes
    assert len(CLASS_TO_IDX) == 7
    for name, idx in CLASS_TO_IDX.items():
        assert IDX_TO_CLASS[idx] == name


def test_random_orthogonal_rotation_is_picklable_and_keeps_shape() -> None:
    rot = RandomOrthogonalRotation()
    restored = pickle.loads(pickle.dumps(rot))
    im = Image.new("RGB", (224, 224), color=(10, 120, 40))
    out = restored(im)
    assert out.size == (224, 224)


def test_random_gaussian_noise_is_picklable_and_applies_noise() -> None:
    im = Image.new("RGB", (64, 64), color=(100, 120, 100))
    noop = pickle.loads(pickle.dumps(RandomGaussianNoise(p=0.0)))
    assert np.array_equal(np.asarray(noop(im)), np.asarray(im))

    noisy_tf = pickle.loads(pickle.dumps(RandomGaussianNoise(p=1.0, sigma_range=(10.0, 15.0))))
    out = noisy_tf(im)
    assert out.size == (64, 64)
    assert out.mode == "RGB"
    assert np.abs(np.asarray(out, dtype=np.float32) - np.asarray(im, dtype=np.float32)).mean() > 3.0


def test_manifest_dataset_loads_images_and_indices(tmp_path: Path) -> None:
    img_path = tmp_path / "train" / "short" / "sample_01.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (224, 224), color=(50, 180, 70)).save(img_path)

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "patch_id,patch_path,rel_path,image_id,template_id,group_id,split,label\n"
        f"p1,{img_path},train/short/sample_01.jpg,img1,01,01,train,short\n",
        encoding="utf-8",
    )

    ds = PCBPatchManifestDataset(manifest_path=manifest, split="train", transform=None)
    assert len(ds) == 1
    img, label_idx = ds[0]
    assert img.size == (224, 224)
    assert IDX_TO_CLASS[label_idx] == "short"


def test_compute_ece_behaves_correctly() -> None:
    y_true = np.array([0, 1, 2])
    perfect_probs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    wrong_overconfident = np.array(
        [
            [0.01, 0.99, 0.0],
            [0.99, 0.01, 0.0],
            [0.99, 0.0, 0.01],
        ]
    )
    assert compute_ece(y_true, perfect_probs) == 0.0
    assert compute_ece(y_true, wrong_overconfident) > 0.95


def test_save_confusion_matrix_plot(tmp_path: Path) -> None:
    cm = np.eye(len(CLASS_NAMES), dtype=int) * 10
    out_png = save_confusion_matrix_plot(cm, CLASS_NAMES, tmp_path / "cm.png")
    assert out_png.exists()
    with Image.open(out_png) as im:
        assert im.size[0] > 100 and im.size[1] > 100

