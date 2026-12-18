"""Étape 6 (Partie 2) — Explicabilité visuelle par Grad-CAM (pure PyTorch + NumPy).

Plomberie prête : hooks PyTorch sur la dernière couche convolutionnelle, superposition
de la carte de chaleur sur le patch PCB, mode image unique et mode galerie (succès + erreurs).

À COMPLÉTER PAR TOI (Mode Coach) :
  - TODO : `compute_gradcam_heatmap(activations, gradients)` (~6 lignes NumPy)

Vérifie ton code en local en 1 seconde avec :
    pytest tests/test_gradcam.py -v
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.vision.src.calibrate import softmax_with_temperature  # noqa: E402
from modules.vision.src.data.dataset import (  # noqa: E402
    IDX_TO_CLASS,
    build_datasets,
    build_transforms,
)
from modules.vision.src.model import get_gradcam_target_layer, load_checkpoint  # noqa: E402


# ==============================================================================
# TODO — CŒUR DE GRAD-CAM (à coder toi-même : ~6 lignes NumPy !)
# ==============================================================================
def compute_gradcam_heatmap(activations: np.ndarray, gradients: np.ndarray) -> np.ndarray:
    """Calcule une carte de chaleur Grad-CAM normalisée dans [0, 1] à partir de (A, G).

    Args:
        activations: tableau NumPy de forme (C, H, W) — sorties de la dernière couche conv
                     (ex. (1280, 7, 7) sur EfficientNet-B0).
        gradients:   tableau NumPy de forme (C, H, W) — gradients du logit cible par rapport
                     à ces activations.

    Returns:
        cam: tableau NumPy 2D de forme (H, W) avec des valeurs dans [0.0, 1.0].

    Indices (formule exacte de Selvaraju et al., 2017) :
        1. Poids d'importance de chaque canal (moyenne spatiale sur H et W, axes 1 et 2) :
           weights = gradients.mean(axis=(1, 2))               # forme (C,)
        2. Combinaison pondérée des cartes d'activation :
           cam = (weights[:, None, None] * activations).sum(axis=0)  # forme (H, W)
        3. ReLU (on ne garde que les contributions positives) :
           cam = np.maximum(cam, 0.0)
        4. Normalisation dans [0, 1] (attention au cas cam.max() == 0 !) :
           max_val = float(cam.max())
           if max_val > 0.0:
               cam = cam / max_val
        5. return cam.astype(np.float32)
    """
    if activations.shape != gradients.shape or activations.ndim != 3:
        raise ValueError(f"Attendu deux tableaux 3D (C, H, W) de même forme, reçu {activations.shape} et {gradients.shape}")

    weights=gradients.mean(axis=(1,2))

    cam=(weights[:,None,None]*activations).sum(axis=0)
    cam=np.maximum(cam,0.0)
    max_val=float(cam.max())
    if max_val > 0.0:
               cam = cam / max_val
    return cam.astype(np.float32)


# ==============================================================================
# PLOMBERIE PRÊTE (hooks PyTorch, superposition couleur, galerie succès/erreurs)
# ==============================================================================
class GradCAMExtractor:
    """Capture automatiquement les activations (forward) et gradients (backward) de la cible."""

    def __init__(self, model: Any, model_name: str) -> None:
        self.model = model
        self.target_layer = get_gradcam_target_layer(model, model_name)
        self._activations: Any = None
        self._gradients: Any = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module: Any, _inputs: Any, output: Any) -> None:
        self._activations = output.detach()

    def _save_gradients(self, _module: Any, _grad_input: Any, grad_output: Any) -> None:
        self._gradients = grad_output[0].detach()

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: Any,
        target_class: int | None = None,
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        """Calcule la prédiction calibrée et la carte de chaleur Grad-CAM (H_feat, W_feat)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        logits_np = logits.detach().cpu().numpy()
        probs = softmax_with_temperature(logits_np, temperature=temperature)[0]
        pred_idx = int(probs.argmax())
        cls_idx = pred_idx if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        acts = self._activations[0].cpu().numpy()
        grads = self._gradients[0].cpu().numpy()
        cam = compute_gradcam_heatmap(acts, grads)

        return {
            "pred_idx": pred_idx,
            "pred_class": IDX_TO_CLASS[pred_idx],
            "confidence": float(probs[pred_idx]),
            "target_idx": cls_idx,
            "heatmap": cam,
        }


def overlay_heatmap_on_image(
    rgb_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Superpose la carte de chaleur (0..1) redimensionnée sur l'image PCB RGB."""
    import matplotlib

    base = rgb_image.convert("RGB")
    w, h = base.size

    cam_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    cam_resized = np.asarray(
        Image.fromarray(cam_uint8).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    colored = (matplotlib.colormaps["jet"](cam_resized)[..., :3] * 255.0).astype(np.float32)
    base_arr = np.asarray(base, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base_arr + alpha * colored, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended)


def generate_single_gradcam(
    checkpoint_path: Path,
    image_path: Path,
    out_path: Path,
    calibration_path: Path | None = None,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    temperature = 1.0
    if calibration_path and calibration_path.exists():
        temperature = float(json.loads(calibration_path.read_text(encoding="utf-8")).get("temperature", 1.0))

    transform = build_transforms("test", image_size=int(ckpt.get("image_size", 224)), use_augmentation=False)
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
    tensor = transform(rgb).unsqueeze(0).to(device)

    extractor = GradCAMExtractor(model, ckpt["model_name"])
    try:
        res = extractor.generate(tensor, temperature=temperature)
    finally:
        extractor.close()

    overlay = overlay_heatmap_on_image(rgb, res["heatmap"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(out_path)
    print(f"[Grad-CAM] Prédit: {res['pred_class']} ({res['confidence']:.1%}) -> {out_path}")
    return res


def generate_test_gallery(
    checkpoint_path: Path,
    manifest_path: Path | None,
    hf_repo: str | None,
    out_dir: Path,
    calibration_path: Path | None = None,
    max_errors: int = 8,
) -> tuple[Path, Path | None]:
    """Génère 2 planches Grad-CAM sur `test` : (1) 1 succès par classe (7), (2) erreurs du modèle."""
    import matplotlib.pyplot as plt
    import torch  # type: ignore[import-not-found]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    temperature = 1.0
    if calibration_path and calibration_path.exists():
        temperature = float(json.loads(calibration_path.read_text(encoding="utf-8")).get("temperature", 1.0))

    raw_test_ds = build_datasets(
        manifest_path=manifest_path,
        hf_repo=hf_repo,
        image_size=int(ckpt.get("image_size", 224)),
        augment_train=False,
    )["test"]
    transform = build_transforms("test", image_size=int(ckpt.get("image_size", 224)), use_augmentation=False)
    # On retire temporairement la transform pour récupérer l'image PIL brute en parallèle
    raw_test_ds.transform = None

    extractor = GradCAMExtractor(model, ckpt["model_name"])
    correct_by_class: dict[str, tuple[Image.Image, Image.Image, str]] = {}
    errors: list[tuple[Image.Image, Image.Image, str]] = []

    try:
        for idx in range(len(raw_test_ds)):
            rgb, true_idx = raw_test_ds[idx]
            true_cls = IDX_TO_CLASS[true_idx]
            need_correct = true_cls not in correct_by_class
            need_error = len(errors) < max_errors
            if not need_correct and not need_error and len(correct_by_class) == len(IDX_TO_CLASS):
                break

            tensor = transform(rgb).unsqueeze(0).to(device)
            res = extractor.generate(tensor, temperature=temperature)
            is_correct = res["pred_idx"] == true_idx

            if is_correct and need_correct:
                overlay = overlay_heatmap_on_image(rgb, res["heatmap"])
                title = f"Vrai: {true_cls}\nPrédit: {res['pred_class']} ({res['confidence']:.1%})"
                correct_by_class[true_cls] = (rgb, overlay, title)
            elif not is_correct and need_error:
                overlay = overlay_heatmap_on_image(rgb, res["heatmap"])
                title = f"ERREUR | Vrai: {true_cls}\nPrédit: {res['pred_class']} ({res['confidence']:.1%})"
                errors.append((rgb, overlay, title))
    finally:
        extractor.close()

    out_dir.mkdir(parents=True, exist_ok=True)

    # Planche 1 : 7 classes (image brute vs Grad-CAM côte à côte)
    n_ok = len(correct_by_class)
    fig, axes = plt.subplots(n_ok, 2, figsize=(6.2, n_ok * 2.5))
    for r, cls_name in enumerate(sorted(correct_by_class.keys())):
        rgb, overlay, title = correct_by_class[cls_name]
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"Patch PCB ({cls_name})", fontsize=9)
        axes[r, 0].axis("off")
        axes[r, 1].imshow(overlay)
        axes[r, 1].set_title(title, fontsize=8.5)
        axes[r, 1].axis("off")
    plt.suptitle(f"Grad-CAM — Prédictions correctes ({ckpt['model_name']}, Test)", fontsize=11)
    plt.tight_layout()
    ok_path = out_dir / f"gradcam_correct_{ckpt['model_name']}.png"
    plt.savefig(ok_path, dpi=140)
    plt.close(fig)
    print(f"[Grad-CAM] Planche succès sauvegardée : {ok_path}")

    # Planche 2 : Erreurs du modèle sur Test
    err_path: Path | None = None
    if errors:
        n_err = len(errors)
        fig, axes = plt.subplots(n_err, 2, figsize=(6.5, n_err * 2.5))
        if n_err == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, (rgb, overlay, title) in enumerate(errors):
            axes[r, 0].imshow(rgb)
            axes[r, 0].set_title("Patch PCB original", fontsize=9)
            axes[r, 0].axis("off")
            axes[r, 1].imshow(overlay)
            axes[r, 1].set_title(title, fontsize=8.5, color="darkred")
            axes[r, 1].axis("off")
        plt.suptitle(f"Grad-CAM — Analyse des erreurs ({ckpt['model_name']}, Test)", fontsize=11)
        plt.tight_layout()
        err_path = out_dir / f"gradcam_errors_{ckpt['model_name']}.png"
        plt.savefig(err_path, dpi=140)
        plt.close(fig)
        print(f"[Grad-CAM] Planche erreurs sauvegardée : {err_path} ({n_err} erreurs)")

    return ok_path, err_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM overlays for PCB CNN.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=None, help="Chemin optionnel vers calibration.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, help="Mode image unique : chemin vers 1 patch PCB")
    mode.add_argument("--hf_repo", type=str, help="Mode galerie Test depuis Hugging Face Hub")
    mode.add_argument("--manifest", type=Path, help="Mode galerie Test depuis manifest.csv")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/gradcam"))
    parser.add_argument("--max_errors", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image:
        generate_single_gradcam(
            checkpoint_path=args.checkpoint,
            image_path=args.image,
            out_path=args.out_dir / f"{args.image.stem}_gradcam.png",
            calibration_path=args.calibration,
        )
    else:
        generate_test_gallery(
            checkpoint_path=args.checkpoint,
            manifest_path=args.manifest,
            hf_repo=args.hf_repo,
            out_dir=args.out_dir,
            calibration_path=args.calibration,
            max_errors=args.max_errors,
        )


if __name__ == "__main__":
    main()
