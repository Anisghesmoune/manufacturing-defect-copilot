"""Étape 7 — Export du CNN PyTorch (.pt) au format ONNX (.onnx) pour inférence locale rapide.

Avantage : en production / sur ton PC local, le service FastAPI utilise `onnxruntime` (~15 Mo)
au lieu d'installer PyTorch (~2 Go), avec une latence CPU ~20-40 ms/image.

Exemple sur Kaggle :
    python3 modules/vision/src/export_onnx.py \
        --checkpoint /kaggle/working/runs_v2/efficientnet_b0/best_efficientnet_b0.pt \
        --out_path /kaggle/working/runs_v2/efficientnet_b0/efficientnet_b0.onnx
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.vision.src.model import load_checkpoint  # noqa: E402


def export_to_onnx(checkpoint_path: Path, out_path: Path, opset: int = 17) -> Path:
    import torch  # type: ignore[import-not-found]

    model, ckpt = load_checkpoint(checkpoint_path, device="cpu")
    model.eval()

    image_size = int(ckpt.get("image_size", 224))
    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
        "opset_version": opset,
        "do_constant_folding": True,
    }
    # Évite la dépendance `onnxscript` sur PyTorch >= 2.5
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, (dummy_input,), str(out_path), **export_kwargs)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX] Export réussi : {out_path} ({size_mb:.2f} Mo)")

    # Vérification numérique automatique PyTorch vs ONNX Runtime (si onnxruntime est installé)
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        with torch.no_grad():
            torch_out = model(dummy_input).numpy()
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        onnx_out = sess.run(["logits"], {"input": dummy_input.numpy()})[0]
        max_diff = float(np.max(np.abs(torch_out - onnx_out)))
        print(f"[ONNX] Parité numérique vérifiée : max |PyTorch - ONNX| = {max_diff:.2e}")
        if max_diff > 1e-3:
            raise AssertionError(f"Écart trop grand entre PyTorch et ONNX : {max_diff}")
    except ImportError:
        print("[ONNX] onnxruntime non installé ici — parité non vérifiée (OK sur CPU local ensuite).")

    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained PCB CNN checkpoint (.pt) to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out_path", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_to_onnx(checkpoint_path=args.checkpoint, out_path=args.out_path, opset=args.opset)


if __name__ == "__main__":
    main()

