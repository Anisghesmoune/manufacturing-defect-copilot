"""Module 2 (NLP) — Partie 5 : Calibration (3 têtes), Export ONNX & Quantification INT8.

Transforme le checkpoint PyTorch `best_nlp_transformer.pt` (~1,1 Go) en artefacts
légers prêts pour le CPU local (FastAPI + `onnxruntime` + `tokenizers`, sans PyTorch) :
1. Calibration par température (`T_urgency`, `T_subsystem`, `T_failure_mode`) apprise
   strictement sur `val` (minimisation NLL) → `calibration_nlp.json`.
2. Export ONNX (`nlp_multitask.onnx`) avec axes dynamiques `(batch, seq_len)` +
   vérification de parité numérique PyTorch vs ONNX Runtime.
3. Quantification dynamique INT8 (`nlp_multitask_int8.onnx`, ~4× plus léger et ~2–3×
   plus rapide sur CPU) + vérification de cohérence des prédictions.
4. Upload privé optionnel vers `inspectra/inspectra-nlp-tickets/<subdir>`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.nlp.src.model import build_multitask_transformer
from modules.nlp.src.prepare_data import (
    FAILURE_MODE_LABELS,
    SUBSYSTEM_LABELS,
    URGENCY_LABELS,
)
from modules.nlp.src.train_baseline import load_ticket_dataframe
from modules.nlp.src.train_transformer import (
    LABEL_MAPS,
    build_torch_dataloader,
    evaluate_model,
)


def _softmax_with_temp(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / exp_vals.sum(axis=1, keepdims=True)


def _compute_nll(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    eps = 1e-12
    chosen = np.clip(probs[np.arange(len(y_true_idx)), y_true_idx], eps, 1.0)
    return float(-np.mean(np.log(chosen)))


def _compute_ece(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        if np.any(in_bin):
            ece += float(in_bin.mean()) * abs(float(correct[in_bin].mean()) - float(confidences[in_bin].mean()))
    return float(ece)


def fit_head_temperature(val_logits: np.ndarray, val_labels_idx: np.ndarray) -> float:
    """Cherche la température optimale T ∈ [0.2, 5.0] minimisant la NLL sur `val`."""
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.2, 5.0, 481):
        probs = _softmax_with_temp(val_logits, float(t))
        nll = _compute_nll(val_labels_idx, probs)
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def calibrate_three_heads(
    model: Any,
    tokenizer: Any,
    df: Any,
    max_length: int,
    device: Any,
) -> dict[str, Any]:
    """Calibre les 3 têtes (`urgency`, `subsystem`, `failure_mode`) sur `val` et vérifie sur `test`."""
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    val_loader = build_torch_dataloader(val_df, tokenizer, max_length=max_length, batch_size=32, shuffle=False)
    test_loader = build_torch_dataloader(test_df, tokenizer, max_length=max_length, batch_size=32, shuffle=False)

    val_res = evaluate_model(model, val_loader, device)
    test_res = evaluate_model(model, test_loader, device)

    temperatures: dict[str, float] = {}
    ece_report: dict[str, dict[str, float]] = {}

    for head in ("urgency", "subsystem", "failure_mode"):
        lmap = LABEL_MAPS[head]
        y_val = np.array([lmap[lbl] for lbl in val_res["trues"][head]], dtype=np.int64)
        y_test = np.array([lmap[lbl] for lbl in test_res["trues"][head]], dtype=np.int64)

        val_logits = val_res["logits"][head]
        test_logits = test_res["logits"][head]

        t_opt = fit_head_temperature(val_logits, y_val)
        ece_before = _compute_ece(y_test, _softmax_with_temp(test_logits, 1.0))
        ece_after = _compute_ece(y_test, _softmax_with_temp(test_logits, t_opt))

        temperatures[head] = t_opt
        ece_report[head] = {
            "temperature": t_opt,
            "test_ece_before": round(ece_before, 4),
            "test_ece_after": round(ece_after, 4),
            "test_f1_macro": test_res["targets"][head]["f1_macro"],
        }
        print(
            f"[Calibration NLP] {head:13s} | T={t_opt:.4f} | "
            f"Test ECE: {ece_before:.4f} -> {ece_after:.4f} | Test F1={test_res['targets'][head]['f1_macro']:.4f}"
        )

    return {
        "temperatures": temperatures,
        "max_length": max_length,
        "labels": {
            "urgency": list(URGENCY_LABELS),
            "subsystem": list(SUBSYSTEM_LABELS),
            "failure_mode": list(FAILURE_MODE_LABELS),
        },
        "test_report": ece_report,
    }


def export_nlp_to_onnx(
    checkpoint_path: Path,
    out_dir: Path,
    hf_repo: str | None = None,
    manifest_path: str | None = None,
    opset: int = 17,
    quantize_int8: bool = True,
    keep_fp32: bool = False,
    push_to_hub: str | None = None,
    hub_subdir: str = "xlm_roberta_v2",
) -> Path:
    import torch  # type: ignore[import-not-found]
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_name = str(ckpt.get("model_name", "xlm-roberta-base"))
    max_length = int(ckpt.get("max_length", 128))
    dropout = float(ckpt.get("dropout", 0.2))

    # Charge le tokenizer sauvegardé à côté du checkpoint ou depuis Hugging Face
    local_tok_dir = checkpoint_path.parent / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(local_tok_dir) if local_tok_dir.exists() else model_name)
    tokenizer_out = out_dir / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_out))

    model = build_multitask_transformer(model_name=model_name, dropout=dropout, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # 1) Calibration température sur val (si dataset fourni)
    if hf_repo or manifest_path:
        model.to(device)
        df = load_ticket_dataframe(manifest_path=manifest_path, hf_repo=hf_repo)
        cal_payload = calibrate_three_heads(model, tokenizer, df, max_length=max_length, device=device)
        cal_payload["model_name"] = model_name
        (out_dir / "calibration_nlp.json").write_text(
            json.dumps(cal_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        model.to("cpu")
        model.eval()

    # 2) Export ONNX FP32 sur CPU
    sample_enc = tokenizer(
        "Foret cassé sur CNC-03 : trous manquants, arrêt ligne immédiat.",
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    dummy_ids = sample_enc["input_ids"]
    dummy_mask = sample_enc["attention_mask"]

    fp32_path = out_dir / "nlp_multitask.onnx"
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits_urgency", "logits_subsystem", "logits_failure_mode"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits_urgency": {0: "batch"},
            "logits_subsystem": {0: "batch"},
            "logits_failure_mode": {0: "batch"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, (dummy_ids, dummy_mask), str(fp32_path), **export_kwargs)
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX NLP] Export FP32 réussi : {fp32_path} ({fp32_mb:.1f} Mo)")

    final_onnx_path = fp32_path

    # 3) Parité numérique + quantification dynamique INT8 (4× plus léger pour CPU local)
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        with torch.no_grad():
            t_u, t_s, t_f = model(dummy_ids, dummy_mask)
            torch_outs = [t_u.numpy(), t_s.numpy(), t_f.numpy()]

        sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        ort_inputs = {
            "input_ids": dummy_ids.numpy().astype(np.int64),
            "attention_mask": dummy_mask.numpy().astype(np.int64),
        }
        onnx_outs = sess.run(None, ort_inputs)
        max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(torch_outs, onnx_outs))
        print(f"[ONNX NLP] Parité numérique FP32 vérifiée : max |PyTorch - ONNX| = {max_diff:.2e}")
        if max_diff > 1e-2:
            raise AssertionError(f"Écart numérique trop grand PyTorch vs ONNX : {max_diff}")

        if quantize_int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]

            int8_path = out_dir / "nlp_multitask_int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QInt8,
            )
            int8_mb = int8_path.stat().st_size / (1024 * 1024)
            print(f"[ONNX NLP] Quantification INT8 réussie : {int8_path} ({int8_mb:.1f} Mo, ÷{fp32_mb / max(int8_mb, 1):.1f})")

            # Vérifie que les classes gagnantes INT8 correspondent au FP32 sur l'exemple
            sess_q = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
            q_outs = sess_q.run(None, ort_inputs)
            for name, o_fp, o_q in zip(("urgency", "subsystem", "failure_mode"), onnx_outs, q_outs):
                print(f"  - Parité argmax INT8 ({name:12s}) : FP32={int(o_fp.argmax())} | INT8={int(o_q.argmax())}")

            final_onnx_path = int8_path
            if not keep_fp32 and fp32_path.exists():
                fp32_path.unlink()
    except ImportError:
        print("[ONNX NLP] onnxruntime non installé ici — quantification INT8 ignorée (installe `pip install onnxruntime`).")

    # 4) Upload privé vers Hugging Face Hub (uniquement les fichiers d'inférence légers)
    if push_to_hub:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi(token=os.getenv("HF_TOKEN"))
        api.create_repo(repo_id=push_to_hub, repo_type="model", private=True, exist_ok=True)
        for rel in (final_onnx_path.name, "calibration_nlp.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"):
            fpath = out_dir / rel
            if fpath.exists():
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=f"{hub_subdir}/{rel}",
                    repo_id=push_to_hub,
                    repo_type="model",
                    commit_message=f"Upload NLP ONNX inference artifact {rel}",
                )
        print(f"[HF Hub] Artefacts ONNX NLP sauvegardés dans {push_to_hub}/{hub_subdir}")

    return final_onnx_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibre et exporte le Transformer NLP multi-têtes en ONNX (INT8).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--hf_repo", type=str, default=None, help="Ex: inspectra/inspectra-pcb-tickets-v1")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no_quantize_int8", action="store_true")
    parser.add_argument("--keep_fp32", action="store_true")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Ex: inspectra/inspectra-nlp-tickets")
    parser.add_argument("--hub_subdir", type=str, default="xlm_roberta_v2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_nlp_to_onnx(
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        hf_repo=args.hf_repo,
        manifest_path=args.manifest,
        opset=args.opset,
        quantize_int8=not args.no_quantize_int8,
        keep_fp32=args.keep_fp32,
        push_to_hub=args.push_to_hub,
        hub_subdir=args.hub_subdir,
    )


if __name__ == "__main__":
    main()

