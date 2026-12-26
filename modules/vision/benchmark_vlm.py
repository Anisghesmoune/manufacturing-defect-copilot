"""Phase 2 — Head-to-Head Benchmark: Specialized CNN vs. General-Purpose VLM (PCB AOI).

Evaluates a Vision-Language Model (default: `Qwen/Qwen3-VL-4B-Instruct`, configurable to
`Qwen/Qwen3-VL-8B-Instruct` or any Hugging Face VLM) on the exact same anti-leakage `test`
split of `inspectra/inspectra-pcb-patches-v1` used by Anis's Vision baselines:
  - Baseline V0 (ResNet18 frozen + LogReg): Macro F1 = 68.91%, ECE = 0.1118
  - EfficientNet-B0 v2 (fine-tuned + calibrated, T=0.64, tau=0.71):
    Macro F1 = 98.06%, ECE = 0.0105, Latency = ~13 ms/image on CPU (ONNX, 15.3 MB)

Example usage (Kaggle / Colab GPU):
    export HF_TOKEN=hf_xxx
    python3 modules/vision/benchmark_vlm.py --model-id Qwen/Qwen3-VL-4B-Instruct

Fast smoke-test (14 stratified test patches):
    python3 modules/vision/benchmark_vlm.py --model-id Qwen/Qwen3-VL-4B-Instruct --max-samples 14

Full benchmark with few-shot prompting and industrial corruptions:
    python3 modules/vision/benchmark_vlm.py \\
        --model-id Qwen/Qwen3-VL-4B-Instruct \\
        --mode few-shot \\
        --eval-corruptions
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import load_config  # noqa: E402
from modules.vision.src.data.build_patches import CLASS_ALIAS_MAP  # noqa: E402
from modules.vision.src.data.dataset import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_IDX,
    HF_SPLIT_MAP,
)
from modules.vision.src.evaluate import (  # noqa: E402
    PERTURBATION_MODES,
    apply_perturbation,
)
from modules.vision.src.train_baseline import (  # noqa: E402
    compute_ece,
    save_confusion_matrix_plot,
)

logger = logging.getLogger("inspectra.benchmark_vlm")

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
CORRUPTION_ONLY_MODES: tuple[str, ...] = tuple(m for m in PERTURBATION_MODES if m != "clean")

# Documented Vision baselines from Phase 1 (same anti-leakage test split by template board)
BASELINE_REFERENCES: dict[str, dict[str, Any]] = {
    "resnet18_v0": {
        "display_name": "Baseline V0 (ResNet18 frozen + LogReg)",
        "architecture": "Frozen ResNet18 + LogisticRegression",
        "deployment": "PyTorch / scikit-learn",
        "f1_macro": 0.6891,
        "ece": 0.1118,
        "latency_ms": None,
        "vram_gb": None,
        "artifact_size_mb": 44.7,
    },
    "efficientnet_b0_v2": {
        "display_name": "EfficientNet-B0 v2 (Fine-tuned + Calibrated)",
        "architecture": "EfficientNet-B0 v2 (T=0.64, τ=0.71)",
        "deployment": "ONNX Runtime CPU (15.3 MB, no PyTorch)",
        "f1_macro": 0.9806,
        "ece": 0.0105,
        "latency_ms": 13.0,
        "vram_gb": 0.0,
        "artifact_size_mb": 15.3,
        "robustness_f1_lighting_blur_range": "97.1%–97.8%",
        "robustness_f1_sensor_noise": 0.9678,
    },
}

CLASS_DESCRIPTIONS: dict[str, str] = {
    "missing_hole": "Circular or annular copper pad missing its drilled center plated through-hole.",
    "mouse_bite": "Small semicircular notch, bite, or indentation eroded into the edge of a copper trace.",
    "normal_ok": "Defect-free PCB region with clean, intact copper traces, pads, and drilled holes.",
    "open_circuit": "Broken or interrupted copper trace with a visible gap severing electrical continuity.",
    "short": "Unwanted copper bridge connecting two adjacent traces or pads causing an electrical short.",
    "spur": "Thin, sharp copper protrusion extending from a trace edge without bridging to another conductor.",
    "spurious_copper": "Isolated stray speck, island, or residue of copper left on bare substrate away from traces.",
}


@dataclass(frozen=True)
class SampleRecord:
    """Single RGB PCB patch and ground-truth label from the dataset split."""

    patch_id: str
    image: Image.Image
    label_idx: int
    label_name: str


@dataclass(frozen=True)
class ParsedVLMPrediction:
    """Structured result parsed from a raw VLM text response."""

    predicted_class: str
    predicted_idx: int
    confidence: float
    parse_failed: bool
    parse_method: str
    raw_response: str


def get_default_hf_dataset_id() -> str:
    """Reads the canonical PCB patches Hugging Face dataset ID from configs/config.yaml."""
    try:
        cfg = load_config()
        repo_id = cfg.get("huggingface", {}).get("datasets", {}).get("pcb_patches")
        if isinstance(repo_id, str) and repo_id.strip():
            return repo_id.strip()
    except Exception:  # pragma: no cover - defensive fallback if config unavailable
        pass
    return "inspectra/inspectra-pcb-patches-v1"


# ==============================================================================
# 1. PROMPT CONSTRUCTION (ZERO-SHOT & FEW-SHOT)
# ==============================================================================
def build_system_prompt() -> str:
    """Builds the AOI system prompt listing exact class names and JSON schema."""
    class_lines = "\n".join(
        f'- "{cls_name}": {CLASS_DESCRIPTIONS[cls_name]}' for cls_name in CLASS_NAMES
    )
    allowed = ", ".join(f'"{c}"' for c in CLASS_NAMES)
    return (
        "You are an industrial Automated Optical Inspection (AOI) vision system for Printed Circuit Boards (PCBs).\n"
        "Classify each 224x224 PCB image patch into EXACTLY ONE of the following 7 classes:\n"
        f"{class_lines}\n\n"
        f"Allowed `predicted_class` values: [{allowed}].\n"
        "Respond ONLY with a valid JSON object matching this exact schema (no markdown fences, no extra text):\n"
        '{"predicted_class": "<class_name>", "confidence": <float between 0.0 and 1.0>}'
    )


def build_query_prompt(is_few_shot: bool = False) -> str:
    """Builds the user classification instruction attached to the target PCB patch."""
    prefix = "Now inspect this target PCB patch and classify it." if is_few_shot else "Inspect this PCB patch and classify it."
    allowed = " | ".join(CLASS_NAMES)
    return (
        f"{prefix}\n"
        f"Choose one class from: {allowed}.\n"
        'Return strict JSON only: {"predicted_class": "<class_name>", "confidence": <float between 0.0 and 1.0>}'
    )


def build_vlm_messages(
    target_image: Image.Image,
    mode: str = "zero-shot",
    few_shot_examples: Sequence[SampleRecord] | None = None,
) -> list[dict[str, Any]]:
    """Constructs multimodal chat messages compatible with Qwen3-VL `AutoProcessor`."""
    if mode not in {"zero-shot", "few-shot"}:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'zero-shot' or 'few-shot'.")

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": build_system_prompt()}],
        }
    ]

    user_content: list[dict[str, Any]] = []
    if mode == "few-shot" and few_shot_examples:
        user_content.append(
            {
                "type": "text",
                "text": "Reference examples from verified PCB boards (1 per class):",
            }
        )
        for idx, ex in enumerate(few_shot_examples, start=1):
            example_json = json.dumps(
                {"predicted_class": ex.label_name, "confidence": 0.99}
            )
            user_content.append({"type": "image", "image": ex.image})
            user_content.append(
                {
                    "type": "text",
                    "text": f"Reference {idx} ground-truth output: {example_json}",
                }
            )

    user_content.append({"type": "image", "image": target_image})
    user_content.append(
        {
            "type": "text",
            "text": build_query_prompt(is_few_shot=(mode == "few-shot" and bool(few_shot_examples))),
        }
    )

    messages.append({"role": "user", "content": user_content})
    return messages


# ==============================================================================
# 2. ROBUST JSON PARSER WITH REGEX FALLBACK
# ==============================================================================
def _normalize_class_candidate(raw_value: Any) -> str | None:
    """Maps a candidate class string to one of the 7 canonical CLASS_NAMES, or None."""
    if not isinstance(raw_value, str):
        return None
    cleaned = re.sub(r"[\s\-]+", "_", raw_value.strip().lower()).strip("\"'`.,;:")
    if cleaned in CLASS_TO_IDX:
        return cleaned
    if cleaned in CLASS_ALIAS_MAP and CLASS_ALIAS_MAP[cleaned] in CLASS_TO_IDX:
        return CLASS_ALIAS_MAP[cleaned]
    return None


def _coerce_confidence(raw_value: Any, default: float = 0.5) -> float:
    """Parses and clamps a confidence score into [0.0, 1.0]."""
    if raw_value is None or isinstance(raw_value, bool):
        return default
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        if not math.isfinite(val):
            return 0.0
        return float(min(1.0, max(0.0, val)))
    if isinstance(raw_value, str):
        txt = raw_value.strip()
        is_pct = txt.endswith("%")
        if is_pct:
            txt = txt[:-1].strip()
        try:
            val = float(txt)
        except ValueError:
            return default
        if not math.isfinite(val):
            return 0.0
        if is_pct:
            val /= 100.0
        return float(min(1.0, max(0.0, val)))
    return default


def _strip_thinking_blocks(text: str) -> str:
    """Strips optional `<think>...</think>` reasoning blocks before extracting answers."""
    without_closed = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in without_closed.lower():
        without_unclosed = re.sub(r"<think>.*$", "", without_closed, flags=re.DOTALL | re.IGNORECASE)
        if without_unclosed.strip():
            return without_unclosed.strip()
    return without_closed.strip()


def _extract_json_candidates(text: str) -> list[tuple[str, str]]:
    """Extracts candidate JSON strings and their extraction method tag."""
    candidates: list[tuple[str, str]] = []
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append((stripped, "strict_json"))

    fenced_matches = re.findall(
        r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE
    )
    for match in fenced_matches:
        candidates.append((match.strip(), "fenced_json"))

    # Balanced-brace scan for `{ ... }` substrings embedded in prose
    start_indices = [m.start() for m in re.finditer(r"\{", text)]
    for start in start_indices:
        depth = 0
        for pos in range(start, len(text)):
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = text[start : pos + 1].strip()
                    method = "strict_json" if snippet == stripped else "embedded_json"
                    candidates.append((snippet, method))
                    break
    return candidates


def parse_vlm_json_response(
    raw_text: str,
    fallback_class: str = "normal_ok",
) -> ParsedVLMPrediction:
    """Parses VLM output into `(predicted_class, confidence)` with regex & safe fallback.

    Never raises on malformed outputs. When neither JSON parsing nor regex extraction yields
    a valid class in `CLASS_NAMES`, marks `parse_failed=True` and maps to `fallback_class`
    with `confidence=0.0`.
    """
    if fallback_class not in CLASS_TO_IDX:
        raise ValueError(f"Invalid fallback_class '{fallback_class}'. Must be in {CLASS_NAMES}.")

    raw_str = raw_text if isinstance(raw_text, str) else str(raw_text or "")
    cleaned = _strip_thinking_blocks(raw_str)

    if cleaned:
        # Step 1: Try strict / fenced / embedded JSON parsing
        for candidate, method in _extract_json_candidates(cleaned):
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue

            raw_cls = (
                payload.get("predicted_class")
                or payload.get("class")
                or payload.get("defect_class")
                or payload.get("label")
            )
            norm_cls = _normalize_class_candidate(raw_cls)
            if norm_cls is not None:
                conf = _coerce_confidence(payload.get("confidence", 0.5), default=0.5)
                return ParsedVLMPrediction(
                    predicted_class=norm_cls,
                    predicted_idx=CLASS_TO_IDX[norm_cls],
                    confidence=conf,
                    parse_failed=False,
                    parse_method=method,
                    raw_response=raw_str,
                )

        # Step 2: Regex fallback for quasi-JSON (single quotes, trailing commas, unquoted values)
        cls_key_match = re.search(
            r"""["']?(?:predicted_class|defect_class|class|label)["']?\s*[:=]\s*["']?([a-zA-Z_\-\s]+?)["']?(?:\s*[,}\n]|$)""",
            cleaned,
            flags=re.IGNORECASE,
        )
        norm_cls = _normalize_class_candidate(cls_key_match.group(1)) if cls_key_match else None

        if norm_cls is None:
            # Look for an explicit exact class identifier (longest names first so `spurious_copper` beats `spur`)
            ordered_names = sorted(
                list(CLASS_NAMES) + list(CLASS_ALIAS_MAP.keys()),
                key=len,
                reverse=True,
            )
            pattern = r"\b(" + "|".join(re.escape(name) for name in ordered_names) + r")\b"
            token_matches = re.findall(pattern, cleaned.lower())
            unique_norm = []
            for tok in token_matches:
                mapped = _normalize_class_candidate(tok)
                if mapped and mapped not in unique_norm:
                    unique_norm.append(mapped)
            # Accept unambiguous single class match in non-JSON prose
            if len(unique_norm) == 1:
                norm_cls = unique_norm[0]

        if norm_cls is not None:
            conf_match = re.search(
                r"""["']?confidence["']?\s*[:=]\s*["']?([+-]?\d+(?:\.\d+)?%?)["']?""",
                cleaned,
                flags=re.IGNORECASE,
            )
            conf = _coerce_confidence(conf_match.group(1), default=0.5) if conf_match else 0.5
            return ParsedVLMPrediction(
                predicted_class=norm_cls,
                predicted_idx=CLASS_TO_IDX[norm_cls],
                confidence=conf,
                parse_failed=False,
                parse_method="regex_fallback",
                raw_response=raw_str,
            )

    logger.warning("Unparseable VLM response (falling back to '%s'): %r", fallback_class, raw_str[:180])
    return ParsedVLMPrediction(
        predicted_class=fallback_class,
        predicted_idx=CLASS_TO_IDX[fallback_class],
        confidence=0.0,
        parse_failed=True,
        parse_method="fallback",
        raw_response=raw_str,
    )


# ==============================================================================
# 3. DATASET LOADING (HUGGING FACE HUB & LOCAL MANIFEST)
# ==============================================================================
def _stratified_subsample(
    samples: list[SampleRecord],
    max_samples: int,
    seed: int = 42,
) -> list[SampleRecord]:
    """Selects `max_samples` deterministically while preserving class coverage."""
    if max_samples <= 0:
        raise ValueError("`max_samples` must be a positive integer.")
    if max_samples >= len(samples):
        return list(samples)

    rng = random.Random(seed)
    by_class: dict[int, list[SampleRecord]] = defaultdict(list)
    for rec in samples:
        by_class[rec.label_idx].append(rec)

    for cls_idx in sorted(by_class):
        rng.shuffle(by_class[cls_idx])

    selected: list[SampleRecord] = []
    active_classes = sorted(by_class.keys())
    round_idx = 0
    while len(selected) < max_samples:
        progressed = False
        for cls_idx in active_classes:
            bucket = by_class[cls_idx]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
        round_idx += 1
    return selected


def load_pcb_split_samples(
    split: str = "test",
    hf_repo: str | None = None,
    manifest_path: str | Path | None = None,
    max_samples: int | None = None,
    seed: int = 42,
    hf_token: str | None = None,
    image_size: int = 224,
) -> list[SampleRecord]:
    """Loads RGB PIL patches and ground-truth labels for `split` (`train`, `val`, or `test`)."""
    records: list[SampleRecord] = []

    if manifest_path is not None:
        manifest_p = Path(manifest_path)
        norm_split = "val" if split == "validation" else split
        df = pd.read_csv(manifest_p)
        sub = df[df["split"] == norm_split].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"No rows found for split='{norm_split}' in {manifest_p}")

        manifest_dir = manifest_p.parent
        for idx, row in sub.iterrows():
            img_path = Path(str(row["patch_path"]))
            if not img_path.exists() and "rel_path" in row.index:
                img_path = manifest_dir / str(row["rel_path"])
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                if rgb.size != (image_size, image_size):
                    rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
            label_name = str(row["label"])
            label_idx = CLASS_TO_IDX[label_name]
            patch_id = str(row.get("patch_id", f"{norm_split}_{idx:04d}"))
            records.append(
                SampleRecord(
                    patch_id=patch_id,
                    image=rgb,
                    label_idx=label_idx,
                    label_name=label_name,
                )
            )
    else:
        from datasets import load_dataset  # type: ignore[import-not-found]

        repo_id = hf_repo or get_default_hf_dataset_id()
        token = hf_token or os.getenv("HF_TOKEN")
        hf_split = HF_SPLIT_MAP.get(split, split)
        ds = load_dataset(repo_id, split=hf_split, token=token)
        label_feature = ds.features.get("label") if hasattr(ds, "features") else None

        for idx in range(len(ds)):
            item = ds[int(idx)]
            rgb = item["image"].convert("RGB")
            if rgb.size != (image_size, image_size):
                rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)

            raw_label = item["label"]
            if str(raw_label) in CLASS_TO_IDX:
                label_name = str(raw_label)
            elif isinstance(raw_label, int) and hasattr(label_feature, "int2str"):
                label_name = str(label_feature.int2str(raw_label))
            else:
                raise ValueError(f"Unknown PCB label '{raw_label}' at index {idx} in {repo_id}:{hf_split}")

            label_idx = CLASS_TO_IDX[label_name]
            patch_id = str(item.get("patch_id", f"{hf_split}_{idx:04d}"))
            records.append(
                SampleRecord(
                    patch_id=patch_id,
                    image=rgb,
                    label_idx=label_idx,
                    label_name=label_name,
                )
            )

    if max_samples is not None:
        records = _stratified_subsample(records, max_samples=max_samples, seed=seed)
    return records


def select_few_shot_examples(
    train_samples: Sequence[SampleRecord],
    shots_per_class: int = 1,
    seed: int = 42,
) -> list[SampleRecord]:
    """Selects `shots_per_class` deterministic reference patches per class from `train`."""
    rng = random.Random(seed)
    by_class: dict[str, list[SampleRecord]] = defaultdict(list)
    for sample in train_samples:
        by_class[sample.label_name].append(sample)

    examples: list[SampleRecord] = []
    for cls_name in CLASS_NAMES:
        candidates = list(by_class.get(cls_name, []))
        if not candidates:
            logger.warning("No train examples found for class '%s' in few-shot selection.", cls_name)
            continue
        rng.shuffle(candidates)
        examples.extend(candidates[:shots_per_class])
    return examples


# ==============================================================================
# 4. HUGGING FACE VLM INFERENCE WRAPPER (`Qwen3-VL-4B-Instruct` / `8B`)
# ==============================================================================
class QwenVLMPredictor:
    """Hugging Face Vision-Language inference wrapper for Qwen3-VL / AutoModelForImageTextToText."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        dtype: str = "auto",
        max_new_tokens: int = 128,
        hf_token: str | None = None,
    ) -> None:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoProcessor  # type: ignore[import-not-found]

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        token = hf_token or os.getenv("HF_TOKEN")

        resolved_dtype = self._resolve_torch_dtype(dtype)
        self.dtype_str = str(resolved_dtype).replace("torch.", "")

        logger.info("Loading processor & VLM '%s' (dtype=%s, device_map='auto')...", model_id, self.dtype_str)
        self.processor = AutoProcessor.from_pretrained(model_id, token=token)
        self.model = self._load_model(model_id=model_id, torch_dtype=resolved_dtype, token=token)
        self.model.eval()
        self._torch = torch

    @staticmethod
    def _resolve_torch_dtype(dtype_name: str) -> Any:
        import torch  # type: ignore[import-not-found]

        if dtype_name == "bfloat16":
            return torch.bfloat16
        if dtype_name == "float16":
            return torch.float16
        if dtype_name == "float32":
            return torch.float32
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32

    @staticmethod
    def _load_model(model_id: str, torch_dtype: Any, token: str | None) -> Any:
        import transformers  # type: ignore[import-not-found]

        loader_cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
        if loader_cls is None or "qwen3-vl" not in model_id.lower():
            loader_cls = getattr(
                transformers,
                "AutoModelForImageTextToText",
                getattr(transformers, "AutoModelForVision2Seq", None),
            )
        if loader_cls is None:
            raise RuntimeError("No compatible VLM AutoModel class found in installed `transformers`.")

        try:
            return loader_cls.from_pretrained(
                model_id,
                dtype=torch_dtype,
                device_map="auto",
                token=token,
            )
        except TypeError:
            return loader_cls.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                device_map="auto",
                token=token,
            )

    def _prepare_inputs(self, messages: list[dict[str, Any]]) -> Any:
        """Prepares tokenized multimodal tensors across `transformers` versions."""
        try:
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        except (TypeError, ValueError):
            prompt_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            try:
                from qwen_vl_utils import process_vision_info  # type: ignore[import-not-found]

                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(
                    text=[prompt_text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
            except ImportError:
                images = [
                    block["image"]
                    for msg in messages
                    for block in msg.get("content", [])
                    if isinstance(block, dict) and block.get("type") == "image"
                ]
                inputs = self.processor(
                    text=[prompt_text],
                    images=images or None,
                    padding=True,
                    return_tensors="pt",
                )

        if hasattr(inputs, "pop"):
            inputs.pop("token_type_ids", None)
        return inputs.to(self.model.device)

    def generate_raw(
        self,
        image: Image.Image,
        mode: str = "zero-shot",
        few_shot_examples: Sequence[SampleRecord] | None = None,
    ) -> str:
        """Runs deterministic greedy VLM generation for a single PCB patch."""
        messages = build_vlm_messages(image, mode=mode, few_shot_examples=few_shot_examples)
        inputs = self._prepare_inputs(messages)

        with self._torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        decoded = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return decoded[0].strip() if decoded else ""


# ==============================================================================
# 5. METRICS, ECE & HEAD-TO-HEAD EVALUATION
# ==============================================================================
def predictions_to_prob_matrix(
    y_pred: np.ndarray,
    confidences: np.ndarray,
    num_classes: int = len(CLASS_NAMES),
) -> np.ndarray:
    """Builds an `(N, C)` probability matrix where top-1 confidence > 1/C."""
    n = len(y_pred)
    probs = np.zeros((n, num_classes), dtype=np.float64)
    if n == 0:
        return probs

    clipped = np.clip(confidences.astype(np.float64), 0.0, 1.0)
    remainder = (1.0 - clipped) / max(1, num_classes - 1)
    probs[:] = remainder[:, None]
    probs[np.arange(n), y_pred] = clipped
    return probs


def compute_vlm_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Computes Expected Calibration Error using the exact 10-bin formula from `calibrate.py`.

    Delegates directly to `compute_ece(y_true, probs)` whenever all top-1 confidences
    exceed `1 / num_classes`, and applies the identical binning formula on `(y_pred, confidences)`
    when low/zero confidences (e.g., 0.0 fallback on parse errors) are present so top-1 class
    assignments and 0.0 confidences are preserved without argmax distortion.
    """
    n = len(y_true)
    if n == 0:
        return 0.0

    clipped = np.clip(confidences.astype(np.float64), 0.0, 1.0)
    uniform_floor = 1.0 / len(CLASS_NAMES)
    if bool(np.all(clipped > uniform_floor)):
        probs = predictions_to_prob_matrix(y_pred, clipped, num_classes=len(CLASS_NAMES))
        return float(compute_ece(y_true, probs, n_bins=n_bins))

    accuracies = (y_pred == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (clipped >= low) & (clipped <= high)
        else:
            mask = (clipped > low) & (clipped <= high)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(clipped[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
) -> dict[str, Any]:
    """Computes Macro F1, per-class Precision/Recall/F1, 7x7 Confusion Matrix, and ECE."""
    num_classes = len(CLASS_NAMES)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    if len(y_true) > 0:
        np.add.at(cm, (y_true, y_pred), 1)

    per_class: dict[str, dict[str, Any]] = {}
    precisions = np.zeros(num_classes, dtype=np.float64)
    recalls = np.zeros(num_classes, dtype=np.float64)
    f1s = np.zeros(num_classes, dtype=np.float64)
    supports = cm.sum(axis=1)
    pred_totals = cm.sum(axis=0)

    for idx, cls_name in enumerate(CLASS_NAMES):
        tp = float(cm[idx, idx])
        prec = tp / float(pred_totals[idx]) if pred_totals[idx] > 0 else 0.0
        rec = tp / float(supports[idx]) if supports[idx] > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        precisions[idx] = prec
        recalls[idx] = rec
        f1s[idx] = f1
        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(supports[idx]),
        }

    if len(y_true) > 0:
        present = np.unique(np.concatenate([y_true, y_pred]))
        accuracy = float((y_true == y_pred).mean())
        prec_macro = float(precisions[present].mean())
        rec_macro = float(recalls[present].mean())
        f1_macro = float(f1s[present].mean())
    else:
        accuracy = 0.0
        prec_macro = 0.0
        rec_macro = 0.0
        f1_macro = 0.0

    ece = compute_vlm_ece(y_true=y_true, y_pred=y_pred, confidences=confidences, n_bins=10)
    return {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "ece": round(ece, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def summarize_split_predictions(
    samples: Sequence[SampleRecord],
    predictions: Sequence[ParsedVLMPrediction],
    latencies_ms: Sequence[float],
    peak_vram_bytes: int = 0,
    device_name: str = "cpu",
) -> dict[str, Any]:
    """Aggregates classification metrics, parse failure statistics, latency, and VRAM."""
    if len(samples) != len(predictions) or len(samples) != len(latencies_ms):
        raise ValueError("`samples`, `predictions`, and `latencies_ms` must have equal length.")

    y_true = np.array([s.label_idx for s in samples], dtype=np.int64)
    y_pred = np.array([p.predicted_idx for p in predictions], dtype=np.int64)
    confidences = np.array([p.confidence for p in predictions], dtype=np.float64)

    cls_metrics = compute_classification_metrics(y_true=y_true, y_pred=y_pred, confidences=confidences)

    total = len(predictions)
    failures = [
        {
            "patch_id": samples[i].patch_id,
            "true_class": samples[i].label_name,
            "fallback_class": predictions[i].predicted_class,
            "raw_response_excerpt": predictions[i].raw_response[:200],
        }
        for i in range(total)
        if predictions[i].parse_failed
    ]
    fail_count = len(failures)
    fail_rate = (fail_count / total) if total > 0 else 0.0
    method_counts = dict(Counter(p.parse_method for p in predictions))

    lat_arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1, dtype=np.float64)
    avg_lat = float(lat_arr.mean()) if latencies_ms else 0.0
    med_lat = float(np.median(lat_arr)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(lat_arr, 95)) if latencies_ms else 0.0
    throughput = (1000.0 / avg_lat) if avg_lat > 0.0 else 0.0

    peak_mb = peak_vram_bytes / (1024.0**2)
    peak_gb = peak_vram_bytes / (1024.0**3)

    return {
        **cls_metrics,
        "latency": {
            "avg_ms_per_image": round(avg_lat, 2),
            "median_ms_per_image": round(med_lat, 2),
            "p95_ms_per_image": round(p95_lat, 2),
            "throughput_img_per_sec": round(throughput, 3),
        },
        "vram": {
            "device": device_name,
            "peak_vram_mb": round(peak_mb, 2),
            "peak_vram_gb": round(peak_gb, 3),
        },
        "parsing": {
            "total_samples": total,
            "parse_failures": fail_count,
            "parse_failure_rate": round(fail_rate, 4),
            "parse_failure_rate_pct": round(fail_rate * 100.0, 2),
            "method_counts": method_counts,
            "sample_failures": failures[:10],
        },
    }


def _detect_cuda_helpers() -> tuple[bool, str, Callable[[], None], Callable[[], None], Callable[[], int]]:
    """Returns CUDA availability, device name, sync, reset_peak_memory, and max_memory callables."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            return (
                True,
                dev_name,
                torch.cuda.synchronize,
                torch.cuda.reset_peak_memory_stats,
                torch.cuda.max_memory_allocated,
            )
    except ImportError:
        pass
    return (False, "cpu", lambda: None, lambda: None, lambda: 0)


def evaluate_samples_with_generate_fn(
    samples: Sequence[SampleRecord],
    generate_fn: Callable[[Image.Image, str, Sequence[SampleRecord] | None], str],
    mode: str = "zero-shot",
    few_shot_examples: Sequence[SampleRecord] | None = None,
    fallback_class: str = "normal_ok",
    perturbation_mode: str = "clean",
    seed: int = 42,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Evaluates a list of PCB samples using `generate_fn`, measuring synced latency and VRAM."""
    _, device_name, sync_fn, reset_vram_fn, max_vram_fn = _detect_cuda_helpers()

    reset_vram_fn()
    sync_fn()

    iterator: Iterable[tuple[int, SampleRecord]]
    if show_progress:
        try:
            from tqdm import tqdm  # type: ignore[import-not-found]

            iterator = tqdm(
                list(enumerate(samples)),
                desc=f"VLM [{mode} | {perturbation_mode}]",
                unit="img",
            )
        except ImportError:  # pragma: no cover
            iterator = enumerate(samples)
    else:
        iterator = enumerate(samples)

    predictions: list[ParsedVLMPrediction] = []
    latencies_ms: list[float] = []

    for idx, sample in iterator:
        eval_img = (
            sample.image
            if perturbation_mode == "clean"
            else apply_perturbation(sample.image, mode=perturbation_mode, seed=seed + idx)
        )

        sync_fn()
        t0 = time.perf_counter()
        raw_output = generate_fn(eval_img, mode, few_shot_examples)
        sync_fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        parsed = parse_vlm_json_response(raw_output, fallback_class=fallback_class)
        predictions.append(parsed)
        latencies_ms.append(elapsed_ms)

    peak_vram_bytes = int(max_vram_fn())
    return summarize_split_predictions(
        samples=samples,
        predictions=predictions,
        latencies_ms=latencies_ms,
        peak_vram_bytes=peak_vram_bytes,
        device_name=device_name,
    )



# ==============================================================================
# 6. BENCHMARK ARTIFACTS (PLOTS, JSON, MARKDOWN REPORT)
# ==============================================================================
def save_comparison_chart(
    vlm_summary: dict[str, Any],
    out_path: Path,
    vlm_label: str = "Qwen3-VL-4B",
    cnn_baseline: dict[str, Any] | None = None,
) -> Path:
    """Saves a 3-panel side-by-side bar chart comparing EfficientNet-B0 v2 vs VLM."""
    import matplotlib.pyplot as plt

    cnn = cnn_baseline or BASELINE_REFERENCES["efficientnet_b0_v2"]
    cnn_label = "EfficientNet-B0 v2\n(Calibrated ONNX)"

    cnn_f1_pct = float(cnn["f1_macro"]) * 100.0
    vlm_f1_pct = float(vlm_summary["f1_macro"]) * 100.0

    cnn_ece = float(cnn["ece"])
    vlm_ece = float(vlm_summary["ece"])

    cnn_lat = max(0.1, float(cnn["latency_ms"]))
    vlm_lat = max(0.1, float(vlm_summary["latency"]["avg_ms_per_image"]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))
    colors = ["#1b7837", "#2166ac"]
    models = [cnn_label, vlm_label]
    x = np.arange(len(models))

    # Panel 1: Macro F1 (%)
    f1_vals = [cnn_f1_pct, vlm_f1_pct]
    bars_f1 = axes[0].bar(x, f1_vals, width=0.52, color=colors)
    axes[0].set_title("Test Macro F1 (%) ↑", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Macro F1 (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=9)
    axes[0].set_ylim(0.0, 112.0)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars_f1, f1_vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    # Panel 2: Expected Calibration Error (ECE)
    ece_vals = [cnn_ece, vlm_ece]
    max_ece = max(max(ece_vals) * 1.25, 0.05)
    bars_ece = axes[1].bar(x, ece_vals, width=0.52, color=colors)
    axes[1].set_title("Calibration Error (ECE) ↓", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("ECE (10 bins)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=9)
    axes[1].set_ylim(0.0, max_ece)
    axes[1].grid(axis="y", alpha=0.3)
    for bar, val in zip(bars_ece, ece_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max_ece * 0.03,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    # Panel 3: Inference Latency (ms/image, log scale)
    lat_vals = [cnn_lat, vlm_lat]
    bars_lat = axes[2].bar(x, lat_vals, width=0.52, color=colors)
    axes[2].set_yscale("log")
    axes[2].set_title("Inference Latency (ms/img, log) ↓", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Latency (ms / image) [log scale]")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models, fontsize=9)
    axes[2].set_ylim(min(lat_vals) * 0.4, max(lat_vals) * 3.5)
    axes[2].grid(axis="y", which="both", alpha=0.3)
    for bar, val in zip(bars_lat, lat_vals):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.18,
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.suptitle(
        f"Industrial PCB Defect Inspection — Specialized CNN vs. {vlm_label.replace(chr(10), ' ')}",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_markdown_report(report_data: dict[str, Any], out_path: Path) -> Path:
    """Generates `reports/cnn_vs_vlm_benchmark.md` with head-to-head comparison and conclusion."""
    meta = report_data["model_metadata"]
    clean = report_data["clean_test"]
    corruptions: dict[str, dict[str, Any]] = report_data.get("corruptions", {})
    baselines = report_data.get("baselines", BASELINE_REFERENCES)

    v0 = baselines["resnet18_v0"]
    cnn = baselines["efficientnet_b0_v2"]

    model_id = meta["model_id"]
    short_vlm = model_id.split("/")[-1]
    mode = meta["mode"]

    vlm_f1_pct = clean["f1_macro"] * 100.0
    cnn_f1_pct = cnn["f1_macro"] * 100.0
    v0_f1_pct = v0["f1_macro"] * 100.0
    f1_delta_pts = cnn_f1_pct - vlm_f1_pct

    vlm_ece = clean["ece"]
    cnn_ece = cnn["ece"]
    vlm_lat = clean["latency"]["avg_ms_per_image"]
    cnn_lat = cnn["latency_ms"]
    speedup = (vlm_lat / cnn_lat) if (cnn_lat and vlm_lat > 0) else 0.0
    vlm_vram_gb = clean["vram"]["peak_vram_gb"]
    parse_fail_pct = clean["parsing"]["parse_failure_rate_pct"]

    lines: list[str] = [
        "# Phase 2 Benchmark — Specialized CNN vs. General-Purpose VLM (PCB Inspection)",
        "",
        "## 1. Benchmark Scope & Reproducibility",
        f"- **Dataset:** `{meta['dataset']}` (`{meta['split']}` split — strict anti-leakage grouping by template board)",
        f"- **Evaluated Samples:** `{meta['num_samples']}` patches (`224×224` RGB, 7 classes: 6 PCB defects + `normal_ok`)",
        f"- **Evaluated VLM:** `{model_id}` (`mode={mode}`, `dtype={meta['dtype']}`, `seed={meta['seed']}`)",
        f"- **Hardware Device:** `{clean['vram']['device']}` (Peak VRAM: `{vlm_vram_gb:.2f} GB` / `{clean['vram']['peak_vram_mb']:.0f} MB`)",
        "",
        "## 2. Head-to-Head Comparison (Same PCB Test Split)",
        "",
        "| Model | Architecture & Deployment | Test Macro F1 ↑ | Test ECE ↓ | Avg Latency ↓ | Peak GPU VRAM ↓ | JSON Parse Failure ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| **Baseline V0** | {v0['architecture']} | `{v0_f1_pct:.2f}%` | `{v0['ece']:.4f}` | — | — | `0.00%` (native) |"
        ),
        (
            f"| **EfficientNet-B0 v2** | {cnn['architecture']} — {cnn['deployment']} | "
            f"**`{cnn_f1_pct:.2f}%`** | **`{cnn_ece:.4f}`** | **`~{cnn_lat:.0f} ms/img`** *(CPU)* | **`0.00 GB`** *(CPU)* | **`0.00%`** *(native)* |"
        ),
        (
            f"| **{short_vlm}** *({mode})* | Hugging Face VLM (`{meta['dtype']}`) | "
            f"`{vlm_f1_pct:.2f}%` | `{vlm_ece:.4f}` | `{vlm_lat:.1f} ms/img` | `{vlm_vram_gb:.2f} GB` | `{parse_fail_pct:.2f}%` |"
        ),
        "",
        "## 3. VLM Per-Class Breakdown (`test`)",
        "",
        "| PCB Class | Precision | Recall | F1-Score | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for cls_name in CLASS_NAMES:
        row = clean["per_class"][cls_name]
        lines.append(
            f"| `{cls_name}` | `{row['precision']:.4f}` | `{row['recall']:.4f}` | `{row['f1']:.4f}` | `{row['support']}` |"
        )

    if corruptions:
        lines.extend(
            [
                "",
                "## 4. Industrial Robustness Under Factory Corruptions",
                "",
                "| Corruption Scenario | EfficientNet-B0 v2 Macro F1 | VLM Macro F1 | VLM ECE | VLM Parse Failure |",
                "| :--- | :---: | :---: | :---: | :---: |",
                f"| `clean` | `98.06%` | `{vlm_f1_pct:.2f}%` | `{vlm_ece:.4f}` | `{parse_fail_pct:.2f}%` |",
            ]
        )
        cnn_rob_ref = {
            "low_light": "97.1%–97.8%",
            "overexposed": "97.1%–97.8%",
            "gaussian_blur": "97.1%–97.8%",
            "sensor_noise": "96.78%",
        }
        for mode_name, c_res in corruptions.items():
            lines.append(
                f"| `{mode_name}` | `{cnn_rob_ref.get(mode_name, '—')}` | "
                f"`{c_res['f1_macro'] * 100.0:.2f}%` | `{c_res['ece']:.4f}` | "
                f"`{c_res['parsing']['parse_failure_rate_pct']:.2f}%` |"
            )

    section_num = 5 if corruptions else 4
    accuracy_phrase = (
        f"outperforms `{short_vlm}` ({mode}) by **{f1_delta_pts:+.2f} percentage points** in Macro F1 "
        f"(`{cnn_f1_pct:.2f}%` vs. `{vlm_f1_pct:.2f}%`)"
        if f1_delta_pts >= 0
        else f"trails `{short_vlm}` ({mode}) by **{abs(f1_delta_pts):.2f} percentage points** in Macro F1 "
        f"(`{cnn_f1_pct:.2f}%` vs. `{vlm_f1_pct:.2f}%`)"
    )
    calibration_phrase = (
        f"achieves **{vlm_ece / max(cnn_ece, 1e-6):.1f}× lower calibration error** (`ECE = {cnn_ece:.4f}` vs. `{vlm_ece:.4f}`), "
        "enabling reliable confidence thresholding (`τ = 0.71`) for selective human review"
        if vlm_ece >= cnn_ece
        else f"records `ECE = {cnn_ece:.4f}` compared to `{vlm_ece:.4f}` for `{short_vlm}`"
    )
    latency_phrase = (
        f"runs **{speedup:.1f}× faster** (`~{cnn_lat:.0f} ms/image` on CPU via a `15.3 MB` ONNX graph vs. "
        f"`{vlm_lat:.1f} ms/image` requiring `{vlm_vram_gb:.2f} GB` GPU VRAM)"
        if speedup >= 1.0
        else f"runs at `~{cnn_lat:.0f} ms/image` on CPU (`15.3 MB` ONNX, `0 GB` GPU VRAM) vs. `{vlm_lat:.1f} ms/image` (`{vlm_vram_gb:.2f} GB` VRAM)"
    )

    lines.extend(
        [
            "",
            f"## {section_num}. Visual Artifacts",
            "- Head-to-head chart: [`cnn_vs_vlm_comparison.png`](cnn_vs_vlm_comparison.png)",
            "- VLM 7×7 confusion matrix: [`vlm_confusion_matrix.png`](vlm_confusion_matrix.png)",
            "- Raw machine-readable metrics: [`vlm_benchmark_metrics.json`](vlm_benchmark_metrics.json)",
            "",
            f"## {section_num + 1}. Engineering Conclusion",
            (
                f"On the anti-leakage PCB test split, our domain-specialized **EfficientNet-B0 v2** {accuracy_phrase}, "
                f"{calibration_phrase}, and {latency_phrase} with **0% schema parse risk** (vs. `{parse_fail_pct:.2f}%` VLM JSON parse failures). "
                "General-purpose VLMs struggle with fine-grained sub-millimeter copper topology distinctions (such as `spur` vs. `short` or "
                "`mouse_bite` vs. `open_circuit`) and verbalized confidence calibration without task-specific fine-tuning. "
                "This quantitatively validates Inspectra's modular architecture: deploy the lightweight calibrated ONNX CNN on the factory edge "
                "for deterministic, real-time Stage-1 defect detection, and reserve compact language models downstream (Stage 4) for SOP-grounded "
                "root-cause and safety report synthesis."
            ),
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def save_benchmark_artifacts(
    report_data: dict[str, Any],
    out_dir: str | Path = Path("reports"),
) -> dict[str, Path]:
    """Writes all 4 required benchmark deliverables into `out_dir` (`reports/`)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    meta = report_data["model_metadata"]
    clean = report_data["clean_test"]
    short_vlm = meta["model_id"].split("/")[-1]
    mode = meta["mode"]

    metrics_json_path = target_dir / "vlm_benchmark_metrics.json"
    with metrics_json_path.open("w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    cm_png_path = save_confusion_matrix_plot(
        cm=np.array(clean["confusion_matrix"], dtype=np.int64),
        class_names=CLASS_NAMES,
        out_path=target_dir / "vlm_confusion_matrix.png",
        title=f"{short_vlm} ({mode}) — PCB Test Confusion Matrix",
    )

    comparison_png_path = save_comparison_chart(
        vlm_summary=clean,
        out_path=target_dir / "cnn_vs_vlm_comparison.png",
        vlm_label=f"{short_vlm}\n({mode})",
        cnn_baseline=report_data.get("baselines", BASELINE_REFERENCES)["efficientnet_b0_v2"],
    )

    markdown_path = generate_markdown_report(
        report_data=report_data,
        out_path=target_dir / "cnn_vs_vlm_benchmark.md",
    )

    return {
        "metrics_json": metrics_json_path,
        "confusion_matrix_png": cm_png_path,
        "comparison_png": comparison_png_path,
        "markdown_report": markdown_path,
    }


# ==============================================================================
# 7. ORCHESTRATOR & CLI ENTRYPOINT
# ==============================================================================
def run_benchmark(
    model_id: str = DEFAULT_MODEL_ID,
    hf_repo: str | None = None,
    manifest_path: str | Path | None = None,
    split: str = "test",
    mode: str = "zero-shot",
    max_samples: int | None = None,
    max_new_tokens: int = 128,
    dtype: str = "auto",
    fallback_class: str = "normal_ok",
    eval_corruptions: bool = False,
    out_dir: str | Path = Path("reports"),
    seed: int = 42,
    hf_token: str | None = None,
    generate_fn: Callable[[Image.Image, str, Sequence[SampleRecord] | None], str] | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Runs the end-to-end VLM benchmark and writes all reports/charts to `out_dir`."""
    resolved_repo = None if manifest_path is not None else (hf_repo or get_default_hf_dataset_id())
    dataset_label = str(manifest_path) if manifest_path is not None else str(resolved_repo)

    logger.info("Loading PCB '%s' split from %s (max_samples=%s)...", split, dataset_label, max_samples)
    test_samples = load_pcb_split_samples(
        split=split,
        hf_repo=resolved_repo,
        manifest_path=manifest_path,
        max_samples=max_samples,
        seed=seed,
        hf_token=hf_token,
    )
    logger.info("Loaded %d test patches across %d classes.", len(test_samples), len(CLASS_NAMES))

    few_shot_examples: list[SampleRecord] | None = None
    if mode == "few-shot":
        logger.info("Loading 1 reference patch per class from 'train' split for few-shot prompting...")
        train_samples = load_pcb_split_samples(
            split="train",
            hf_repo=resolved_repo,
            manifest_path=manifest_path,
            max_samples=None,
            seed=seed,
            hf_token=hf_token,
        )
        few_shot_examples = select_few_shot_examples(train_samples, shots_per_class=1, seed=seed)
        logger.info("Selected %d few-shot reference patches.", len(few_shot_examples))

    resolved_dtype = dtype
    if generate_fn is None:
        predictor = QwenVLMPredictor(
            model_id=model_id,
            dtype=dtype,
            max_new_tokens=max_new_tokens,
            hf_token=hf_token,
        )
        generate_fn = predictor.generate_raw
        resolved_dtype = predictor.dtype_str

    clean_summary = evaluate_samples_with_generate_fn(
        samples=test_samples,
        generate_fn=generate_fn,
        mode=mode,
        few_shot_examples=few_shot_examples,
        fallback_class=fallback_class,
        perturbation_mode="clean",
        seed=seed,
        show_progress=show_progress,
    )

    corruption_summaries: dict[str, dict[str, Any]] = {}
    if eval_corruptions:
        for corr_mode in CORRUPTION_ONLY_MODES:
            logger.info("Evaluating VLM under industrial corruption '%s'...", corr_mode)
            corruption_summaries[corr_mode] = evaluate_samples_with_generate_fn(
                samples=test_samples,
                generate_fn=generate_fn,
                mode=mode,
                few_shot_examples=few_shot_examples,
                fallback_class=fallback_class,
                perturbation_mode=corr_mode,
                seed=seed,
                show_progress=show_progress,
            )

    report_data: dict[str, Any] = {
        "model_metadata": {
            "model_id": model_id,
            "mode": mode,
            "dtype": resolved_dtype,
            "max_new_tokens": max_new_tokens,
            "dataset": dataset_label,
            "split": split,
            "num_samples": len(test_samples),
            "max_samples": max_samples,
            "fallback_class": fallback_class,
            "eval_corruptions": eval_corruptions,
            "classes": list(CLASS_NAMES),
            "seed": seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "baselines": BASELINE_REFERENCES,
        "clean_test": clean_summary,
        "corruptions": corruption_summaries,
    }

    artifact_paths = save_benchmark_artifacts(report_data=report_data, out_dir=out_dir)

    print("\n" + "=" * 72)
    print(f"VLM BENCHMARK COMPLETE — {model_id} ({mode})")
    print("=" * 72)
    print(f"Samples Evaluated  : {len(test_samples)} ({dataset_label} [{split}])")
    print(
        f"Test Macro F1      : {clean_summary['f1_macro'] * 100.0:.2f}% "
        f"(EfficientNet-B0 v2: {BASELINE_REFERENCES['efficientnet_b0_v2']['f1_macro'] * 100.0:.2f}%)"
    )
    print(
        f"Test ECE (10-bin)  : {clean_summary['ece']:.4f} "
        f"(EfficientNet-B0 v2: {BASELINE_REFERENCES['efficientnet_b0_v2']['ece']:.4f})"
    )
    print(
        f"Avg Latency        : {clean_summary['latency']['avg_ms_per_image']:.1f} ms/image "
        f"(EfficientNet-B0 v2 ONNX CPU: ~13.0 ms/image)"
    )
    print(f"Peak GPU VRAM      : {clean_summary['vram']['peak_vram_gb']:.2f} GB ({clean_summary['vram']['device']})")
    print(
        f"JSON Parse Failure : {clean_summary['parsing']['parse_failure_rate_pct']:.2f}% "
        f"({clean_summary['parsing']['parse_failures']}/{len(test_samples)})"
    )
    print("-" * 72)
    for label, path in artifact_paths.items():
        print(f"  {label:<22}: {path}")
    print("=" * 72)

    return report_data


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses CLI options for `modules/vision/benchmark_vlm.py`."""
    parser = argparse.ArgumentParser(
        description="Benchmark a general-purpose VLM (Qwen3-VL) against Inspectra's calibrated PCB CNN."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face VLM model ID (default: {DEFAULT_MODEL_ID}, e.g. Qwen/Qwen3-VL-8B-Instruct).",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Private Hugging Face dataset ID (defaults to configs/config.yaml: inspectra/inspectra-pcb-patches-v1).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to a local manifest.csv (overrides --hf-repo when set).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "validation", "test"],
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="zero-shot",
        choices=["zero-shot", "few-shot"],
        help="Prompting mode: zero-shot (default) or few-shot (1 train patch per class).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on evaluated samples (stratified across classes) for fast smoke-testing.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum generated tokens per image response (default: 128).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Model floating-point precision (default: auto -> bfloat16 on L4/A100, float16 on T4).",
    )
    parser.add_argument(
        "--fallback-class",
        type=str,
        default="normal_ok",
        choices=list(CLASS_NAMES),
        help="Fallback class assigned when a VLM response cannot be parsed (default: normal_ok).",
    )
    parser.add_argument(
        "--eval-corruptions",
        action="store_true",
        help="Also evaluate VLM on industrial corruptions (low_light, overexposed, gaussian_blur, sensor_noise).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports"),
        help="Output directory for benchmark JSON, charts, and Markdown report (default: reports).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible subsampling, few-shot selection, and sensor noise.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    run_benchmark(
        model_id=args.model_id,
        hf_repo=args.hf_repo,
        manifest_path=args.manifest,
        split=args.split,
        mode=args.mode,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        dtype=args.dtype,
        fallback_class=args.fallback_class,
        eval_corruptions=args.eval_corruptions,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
