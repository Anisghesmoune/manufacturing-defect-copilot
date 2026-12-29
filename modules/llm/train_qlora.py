"""Phase 4 (T2.4) — 4-Bit QLoRA Fine-Tuning CLI for Module 4 (LLM Report Generator).

Fine-tunes `Qwen/Qwen2.5-3B-Instruct` (or configurable `--model-id`) on the anti-leakage
`train` (315) and `val` (63) splits of `inspectra/inspectra-llm-reports-v1` using 4-bit NF4
quantization (`bitsandbytes`), `peft` LoRA adapters, and `trl.SFTTrainer` with assistant-only
completion loss masking.

Outputs:
  - Trained LoRA adapter & tokenizer: `models_artifacts/llm/qlora_adapter/`
  - Training & validation loss log:   `reports/llm_qlora_training_log.json`
  - Training & validation loss plot:  `reports/llm_qlora_loss_curve.png`
  - Optional private HF Hub push:     `inspectra/inspectra-llm-qlora` (`--push-to-hub`)
  - Optional merged FP16 checkpoint:  `models_artifacts/llm/merged/` (`--merge-and-save`)

Usage (Kaggle / Colab T4 or L4 GPU):
    export HF_TOKEN=hf_xxx
    python3 modules/llm/train_qlora.py \\
        --model-id Qwen/Qwen2.5-3B-Instruct \\
        --push-to-hub \\
        --hub-repo inspectra/inspectra-llm-qlora
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import inspect
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.llm.eval import (  # noqa: E402
    DEFAULT_BASE_MODEL_ID,
    DEFAULT_HF_DATASET_ID,
    load_eval_records,
    resolve_compute_dtype,
)

logger = logging.getLogger("inspectra.train_qlora")

DEFAULT_HUB_MODEL_REPO = "inspectra/inspectra-llm-qlora"
DEFAULT_ADAPTER_DIR = Path("models_artifacts/llm/qlora_adapter")
DEFAULT_MERGED_DIR = Path("models_artifacts/llm/merged")
DEFAULT_TRAINING_LOG_JSON = Path("reports/llm_qlora_training_log.json")
DEFAULT_LOSS_PLOT_PNG = Path("reports/llm_qlora_loss_curve.png")
DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class FallbackLoraConfig:
    """CPU-only fallback spec mirroring `peft.LoraConfig` when `peft` is not installed locally."""

    r: int
    lora_alpha: int
    lora_dropout: float
    bias: str
    task_type: str
    target_modules: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ==============================================================================
# 1. MODULAR CONFIG & DATASET HELPERS (CPU-TESTABLE)
# ==============================================================================
def parse_target_modules(raw_modules: str | Sequence[str]) -> list[str]:
    """Parses a comma-separated string or sequence of linear projection names into a clean list."""
    if isinstance(raw_modules, str):
        items = [m.strip() for m in raw_modules.split(",") if m.strip()]
    else:
        items = [str(m).strip() for m in raw_modules if str(m).strip()]
    if not items:
        raise ValueError("`target_modules` must specify at least one linear module name.")
    return items


def build_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: str | Sequence[str] = DEFAULT_TARGET_MODULES,
    bias: str = "none",
    task_type: str = "CAUSAL_LM",
) -> Any:
    """Constructs `peft.LoraConfig` (or `FallbackLoraConfig` in lightweight CPU test envs)."""
    modules_list = parse_target_modules(target_modules)
    try:
        from peft import LoraConfig  # type: ignore[import-not-found]

        return LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=bias,
            task_type=task_type,
            target_modules=modules_list,
        )
    except ImportError:
        return FallbackLoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=bias,
            task_type=task_type,
            target_modules=modules_list,
        )


def build_bnb_4bit_config(compute_dtype: Any) -> Any:
    """Constructs 4-bit NF4 double-quantization `BitsAndBytesConfig`."""
    from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def convert_messages_to_prompt_completion(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Splits 3-turn `messages` into conversational `prompt` + `completion` for assistant-only loss."""
    formatted: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        messages = rec.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"Record at index {idx} is missing valid `messages` array.")
        if messages[-1].get("role") != "assistant":
            raise ValueError(f"Record at index {idx} must end with an 'assistant' message.")

        prompt_msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in messages[:-1]
        ]
        completion_msgs = [
            {"role": "assistant", "content": str(messages[-1]["content"])}
        ]
        formatted.append({"prompt": prompt_msgs, "completion": completion_msgs})
    return formatted


def convert_messages_to_chat_text(
    records: Sequence[dict[str, Any]],
    apply_template_fn: Callable[[list[dict[str, str]]], str],
) -> list[dict[str, str]]:
    """Formats `messages` into a single `text` field for legacy `trl` versions."""
    out: list[dict[str, str]] = []
    for rec in records:
        msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in rec["messages"]
        ]
        out.append({"text": apply_template_fn(msgs)})
    return out


def _collect_accepted_init_params(cls: type) -> set[str]:
    """Collects all explicit keyword parameter names across `cls` and its base classes."""
    accepted: set[str] = set()
    for base in cls.__mro__:
        init = getattr(base, "__init__", None)
        if init is None:
            continue
        try:
            sig = inspect.signature(init)
        except (TypeError, ValueError):
            continue
        for name, param in sig.parameters.items():
            if name != "self" and param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                accepted.add(name)
    return accepted


# ==============================================================================
# 2. LOSS CURVE EXTRACTION, PLOTTING & MODEL CARD
# ==============================================================================
def extract_loss_curves(
    log_history: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Extracts `(train_curve, val_curve)` points from Hugging Face `trainer.state.log_history`."""
    train_points: list[dict[str, float]] = []
    val_points: list[dict[str, float]] = []

    for entry in log_history:
        step = float(entry.get("step", 0))
        epoch = float(entry.get("epoch", 0.0))
        if "loss" in entry and "eval_loss" not in entry:
            train_points.append(
                {
                    "step": step,
                    "epoch": round(epoch, 4),
                    "loss": round(float(entry["loss"]), 5),
                }
            )
        if "eval_loss" in entry:
            val_points.append(
                {
                    "step": step,
                    "epoch": round(epoch, 4),
                    "eval_loss": round(float(entry["eval_loss"]), 5),
                }
            )
    return train_points, val_points


def save_loss_curve_plot(
    log_history: Sequence[dict[str, Any]],
    out_path: Path,
    model_id: str = DEFAULT_BASE_MODEL_ID,
) -> Path:
    """Plots QLoRA training and validation loss curves into `reports/llm_qlora_loss_curve.png`."""
    import matplotlib.pyplot as plt

    train_pts, val_pts = extract_loss_curves(log_history)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))

    if train_pts:
        ax.plot(
            [p["step"] for p in train_pts],
            [p["loss"] for p in train_pts],
            marker="o",
            markersize=4,
            linewidth=1.8,
            color="#2b8cbe",
            label="Train Loss (Assistant Completion)",
        )

    if val_pts:
        val_steps = [p["step"] for p in val_pts]
        val_losses = [p["eval_loss"] for p in val_pts]
        ax.plot(
            val_steps,
            val_losses,
            marker="s",
            markersize=5,
            linewidth=2.0,
            color="#d95f0e",
            label="Validation Loss (Unseen SOP Groups)",
        )
        best_idx = int(np.argmin(val_losses))
        ax.scatter(
            [val_steps[best_idx]],
            [val_losses[best_idx]],
            color="#1b7837",
            s=85,
            zorder=5,
            label=f"Best Checkpoint (step {int(val_steps[best_idx])}, val_loss={val_losses[best_idx]:.4f})",
        )

    ax.set_title(f"Module 4 QLoRA Fine-Tuning Loss — {model_id}", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Cross-Entropy Loss (Assistant Tokens Only)")
    ax.grid(alpha=0.3)
    if train_pts or val_pts:
        ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def build_adapter_model_card(
    model_id: str,
    hub_repo: str,
    dataset_source: str,
    hyperparams: dict[str, Any],
    best_eval_loss: float | None,
) -> str:
    """Generates a Hugging Face Model Card (`README.md`) for the trained LoRA adapter."""
    best_loss_str = f"`{best_eval_loss:.4f}`" if best_eval_loss is not None else "`N/A`"
    target_mods = ", ".join(f"`{m}`" for m in hyperparams["target_modules"])
    return (
        "---\n"
        "license: other\n"
        f"base_model: {model_id}\n"
        "library_name: peft\n"
        "tags:\n"
        "  - qlora\n"
        "  - peft\n"
        "  - pcb\n"
        "  - manufacturing\n"
        "  - rag-grounding\n"
        "  - inspectra\n"
        "---\n\n"
        f"# `{hub_repo}` — Inspectra Module 4 Grounded PCB RCA & Safety QLoRA Adapter\n\n"
        f"4-bit NF4 QLoRA adapter fine-tuned on `{model_id}` for **Inspectra (Manufacturing Defect Copilot)**.\n"
        "Synthesizes schema-locked `FinalReport` JSON responses strictly grounded in calibrated CNN outputs (`EfficientNet-B0 v2`, `τ = 0.71`), "
        "NLP shop-floor ticket classifications, and retrieved PCB/EHS SOP chunks (`[SOP-ID, Step X.Y]`).\n\n"
        "## Training Summary\n\n"
        f"- **Base Model:** `{model_id}`\n"
        f"- **Dataset:** `{dataset_source}` (`train`: `{hyperparams['train_samples']}`, `val`: `{hyperparams['val_samples']}` — strict anti-leakage SOP split)\n"
        f"- **Best Validation Loss:** {best_loss_str}\n"
        f"- **Quantization:** 4-bit `nf4` (`double_quant=True`, `compute_dtype={hyperparams['compute_dtype']}`)\n"
        f"- **LoRA Config:** `r={hyperparams['lora_r']}`, `alpha={hyperparams['lora_alpha']}`, `dropout={hyperparams['lora_dropout']}`, target modules: {target_mods}\n"
        f"- **Optimization:** `paged_adamw_8bit`, `lr={hyperparams['lr']}`, `epochs={hyperparams['epochs']}`, "
        f"`effective_batch_size={hyperparams['batch_size'] * hyperparams['grad_accum']}` (`{hyperparams['batch_size']} × {hyperparams['grad_accum']}`), "
        f"`max_seq_length={hyperparams['max_seq_length']}`\n\n"
        "## Enforced Safety & Refusal Protocols\n\n"
        "1. **Zero Unsourced Claims:** Every root-cause statement, corrective action, and safety step cites `[SOP-ID, Step X.Y]` from `rag_output.chunks`.\n"
        "2. **Empty RAG Refusal (`empty_rag`):** Outputs `citations: []`, refuses speculative diagnosis, quarantines the lot, and escalates to quality engineering.\n"
        "3. **Low Vision Confidence (`< 0.71`):** Flags mandatory human operator stereo-microscope verification prior to physical rework.\n"
        "4. **Missing Safety Guidance (`missing_safety`):** Never invents PPE/LOTO steps; explicitly declares absence of safety SOPs and refers to the site EHS manual.\n"
    )


# ==============================================================================
# 3. QLoRA TRAINING RUNNER & OPTIONAL MERGE / HF HUB UPLOAD
# ==============================================================================
def _set_seed(seed: int) -> None:
    import torch  # type: ignore[import-not-found]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_and_val_records(
    hf_dataset: str = DEFAULT_HF_DATASET_ID,
    local_dir: str | Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    seed: int = 42,
    hf_token: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Loads `train` and `val` splits from `--local-dir` or Hugging Face Hub."""
    if local_dir is not None:
        base = Path(local_dir)
        train_recs, src = load_eval_records(
            local_jsonl=base / "train.jsonl",
            max_samples=max_train_samples,
            seed=seed,
        )
        val_recs, _ = load_eval_records(
            local_jsonl=base / "val.jsonl",
            max_samples=max_val_samples,
            seed=seed,
        )
        return train_recs, val_recs, str(base)

    train_recs, train_src = load_eval_records(
        hf_dataset=hf_dataset,
        split="train",
        max_samples=max_train_samples,
        seed=seed,
        hf_token=hf_token,
    )
    val_recs, _ = load_eval_records(
        hf_dataset=hf_dataset,
        split="val",
        max_samples=max_val_samples,
        seed=seed,
        hf_token=hf_token,
    )
    dataset_label = hf_dataset if train_src.startswith(hf_dataset) else str(Path(train_src).parent)
    return train_recs, val_recs, dataset_label


def run_qlora_training(
    model_id: str = DEFAULT_BASE_MODEL_ID,
    hf_dataset: str = DEFAULT_HF_DATASET_ID,
    local_dir: str | Path | None = None,
    output_dir: str | Path = DEFAULT_ADAPTER_DIR,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 8,
    max_seq_length: int = 2048,
    warmup_ratio: float = 0.05,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: str | Sequence[str] = DEFAULT_TARGET_MODULES,
    seed: int = 42,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    log_json_path: str | Path = DEFAULT_TRAINING_LOG_JSON,
    loss_plot_path: str | Path = DEFAULT_LOSS_PLOT_PNG,
    push_to_hub: bool = False,
    hub_repo: str = DEFAULT_HUB_MODEL_REPO,
    merge_and_save: bool = False,
    merged_dir: str | Path = DEFAULT_MERGED_DIR,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Executes 4-bit QLoRA SFT training, saves adapter/plots, and optionally pushes/merges."""
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import PeftModel, prepare_model_for_kbit_training  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    import trl  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    _set_seed(seed)
    token = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None

    if push_to_hub and not token:
        raise RuntimeError("HF_TOKEN environment variable is required when --push-to-hub is enabled.")

    train_recs, val_recs, dataset_source = load_train_and_val_records(
        hf_dataset=hf_dataset,
        local_dir=local_dir,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        seed=seed,
        hf_token=token,
    )
    logger.info(
        "Loaded QLoRA splits from '%s': train=%d | val=%d",
        dataset_source,
        len(train_recs),
        len(val_recs),
    )

    compute_dtype = resolve_compute_dtype("auto")
    dtype_str = str(compute_dtype).replace("torch.", "")
    use_bf16 = bool(torch.cuda.is_available() and compute_dtype == torch.bfloat16)
    use_fp16 = bool(torch.cuda.is_available() and compute_dtype == torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = build_bnb_4bit_config(compute_dtype=compute_dtype)
    lora_config = build_lora_config(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )

    logger.info("Loading 4-bit NF4 base model '%s' (compute_dtype=%s)...", model_id, dtype_str)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            dtype=compute_dtype,
            device_map="auto",
            token=token,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype,
            device_map="auto",
            token=token,
        )

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    out_dir_p = Path(output_dir)
    ckpt_dir = out_dir_p / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    steps_per_epoch = max(1, math.ceil(len(train_recs) / max(1, batch_size * grad_accum)))
    total_steps = max(1, steps_per_epoch * epochs)
    eval_steps = max(1, steps_per_epoch // 2)
    logging_steps = max(1, min(5, eval_steps))

    sft_cfg_params = _collect_accepted_init_params(SFTConfig)
    sft_trainer_params = _collect_accepted_init_params(SFTTrainer)

    supports_prompt_completion = "completion_only_loss" in sft_cfg_params
    data_collator = None

    if supports_prompt_completion:
        logger.info("Using TRL conversational prompt-completion format (`completion_only_loss=True`).")
        train_ds = Dataset.from_list(convert_messages_to_prompt_completion(train_recs))
        val_ds = Dataset.from_list(convert_messages_to_prompt_completion(val_recs))
    else:
        logger.info("Legacy TRL detected; formatting chat template text with completion-only collator.")
        fmt_fn = lambda msgs: tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        train_ds = Dataset.from_list(convert_messages_to_chat_text(train_recs, fmt_fn))
        val_ds = Dataset.from_list(convert_messages_to_chat_text(val_recs, fmt_fn))
        collator_cls = getattr(trl, "DataCollatorForCompletionOnlyLM", None)
        sample_txt = train_ds[0]["text"]
        if collator_cls is not None and "<|im_start|>assistant\n" in sample_txt:
            data_collator = collator_cls(response_template="<|im_start|>assistant\n", tokenizer=tokenizer)

    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "logging_steps": logging_steps,
        "save_strategy": "steps",
        "save_steps": eval_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "gradient_checkpointing": True,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "seed": seed,
        "report_to": "none",
    }

    if "gradient_checkpointing_kwargs" in sft_cfg_params:
        cfg_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "warmup_ratio" in sft_cfg_params:
        cfg_kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in sft_cfg_params:
        cfg_kwargs["warmup_steps"] = max(1, round(total_steps * warmup_ratio))

    if "eval_strategy" in sft_cfg_params:
        cfg_kwargs["eval_strategy"] = "steps"
        cfg_kwargs["eval_steps"] = eval_steps
    elif "evaluation_strategy" in sft_cfg_params:
        cfg_kwargs["evaluation_strategy"] = "steps"
        cfg_kwargs["eval_steps"] = eval_steps

    if "max_length" in sft_cfg_params:
        cfg_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in sft_cfg_params:
        cfg_kwargs["max_seq_length"] = max_seq_length

    if supports_prompt_completion:
        cfg_kwargs["completion_only_loss"] = True
    elif "dataset_text_field" in sft_cfg_params:
        cfg_kwargs["dataset_text_field"] = "text"

    if "packing" in sft_cfg_params:
        cfg_kwargs["packing"] = False

    filtered_cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in sft_cfg_params}
    sft_args = SFTConfig(**filtered_cfg_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "peft_config": lora_config,
    }
    if "processing_class" in sft_trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sft_trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if data_collator is not None and "data_collator" in sft_trainer_params:
        trainer_kwargs["data_collator"] = data_collator
    if not supports_prompt_completion and "dataset_text_field" in sft_trainer_params:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in sft_trainer_params and "max_seq_length" not in filtered_cfg_kwargs and "max_length" not in filtered_cfg_kwargs:
        trainer_kwargs["max_seq_length"] = max_seq_length

    trainer = SFTTrainer(**trainer_kwargs)
    logger.info("Starting 4-bit QLoRA training (%d epochs, %d est. steps)...", epochs, total_steps)
    train_output = trainer.train()

    # Save best LoRA adapter + tokenizer cleanly into `out_dir_p`
    out_dir_p.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out_dir_p))
    tokenizer.save_pretrained(str(out_dir_p))

    log_history = list(trainer.state.log_history)
    train_curve, val_curve = extract_loss_curves(log_history)
    best_eval_loss = (
        min(p["eval_loss"] for p in val_curve)
        if val_curve
        else (float(trainer.state.best_metric) if trainer.state.best_metric is not None else None)
    )

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024.0**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    elapsed_s = round(time.perf_counter() - t0, 2)

    modules_list = parse_target_modules(target_modules)
    hyperparams = {
        "model_id": model_id,
        "dataset_source": dataset_source,
        "train_samples": len(train_recs),
        "val_samples": len(val_recs),
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_seq_length": max_seq_length,
        "warmup_ratio": warmup_ratio,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": modules_list,
        "compute_dtype": dtype_str,
        "seed": seed,
    }

    card_path = out_dir_p / "README.md"
    card_path.write_text(
        build_adapter_model_card(
            model_id=model_id,
            hub_repo=hub_repo,
            dataset_source=dataset_source,
            hyperparams=hyperparams,
            best_eval_loss=best_eval_loss,
        ),
        encoding="utf-8",
    )

    loss_png = save_loss_curve_plot(log_history=log_history, out_path=Path(loss_plot_path), model_id=model_id)

    training_summary: dict[str, Any] = {
        "hyperparams": hyperparams,
        "train_runtime_seconds": elapsed_s,
        "final_train_loss": round(float(train_output.training_loss), 5),
        "best_eval_loss": round(float(best_eval_loss), 5) if best_eval_loss is not None else None,
        "device": device_name,
        "peak_vram_gb": peak_vram_gb,
        "adapter_dir": str(out_dir_p),
        "loss_curve_png": str(loss_png),
        "train_curve": train_curve,
        "val_curve": val_curve,
        "raw_log_history": log_history,
        "pushed_to_hub": False,
        "hub_repo": hub_repo if push_to_hub else None,
        "merged_dir": None,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    if push_to_hub:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        logger.info("Uploading LoRA adapter & Model Card to private HF repo '%s'...", hub_repo)
        api = HfApi(token=token)
        api.create_repo(repo_id=hub_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir_p),
            repo_id=hub_repo,
            repo_type="model",
            ignore_patterns=["checkpoints/*", "checkpoints/**"],
            commit_message=f"Upload QLoRA PCB RCA & Safety adapter ({model_id}, best_val_loss={best_eval_loss})",
        )
        training_summary["pushed_to_hub"] = True
        logger.info("Successfully pushed LoRA adapter to https://huggingface.co/%s", hub_repo)

    if merge_and_save:
        merged_p = Path(merged_dir)
        merged_p.mkdir(parents=True, exist_ok=True)
        logger.info("Freeing 4-bit trainer VRAM and merging LoRA into FP16 base weights -> '%s'...", merged_p)
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        merge_dtype = torch.float16 if compute_dtype == torch.float16 else torch.bfloat16
        try:
            base_fp = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=merge_dtype,
                device_map="auto",
                token=token,
            )
        except TypeError:
            base_fp = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=merge_dtype,
                device_map="auto",
                token=token,
            )
        peft_wrapped = PeftModel.from_pretrained(base_fp, str(out_dir_p))
        merged_model = peft_wrapped.merge_and_unload()
        merged_model.save_pretrained(str(merged_p), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_p))
        training_summary["merged_dir"] = str(merged_p)
        logger.info("Merged model saved to '%s' (ready for GGUF conversion).", merged_p)

    log_json_p = Path(log_json_path)
    log_json_p.parent.mkdir(parents=True, exist_ok=True)
    log_json_p.write_text(json.dumps(training_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 74)
    print(f"QLoRA FINE-TUNING COMPLETE — {model_id}")
    print("=" * 74)
    print(f"Adapter Saved To    : {out_dir_p}")
    print(f"Final Train Loss    : {training_summary['final_train_loss']}")
    print(f"Best Val Loss       : {training_summary['best_eval_loss']}")
    print(f"Elapsed / Peak VRAM : {elapsed_s:.1f}s | {peak_vram_gb:.2f} GB ({device_name})")
    print(f"Training Log JSON   : {log_json_p}")
    print(f"Loss Curve PNG      : {loss_png}")
    if training_summary["pushed_to_hub"]:
        print(f"Private HF Hub Repo : https://huggingface.co/{hub_repo}")
    if training_summary["merged_dir"]:
        print(f"Merged FP16 Weights : {training_summary['merged_dir']}")
    print("=" * 74)

    return training_summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Module 4 (LLM) with 4-bit NF4 QLoRA on Inspectra's grounded PCB report dataset."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_BASE_MODEL_ID,
        help=f"Hugging Face base CausalLM ID (default: {DEFAULT_BASE_MODEL_ID}).",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_DATASET_ID,
        help=f"Private Hugging Face dataset repo ID (default: {DEFAULT_HF_DATASET_ID}).",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Optional local dataset directory containing train.jsonl & val.jsonl (e.g. data/llm_dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
        help=f"Output directory for LoRA adapter & tokenizer (default: {DEFAULT_ADAPTER_DIR}).",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3).")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate (default: 2e-4).")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size (default: 1).")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (default: 8).")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Max token sequence length (default: 2048).")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Cosine LR warmup ratio (default: 0.05).")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r (default: 16).")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha scaling (default: 32).")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout probability (default: 0.05).")
    parser.add_argument(
        "--target-modules",
        type=str,
        default=",".join(DEFAULT_TARGET_MODULES),
        help="Comma-separated linear modules for LoRA injection.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap on train samples.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional cap on val samples.")
    parser.add_argument(
        "--log-json",
        type=Path,
        default=DEFAULT_TRAINING_LOG_JSON,
        help=f"Output path for training log JSON (default: {DEFAULT_TRAINING_LOG_JSON}).",
    )
    parser.add_argument(
        "--loss-plot",
        type=Path,
        default=DEFAULT_LOSS_PLOT_PNG,
        help=f"Output path for loss curve PNG (default: {DEFAULT_LOSS_PLOT_PNG}).",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push trained LoRA adapter and Model Card to private Hugging Face Hub repo.",
    )
    parser.add_argument(
        "--hub-repo",
        type=str,
        default=DEFAULT_HUB_MODEL_REPO,
        help=f"Target private Hugging Face model repository (default: {DEFAULT_HUB_MODEL_REPO}).",
    )
    parser.add_argument(
        "--merge-and-save",
        action="store_true",
        help="Also merge LoRA weights into FP16/BF16 base model for optional GGUF conversion.",
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=DEFAULT_MERGED_DIR,
        help=f"Output directory for merged model weights (default: {DEFAULT_MERGED_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    run_qlora_training(
        model_id=args.model_id,
        hf_dataset=args.hf_dataset,
        local_dir=args.local_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_length=args.max_seq_length,
        warmup_ratio=args.warmup_ratio,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        log_json_path=args.log_json,
        loss_plot_path=args.loss_plot,
        push_to_hub=args.push_to_hub,
        hub_repo=args.hub_repo,
        merge_and_save=args.merge_and_save,
        merged_dir=args.merged_dir,
    )


if __name__ == "__main__":
    main()
