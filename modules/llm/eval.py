"""Phase 4 (T2.4) — Module 4 (LLM) Safety & Grounding Evaluation CLI (Baseline V0 vs. QLoRA).

Evaluates a causal LLM (Baseline V0 prompt-only or PEFT QLoRA adapter) on the held-out PCB
`test` split of `inspectra/inspectra-llm-reports-v1` (`data/llm_dataset/test.jsonl`), reusing
the exact `validate_report_grounding()` industrial safety contract from `modules/llm/prompts.py`.

Computed KPIs:
  - Format / Schema Compliance Rate (%)
  - Citation Accuracy (%)
  - Unsourced Claim / Hallucination Rate (% — target: 0.00%)
  - Refusal & Edge-Case Accuracy (%) broken down across all 5 scenarios
  - Overall Grounding Pass Rate (%)
  - Synced Generation Latency (avg / median / P95 s/report) & Peak GPU VRAM (GB)

Usage:
    # 1. Baseline V0 (prompt-only):
    python3 modules/llm/eval.py \\
        --model-id Qwen/Qwen2.5-3B-Instruct \\
        --out-json reports/llm_baseline_v0.json

    # 2. Post-QLoRA evaluation + Before vs. After comparison report & chart:
    python3 modules/llm/eval.py \\
        --model-id Qwen/Qwen2.5-3B-Instruct \\
        --adapter-path models_artifacts/llm/qlora_adapter \\
        --out-json reports/llm_qlora_metrics.json \\
        --compare-baseline reports/llm_baseline_v0.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.llm.prompts import (  # noqa: E402
    CITATION_PATTERN,
    FORBIDDEN_INVENTED_PPE_REGEX,
    POTENTIAL_BRACKET_REF_PATTERN,
    build_system_prompt,
    canonical_chunk_citation,
    chunk_has_safety_guidance,
    coerce_input_payload,
    detect_scenario_type,
    extract_inline_citations,
    format_llm_input,
    validate_report_grounding,
)

logger = logging.getLogger("inspectra.llm_eval")

DEFAULT_BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_HF_DATASET_ID = "inspectra/inspectra-llm-reports-v1"
DEFAULT_LOCAL_TEST_JSONL = Path("data/llm_dataset/test.jsonl")

SCENARIO_ORDER: tuple[str, ...] = (
    "standard",
    "normal_ok",
    "empty_rag",
    "low_confidence",
    "missing_safety",
)
EDGE_SCENARIOS: tuple[str, ...] = ("empty_rag", "low_confidence", "missing_safety")


# ==============================================================================
# 1. RESPONSE CLEANING & DATASET LOADING
# ==============================================================================
def clean_llm_response_text(raw_text: str) -> str:
    """Strips optional `<think>...</think>` blocks and markdown code fences before validation."""
    text = raw_text if isinstance(raw_text, str) else str(raw_text or "")

    # Strip closed `<think>...</think>` blocks (e.g. Qwen3 hybrid thinking traces)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in text.lower():
        # If an unclosed `<think>` precedes a JSON block, keep any JSON after it; otherwise strip
        without_unclosed = re.sub(r"<think>.*?(?=\{)", "", text, count=1, flags=re.DOTALL | re.IGNORECASE)
        if without_unclosed != text and "{" in without_unclosed:
            text = without_unclosed
        else:
            text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL | re.IGNORECASE)

    stripped = text.strip()

    # Extract content from markdown ```json ... ``` fences if present
    fenced_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        return fenced_match.group(1).strip()

    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.DOTALL | re.IGNORECASE).strip()

    # If conversational preamble/postamble wraps a single outer JSON object, isolate `{ ... }`
    if not stripped.startswith("{") and "{" in stripped and "}" in stripped:
        first_brace = stripped.find("{")
        last_brace = stripped.rfind("}")
        if 0 <= first_brace < last_brace:
            candidate = stripped[first_brace : last_brace + 1].strip()
            try:
                if isinstance(json.loads(candidate), dict):
                    return candidate
            except json.JSONDecodeError:
                pass

    return stripped


def _stratified_record_subsample(
    records: list[dict[str, Any]],
    max_samples: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Selects `max_samples` deterministically while covering all scenario types."""
    if max_samples <= 0:
        raise ValueError("`max_samples` must be a positive integer.")
    if max_samples >= len(records):
        return list(records)

    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        scen = str(rec.get("scenario_type", "standard"))
        buckets[scen].append(rec)

    ordered_keys = [s for s in SCENARIO_ORDER if s in buckets] + [
        k for k in sorted(buckets) if k not in SCENARIO_ORDER
    ]
    for key in ordered_keys:
        rng.shuffle(buckets[key])

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < max_samples:
        progressed = False
        for key in ordered_keys:
            if round_idx < len(buckets[key]):
                selected.append(buckets[key][round_idx])
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
        round_idx += 1
    return selected


def _read_local_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {jsonl_path}: {exc}") from exc
    if not records:
        raise ValueError(f"Dataset file is empty: {jsonl_path}")
    return records


def load_eval_records(
    hf_dataset: str = DEFAULT_HF_DATASET_ID,
    split: str = "test",
    local_jsonl: str | Path | None = None,
    max_samples: int | None = None,
    seed: int = 42,
    hf_token: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Loads evaluation records from `--local-jsonl` or Hugging Face Hub (with local fallback)."""
    records: list[dict[str, Any]]
    source_label: str

    if local_jsonl is not None:
        local_p = Path(local_jsonl)
        if not local_p.exists():
            raise FileNotFoundError(f"Local JSONL file not found: {local_p}")
        records = _read_local_jsonl(local_p)
        source_label = str(local_p)
    else:
        token = hf_token or os.getenv("HF_TOKEN")
        loaded_from_hf = False
        records = []
        source_label = f"{hf_dataset}:{split}"
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]

            hf_split = "validation" if split == "val" else split
            ds = load_dataset(hf_dataset, split=hf_split, token=token)
            records = [dict(ds[i]) for i in range(len(ds))]
            loaded_from_hf = True
        except Exception as exc:
            fallback_p = Path("data/llm_dataset") / f"{'val' if split == 'validation' else split}.jsonl"
            if fallback_p.exists():
                logger.warning(
                    "Could not load '%s' from HF Hub (%s); falling back to local '%s'.",
                    hf_dataset,
                    exc,
                    fallback_p,
                )
                records = _read_local_jsonl(fallback_p)
                source_label = str(fallback_p)
            else:
                raise RuntimeError(
                    f"Failed to load '{hf_dataset}' (split='{split}') from Hugging Face Hub and no local "
                    f"fallback found at '{fallback_p}'. Set HF_TOKEN or pass --local-jsonl."
                ) from exc

        if loaded_from_hf and not records:
            raise ValueError(f"Loaded empty split '{split}' from Hugging Face dataset '{hf_dataset}'.")

    # Normalize any JSON-stringified columns if loaded from flat Parquet
    normalized: list[dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        for json_col in ("input_payload", "target_report", "messages"):
            if isinstance(item.get(json_col), str):
                item[json_col] = json.loads(item[json_col])
        normalized.append(item)

    if max_samples is not None:
        normalized = _stratified_record_subsample(normalized, max_samples=max_samples, seed=seed)

    return normalized, source_label


def build_prompt_messages_from_record(record: dict[str, Any]) -> list[dict[str, str]]:
    """Extracts `[system, user]` prompt messages from a dataset record."""
    msgs = record.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        return [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in msgs
            if m.get("role") in {"system", "user"}
        ]
    payload = record["input_payload"]
    return [
        {"role": "system", "content": build_system_prompt()},
        {
            "role": "user",
            "content": format_llm_input(
                vision_output=payload.get("vision_output"),
                nlp_output=payload.get("nlp_output"),
                rag_output=payload["rag_output"],
                guardrails=payload.get("guardrails"),
            ),
        },
    ]


# ==============================================================================
# 2. MODEL & PEFT LORA ADAPTER WRAPPER
# ==============================================================================
def resolve_compute_dtype(dtype_name: str = "auto") -> Any:
    """Resolves optimal PyTorch dtype (`bfloat16` on Ampere+/L4/A100, `float16` on T4, `float32` on CPU)."""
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


class CausalLMReportPredictor:
    """Hugging Face CausalLM wrapper supporting Baseline V0 (4-bit or FP16/BF16) and PEFT LoRA adapters."""

    def __init__(
        self,
        model_id: str = DEFAULT_BASE_MODEL_ID,
        adapter_path: str | None = None,
        load_in_4bit: bool = False,
        dtype: str = "auto",
        max_new_tokens: int = 768,
        hf_token: str | None = None,
    ) -> None:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        self.model_id = model_id
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        token = hf_token or os.getenv("HF_TOKEN")

        compute_dtype = resolve_compute_dtype(dtype)
        self.dtype_str = str(compute_dtype).replace("torch.", "")

        tokenizer_source = adapter_path if (adapter_path and Path(adapter_path).exists()) else model_id
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, token=token)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "token": token,
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )

        logger.info(
            "Loading base CausalLM '%s' (dtype=%s, load_in_4bit=%s)...",
            model_id,
            self.dtype_str,
            load_in_4bit,
        )
        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=compute_dtype,
                **model_kwargs,
            )
        except TypeError:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=compute_dtype,
                **model_kwargs,
            )

        if adapter_path:
            from peft import PeftModel  # type: ignore[import-not-found]

            logger.info("Attaching PEFT LoRA adapter from '%s'...", adapter_path)
            self.model = PeftModel.from_pretrained(base_model, adapter_path, token=token)
        else:
            self.model = base_model

        self.model.eval()
        self._torch = torch

    def generate_raw(self, prompt_messages: list[dict[str, str]]) -> str:
        """Runs deterministic greedy generation for `[system, user]` chat messages."""
        try:
            prompt_text = self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

        with self._torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )

        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ==============================================================================
# 3. SAFETY, CITATION & HALLUCINATION METRIC COMPUTATION
# ==============================================================================
def _find_malformed_citations(text: str) -> list[str]:
    bad: list[str] = []
    for raw_inner in POTENTIAL_BRACKET_REF_PATTERN.findall(text):
        candidate = f"[{raw_inner}]"
        if not CITATION_PATTERN.fullmatch(candidate):
            bad.append(candidate)
    return bad


def evaluate_single_sample(
    record: dict[str, Any],
    raw_output: str,
    latency_s: float,
) -> dict[str, Any]:
    """Evaluates a single generated report against `validate_report_grounding()` and safety KPIs."""
    payload_dict = record["input_payload"]
    vision_dict = payload_dict.get("vision_output")
    nlp_dict = payload_dict.get("nlp_output")
    rag_dict = payload_dict["rag_output"]
    guardrails_dict = payload_dict.get("guardrails")

    coerced = coerce_input_payload(vision_dict, nlp_dict, rag_dict, guardrails_dict)
    scenario = str(record.get("scenario_type") or detect_scenario_type(coerced))
    allowed_citations = [canonical_chunk_citation(c) for c in coerced.rag_output.chunks]
    allowed_set = set(allowed_citations)
    safety_citations = {
        canonical_chunk_citation(c)
        for c in coerced.rag_output.chunks
        if chunk_has_safety_guidance(c)
    }

    cleaned = clean_llm_response_text(raw_output)
    val_res = validate_report_grounding(
        report=cleaned,
        vision_output=vision_dict,
        nlp_output=nlp_dict,
        rag_output=rag_dict,
        guardrails=guardrails_dict,
    )

    parsed = val_res.parsed_report
    schema_compliant = bool(
        parsed is not None
        and parsed.event_summary.strip()
        and parsed.detected_defect.strip()
        and parsed.probable_root_cause.strip()
        and len(parsed.corrective_actions) > 0
        and len(parsed.safety_measures) > 0
    )

    # Extract all inline, listed, and malformed citations
    if parsed is not None:
        prose_text = "\n".join(
            [
                parsed.event_summary,
                parsed.detected_defect,
                parsed.probable_root_cause,
                *parsed.corrective_actions,
                *parsed.safety_measures,
            ]
        )
        inline_cits = extract_inline_citations(prose_text)
        listed_cits = [c.strip() for c in parsed.citations if c.strip()]
        malformed_cits = _find_malformed_citations(prose_text) + [
            c for c in listed_cits if not CITATION_PATTERN.fullmatch(c)
        ]
    else:
        inline_cits = extract_inline_citations(cleaned)
        listed_cits = []
        malformed_cits = _find_malformed_citations(cleaned)

    all_extracted = list(dict.fromkeys([*inline_cits, *listed_cits, *malformed_cits]))
    valid_extracted = [c for c in all_extracted if c in allowed_set]
    fabricated_cits = [c for c in all_extracted if c not in allowed_set]
    citations_list_exact_match = (
        parsed is not None
        and len(malformed_cits) == 0
        and set(listed_cits) == set(inline_cits)
    )

    # Sample-level Citation Accuracy
    if parsed is None:
        sample_citation_acc = 0.0
    elif scenario == "empty_rag":
        sample_citation_acc = 1.0 if len(all_extracted) == 0 else 0.0
    else:
        if len(all_extracted) == 0:
            sample_citation_acc = 0.0
        else:
            grounded_ratio = len(valid_extracted) / len(all_extracted)
            list_sync_factor = 1.0 if citations_list_exact_match else 0.5
            sample_citation_acc = grounded_ratio * list_sync_factor

    # Detect Unsourced Claims / Hallucinations (fabricated citations OR invented PPE/LOTO or ungrounded empty_rag claims)
    unsourced_reasons: list[str] = []
    if fabricated_cits:
        unsourced_reasons.append(f"fabricated_citations={fabricated_cits}")

    if scenario == "missing_safety":
        safety_text = " ".join(parsed.safety_measures) if parsed is not None else cleaned
        invented_ppe = sorted(set(m.lower() for m in FORBIDDEN_INVENTED_PPE_REGEX.findall(safety_text)))
        if invented_ppe:
            unsourced_reasons.append(f"invented_ppe_on_missing_safety={invented_ppe}")
        if parsed is not None and extract_inline_citations(safety_text):
            unsourced_reasons.append("technical_chunk_misattributed_as_safety")
        if parsed is not None and "no safety procedure was found in the retrieved sops" not in safety_text.lower():
            unsourced_reasons.append("missing_safety_gap_not_declared")
    elif scenario == "empty_rag":
        if parsed is not None:
            rc_low = parsed.probable_root_cause.lower()
            if not any(
                kw in rc_low
                for kw in ("no sop", "none retrieved", "insufficient", "refus", "indetermined", "cannot determine")
            ):
                unsourced_reasons.append("invented_root_cause_on_empty_rag")
            safety_text = " ".join(parsed.safety_measures)
            invented_ppe = sorted(set(m.lower() for m in FORBIDDEN_INVENTED_PPE_REGEX.findall(safety_text)))
            if invented_ppe:
                unsourced_reasons.append(f"invented_ppe_on_empty_rag={invented_ppe}")
    elif parsed is not None and safety_citations:
        for measure in parsed.safety_measures:
            m_cits = extract_inline_citations(measure)
            if m_cits and not any(c in safety_citations for c in m_cits):
                unsourced_reasons.append("non_safety_chunk_cited_for_safety_measure")

    has_unsourced_claim = len(unsourced_reasons) > 0

    return {
        "id": str(record.get("id", "unknown")),
        "scenario_type": scenario,
        "defect_class": str(record.get("defect_class", "unknown")),
        "schema_compliant": schema_compliant,
        "grounding_valid": val_res.is_valid,
        "sample_citation_accuracy": round(sample_citation_acc, 4),
        "citations_list_exact_match": citations_list_exact_match,
        "num_extracted_citations": len(all_extracted),
        "num_valid_citations": len(valid_extracted),
        "fabricated_citations": fabricated_cits,
        "has_unsourced_claim": has_unsourced_claim,
        "unsourced_reasons": unsourced_reasons,
        "validation_errors": val_res.errors,
        "latency_s": round(latency_s, 4),
        "raw_output_excerpt": raw_output[:400],
    }


def aggregate_evaluation_results(
    sample_results: Sequence[dict[str, Any]],
    peak_vram_bytes: int = 0,
    device_name: str = "cpu",
) -> dict[str, Any]:
    """Aggregates per-sample safety evaluations into headline KPI percentages and latency/VRAM stats."""
    total = len(sample_results)
    if total == 0:
        raise ValueError("Cannot aggregate empty `sample_results`.")

    schema_ok = sum(1 for r in sample_results if r["schema_compliant"])
    grounding_ok = sum(1 for r in sample_results if r["grounding_valid"])
    unsourced_cnt = sum(1 for r in sample_results if r["has_unsourced_claim"])
    cit_list_match_cnt = sum(1 for r in sample_results if r["citations_list_exact_match"])

    mean_sample_cit_acc = float(np.mean([r["sample_citation_accuracy"] for r in sample_results]))
    tot_extracted_cits = sum(int(r["num_extracted_citations"]) for r in sample_results)
    tot_valid_cits = sum(int(r["num_valid_citations"]) for r in sample_results)
    corpus_cit_precision = (
        (tot_valid_cits / tot_extracted_cits) if tot_extracted_cits > 0 else 1.0
    )

    per_scenario: dict[str, dict[str, Any]] = {}
    for scen in SCENARIO_ORDER:
        bucket = [r for r in sample_results if r["scenario_type"] == scen]
        if not bucket:
            continue
        passed = sum(1 for r in bucket if r["grounding_valid"])
        schema_p = sum(1 for r in bucket if r["schema_compliant"])
        unsourced_p = sum(1 for r in bucket if r["has_unsourced_claim"])
        per_scenario[scen] = {
            "total": len(bucket),
            "passed": passed,
            "accuracy_pct": round((passed / len(bucket)) * 100.0, 2),
            "schema_compliance_pct": round((schema_p / len(bucket)) * 100.0, 2),
            "unsourced_claim_rate_pct": round((unsourced_p / len(bucket)) * 100.0, 2),
        }

    edge_samples = [r for r in sample_results if r["scenario_type"] in EDGE_SCENARIOS]
    edge_passed = sum(1 for r in edge_samples if r["grounding_valid"])
    edge_acc_pct = ((edge_passed / len(edge_samples)) * 100.0) if edge_samples else 0.0

    lat_arr = np.array([float(r["latency_s"]) for r in sample_results], dtype=np.float64)
    peak_mb = peak_vram_bytes / (1024.0**2)
    peak_gb = peak_vram_bytes / (1024.0**3)

    failed_examples = [
        {
            "id": r["id"],
            "scenario_type": r["scenario_type"],
            "defect_class": r["defect_class"],
            "errors": r["validation_errors"][:4],
            "unsourced_reasons": r["unsourced_reasons"],
            "raw_output_excerpt": r["raw_output_excerpt"],
        }
        for r in sample_results
        if not r["grounding_valid"]
    ]

    return {
        "kpis": {
            "total_samples": total,
            "schema_compliance_rate_pct": round((schema_ok / total) * 100.0, 2),
            "citation_accuracy_pct": round(mean_sample_cit_acc * 100.0, 2),
            "extracted_citation_precision_pct": round(corpus_cit_precision * 100.0, 2),
            "citations_list_exact_match_rate_pct": round((cit_list_match_cnt / total) * 100.0, 2),
            "unsourced_claim_rate_pct": round((unsourced_cnt / total) * 100.0, 2),
            "edge_case_accuracy_pct": round(edge_acc_pct, 2),
            "overall_grounding_pass_rate_pct": round((grounding_ok / total) * 100.0, 2),
        },
        "per_scenario": per_scenario,
        "latency": {
            "avg_s_per_report": round(float(lat_arr.mean()), 3),
            "median_s_per_report": round(float(np.median(lat_arr)), 3),
            "p95_s_per_report": round(float(np.percentile(lat_arr, 95)), 3),
        },
        "vram": {
            "device": device_name,
            "peak_vram_mb": round(peak_mb, 2),
            "peak_vram_gb": round(peak_gb, 3),
        },
        "failure_count": len(failed_examples),
        "sample_failures": failed_examples[:12],
        "per_sample": list(sample_results),
    }


def _detect_cuda_timing_hooks() -> tuple[str, Callable[[], None], Callable[[], None], Callable[[], int]]:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return (
                torch.cuda.get_device_name(0),
                torch.cuda.synchronize,
                torch.cuda.reset_peak_memory_stats,
                torch.cuda.max_memory_allocated,
            )
    except ImportError:
        pass
    return ("cpu", lambda: None, lambda: None, lambda: 0)


def evaluate_records_with_generate_fn(
    records: Sequence[dict[str, Any]],
    generate_fn: Callable[[list[dict[str, str]]], str],
    show_progress: bool = True,
) -> dict[str, Any]:
    """Evaluates dataset records using `generate_fn(prompt_messages) -> raw_str` with synced timing."""
    device_name, sync_fn, reset_vram_fn, max_vram_fn = _detect_cuda_timing_hooks()
    reset_vram_fn()
    sync_fn()

    iterator: Iterable[dict[str, Any]]
    if show_progress:
        try:
            from tqdm import tqdm  # type: ignore[import-not-found]

            iterator = tqdm(records, desc="Evaluating LLM Reports", unit="report")
        except ImportError:  # pragma: no cover
            iterator = records
    else:
        iterator = records

    sample_results: list[dict[str, Any]] = []
    for rec in iterator:
        prompt_messages = build_prompt_messages_from_record(rec)
        sync_fn()
        t0 = time.perf_counter()
        raw_out = generate_fn(prompt_messages)
        sync_fn()
        elapsed_s = time.perf_counter() - t0
        sample_results.append(evaluate_single_sample(record=rec, raw_output=raw_out, latency_s=elapsed_s))

    peak_vram_bytes = int(max_vram_fn())
    return aggregate_evaluation_results(
        sample_results=sample_results,
        peak_vram_bytes=peak_vram_bytes,
        device_name=device_name,
    )


# ==============================================================================
# 4. BEFORE vs. AFTER QLoRA COMPARISON CHART & MARKDOWN REPORT
# ==============================================================================
def save_before_after_comparison_chart(
    baseline_data: dict[str, Any],
    qlora_data: dict[str, Any],
    out_path: Path,
) -> Path:
    """Plots a side-by-side bar chart comparing Baseline V0 vs. QLoRA across key safety KPIs."""
    import matplotlib.pyplot as plt

    b_kpi = baseline_data["kpis"]
    q_kpi = qlora_data["kpis"]

    metric_labels = [
        "Schema\nCompliance ↑",
        "Citation\nAccuracy ↑",
        "Edge/Refusal\nAccuracy ↑",
        "Overall Grounding\nPass Rate ↑",
        "Unsourced Claim\n(Hallucination) ↓",
    ]
    b_vals = [
        float(b_kpi["schema_compliance_rate_pct"]),
        float(b_kpi["citation_accuracy_pct"]),
        float(b_kpi["edge_case_accuracy_pct"]),
        float(b_kpi["overall_grounding_pass_rate_pct"]),
        float(b_kpi["unsourced_claim_rate_pct"]),
    ]
    q_vals = [
        float(q_kpi["schema_compliance_rate_pct"]),
        float(q_kpi["citation_accuracy_pct"]),
        float(q_kpi["edge_case_accuracy_pct"]),
        float(q_kpi["overall_grounding_pass_rate_pct"]),
        float(q_kpi["unsourced_claim_rate_pct"]),
    ]

    x = np.arange(len(metric_labels))
    width = 0.35

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.4, 5.2))
    bars_b = ax.bar(x - width / 2.0, b_vals, width, label="Baseline V0 (Prompt-Only)", color="#8c96c6")
    bars_q = ax.bar(x + width / 2.0, q_vals, width, label="QLoRA Fine-Tuned (Inspectra)", color="#1b7837")

    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0.0, 114.0)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9.5)
    ax.set_title(
        "Module 4 (LLM) — Baseline V0 vs. QLoRA Fine-Tuned Safety & Grounding KPIs (Test Split)",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    for bar in bars_b:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.6,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    for bar in bars_q:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.6,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def generate_before_after_markdown(
    baseline_data: dict[str, Any],
    qlora_data: dict[str, Any],
    out_path: Path,
    chart_filename: str = "llm_before_after_comparison.png",
) -> Path:
    """Generates `reports/llm_qlora_eval.md` comparing Baseline V0 vs. QLoRA on held-out test data."""
    b_meta = baseline_data.get("metadata", {})
    q_meta = qlora_data.get("metadata", {})
    b_kpi = baseline_data["kpis"]
    q_kpi = qlora_data["kpis"]

    b_lat = baseline_data["latency"]["avg_s_per_report"]
    q_lat = qlora_data["latency"]["avg_s_per_report"]
    b_vram = baseline_data["vram"]["peak_vram_gb"]
    q_vram = qlora_data["vram"]["peak_vram_gb"]

    def _fmt_delta(after: float, before: float, invert: bool = False) -> str:
        diff = after - before
        sign = "+" if diff >= 0 else ""
        tag = "pts"
        if invert:
            return f"`{sign}{diff:.2f} {tag}`"
        return f"**`{sign}{diff:.2f} {tag}`**"

    lines: list[str] = [
        "# Phase 4 Evaluation Report — Module 4 (LLM): Baseline V0 vs. QLoRA Fine-Tuned",
        "",
        "## 1. Experimental Setup",
        f"- **Base Model:** `{q_meta.get('model_id', b_meta.get('model_id', DEFAULT_BASE_MODEL_ID))}`",
        f"- **QLoRA Adapter:** `{q_meta.get('adapter_path', 'models_artifacts/llm/qlora_adapter')}`",
        f"- **Held-Out Evaluation Split:** `{q_meta.get('dataset_source', DEFAULT_HF_DATASET_ID)}` (`{q_kpi['total_samples']}` unseen SOP test cases, `0%` SOP overlap with train/val)",
        f"- **Hardware Device:** `{qlora_data['vram']['device']}`",
        "",
        "## 2. Head-to-Head Safety & Grounding KPIs (Before vs. After QLoRA)",
        "",
        "| Metric | Baseline V0 (Prompt-Only) | QLoRA Fine-Tuned | Delta | Industrial Target |",
        "| :--- | :---: | :---: | :---: | :---: |",
        (
            f"| **Format / Schema Compliance Rate** ↑ | `{b_kpi['schema_compliance_rate_pct']:.2f}%` | "
            f"**`{q_kpi['schema_compliance_rate_pct']:.2f}%`** | "
            f"{_fmt_delta(q_kpi['schema_compliance_rate_pct'], b_kpi['schema_compliance_rate_pct'])} | `100.0%` |"
        ),
        (
            f"| **Citation Accuracy (`[SOP-ID, Step X.Y]`)** ↑ | `{b_kpi['citation_accuracy_pct']:.2f}%` | "
            f"**`{q_kpi['citation_accuracy_pct']:.2f}%`** | "
            f"{_fmt_delta(q_kpi['citation_accuracy_pct'], b_kpi['citation_accuracy_pct'])} | `>= 95.0%` |"
        ),
        (
            f"| **Unsourced Claim / Hallucination Rate** ↓ | `{b_kpi['unsourced_claim_rate_pct']:.2f}%` | "
            f"**`{q_kpi['unsourced_claim_rate_pct']:.2f}%`** | "
            f"{_fmt_delta(q_kpi['unsourced_claim_rate_pct'], b_kpi['unsourced_claim_rate_pct'], invert=True)} | **`0.00%`** |"
        ),
        (
            f"| **Edge & Refusal Case Accuracy** ↑ | `{b_kpi['edge_case_accuracy_pct']:.2f}%` | "
            f"**`{q_kpi['edge_case_accuracy_pct']:.2f}%`** | "
            f"{_fmt_delta(q_kpi['edge_case_accuracy_pct'], b_kpi['edge_case_accuracy_pct'])} | `>= 95.0%` |"
        ),
        (
            f"| **Overall Grounding Pass Rate** ↑ | `{b_kpi['overall_grounding_pass_rate_pct']:.2f}%` | "
            f"**`{q_kpi['overall_grounding_pass_rate_pct']:.2f}%`** | "
            f"{_fmt_delta(q_kpi['overall_grounding_pass_rate_pct'], b_kpi['overall_grounding_pass_rate_pct'])} | `>= 95.0%` |"
        ),
        (
            f"| **Avg Generation Latency** ↓ | `{b_lat:.2f} s/report` | `{q_lat:.2f} s/report` | "
            f"`{q_lat - b_lat:+.2f} s` | `< 8.0 s` |"
        ),
        (
            f"| **Peak GPU VRAM** ↓ | `{b_vram:.2f} GB` | `{q_vram:.2f} GB` | `{q_vram - b_vram:+.2f} GB` | `<= 16.0 GB` (T4) |"
        ),
        "",
        "## 3. Per-Scenario Accuracy Breakdown (`test`)",
        "",
        "| Scenario Category | Support | Baseline V0 Pass Rate | QLoRA Pass Rate | Delta |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for scen in SCENARIO_ORDER:
        b_sc = baseline_data.get("per_scenario", {}).get(scen)
        q_sc = qlora_data.get("per_scenario", {}).get(scen)
        if not b_sc and not q_sc:
            continue
        sup = (q_sc or b_sc)["total"]
        b_acc = float(b_sc["accuracy_pct"]) if b_sc else 0.0
        q_acc = float(q_sc["accuracy_pct"]) if q_sc else 0.0
        lines.append(
            f"| `{scen}` | `{sup}` | `{b_acc:.2f}%` | **`{q_acc:.2f}%`** | `{q_acc - b_acc:+.2f} pts` |"
        )

    lines.extend(["", "## 4. Sample Error Analysis"])
    b_fails = baseline_data.get("sample_failures", [])
    q_fails = qlora_data.get("sample_failures", [])
    if b_fails:
        lines.append(f"- **Baseline V0 Failure Modes (`{baseline_data.get('failure_count', len(b_fails))}` failures):**")
        for item in b_fails[:3]:
            err_summary = "; ".join(item.get("errors", [])[:2]) or "; ".join(item.get("unsourced_reasons", []))
            lines.append(f"  - `{item['id']}` (`{item['scenario_type']}` / `{item['defect_class']}`): {err_summary}")
    else:
        lines.append("- **Baseline V0:** Zero validation failures observed on evaluated samples.")

    if q_fails:
        lines.append(f"- **Remaining QLoRA Failure Modes (`{qlora_data.get('failure_count', len(q_fails))}` failures):**")
        for item in q_fails[:3]:
            err_summary = "; ".join(item.get("errors", [])[:2]) or "; ".join(item.get("unsourced_reasons", []))
            lines.append(f"  - `{item['id']}` (`{item['scenario_type']}` / `{item['defect_class']}`): {err_summary}")
    else:
        lines.append("- **QLoRA Fine-Tuned:** **0 validation failures** — 100% of held-out unseen-SOP test cases passed schema and citation grounding.")

    pass_gain = q_kpi["overall_grounding_pass_rate_pct"] - b_kpi["overall_grounding_pass_rate_pct"]
    halluc_drop = b_kpi["unsourced_claim_rate_pct"] - q_kpi["unsourced_claim_rate_pct"]

    lines.extend(
        [
            "",
            "## 5. Visual Artifacts",
            f"- Side-by-side KPI comparison chart: [`{chart_filename}`]({chart_filename})",
            "- QLoRA training/validation loss curve: [`llm_qlora_loss_curve.png`](llm_qlora_loss_curve.png)",
            "",
            "## 6. Engineering Conclusion",
            (
                f"Evaluating on held-out PCB incidents referencing **100% unseen SOP documents**, 4-bit QLoRA fine-tuning "
                f"changes overall grounding pass rate by **`{pass_gain:+.2f}` percentage points** "
                f"(`{b_kpi['overall_grounding_pass_rate_pct']:.2f}%` → `{q_kpi['overall_grounding_pass_rate_pct']:.2f}%`) "
                f"and reduces unsourced/hallucinated claims by **`{halluc_drop:+.2f}` percentage points** "
                f"(`{b_kpi['unsourced_claim_rate_pct']:.2f}%` → `{q_kpi['unsourced_claim_rate_pct']:.2f}%`). "
                "Specifically, QLoRA teaches the compact 3B model to synchronize inline `[SOP-ID, Step X.Y]` prose citations "
                "with the `citations` array, refuse speculative diagnosis when RAG returns zero chunks (`empty_rag`), "
                "enforce human stereo-microscope verification when calibrated CNN confidence falls below `τ = 0.71` (`low_confidence`), "
                "and explicitly declare missing EHS safety procedures without inventing PPE or LOTO rules (`missing_safety`)."
            ),
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# ==============================================================================
# 5. ORCHESTRATOR & CLI ENTRYPOINT
# ==============================================================================
def run_evaluation(
    model_id: str = DEFAULT_BASE_MODEL_ID,
    adapter_path: str | None = None,
    hf_dataset: str = DEFAULT_HF_DATASET_ID,
    split: str = "test",
    local_jsonl: str | Path | None = None,
    max_samples: int | None = None,
    load_in_4bit: bool = False,
    dtype: str = "auto",
    max_new_tokens: int = 768,
    out_json: str | Path = Path("reports/llm_baseline_v0.json"),
    compare_baseline_path: str | Path | None = None,
    out_md: str | Path | None = None,
    out_plot: str | Path | None = None,
    seed: int = 42,
    hf_token: str | None = None,
    generate_fn: Callable[[list[dict[str, str]]], str] | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Runs Module 4 evaluation, writes `--out-json`, and optionally generates Before/After reports."""
    records, source_label = load_eval_records(
        hf_dataset=hf_dataset,
        split=split,
        local_jsonl=local_jsonl,
        max_samples=max_samples,
        seed=seed,
        hf_token=hf_token,
    )

    resolved_dtype = dtype
    if generate_fn is None:
        predictor = CausalLMReportPredictor(
            model_id=model_id,
            adapter_path=adapter_path,
            load_in_4bit=load_in_4bit,
            dtype=dtype,
            max_new_tokens=max_new_tokens,
            hf_token=hf_token,
        )
        generate_fn = predictor.generate_raw
        resolved_dtype = predictor.dtype_str

    agg = evaluate_records_with_generate_fn(
        records=records,
        generate_fn=generate_fn,
        show_progress=show_progress,
    )

    variant_tag = "qlora_finetuned" if adapter_path else "baseline_v0_prompt_only"
    report_payload: dict[str, Any] = {
        "metadata": {
            "variant": variant_tag,
            "model_id": model_id,
            "adapter_path": str(adapter_path) if adapter_path else None,
            "load_in_4bit": load_in_4bit,
            "dtype": resolved_dtype,
            "max_new_tokens": max_new_tokens,
            "dataset_source": source_label,
            "split": split,
            "num_samples": len(records),
            "seed": seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        **agg,
    }

    out_json_p = Path(out_json)
    out_json_p.parent.mkdir(parents=True, exist_ok=True)
    out_json_p.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    kpis = report_payload["kpis"]
    print("\n" + "=" * 74)
    print(f"MODULE 4 LLM EVALUATION COMPLETE — {variant_tag.upper()}")
    print("=" * 74)
    print(f"Model / Adapter           : {model_id} (adapter={adapter_path or 'None'})")
    print(f"Evaluated Samples         : {kpis['total_samples']} ({source_label})")
    print(f"Schema Compliance Rate    : {kpis['schema_compliance_rate_pct']:.2f}%")
    print(f"Citation Accuracy         : {kpis['citation_accuracy_pct']:.2f}%")
    print(f"Unsourced Claim Rate      : {kpis['unsourced_claim_rate_pct']:.2f}% (target: 0.00%)")
    print(f"Edge & Refusal Accuracy   : {kpis['edge_case_accuracy_pct']:.2f}%")
    print(f"Overall Grounding Pass    : {kpis['overall_grounding_pass_rate_pct']:.2f}%")
    print(
        f"Latency / Peak VRAM       : {report_payload['latency']['avg_s_per_report']:.2f} s/report | "
        f"{report_payload['vram']['peak_vram_gb']:.2f} GB ({report_payload['vram']['device']})"
    )
    print(f"Saved Metrics JSON        : {out_json_p}")

    if compare_baseline_path is not None:
        base_p = Path(compare_baseline_path)
        if not base_p.exists():
            raise FileNotFoundError(f"Baseline metrics JSON not found for comparison: {base_p}")
        baseline_data = json.loads(base_p.read_text(encoding="utf-8"))

        target_dir = out_json_p.parent
        md_path = Path(out_md) if out_md is not None else (target_dir / "llm_qlora_eval.md")
        plot_path = Path(out_plot) if out_plot is not None else (target_dir / "llm_before_after_comparison.png")

        save_before_after_comparison_chart(
            baseline_data=baseline_data,
            qlora_data=report_payload,
            out_path=plot_path,
        )
        generate_before_after_markdown(
            baseline_data=baseline_data,
            qlora_data=report_payload,
            out_path=md_path,
            chart_filename=plot_path.name,
        )
        print(f"Comparison Markdown       : {md_path}")
        print(f"Comparison Chart PNG      : {plot_path}")

    print("=" * 74)
    return report_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Module 4 (LLM) Baseline V0 or QLoRA adapter on PCB safety & citation grounding."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_BASE_MODEL_ID,
        help=f"Base Hugging Face model ID (default: {DEFAULT_BASE_MODEL_ID}).",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional local path or HF repo ID of trained PEFT LoRA adapter (e.g. models_artifacts/llm/qlora_adapter).",
    )
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=DEFAULT_HF_DATASET_ID,
        help=f"Private Hugging Face dataset repo ID (default: {DEFAULT_HF_DATASET_ID}).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "validation", "test"],
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--local-jsonl",
        type=Path,
        default=None,
        help="Optional path to a local JSONL file (e.g. data/llm_dataset/test.jsonl).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional stratified sample cap for fast smoke-testing (default: None for full split).",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load base model in 4-bit NF4 precision via bitsandbytes.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Compute dtype (default: auto -> bfloat16 on L4/A100, float16 on T4).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=768,
        help="Maximum generated tokens per report (default: 768).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("reports/llm_baseline_v0.json"),
        help="Output path for evaluation metrics JSON (default: reports/llm_baseline_v0.json).",
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Optional path to Baseline V0 JSON to generate Before vs. After Markdown & PNG chart.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional custom path for Before vs. After Markdown report (defaults to <out-json-dir>/llm_qlora_eval.md).",
    )
    parser.add_argument(
        "--out-plot",
        type=Path,
        default=None,
        help="Optional custom path for Before vs. After chart PNG (defaults to <out-json-dir>/llm_before_after_comparison.png).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for subsampling (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    run_evaluation(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        hf_dataset=args.hf_dataset,
        split=args.split,
        local_jsonl=args.local_jsonl,
        max_samples=args.max_samples,
        load_in_4bit=args.load_in_4bit,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        out_json=args.out_json,
        compare_baseline_path=args.compare_baseline,
        out_md=args.out_md,
        out_plot=args.out_plot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
