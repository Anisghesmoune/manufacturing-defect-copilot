"""Phase 3 (T1.5) — Validate & Upload Module 4 QLoRA Dataset to Hugging Face Hub.

Validates 100% schema/citation compliance, Parquet integrity, and zero cross-split leakage,
generates the Hugging Face Dataset Card (`README.md`), and pushes `data/llm_dataset` to the
private Hugging Face dataset repository `inspectra/inspectra-llm-reports-v1`.

Usage:
    # Offline full validation + Dataset Card generation (zero network calls):
    python3 scripts/upload_llm_dataset.py --dry-run

    # Push to private Hugging Face Hub repo:
    export HF_TOKEN=hf_xxx
    python3 scripts/upload_llm_dataset.py --repo-id inspectra/inspectra-llm-reports-v1
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.llm.build_dataset import audit_dataset_splits  # noqa: E402
from modules.llm.parquet_io import verify_parquet_file  # noqa: E402
from modules.vision.src.data.dataset import CLASS_NAMES  # noqa: E402

DEFAULT_HF_DATASET_REPO = "inspectra/inspectra-llm-reports-v1"
REQUIRED_SPLITS: tuple[str, ...] = ("train", "val", "test")


def load_jsonl_split(path: Path) -> list[dict[str, Any]]:
    """Loads a JSONL dataset split file into memory."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required JSONL split file: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    if not records:
        raise ValueError(f"Split file is empty: {path}")
    return records


def build_dataset_card_markdown(repo_id: str, audit: dict[str, Any]) -> str:
    """Generates a Hugging Face Hub Dataset Card (`README.md`) with YAML metadata."""
    total = audit["total_samples"]
    tr_n = audit["split_counts"]["train"]
    va_n = audit["split_counts"]["val"]
    te_n = audit["split_counts"]["test"]

    class_rows = "\n".join(
        f"| `{cls}` | `{audit['class_counts_by_split']['train'].get(cls, 0)}` | "
        f"`{audit['class_counts_by_split']['val'].get(cls, 0)}` | "
        f"`{audit['class_counts_by_split']['test'].get(cls, 0)}` | "
        f"`{audit['class_counts_by_split']['train'].get(cls, 0) + audit['class_counts_by_split']['val'].get(cls, 0) + audit['class_counts_by_split']['test'].get(cls, 0)}` |"
        for cls in CLASS_NAMES
    )

    scen_rows = "\n".join(
        f"| `{sc}` | `{audit['scenario_counts_by_split']['train'].get(sc, 0)}` | "
        f"`{audit['scenario_counts_by_split']['val'].get(sc, 0)}` | "
        f"`{audit['scenario_counts_by_split']['test'].get(sc, 0)}` | "
        f"`{audit['scenario_counts_total'].get(sc, 0)}` | "
        f"`{(audit['scenario_counts_total'].get(sc, 0) / max(1, total)) * 100.0:.2f}%` |"
        for sc in ("standard", "normal_ok", "empty_rag", "low_confidence", "missing_safety")
    )

    return (
        "---\n"
        "license: other\n"
        "pretty_name: Inspectra PCB Root-Cause & Safety Reports (QLoRA v1)\n"
        "language:\n"
        "  - en\n"
        "  - fr\n"
        "task_categories:\n"
        "  - text-generation\n"
        "tags:\n"
        "  - pcb\n"
        "  - manufacturing\n"
        "  - qlora\n"
        "  - rag-grounding\n"
        "  - industrial-safety\n"
        "configs:\n"
        "  - config_name: default\n"
        "    data_files:\n"
        "      - split: train\n"
        "        path: train.jsonl\n"
        "      - split: validation\n"
        "        path: val.jsonl\n"
        "      - split: test\n"
        "        path: test.jsonl\n"
        "---\n\n"
        f"# `{repo_id}` — Grounded PCB Root-Cause & Safety QLoRA Dataset\n\n"
        "Supervised fine-tuning (SFT / QLoRA) dataset for **Module 4 (LLM)** of the **Manufacturing Defect Copilot (Inspectra)**.\n"
        "Trains `Qwen/Qwen2.5-3B-Instruct` to synthesize strictly grounded `FinalReport` JSON responses from calibrated Vision (`EfficientNet-B0 v2`, `τ = 0.71`), NLP ticket metadata, and retrieved PCB/EHS SOP chunks.\n\n"
        "## Dataset Summary & Anti-Leakage Guarantees\n\n"
        f"- **Total Verified Examples:** `{total}` (`train={tr_n}`, `val={va_n}`, `test={te_n}` — `75% / 15% / 10%`)\n"
        f"- **Schema & Inline Citation Grounding:** `{audit['compliance_rate'] * 100.0:.2f}%` (`0` fabricated `[SOP-ID, Step X.Y]` citations)\n"
        f"- **Edge & Safety Refusal Coverage:** `{audit['edge_case_ratio'] * 100.0:.2f}%` (`empty_rag`, `low_confidence`, `missing_safety`)\n"
        f"- **Strict Anti-Leakage Partition:** `0` shared `group_key`s, `0` shared `(defect_class, sop_doc_id)` pairs, and `0` duplicate prompts across `train`, `val`, and `test`. Every `test` example references unseen SOP documents.\n\n"
        "## Scenario Distribution\n\n"
        "| Scenario | Train | Val | Test | Total | Share |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
        f"{scen_rows}\n\n"
        "## PCB Defect Class Balance\n\n"
        "| PCB Class | Train | Val | Test | Total |\n"
        "| :--- | :---: | :---: | :---: | :---: |\n"
        f"{class_rows}\n\n"
        "## Record Schema (`train.jsonl` / `train.parquet`)\n\n"
        "- `id` (`string`): Unique deterministic sample identifier.\n"
        "- `split` (`string`): `train`, `val`, or `test`.\n"
        "- `scenario_type` (`string`): `standard`, `normal_ok`, `empty_rag`, `low_confidence`, or `missing_safety`.\n"
        "- `defect_class` (`string`): One of the 7 canonical PCB classes from `core/schemas.py`.\n"
        "- `group_key` (`string`): Anti-leakage grouping key (`<defect_class>::<primary_sop_doc_id>`).\n"
        "- `input_payload` (`object`): Structured `vision_output`, `nlp_output`, `rag_output`, and `guardrails`.\n"
        "- `target_report` (`object`): Validated `FinalReport` contract (`event_summary`, `detected_defect`, `probable_root_cause`, `corrective_actions`, `safety_measures`, `citations`, `requires_human_validation`).\n"
        "- `messages` (`list[object]`): 3-turn `system` / `user` / `assistant` chat array ready for `trl.SFTTrainer`.\n\n"
        "## Hard Industrial Safety Rules\n\n"
        "1. **Zero Unsourced Claims:** Every technical diagnosis, corrective action, and safety step must cite an exact retrieved chunk `[SOP-ID, Step X.Y]`.\n"
        "2. **Empty RAG Refusal (`empty_rag`):** When `rag_output.chunks` is empty (`abort_llm_if_rag_empty: true`), refuse to guess root causes or repair steps, output `citations: []`, quarantine the board, and escalate to a quality/process engineer.\n"
        "3. **Low Calibrated CNN Confidence (`low_confidence`, `< 0.71`):** Require mandatory human operator stereo-microscope verification before executing any physical rework.\n"
        "4. **Missing Safety Context (`missing_safety`):** Cite technical steps accurately without inventing PPE/LOTO rules, and explicitly declare that no safety procedure was found in the retrieved SOPs (consult EHS/site safety manual first).\n"
    )


def validate_and_upload_dataset(
    data_dir: str | Path = Path("data/llm_dataset"),
    repo_id: str = DEFAULT_HF_DATASET_REPO,
    private: bool = True,
    dry_run: bool = False,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Validates local JSONL/Parquet splits, writes `README.md`, and optionally uploads to HF Hub."""
    dataset_dir = Path(data_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory '{dataset_dir}' does not exist. Run `python3 modules/llm/build_dataset.py` first."
        )

    records_by_split: dict[str, list[dict[str, Any]]] = {}
    parquet_checks: dict[str, dict[str, Any]] = {}
    for split_name in REQUIRED_SPLITS:
        records_by_split[split_name] = load_jsonl_split(dataset_dir / f"{split_name}.jsonl")
        parquet_path = dataset_dir / f"{split_name}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Missing required Parquet split file: {parquet_path}")
        parquet_checks[split_name] = verify_parquet_file(parquet_path)

    audit = audit_dataset_splits(records_by_split)
    if audit["validation_failures"]:
        raise RuntimeError(
            f"Dataset failed schema/citation grounding validation ({len(audit['validation_failures'])} errors): "
            f"{audit['validation_failures'][0]}"
        )
    if audit["total_group_leakage"] > 0 or audit["total_class_doc_leakage"] > 0:
        raise RuntimeError(
            f"Cross-split leakage detected! group_overlaps={audit['group_overlaps']}, "
            f"class_doc_overlaps={audit['class_doc_overlaps']}"
        )
    if audit["duplicate_prompt_count"] > 0:
        raise RuntimeError(f"Found {audit['duplicate_prompt_count']} duplicate user prompts across splits.")

    readme_path = dataset_dir / "README.md"
    readme_path.write_text(build_dataset_card_markdown(repo_id=repo_id, audit=audit), encoding="utf-8")

    print("=" * 72)
    print(f"HF DATASET VALIDATION PASSED — {repo_id} (private={private})")
    print("=" * 72)
    print(f"Verified Splits   : {audit['split_counts']} (total={audit['total_samples']})")
    print(f"Grounding & Schema: {audit['compliance_rate'] * 100.0:.2f}% | Leakage: 0 | Dup Prompts: 0")
    print(f"Dataset Card      : {readme_path}")

    uploaded = False
    if dry_run:
        print("[DRY-RUN] Validation complete and Dataset Card generated. Skipping Hugging Face Hub upload.")
    else:
        token = (hf_token or os.getenv("HF_TOKEN") or "").strip()
        if not token:
            raise RuntimeError(
                "HF_TOKEN environment variable is required to push to Hugging Face Hub (or use --dry-run)."
            )
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(dataset_dir),
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload validated QLoRA PCB reports dataset ({audit['total_samples']} samples)",
        )
        uploaded = True
        print(f"[HF HUB] Uploaded dataset to https://huggingface.co/datasets/{repo_id} (private={private})")

    print("=" * 72)
    return {
        "repo_id": repo_id,
        "private": private,
        "dry_run": dry_run,
        "uploaded": uploaded,
        "dataset_card": str(readme_path),
        "parquet_checks": parquet_checks,
        "audit": audit,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and upload Inspectra Module 4 QLoRA dataset to Hugging Face Hub."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/llm_dataset"),
        help="Directory containing generated JSONL/Parquet splits (default: data/llm_dataset).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_HF_DATASET_REPO,
        help=f"Target Hugging Face dataset repository (default: {DEFAULT_HF_DATASET_REPO}).",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Publish dataset publicly (default is private=True).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full validation and write Dataset Card without making network calls.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    validate_and_upload_dataset(
        data_dir=args.data_dir,
        repo_id=args.repo_id,
        private=not args.public,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
