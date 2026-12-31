"""Télécharge les artefacts d'inférence (ONNX + calibration.json) depuis Hugging Face Hub.

Usage :
    export HF_TOKEN=hf_xxx
    python3 scripts/download_models.py --module vision
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import PROJECT_ROOT, load_config  # noqa: E402

VISION_INFERENCE_PATTERNS = [
    "efficientnet_b0_v2/efficientnet_b0.onnx",
    "efficientnet_b0_v2/calibration.json",
]

NLP_INFERENCE_PATTERNS = [
    "xlm_roberta_v2/nlp_multitask_int8.onnx",
    "xlm_roberta_v2/calibration_nlp.json",
    "xlm_roberta_v2/tokenizer/tokenizer.json",
    "xlm_roberta_v2/tokenizer/tokenizer_config.json",
]

RAG_INFERENCE_PATTERNS = [
    "pcb_sop_e5_small_v1/embedder_int8.onnx",
    "pcb_sop_e5_small_v1/chunks.jsonl",
    "pcb_sop_e5_small_v1/embeddings.npy",
    "pcb_sop_e5_small_v1/sop_index.faiss",
    "pcb_sop_e5_small_v1/index_meta.json",
    "pcb_sop_e5_small_v1/tokenizer/tokenizer.json",
    "pcb_sop_e5_small_v1/tokenizer/tokenizer_config.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download versioned model artifacts from Hugging Face Hub.")
    parser.add_argument("--module", choices=["vision", "nlp", "rag", "llm", "all"], default="vision")
    parser.add_argument("--full", action="store_true", help="Télécharger tout le dépôt (y compris les .pt et plots)")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    cfg = load_config()
    hf_models = cfg["huggingface"]["models"]
    token = os.getenv("HF_TOKEN")
    targets = ["vision", "nlp", "rag", "llm"] if args.module == "all" else [args.module]

    for mod in targets:
        repo_key = "llm_lora" if mod == "llm" else mod
        repo_id = hf_models[repo_key]
        if "YOUR_HF_ORG" in repo_id:
            print(f"[SKIP] Configurez huggingface.models.{repo_key} dans configs/config.yaml")
            continue

        local_dir = PROJECT_ROOT / "models_artifacts" / mod
        local_dir.mkdir(parents=True, exist_ok=True)
        allow_patterns = None
        if not args.full:
            if mod == "vision":
                allow_patterns = VISION_INFERENCE_PATTERNS
            elif mod == "nlp":
                allow_patterns = NLP_INFERENCE_PATTERNS
            elif mod == "rag":
                allow_patterns = RAG_INFERENCE_PATTERNS

        print(f"Téléchargement {repo_id} -> {local_dir} ...")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            allow_patterns=allow_patterns,
            token=token,
        )
        print(f"[OK] {mod} prêt dans {local_dir}")


if __name__ == "__main__":
    main()
