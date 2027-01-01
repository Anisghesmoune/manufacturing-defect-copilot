"""Télécharge les artefacts d'inférence (ONNX + calibration.json) depuis Hugging Face Hub.

Usage :
    export HF_TOKEN=hf_xxx
    python3 scripts/download_models.py --module all
    python3 scripts/download_models.py --check   # les fichiers présents sont-ils ceux de la démo ?
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import PROJECT_ROOT, load_config  # noqa: E402

VISION_INFERENCE_PATTERNS = [
    "efficientnet_b0_v5/efficientnet_b0.onnx",
    "efficientnet_b0_v5/calibration.json",
    "yolo_defaut_v1/yolo.onnx",
    "yolo_defaut_v1/yolo_calibration.json",
]

NLP_INFERENCE_PATTERNS = [
    "xlm_roberta_v2/nlp_multitask_int8.onnx",
    "xlm_roberta_v2/calibration_nlp.json",
    "xlm_roberta_v2/tokenizer/tokenizer.json",
    "xlm_roberta_v2/tokenizer/tokenizer_config.json",
]

RAG_INFERENCE_PATTERNS = [
    "pcb_sop_v2_e5_small/embedder_int8.onnx",
    "pcb_sop_v2_e5_small/chunks.jsonl",
    "pcb_sop_v2_e5_small/embeddings.npy",
    "pcb_sop_v2_e5_small/sop_index.faiss",
    "pcb_sop_v2_e5_small/index_meta.json",
    "pcb_sop_v2_e5_small/tokenizer/tokenizer.json",
    "pcb_sop_v2_e5_small/tokenizer/tokenizer_config.json",
]


def check_files(root: Path = PROJECT_ROOT) -> list[str]:
    """Compare les modèles présents aux empreintes de la démo (`configs/models.sha256`)."""
    problems = []
    for line in (PROJECT_ROOT / "configs" / "models.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        path = root / name
        if not path.exists():
            problems.append(f"absent : {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"autre version : {name}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Download versioned model artifacts from Hugging Face Hub.")
    parser.add_argument("--module", choices=["vision", "nlp", "rag", "llm", "all"], default="vision")
    parser.add_argument("--full", action="store_true", help="Télécharger tout le dépôt (y compris les .pt et plots)")
    parser.add_argument("--check", action="store_true", help="Comparer les fichiers présents à ceux de la démo, sans télécharger")
    args = parser.parse_args()

    if args.check:
        problems = check_files()
        print("\n".join(problems) or "[OK] mêmes fichiers que la démo")
        sys.exit(bool(problems))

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
