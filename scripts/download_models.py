"""Télécharge les artefacts modèles (poids .pt / .onnx / adapters LoRA) depuis Hugging Face Hub.

Usage :
    export HF_TOKEN=hf_xxx
    python scripts/download_models.py --module vision
"""

import argparse
import os
from pathlib import Path

from core.config import PROJECT_ROOT, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Download versioned model artifacts from Hugging Face Hub.")
    parser.add_argument("--module", choices=["vision", "nlp", "llm", "all"], default="all")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    cfg = load_config()
    hf_models = cfg["huggingface"]["models"]
    token = os.getenv("HF_TOKEN")
    targets = ["vision", "nlp", "llm"] if args.module == "all" else [args.module]

    for mod in targets:
        repo_key = "llm_lora" if mod == "llm" else mod
        repo_id = hf_models[repo_key]
        if "YOUR_HF_ORG" in repo_id:
            print(f"[SKIP] Configurez huggingface.models.{repo_key} dans configs/config.yaml")
            continue
        local_dir = PROJECT_ROOT / "models_artifacts" / mod
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"Téléchargement {repo_id} -> {local_dir} ...")
        snapshot_download(repo_id=repo_id, local_dir=str(local_dir), token=token)
        print(f"[OK] {mod}")


if __name__ == "__main__":
    main()

