"""Module 3 (RAG) — Partie 3 : Indexation Embeddings Multilingues, FAISS & Export ONNX INT8.

Exécuté sur Kaggle (GPU ou CPU, ~45 secondes) :
1. Découpe toutes les fiches SOP (`data/knowledge_base/sops/*.md`) via `chunker.py`.
2. Encode les chunks enrichis avec un modèle d'embeddings multilingue HF :
   - Par défaut : `intfloat/multilingual-e5-small` (384 dims, 100 langues FR/EN, ~118 Mo en INT8 ONNX,
     < 8 ms/requête sur CPU local — idéal pour `.venv` sans PyTorch !).
   - Alternative : `BAAI/bge-m3` (1 024 dims, ~560 Mo en INT8 ONNX).
3. Construit et sauvegarde :
   - `chunks.jsonl` (les 23 chunks structurés)
   - `embeddings.npy` (vecteurs normalisés L2 en float32)
   - `sop_index.faiss` (`faiss.IndexFlatIP`, si `faiss` est installé)
   - `embedder_int8.onnx` + `tokenizer/tokenizer.json` (pour encoder les requêtes en local sans PyTorch !)
   - `index_meta.json` (modèle, préfixes query/passage, dimension, date)
4. Évalue automatiquement **BM25 seul** vs **Dense seul** vs **Hybride RRF** (`Recall@1`, `Recall@3`, `MRR`)
   et pousse les artefacts légers en privé sur `inspectra/inspectra-rag-index`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.rag.src.chunker import load_all_sop_chunks, save_chunks_jsonl


def _get_e5_prefixes(model_name: str) -> tuple[str, str]:
    """Les modèles `e5` exigent les préfixes `'query: '` et `'passage: '` ; `bge` n'en a pas besoin."""
    if "e5" in model_name.lower():
        return "query: ", "passage: "
    return "", ""


def build_rag_index(
    sops_dir: Path,
    out_dir: Path,
    model_name: str = "intfloat/multilingual-e5-small",
    max_length: int = 256,
    quantize_int8: bool = True,
    push_to_hub: str | None = None,
    hub_subdir: str = "pcb_sop_e5_small_v1",
) -> dict[str, Any]:
    """Indexe les SOP PCB, construit FAISS, exporte l'embedder ONNX INT8 et évalue le RAG."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]

    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = load_all_sop_chunks(sops_dir)
    save_chunks_jsonl(chunks, out_dir / "chunks.jsonl")

    query_prefix, passage_prefix = _get_e5_prefixes(model_name)
    print(f"[RAG Index] {len(chunks)} chunks | Modèle={model_name} | Préfixes=('{query_prefix}', '{passage_prefix}')")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer_dir = out_dir / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))

    base_model = AutoModel.from_pretrained(model_name)
    base_model.eval()

    class _NormalizedMeanPoolEncoder(nn.Module):
        def __init__(self, enc: Any) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
            token_emb = out.last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(token_emb.dtype)
            pooled = (token_emb * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            return torch.nn.functional.normalize(pooled, p=2, dim=1)

    encoder = _NormalizedMeanPoolEncoder(base_model).eval()

    # 1) Encodage des chunks SOP (vecteurs normalisés L2)
    passages = [f"{passage_prefix}{c.enriched_text}" for c in chunks]
    enc_batch = tokenizer(
        passages,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        doc_embeddings = encoder(enc_batch["input_ids"], enc_batch["attention_mask"]).cpu().numpy().astype(np.float32)

    np.save(out_dir / "embeddings.npy", doc_embeddings)
    dim = int(doc_embeddings.shape[1])
    print(f"[RAG Index] Embeddings calculés : forme {doc_embeddings.shape} (L2 normalisés)")

    # 2) Index FAISS IndexFlatIP (produit scalaire sur vecteurs L2 = similarité cosinus exacte)
    faiss_saved = False
    try:
        import faiss  # type: ignore[import-not-found]

        index = faiss.IndexFlatIP(dim)
        index.add(doc_embeddings)
        faiss.write_index(index, str(out_dir / "sop_index.faiss"))
        faiss_saved = True
        print(f"[FAISS] IndexFlatIP sauvegardé : {out_dir / 'sop_index.faiss'} ({index.ntotal} vecteurs)")
    except ImportError:
        print("[FAISS] faiss-cpu non installé ici — `embeddings.npy` reste 100 % utilisable via NumPy.")

    # 3) Export ONNX + Quantification INT8 de l'encodeur (pour requêtes live sans PyTorch !)
    dummy = tokenizer(
        f"{query_prefix}PCB defect: missing_hole | subsystem: cnc_drilling",
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    fp32_path = out_dir / "embedder.onnx"
    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["embedding"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "embedding": {0: "batch"},
        },
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(encoder, (dummy["input_ids"], dummy["attention_mask"]), str(fp32_path), **export_kwargs)
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX RAG] Export FP32 réussi : {fp32_path} ({fp32_mb:.1f} Mo)")

    final_onnx_name = fp32_path.name
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        with torch.no_grad():
            torch_vec = encoder(dummy["input_ids"], dummy["attention_mask"]).numpy()
        sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        ort_in = {
            "input_ids": dummy["input_ids"].numpy().astype(np.int64),
            "attention_mask": dummy["attention_mask"].numpy().astype(np.int64),
        }
        onnx_vec = sess.run(["embedding"], ort_in)[0]
        max_diff = float(np.max(np.abs(torch_vec - onnx_vec)))
        print(f"[ONNX RAG] Parité FP32 vérifiée : max |PyTorch - ONNX| = {max_diff:.2e}")

        if quantize_int8:
            from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]

            int8_path = out_dir / "embedder_int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QInt8,
            )
            int8_mb = int8_path.stat().st_size / (1024 * 1024)
            sess_q = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
            q_vec = sess_q.run(["embedding"], ort_in)[0]
            cos_q = float(np.dot(onnx_vec[0], q_vec[0]))
            print(f"[ONNX RAG] Quantification INT8 : {int8_path} ({int8_mb:.1f} Mo, ÷{fp32_mb / max(int8_mb, 1):.1f}, cos(FP32,INT8)={cos_q:.4f})")
            final_onnx_name = int8_path.name
            fp32_path.unlink(missing_ok=True)
    except ImportError:
        print("[ONNX RAG] onnxruntime non installé ici — quantification INT8 ignorée.")

    meta: dict[str, Any] = {
        "model_name": model_name,
        "embedding_dim": dim,
        "num_chunks": len(chunks),
        "max_length": max_length,
        "query_prefix": query_prefix,
        "passage_prefix": passage_prefix,
        "onnx_file": final_onnx_name,
        "has_faiss_index": faiss_saved,
    }
    (out_dir / "index_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4) Évaluation comparative immédiate BM25 vs Dense vs Hybride RRF
    from modules.rag.src.evaluate_rag import RAG_EVAL_BENCHMARK, evaluate_retriever_fn
    from modules.rag.src.hybrid_search import BM25Index, cosine_similarity_matrix, reciprocal_rank_fusion

    bm25 = BM25Index([c.enriched_text for c in chunks])
    encode_q = load_query_encoder(out_dir)

    def dense_rank(q: str) -> list[int]:
        sims = cosine_similarity_matrix(encode_q(q), doc_embeddings)
        return sorted(range(len(chunks)), key=lambda i: (-float(sims[i]), i))

    def hybrid_rank(q: str) -> list[int]:
        return [idx for idx, _ in reciprocal_rank_fusion(dense_rank(q), bm25.rank(q), k=60)]

    eval_summary = {
        "bm25_only": evaluate_retriever_fn(chunks, bm25.rank),
        "dense_only": evaluate_retriever_fn(chunks, dense_rank),
        "hybrid_rrf": evaluate_retriever_fn(chunks, hybrid_rank),
    }

    # Calibration expérimentale du seuil d'abstention (In-Domain PCB vs Out-Of-Domain)
    ood_queries = [
        "Recette de pizza quatre fromages au four traditionnel",
        "Quel temps fera-t-il demain à Alger ?",
        "Résultat du match de football de la Ligue des Champions",
        "Comment rédiger une lettre de motivation pour un stage marketing ?",
    ]
    in_domain_top1 = [float(cosine_similarity_matrix(encode_q(item["query"]), doc_embeddings).max()) for item in RAG_EVAL_BENCHMARK]
    ood_top1 = [float(cosine_similarity_matrix(encode_q(q), doc_embeddings).max()) for q in ood_queries]
    in_min, in_med = min(in_domain_top1), float(np.median(in_domain_top1))
    ood_max = max(ood_top1)
    recommended_threshold = round((in_min + ood_max) / 2.0, 4)

    threshold_cal = {
        "in_domain_min_cos": round(in_min, 4),
        "in_domain_median_cos": round(in_med, 4),
        "out_of_domain_max_cos": round(ood_max, 4),
        "recommended_min_relevance_score": recommended_threshold,
    }
    meta["threshold_calibration"] = threshold_cal
    (out_dir / "index_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    eval_summary["threshold_calibration"] = threshold_cal
    (out_dir / "rag_eval_metrics.json").write_text(json.dumps(eval_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== ÉVALUATION COMPARATIVE RAG (16 requêtes PCB FR/EN) ===")
    for name in ("bm25_only", "dense_only", "hybrid_rrf"):
        rep = eval_summary[name]
        print(
            f"  - {name:12s} | Recall@1={rep['recall@1']:.2%} | "
            f"Recall@3={rep['recall@3']:.2%} | Recall@4={rep['recall@4']:.2%} | MRR={rep['mrr']:.4f}"
        )
    print(
        f"\n=== CALIBRATION EXPÉRIMENTALE DU SEUIL D'ABSTENTION ===\n"
        f"  In-Domain (16 requêtes PCB) : min={in_min:.4f} | médiane={in_med:.4f}\n"
        f"  Out-Of-Domain (4 hors-sujet): max={ood_max:.4f}\n"
        f"  Seuil recommandé            : {recommended_threshold:.4f}"
    )

    # 5) Upload privé vers Hugging Face Hub (optionnel)
    if push_to_hub:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi(token=os.getenv("HF_TOKEN"))
        api.create_repo(repo_id=push_to_hub, repo_type="model", private=True, exist_ok=True)
        files_to_upload = [
            final_onnx_name,
            "chunks.jsonl",
            "embeddings.npy",
            "index_meta.json",
            "rag_eval_metrics.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ]
        if faiss_saved:
            files_to_upload.append("sop_index.faiss")
        for rel in files_to_upload:
            fpath = out_dir / rel
            if fpath.exists():
                api.upload_file(
                    path_or_fileobj=str(fpath),
                    path_in_repo=f"{hub_subdir}/{rel}",
                    repo_id=push_to_hub,
                    repo_type="model",
                    commit_message=f"Upload RAG index artifact {rel}",
                )
        print(f"[HF Hub] Index RAG + Embedder ONNX sauvegardés dans {push_to_hub}/{hub_subdir}")

    return {"meta": meta, "eval": eval_summary}


def load_query_encoder(index_dir: str | Path) -> Callable[[str], np.ndarray]:
    """Charge l'encodeur ONNX + `tokenizers` (compatible 0.x et 1.0+) pour encoder 1 requête."""
    import onnxruntime as ort  # type: ignore[import-not-found]
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    folder = Path(index_dir)
    meta = json.loads((folder / "index_meta.json").read_text(encoding="utf-8"))
    onnx_path = folder / meta["onnx_file"]
    tok_path = folder / "tokenizer" / "tokenizer.json"
    max_length = int(meta.get("max_length", 256))
    query_prefix = str(meta.get("query_prefix", ""))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    raw_tok = Tokenizer.from_file(str(tok_path))
    if hasattr(raw_tok, "enable_truncation"):
        raw_tok.enable_truncation(max_length=max_length)
        tok = raw_tok
    elif hasattr(raw_tok, "compile"):
        tok = raw_tok.compile()
    else:
        tok = raw_tok

    def _encode(query: str) -> np.ndarray:
        enc = tok.encode(f"{query_prefix}{query}")
        ids = list(enc.ids)
        mask = list(enc.attention_mask)
        if len(ids) > max_length:
            ids = ids[: max_length - 1] + [ids[-1]]
            mask = mask[:max_length]
        vec = sess.run(
            ["embedding"],
            {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.array([mask], dtype=np.int64),
            },
        )[0][0]
        return vec.astype(np.float32)

    return _encode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construit l'index RAG PCB (Embeddings + FAISS + ONNX INT8).")
    parser.add_argument("--sops_dir", type=Path, default=Path("data/knowledge_base/sops"))
    parser.add_argument("--out_dir", type=Path, default=Path("models_artifacts/rag/pcb_sop_e5_small_v1"))
    parser.add_argument("--model_name", type=str, default="intfloat/multilingual-e5-small")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--no_quantize_int8", action="store_true")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Ex: inspectra/inspectra-rag-index")
    parser.add_argument("--hub_subdir", type=str, default="pcb_sop_e5_small_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_rag_index(
        sops_dir=args.sops_dir,
        out_dir=args.out_dir,
        model_name=args.model_name,
        max_length=args.max_length,
        quantize_int8=not args.no_quantize_int8,
        push_to_hub=args.push_to_hub,
        hub_subdir=args.hub_subdir,
    )


if __name__ == "__main__":
    main()

