"""Module 2 (NLP) — Partie 4 : Fine-tuning Transformer Multi-Têtes sur Kaggle GPU.

Entraîne un seul encodeur multilingue (`xlm-roberta-base`) avec 3 têtes linéaires
(`urgency`, `subsystem`, `failure_mode`) sur `inspectra/inspectra-pcb-tickets-v1` :
- Entrée texte : `clean_ticket(text)` (phrase complète conservée pour l'attention)
- Optimiseur : `AdamW` avec LR différentiel (`encoder=2e-5`, `heads=3e-4`)
- Scheduler : Warmup linéaire (10 %) + décroissance cosinus
- Régularisation : `Dropout(0.2)`, `weight_decay=0.01`, `label_smoothing=0.05`,
  `class_weight` inversement proportionnel à la fréquence sur `train`
- Sélection du meilleur checkpoint : uniquement sur la moyenne des 3 F1 Macro sur `val`
- Évaluation finale unique sur `test` + comparaison directe avec la Baseline V0
- Upload privé optionnel vers `inspectra/inspectra-nlp-tickets` sur Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.nlp.src.model import build_multitask_transformer
from modules.nlp.src.prepare_data import (
    FAILURE_MODE_LABELS,
    SUBSYSTEM_LABELS,
    URGENCY_LABELS,
)
from modules.nlp.src.preprocess import clean_ticket
from modules.nlp.src.train_baseline import (
    compute_macro_f1,
    load_ticket_dataframe,
    save_confusion_matrix_png,
)

LABEL_MAPS: dict[str, dict[str, int]] = {
    "urgency": {lbl: i for i, lbl in enumerate(URGENCY_LABELS)},
    "subsystem": {lbl: i for i, lbl in enumerate(SUBSYSTEM_LABELS)},
    "failure_mode": {lbl: i for i, lbl in enumerate(FAILURE_MODE_LABELS)},
}
IDX_MAPS: dict[str, tuple[str, ...]] = {
    "urgency": URGENCY_LABELS,
    "subsystem": SUBSYSTEM_LABELS,
    "failure_mode": FAILURE_MODE_LABELS,
}


def set_seed(seed: int = 42) -> None:
    import torch  # type: ignore[import-not-found]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(series: pd.Series, labels: tuple[str, ...]) -> Any:
    """Calcule des poids de classe équilibrés `N / (K * count_c)` pour CrossEntropyLoss."""
    import torch  # type: ignore[import-not-found]

    counts = series.value_counts().to_dict()
    total = float(len(series))
    k = float(len(labels))
    weights = [total / (k * max(float(counts.get(lbl, 1)), 1.0)) for lbl in labels]
    return torch.tensor(weights, dtype=torch.float32)


def build_torch_dataloader(
    df: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
) -> Any:
    """Crée un DataLoader PyTorch pour un split de tickets PCB."""
    import torch  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader, Dataset  # type: ignore[import-not-found]

    texts = [clean_ticket(t) for t in df["text"].astype(str).tolist()]
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    y_u = torch.tensor([LABEL_MAPS["urgency"][v] for v in df["urgency"].astype(str)], dtype=torch.long)
    y_s = torch.tensor([LABEL_MAPS["subsystem"][v] for v in df["subsystem"].astype(str)], dtype=torch.long)
    y_f = torch.tensor([LABEL_MAPS["failure_mode"][v] for v in df["failure_mode"].astype(str)], dtype=torch.long)

    class _TicketDataset(Dataset):
        def __len__(self) -> int:
            return len(texts)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return {
                "input_ids": enc["input_ids"][idx],
                "attention_mask": enc["attention_mask"][idx],
                "urgency": y_u[idx],
                "subsystem": y_s[idx],
                "failure_mode": y_f[idx],
            }

    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(_TicketDataset(), batch_size=batch_size, shuffle=shuffle, generator=gen)


def evaluate_model(model: Any, loader: Any, device: Any) -> dict[str, Any]:
    """Évalue le modèle multi-têtes sur un DataLoader (`val` ou `test`)."""
    import torch  # type: ignore[import-not-found]

    model.eval()
    preds: dict[str, list[str]] = {"urgency": [], "subsystem": [], "failure_mode": []}
    trues: dict[str, list[str]] = {"urgency": [], "subsystem": [], "failure_mode": []}
    logits_all: dict[str, list[np.ndarray]] = {"urgency": [], "subsystem": [], "failure_mode": []}

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            lu, ls, lf = model(input_ids=input_ids, attention_mask=attention_mask)

            for name, logits in (("urgency", lu), ("subsystem", ls), ("failure_mode", lf)):
                np_logits = logits.detach().cpu().numpy()
                logits_all[name].append(np_logits)
                pred_idx = np_logits.argmax(axis=1).tolist()
                true_idx = batch[name].cpu().numpy().tolist()
                preds[name].extend(IDX_MAPS[name][i] for i in pred_idx)
                trues[name].extend(IDX_MAPS[name][i] for i in true_idx)

    metrics: dict[str, Any] = {"targets": {}, "preds": preds, "trues": trues, "logits": {}}
    f1_list: list[float] = []
    for name in ("urgency", "subsystem", "failure_mode"):
        f1 = compute_macro_f1(trues[name], preds[name], IDX_MAPS[name])
        acc = float(np.mean([yt == yp for yt, yp in zip(trues[name], preds[name])]))
        metrics["targets"][name] = {
            "f1_macro": round(f1, 4),
            "accuracy": round(acc, 4),
        }
        metrics["logits"][name] = np.concatenate(logits_all[name], axis=0)
        f1_list.append(f1)

    metrics["mean_f1_macro"] = round(float(np.mean(f1_list)), 4)
    return metrics


def save_training_curves(history: list[dict[str, float]], out_path: Path) -> None:
    """Enregistre les courbes de loss et F1 Macro par époque."""
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].set_title("Perte Multi-Tâches (Train)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_mean_f1"] for h in history], marker="o", linewidth=2, label="Val Mean F1")
    axes[1].plot(epochs, [h["val_urgency_f1"] for h in history], linestyle="--", label="Val Urgency F1")
    axes[1].plot(epochs, [h["val_subsystem_f1"] for h in history], linestyle="--", label="Val Subsystem F1")
    axes[1].plot(epochs, [h["val_failure_mode_f1"] for h in history], linestyle="--", label="Val Failure Mode F1")
    axes[1].set_title("Évolution F1 Macro sur Validation")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("F1 Macro")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def push_artifacts_to_hub(out_dir: Path, repo_id: str, subdir: str, token: str | None = None) -> None:
    """Pousse le checkpoint, le tokenizer et les métriques sur Hugging Face Hub (privé)."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    hf_token = token or os.getenv("HF_TOKEN")
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="model",
        path_in_repo=subdir,
        commit_message=f"Upload NLP multi-task Transformer artifacts ({subdir})",
    )
    print(f"[HF Hub] Artefacts NLP sauvegardés dans {repo_id}/{subdir}")


def train_transformer(args: argparse.Namespace) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore[import-not-found]

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_ticket_dataframe(manifest_path=args.manifest, hf_repo=args.hf_repo)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    print(f"[NLP Transformer] Modèle={args.model_name} | Device={device} | Train={len(train_df)} Val={len(val_df)} Test={len(test_df)}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_loader = build_torch_dataloader(train_df, tokenizer, args.max_length, args.batch_size, shuffle=True, seed=args.seed)
    val_loader = build_torch_dataloader(val_df, tokenizer, args.max_length, args.batch_size, shuffle=False)
    test_loader = build_torch_dataloader(test_df, tokenizer, args.max_length, args.batch_size, shuffle=False)

    model = build_multitask_transformer(model_name=args.model_name, dropout=args.dropout, pretrained=True).to(device)

    # Pertes pondérées par classe + label smoothing léger (0.05)
    loss_u_fn = nn.CrossEntropyLoss(
        weight=compute_class_weights(train_df["urgency"], URGENCY_LABELS).to(device),
        label_smoothing=args.label_smoothing,
    )
    loss_s_fn = nn.CrossEntropyLoss(
        weight=compute_class_weights(train_df["subsystem"], SUBSYSTEM_LABELS).to(device),
        label_smoothing=args.label_smoothing,
    )
    loss_f_fn = nn.CrossEntropyLoss(
        weight=compute_class_weights(train_df["failure_mode"], FAILURE_MODE_LABELS).to(device),
        label_smoothing=args.label_smoothing,
    )

    # LR différentiel : encodeur doux (2e-5), nouvelles têtes plus rapides (3e-4)
    encoder_params = list(model.encoder.parameters())
    head_params = (
        list(model.head_urgency.parameters())
        + list(model.head_subsystem.parameters())
        + list(model.head_failure_mode.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": args.encoder_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = max(1, int(0.10 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, float]] = []
    ckpt_path = out_dir / "best_nlp_transformer.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y_u = batch["urgency"].to(device)
            y_s = batch["subsystem"].to(device)
            y_f = batch["failure_mode"].to(device)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                lu, ls, lf = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = 1.2 * loss_u_fn(lu, y_u) + 1.0 * loss_s_fn(ls, y_s) + 1.2 * loss_f_fn(lf, y_f)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())

        avg_loss = running_loss / max(len(train_loader), 1)
        val_res = evaluate_model(model, val_loader, device)
        val_mean_f1 = val_res["mean_f1_macro"]
        u_f1 = val_res["targets"]["urgency"]["f1_macro"]
        s_f1 = val_res["targets"]["subsystem"]["f1_macro"]
        f_f1 = val_res["targets"]["failure_mode"]["f1_macro"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_mean_f1": val_mean_f1,
                "val_urgency_f1": u_f1,
                "val_subsystem_f1": s_f1,
                "val_failure_mode_f1": f_f1,
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"val_mean_F1={val_mean_f1:.4f} (urg={u_f1:.4f}, sub={s_f1:.4f}, fm={f_f1:.4f})"
        )

        if val_mean_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_mean_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_name": args.model_name,
                    "max_length": args.max_length,
                    "dropout": args.dropout,
                    "best_epoch": best_epoch,
                    "best_val_mean_f1": best_val_f1,
                    "labels": {
                        "urgency": list(URGENCY_LABELS),
                        "subsystem": list(SUBSYSTEM_LABELS),
                        "failure_mode": list(FAILURE_MODE_LABELS),
                    },
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[EarlyStopping] Arrêt anticipé à l'époque {epoch} (meilleure époque : {best_epoch}).")
                break

    # Sauvegarde du tokenizer (requis pour l'inférence locale / ONNX)
    tokenizer_dir = out_dir / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))
    save_training_curves(history, out_dir / "training_curves_nlp.png")

    # Recharge du meilleur checkpoint sur val → évaluation finale unique sur test
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    val_final = evaluate_model(model, val_loader, device)
    test_final = evaluate_model(model, test_loader, device)

    for target in ("urgency", "subsystem", "failure_mode"):
        save_confusion_matrix_png(
            y_true=test_final["trues"][target],
            y_pred=test_final["preds"][target],
            labels=IDX_MAPS[target],
            title=f"{args.model_name} — {target} (Test F1={test_final['targets'][target]['f1_macro']:.2%})",
            out_path=out_dir / f"cm_{target}.png",
        )

    summary: dict[str, Any] = {
        "model_name": args.model_name,
        "max_length": args.max_length,
        "best_epoch": best_epoch,
        "val_mean_f1_macro": val_final["mean_f1_macro"],
        "test_mean_f1_macro": test_final["mean_f1_macro"],
        "val_targets": val_final["targets"],
        "test_targets": test_final["targets"],
        "history": history,
    }
    (out_dir / "metrics_nlp.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== RÉSUMÉ FINAL {args.model_name.upper()} (meilleure époque {best_epoch}) ===")
    for target in ("urgency", "subsystem", "failure_mode"):
        vf = val_final["targets"][target]["f1_macro"]
        tf = test_final["targets"][target]["f1_macro"]
        ta = test_final["targets"][target]["accuracy"]
        print(f"  - {target:13s} | Val F1={vf:.4f} | Test F1={tf:.4f} | Test Acc={ta:.4f}")
    print(f"\n  Moyenne 3 cibles | Val F1={val_final['mean_f1_macro']:.4f} | Test F1={test_final['mean_f1_macro']:.4f}")
    print(f"  Checkpoint       : {ckpt_path}")

    if args.push_to_hub:
        subdir = args.hub_subdir or args.model_name.replace("/", "_")
        push_artifacts_to_hub(out_dir=out_dir, repo_id=args.push_to_hub, subdir=subdir)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning Transformer multi-têtes PCB (Inspectra).")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--hf_repo", type=str, default=None, help="Ex: inspectra/inspectra-pcb-tickets-v1")
    parser.add_argument("--model_name", type=str, default="xlm-roberta-base")
    parser.add_argument("--out_dir", type=str, default="reports/nlp_xlm_roberta")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--encoder_lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push_to_hub", type=str, default=None, help="Ex: inspectra/inspectra-nlp-tickets")
    parser.add_argument("--hub_subdir", type=str, default="xlm_roberta_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_transformer(args)


if __name__ == "__main__":
    main()

