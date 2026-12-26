"""Module 2 (NLP) — Partie 4 : Fine-tuning Transformer Multi-Têtes sur Kaggle GPU (v2).

Entraîne un seul encodeur multilingue (`xlm-roberta-base`) avec 3 têtes linéaires
(`urgency`, `subsystem`, `failure_mode`) sur `inspectra/inspectra-pcb-tickets-v1`,
avec support du co-entraînement auxiliaire sur de **vrais ordres de travail publics**
(`--aux_hf_repo karthe05/maintenance-work-order-triage-data`) via `ignore_index=-100` :
- Sur les tickets PCB : les 3 têtes apprennent (`urgency`, `subsystem`, `failure_mode`).
- Sur les tickets publics `karthe05` : seule la tête `urgency` (et l'encodeur partagé)
  apprend la gravité industrielle (`STOP_NOW→critical`, `TODAY→high`, `PLAN→medium`,
  `MONITOR→low`), tandis que `subsystem` et `failure_mode` reçoivent `-100` (ignorés).
- Évaluation finale double :
  1. Test PCB bilingue anti-fuite (`inspectra/inspectra-pcb-tickets-v1`, 3 cibles)
  2. Test public industriel réel (`karthe05`, 1 500 tickets sur `urgency`).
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

IGNORE_INDEX: int = -100

# Mapping exact 1-pour-1 entre karthe05 (MaintNorm/MaintIE) et UrgencyLevel (core/schemas.py)
KARTHE_PRIORITY_MAP: dict[str, str] = {
    "STOP_NOW": "critical",
    "TODAY": "high",
    "PLAN": "medium",
    "MONITOR": "low",
}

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


def prepare_aux_dataframe(
    raw_df: pd.DataFrame,
    max_samples: int | None = 800,
    seed: int = 42,
) -> pd.DataFrame:
    """Convertit un DataFrame `karthe05` au schéma Inspectra (avec `subsystem`/`failure_mode` masqués).

    Priorise les tickets réels (`source == 'real'`) et équilibre les 4 niveaux d'urgence
    lorsqu'on sous-échantillonne à `max_samples`.
    """
    df = raw_df.copy()
    if "priority" not in df.columns or "text" not in df.columns:
        raise ValueError("Le dataset auxiliaire doit contenir les colonnes 'text' et 'priority'.")

    df["urgency"] = df["priority"].astype(str).map(KARTHE_PRIORITY_MAP)
    df = df.dropna(subset=["urgency", "text"]).reset_index(drop=True)

    # Priorité aux vrais tickets techniciens (`source == 'real'`)
    if "source" in df.columns:
        df["_is_real"] = (df["source"].astype(str).str.lower() == "real").astype(int)
    else:
        df["_is_real"] = 1

    if max_samples is not None and len(df) > max_samples:
        per_class = max(1, max_samples // len(URGENCY_LABELS))
        sampled_parts: list[pd.DataFrame] = []
        for urg in URGENCY_LABELS:
            sub = df[df["urgency"] == urg]
            if sub.empty:
                continue
            real_sub = sub[sub["_is_real"] == 1]
            syn_sub = sub[sub["_is_real"] == 0]
            if len(real_sub) >= per_class:
                picked = real_sub.sample(n=per_class, random_state=seed)
            else:
                needed = per_class - len(real_sub)
                extra = syn_sub.sample(n=min(needed, len(syn_sub)), random_state=seed) if not syn_sub.empty else syn_sub
                picked = pd.concat([real_sub, extra], ignore_index=True)
            sampled_parts.append(picked)
        df = pd.concat(sampled_parts, ignore_index=True)

    return pd.DataFrame(
        {
            "text": df["text"].astype(str).tolist(),
            "urgency": df["urgency"].astype(str).tolist(),
            "subsystem": [None] * len(df),
            "failure_mode": [None] * len(df),
            "domain": ["public_mwo"] * len(df),
        }
    )


def load_aux_public_splits(
    aux_hf_repo: str,
    aux_max_samples: int = 800,
    seed: int = 42,
    hf_token: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge `train` (sous-échantillonné équilibré) et `test` complet depuis un repo public HF."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    token = hf_token or os.getenv("HF_TOKEN")
    ds_dict = load_dataset(aux_hf_repo, token=token)
    aux_train = prepare_aux_dataframe(ds_dict["train"].to_pandas(), max_samples=aux_max_samples, seed=seed)
    aux_test = prepare_aux_dataframe(ds_dict["test"].to_pandas(), max_samples=None, seed=seed)
    return aux_train, aux_test


def compute_class_weights(series: pd.Series, labels: tuple[str, ...]) -> Any:
    """Calcule des poids de classe équilibrés `N / (K * count_c)` en ignorant les valeurs nulles."""
    import torch  # type: ignore[import-not-found]

    valid = series.dropna().astype(str)
    counts = valid.value_counts().to_dict()
    total = float(max(len(valid), 1))
    k = float(len(labels))
    weights = [total / (k * max(float(counts.get(lbl, 1)), 1.0)) for lbl in labels]
    return torch.tensor(weights, dtype=torch.float32)


def masked_ce_loss(loss_fn: Any, logits: Any, targets: Any) -> Any:
    """Calcule CrossEntropyLoss sans jamais produire NaN si tout le batch vaut IGNORE_INDEX."""
    valid = targets != IGNORE_INDEX
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return loss_fn(logits, targets)


def _encode_target_column(series: pd.Series, label_map: dict[str, int]) -> list[int]:
    encoded: list[int] = []
    for val in series.tolist():
        if val is None or (isinstance(val, float) and np.isnan(val)):
            encoded.append(IGNORE_INDEX)
        else:
            encoded.append(label_map[str(val)])
    return encoded


def build_torch_dataloader(
    df: pd.DataFrame,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
) -> Any:
    """Crée un DataLoader PyTorch pour un split (supporte `None` → `IGNORE_INDEX = -100`)."""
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
    y_u = torch.tensor(_encode_target_column(df["urgency"], LABEL_MAPS["urgency"]), dtype=torch.long)
    y_s = torch.tensor(_encode_target_column(df["subsystem"], LABEL_MAPS["subsystem"]), dtype=torch.long)
    y_f = torch.tensor(_encode_target_column(df["failure_mode"], LABEL_MAPS["failure_mode"]), dtype=torch.long)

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


def freeze_lower_encoder_layers(model: Any, num_layers_to_freeze: int) -> int:
    """Gèle les `num_layers_to_freeze` premières couches du Transformer pour limiter l'overfitting."""
    if num_layers_to_freeze <= 0:
        return 0

    layers = None
    if hasattr(model.encoder, "encoder") and hasattr(model.encoder.encoder, "layer"):
        layers = model.encoder.encoder.layer  # XLM-RoBERTa / BERT / RoBERTa
    elif hasattr(model.encoder, "transformer") and hasattr(model.encoder.transformer, "layer"):
        layers = model.encoder.transformer.layer  # DistilBERT

    if layers is None:
        return 0

    frozen = 0
    for layer in layers[:num_layers_to_freeze]:
        for param in layer.parameters():
            param.requires_grad = False
        frozen += 1
    return frozen


def evaluate_model(
    model: Any,
    loader: Any,
    device: Any,
    targets_to_eval: tuple[str, ...] = ("urgency", "subsystem", "failure_mode"),
) -> dict[str, Any]:
    """Évalue le modèle multi-têtes sur un DataLoader (`val`, `test` PCB ou `test` public)."""
    import torch  # type: ignore[import-not-found]

    model.eval()
    preds: dict[str, list[str]] = {name: [] for name in targets_to_eval}
    trues: dict[str, list[str]] = {name: [] for name in targets_to_eval}
    logits_all: dict[str, list[np.ndarray]] = {name: [] for name in targets_to_eval}

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            lu, ls, lf = model(input_ids=input_ids, attention_mask=attention_mask)
            head_map = {"urgency": lu, "subsystem": ls, "failure_mode": lf}

            for name in targets_to_eval:
                np_logits = head_map[name].detach().cpu().numpy()
                true_arr = batch[name].cpu().numpy()
                valid_mask = true_arr != IGNORE_INDEX
                if not valid_mask.any():
                    continue
                valid_logits = np_logits[valid_mask]
                valid_trues = true_arr[valid_mask].tolist()
                valid_preds = valid_logits.argmax(axis=1).tolist()

                logits_all[name].append(valid_logits)
                preds[name].extend(IDX_MAPS[name][i] for i in valid_preds)
                trues[name].extend(IDX_MAPS[name][i] for i in valid_trues)

    metrics: dict[str, Any] = {"targets": {}, "preds": preds, "trues": trues, "logits": {}}
    f1_list: list[float] = []
    for name in targets_to_eval:
        f1 = compute_macro_f1(trues[name], preds[name], IDX_MAPS[name])
        acc = float(np.mean([yt == yp for yt, yp in zip(trues[name], preds[name])]))
        metrics["targets"][name] = {
            "f1_macro": round(f1, 4),
            "accuracy": round(acc, 4),
            "n_samples": len(trues[name]),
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
    axes[1].set_title("Évolution F1 Macro sur Validation PCB")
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
    pcb_train_df = df[df["split"] == "train"][["text", "urgency", "subsystem", "failure_mode"]].copy()
    pcb_train_df["domain"] = "pcb"
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    aux_test_df: pd.DataFrame | None = None
    aux_train_count = 0
    if args.aux_hf_repo:
        aux_train_df, aux_test_df = load_aux_public_splits(
            aux_hf_repo=args.aux_hf_repo,
            aux_max_samples=args.aux_max_samples,
            seed=args.seed,
        )
        aux_train_count = len(aux_train_df)
        train_df = pd.concat([pcb_train_df, aux_train_df], ignore_index=True)
        print(
            f"[Co-Entraînement] PCB Train={len(pcb_train_df)} + Public ({args.aux_hf_repo}) "
            f"Train={aux_train_count} (masqué -100 sur sub/fm) | Public Test={len(aux_test_df)}"
        )
    else:
        train_df = pcb_train_df.reset_index(drop=True)

    print(
        f"[NLP Transformer] Modèle={args.model_name} | Device={device} | "
        f"Train total={len(train_df)} Val PCB={len(val_df)} Test PCB={len(test_df)}"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_loader = build_torch_dataloader(train_df, tokenizer, args.max_length, args.batch_size, shuffle=True, seed=args.seed)
    val_loader = build_torch_dataloader(val_df, tokenizer, args.max_length, args.batch_size, shuffle=False)
    test_loader = build_torch_dataloader(test_df, tokenizer, args.max_length, args.batch_size, shuffle=False)

    model = build_multitask_transformer(model_name=args.model_name, dropout=args.dropout, pretrained=True).to(device)
    frozen_layers = freeze_lower_encoder_layers(model, args.freeze_layers)
    if frozen_layers > 0:
        print(f"[Régularisation] {frozen_layers} couches basses de l'encodeur gelées.")

    # Pertes pondérées par classe + ignore_index=-100 + label smoothing léger (0.05)
    loss_u_fn = nn.CrossEntropyLoss(
        weight=compute_class_weights(train_df["urgency"], URGENCY_LABELS).to(device),
        label_smoothing=args.label_smoothing,
        ignore_index=IGNORE_INDEX,
    )
    loss_s_fn = nn.CrossEntropyLoss(
        weight=compute_class_weights(train_df["subsystem"], SUBSYSTEM_LABELS).to(device),
        label_smoothing=args.label_smoothing,
        ignore_index=IGNORE_INDEX,
    )
    loss_f_fn = nn.CrossEntropyLoss(
        weight=compute_class_weights(train_df["failure_mode"], FAILURE_MODE_LABELS).to(device),
        label_smoothing=args.label_smoothing,
        ignore_index=IGNORE_INDEX,
    )

    # LR différentiel : encodeur doux (2e-5), nouvelles têtes plus rapides (3e-4)
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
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
                loss = (
                    1.2 * masked_ce_loss(loss_u_fn, lu, y_u)
                    + 1.0 * masked_ce_loss(loss_s_fn, ls, y_s)
                    + 1.2 * masked_ce_loss(loss_f_fn, lf, y_f)
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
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
                    "aux_hf_repo": args.aux_hf_repo,
                    "aux_train_samples": aux_train_count,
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

    # Recharge du meilleur checkpoint sur val → évaluation finale unique sur test PCB
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    val_final = evaluate_model(model, val_loader, device)
    test_final = evaluate_model(model, test_loader, device)

    for target in ("urgency", "subsystem", "failure_mode"):
        save_confusion_matrix_png(
            y_true=test_final["trues"][target],
            y_pred=test_final["preds"][target],
            labels=IDX_MAPS[target],
            title=f"{args.model_name} — {target} (Test PCB F1={test_final['targets'][target]['f1_macro']:.2%})",
            out_path=out_dir / f"cm_{target}.png",
        )

    # Benchmark externe sur le test public réel (1 500 ordres de travail) si activé
    public_test_summary: dict[str, Any] | None = None
    if aux_test_df is not None:
        aux_test_loader = build_torch_dataloader(aux_test_df, tokenizer, args.max_length, args.batch_size * 2, shuffle=False)
        pub_res = evaluate_model(model, aux_test_loader, device, targets_to_eval=("urgency",))
        public_test_summary = {
            "repo": args.aux_hf_repo,
            "urgency": pub_res["targets"]["urgency"],
        }
        save_confusion_matrix_png(
            y_true=pub_res["trues"]["urgency"],
            y_pred=pub_res["preds"]["urgency"],
            labels=URGENCY_LABELS,
            title=f"Benchmark Public ({args.aux_hf_repo}) — urgency (F1={pub_res['targets']['urgency']['f1_macro']:.2%})",
            out_path=out_dir / "cm_public_urgency.png",
        )

    summary: dict[str, Any] = {
        "model_name": args.model_name,
        "max_length": args.max_length,
        "freeze_layers": frozen_layers,
        "aux_hf_repo": args.aux_hf_repo,
        "aux_train_samples": aux_train_count,
        "best_epoch": best_epoch,
        "val_mean_f1_macro": val_final["mean_f1_macro"],
        "test_mean_f1_macro": test_final["mean_f1_macro"],
        "val_targets": val_final["targets"],
        "test_targets": test_final["targets"],
        "public_benchmark": public_test_summary,
        "history": history,
    }
    (out_dir / "metrics_nlp.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== RÉSUMÉ FINAL {args.model_name.upper()} (meilleure époque {best_epoch}) ===")
    for target in ("urgency", "subsystem", "failure_mode"):
        vf = val_final["targets"][target]["f1_macro"]
        tf = test_final["targets"][target]["f1_macro"]
        ta = test_final["targets"][target]["accuracy"]
        print(f"  - {target:13s} | Val F1={vf:.4f} | Test F1={tf:.4f} | Test Acc={ta:.4f}")
    print(f"\n  Moyenne 3 cibles (PCB) | Val F1={val_final['mean_f1_macro']:.4f} | Test F1={test_final['mean_f1_macro']:.4f}")
    if public_test_summary is not None:
        pu = public_test_summary["urgency"]
        print(
            f"  Benchmark Public ({args.aux_hf_repo}, N={pu['n_samples']}) | "
            f"Urgency F1={pu['f1_macro']:.4f} | Acc={pu['accuracy']:.4f}"
        )
    print(f"  Checkpoint       : {ckpt_path}")

    if args.push_to_hub:
        subdir = args.hub_subdir or args.model_name.replace("/", "_")
        push_artifacts_to_hub(out_dir=out_dir, repo_id=args.push_to_hub, subdir=subdir)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning Transformer multi-têtes PCB (Inspectra).")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--hf_repo", type=str, default=None, help="Ex: inspectra/inspectra-pcb-tickets-v1")
    parser.add_argument("--aux_hf_repo", type=str, default=None, help="Ex: karthe05/maintenance-work-order-triage-data")
    parser.add_argument("--aux_max_samples", type=int, default=800, help="Nombre max de tickets publics ajoutés au train")
    parser.add_argument("--model_name", type=str, default="xlm-roberta-base")
    parser.add_argument("--out_dir", type=str, default="reports/nlp_xlm_roberta_v2")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--encoder_lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--freeze_layers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push_to_hub", type=str, default=None, help="Ex: inspectra/inspectra-nlp-tickets")
    parser.add_argument("--hub_subdir", type=str, default="xlm_roberta_v2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_transformer(args)


if __name__ == "__main__":
    main()
