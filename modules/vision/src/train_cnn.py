"""Étape 5 — Entraînement & Fine-tuning CNN en 2 phases (ResNet / EfficientNet).

Stratégie Transfer Learning :
- Phase 1 (Warmup)      : backbone gelé, seule la tête PCB s'entraîne (ex. 4 époques, lr=1e-3).
- Phase 2 (Fine-tuning) : dégel complet avec learning rate différentiel (backbone = lr * 0.3,
                          tête = lr), AdamW, CosineAnnealingLR, Label Smoothing (0.05) et
                          EarlyStopping sur le F1 macro validation.

Exemple sur Kaggle (depuis Hugging Face Hub) :
    python3 modules/vision/src/train_cnn.py \
        --hf_repo inspectra/inspectra-pcb-patches-v1 \
        --model efficientnet_b0 \
        --warmup_epochs 4 \
        --epochs 25 \
        --batch_size 32 \
        --out_dir /kaggle/working/runs/efficientnet_b0
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

# Assure les imports `modules.*` même hors du répertoire racine (ex. Kaggle /kaggle/working)
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.vision.src.data.dataset import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_IDX,
    build_dataloaders,
)
from modules.vision.src.model import (  # noqa: E402
    SUPPORTED_MODELS,
    build_cnn_model,
    freeze_backbone,
    load_checkpoint,
    save_checkpoint,
    split_backbone_and_head_params,
    unfreeze_all,
)
from modules.vision.src.train_baseline import (  # noqa: E402
    evaluate_predictions,
    save_confusion_matrix_plot,
)


def set_seed(seed: int) -> None:
    """Fixe les graines aléatoires pour la reproductibilité."""
    import torch  # type: ignore[import-not-found]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights_array(label_indices: list[int], num_classes: int = len(CLASS_NAMES)) -> np.ndarray:
    """Calcule des poids de classes inversement proportionnels aux effectifs (moyenne = 1.0)."""
    counts = Counter(label_indices)
    total = sum(counts.values())
    if total == 0:
        return np.ones(num_classes, dtype=np.float32)

    weights = np.array(
        [total / (num_classes * max(1, counts.get(i, 0))) for i in range(num_classes)],
        dtype=np.float32,
    )
    weights = weights / weights.mean()
    return weights


def extract_train_label_indices(train_dataset: Any) -> list[int]:
    """Récupère les indices de classes du split train sans charger les images."""
    if hasattr(train_dataset, "df"):
        return [CLASS_TO_IDX[str(lbl)] for lbl in train_dataset.df["label"].tolist()]
    if hasattr(train_dataset, "ds"):
        return [CLASS_TO_IDX[str(lbl)] for lbl in train_dataset.ds["label"]]
    return [int(train_dataset[i][1]) for i in range(len(train_dataset))]


def save_training_curves_plot(
    history: list[dict[str, Any]],
    out_path: Path,
    model_name: str,
    warmup_epochs: int,
) -> Path:
    """Trace les courbes Loss et F1 Macro (Train vs Val) avec la transition Phase 1 -> Phase 2."""
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_f1 = [h["train_f1_macro"] for h in history]
    val_f1 = [h["val_f1_macro"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Subplot 1 : Loss
    axes[0].plot(epochs, train_loss, marker="o", markersize=3, label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="o", markersize=3, label="Val Loss")
    if 0 < warmup_epochs < max(epochs):
        axes[0].axvline(warmup_epochs + 0.5, color="gray", linestyle="--", linewidth=1, label="Dégel (Phase 2)")
    axes[0].set_title(f"{model_name} — Perte (Loss)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Subplot 2 : F1 Macro
    axes[1].plot(epochs, train_f1, marker="o", markersize=3, label="Train F1 Macro")
    axes[1].plot(epochs, val_f1, marker="o", markersize=3, label="Val F1 Macro")
    if 0 < warmup_epochs < max(epochs):
        axes[1].axvline(warmup_epochs + 0.5, color="gray", linestyle="--", linewidth=1, label="Dégel (Phase 2)")
    axes[1].set_title(f"{model_name} — F1 Macro")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("F1 Macro")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_one_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    optimizer: Any = None,
    scaler: Any = None,
    max_batches: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exécute une époque d'entraînement (si optimizer != None) ou d'évaluation."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    use_amp = device.type == "cuda"

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch_idx, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

            probs = torch.softmax(logits.detach().float(), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.detach().cpu().numpy())

            bs = int(labels.size(0))
            total_loss += float(loss.item()) * bs
            total_samples += bs

    avg_loss = total_loss / max(1, total_samples)
    return avg_loss, np.concatenate(all_labels, axis=0), np.concatenate(all_probs, axis=0)


def push_model_artifacts_to_hub(out_dir: Path, repo_id: str, model_name: str, private: bool = True) -> None:
    """Pousse le dossier de résultats (checkpoint .pt, métriques JSON, courbes) vers Hugging Face Hub."""
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    token = os.getenv("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        path_in_repo=model_name,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload trained {model_name} PCB CNN artifacts",
    )
    print(f"[HF HUB] Artefacts '{model_name}' poussés vers https://huggingface.co/{repo_id} (private={private}).")


def train_cnn(
    manifest_path: Path | None,
    hf_repo: str | None,
    model_name: str,
    out_dir: Path,
    warmup_epochs: int = 4,
    epochs: int = 25,
    batch_size: int = 32,
    image_size: int = 224,
    warmup_lr: float = 1e-3,
    lr: float = 3e-4,
    backbone_lr_mult: float = 0.3,
    weight_decay: float = 1e-2,
    dropout: float = 0.2,
    label_smoothing: float = 0.05,
    patience: int = 6,
    num_workers: int = 2,
    seed: int = 42,
    dry_run: bool = False,
    push_to_hub: str | None = None,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        warmup_epochs = 1
        epochs = 2
        max_batches = 2
        print("[CNN] Mode --dry_run activé (2 batches max par époque).")
    else:
        max_batches = None

    print(f"[CNN] Modèle : {model_name} | Device : {device} | Warmup : {warmup_epochs} + Fine-tune : {epochs}")

    loaders = build_dataloaders(
        manifest_path=manifest_path,
        hf_repo=hf_repo,
        batch_size=batch_size,
        image_size=image_size,
        augment_train=True,
        num_workers=num_workers,
        seed=seed,
    )

    train_label_indices = extract_train_label_indices(loaders["train"].dataset)
    class_weights_np = compute_class_weights_array(train_label_indices, num_classes=len(CLASS_NAMES))
    class_weights_t = torch.tensor(class_weights_np, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=label_smoothing)
    model = build_cnn_model(
        model_name=model_name,
        num_classes=len(CLASS_NAMES),
        pretrained=True,
        dropout=dropout,
    ).to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    best_ckpt_path = out_dir / f"best_{model_name}.pt"

    total_epochs = warmup_epochs + epochs
    optimizer = None
    scheduler = None

    for epoch in range(1, total_epochs + 1):
        # Transition Phase 1 -> Phase 2
        if epoch == 1 and warmup_epochs > 0:
            phase = "warmup"
            freeze_backbone(model, model_name)
            head_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(head_params, lr=warmup_lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, warmup_epochs))
            print(f"\n--- Phase 1 : Warmup de la tête ({warmup_epochs} époques, lr={warmup_lr}) ---")
        elif epoch == warmup_epochs + 1:
            phase = "finetune"
            unfreeze_all(model)
            backbone_params, head_params = split_backbone_and_head_params(model, model_name)
            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": lr * backbone_lr_mult},
                    {"params": head_params, "lr": lr},
                ],
                weight_decay=weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
            epochs_no_improve = 0  # Réinitialise la patience au début de la Phase 2
            print(
                f"\n--- Phase 2 : Fine-tuning complet ({epochs} époques, "
                f"lr_backbone={lr * backbone_lr_mult:.1e}, lr_head={lr:.1e}) ---"
            )
        else:
            phase = "warmup" if epoch <= warmup_epochs else "finetune"

        assert optimizer is not None and scheduler is not None
        train_loss, y_tr, p_tr = run_one_epoch(
            model, loaders["train"], criterion, device, optimizer=optimizer, scaler=scaler, max_batches=max_batches
        )
        val_loss, y_va, p_va = run_one_epoch(
            model, loaders["val"], criterion, device, optimizer=None, max_batches=max_batches
        )
        scheduler.step()

        tr_res = evaluate_predictions(y_tr, p_tr)
        va_res = evaluate_predictions(y_va, p_va)
        current_lr = float(optimizer.param_groups[-1]["lr"])

        history.append(
            {
                "epoch": epoch,
                "phase": phase,
                "lr_head": round(current_lr, 7),
                "train_loss": round(train_loss, 4),
                "train_f1_macro": tr_res["f1_macro"],
                "val_loss": round(val_loss, 4),
                "val_f1_macro": va_res["f1_macro"],
                "val_accuracy": va_res["accuracy"],
                "val_ece": va_res["ece"],
            }
        )

        marker = ""
        if va_res["f1_macro"] > best_val_f1:
            best_val_f1 = va_res["f1_macro"]
            best_epoch = epoch
            epochs_no_improve = 0
            save_checkpoint(
                path=best_ckpt_path,
                model=model,
                model_name=model_name,
                image_size=image_size,
                dropout=dropout,
                best_epoch=best_epoch,
                best_val_f1=best_val_f1,
            )
            marker = "  ★ BEST"
        elif phase == "finetune":
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{total_epochs} [{phase:8s}] | "
            f"train_loss={train_loss:.4f} f1={tr_res['f1_macro']:.4f} | "
            f"val_loss={val_loss:.4f} f1={va_res['f1_macro']:.4f} acc={va_res['accuracy']:.4f} "
            f"ece={va_res['ece']:.4f}{marker}"
        )

        if phase == "finetune" and epochs_no_improve >= patience:
            print(f"[EarlyStopping] Aucun gain sur val F1 macro depuis {patience} époques — arrêt propre.")
            break

    # Sauvegarde de l'historique et des courbes
    history_csv = out_dir / f"history_{model_name}.csv"
    pd.DataFrame(history).to_csv(history_csv, index=False)
    curves_png = save_training_curves_plot(
        history=history,
        out_path=out_dir / f"training_curves_{model_name}.png",
        model_name=model_name,
        warmup_epochs=warmup_epochs,
    )

    # Évaluation finale en rechargeant STRICTEMENT le meilleur checkpoint (val)
    best_model, _ = load_checkpoint(best_ckpt_path, device=device)
    _, y_val_best, p_val_best = run_one_epoch(best_model, loaders["val"], criterion, device, max_batches=max_batches)
    _, y_test_best, p_test_best = run_one_epoch(best_model, loaders["test"], criterion, device, max_batches=max_batches)

    val_metrics = evaluate_predictions(y_val_best, p_val_best)
    test_metrics = evaluate_predictions(y_test_best, p_test_best)

    cm_path = save_confusion_matrix_plot(
        cm=np.array(test_metrics["confusion_matrix"]),
        class_names=CLASS_NAMES,
        out_path=out_dir / f"confusion_matrix_{model_name}.png",
        title=f"{model_name} (Fine-tuné PCB) — Matrice de confusion (Test)",
    )

    report = {
        "model_name": model_name,
        "source": str(manifest_path) if manifest_path else str(hf_repo),
        "checkpoint": str(best_ckpt_path),
        "best_epoch": best_epoch,
        "hyperparams": {
            "warmup_epochs": warmup_epochs,
            "epochs": epochs,
            "batch_size": batch_size,
            "image_size": image_size,
            "warmup_lr": warmup_lr,
            "lr": lr,
            "backbone_lr_mult": backbone_lr_mult,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "label_smoothing": label_smoothing,
            "patience": patience,
            "seed": seed,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "val": val_metrics,
        "test": test_metrics,
    }

    metrics_path = out_dir / f"metrics_{model_name}.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n=== RÉSUMÉ FINAL {model_name.upper()} (meilleur checkpoint époque {best_epoch}) ===")
    print(f"Val  F1 Macro : {val_metrics['f1_macro']:.4f} | Val  Acc : {val_metrics['accuracy']:.4f} | Val  ECE : {val_metrics['ece']:.4f}")
    print(f"Test F1 Macro : {test_metrics['f1_macro']:.4f} | Test Acc : {test_metrics['accuracy']:.4f} | Test ECE : {test_metrics['ece']:.4f}")
    print(f"Checkpoint    : {best_ckpt_path}")
    print(f"Courbes       : {curves_png}")
    print(f"Matrice CM    : {cm_path}")
    print(f"Rapport JSON  : {metrics_path}")

    if push_to_hub and not dry_run:
        push_model_artifacts_to_hub(out_dir=out_dir, repo_id=push_to_hub, model_name=model_name, private=True)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a CNN (ResNet / EfficientNet) on PCB patches.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="Chemin vers manifest.csv local")
    src.add_argument("--hf_repo", type=str, help="Repo Hugging Face Hub (ex: inspectra/inspectra-pcb-patches-v1)")
    parser.add_argument("--model", type=str, default="efficientnet_b0", choices=list(SUPPORTED_MODELS))
    parser.add_argument("--out_dir", type=Path, default=Path("models_artifacts/vision/efficientnet_b0"))
    parser.add_argument("--warmup_epochs", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--warmup_lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone_lr_mult", type=float, default=0.3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Test rapide (2 batches/époque) pour vérifier le pipeline")
    parser.add_argument("--push_to_hub", type=str, default=None, help="Repo modèle HF privé (ex: inspectra/inspectra-vision-cnn)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_cnn(
        manifest_path=args.manifest,
        hf_repo=args.hf_repo,
        model_name=args.model,
        out_dir=args.out_dir,
        warmup_epochs=args.warmup_epochs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        warmup_lr=args.warmup_lr,
        lr=args.lr,
        backbone_lr_mult=args.backbone_lr_mult,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
        dry_run=args.dry_run,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
