"""Fabrique partagée des architectures CNN PCB (ResNet / EfficientNet) & checkpoints.

Utilisée par train_cnn.py, calibrate.py, evaluate.py, gradcam.py et predictor.py
afin de garantir une construction 100 % identique entre entraînement et inférence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modules.vision.src.data.dataset import CLASS_NAMES

SUPPORTED_MODELS: tuple[str, ...] = (
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "efficientnet_b2",
)


def build_cnn_model(
    model_name: str = "efficientnet_b0",
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.2,
) -> Any:
    """Instancie un backbone ResNet ou EfficientNet avec une tête de classification PCB."""
    import torch.nn as nn  # type: ignore[import-not-found]
    from torchvision import models  # type: ignore[import-not-found]

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Modèle non supporté : '{model_name}'. Choix : {SUPPORTED_MODELS}")

    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        return model

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        return model

    # efficientnet_b2
    weights = models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return model


def get_head_module(model: Any, model_name: str) -> Any:
    """Renvoie le module de tête de classification (`fc` pour ResNet, `classifier` pour EfficientNet)."""
    if model_name.startswith("resnet"):
        return model.fc
    return model.classifier


def get_gradcam_target_layer(model: Any, model_name: str) -> Any:
    """Renvoie la dernière couche convolutionnelle cible pour Grad-CAM (Étape 6)."""
    if model_name.startswith("resnet"):
        return model.layer4[-1]
    return model.features[-1]


def freeze_backbone(model: Any, model_name: str) -> None:
    """Gèle tout le backbone sauf la tête de classification (Phase 1 : Warmup)."""
    for p in model.parameters():
        p.requires_grad = False
    head = get_head_module(model, model_name)
    for p in head.parameters():
        p.requires_grad = True


def unfreeze_all(model: Any) -> None:
    """Dégèle tous les paramètres du réseau (Phase 2 : Fine-tuning complet)."""
    for p in model.parameters():
        p.requires_grad = True


def split_backbone_and_head_params(model: Any, model_name: str) -> tuple[list[Any], list[Any]]:
    """Sépare les paramètres du backbone et de la tête pour un learning rate différentiel."""
    head = get_head_module(model, model_name)
    head_ids = {id(p) for p in head.parameters()}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]
    return backbone_params, head_params


def save_checkpoint(
    path: Path,
    model: Any,
    model_name: str,
    image_size: int,
    dropout: float,
    best_epoch: int,
    best_val_f1: float,
    classes: tuple[str, ...] = CLASS_NAMES,
) -> Path:
    """Sauvegarde un checkpoint autonome contenant poids + métadonnées d'architecture."""
    import torch  # type: ignore[import-not-found]

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model_name,
        "num_classes": len(classes),
        "classes": list(classes),
        "image_size": image_size,
        "dropout": dropout,
        "best_epoch": best_epoch,
        "best_val_f1": round(float(best_val_f1), 4),
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: Path | str, device: Any = "cpu") -> tuple[Any, dict[str, Any]]:
    """Recharge un modèle CNN prêt pour l'évaluation, la calibration ou l'inférence."""
    import torch  # type: ignore[import-not-found]

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_cnn_model(
        model_name=ckpt["model_name"],
        num_classes=int(ckpt["num_classes"]),
        pretrained=False,
        dropout=float(ckpt.get("dropout", 0.2)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt

