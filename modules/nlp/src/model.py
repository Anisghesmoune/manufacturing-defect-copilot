"""Module 2 (NLP) — Partie 4 : Architecture Transformer Multi-Têtes (XLM-RoBERTa).

Un seul encodeur Transformer multilingue partagé (`xlm-roberta-base`, 768 dims)
suivi de 3 têtes linéaires spécialisées alignées sur `NLPOutput` :
- Tête 1 : `urgency`      (4 classes)
- Tête 2 : `subsystem`    (6 classes)
- Tête 3 : `failure_mode` (7 classes)

Contient :
- Deux fonctions pures NumPy (`masked_mean_pooling_np`, `decode_multitask_logits`)
  à compléter et tester localement sans PyTorch.
- La classe PyTorch `MultiTaskPCBTransformer` utilisée sur Kaggle GPU.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from modules.nlp.src.prepare_data import (
    FAILURE_MODE_LABELS,
    SUBSYSTEM_LABELS,
    URGENCY_LABELS,
)


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    """Softmax numériquement stable sur un vecteur 1D de logits."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def masked_mean_pooling_np(
    token_embeddings: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    """Résume les embeddings de tokens `(B, T, D)` en 1 vecteur par ticket `(B, D)`.

    Pourquoi « Masked » Mean Pooling ?
    Quand on passe un batch de tickets dans un Transformer, les phrases courtes
    sont complétées par des tokens artificiels `[PAD]` (où `attention_mask == 0`).
    Faire une moyenne simple mélangerait les vrais mots avec les `[PAD]`.
    On multiplie donc par le masque pour annuler les `[PAD]`, puis on divise
    uniquement par le nombre de VRAIS tokens !

    Indices :
        1. Passer le masque à la forme `(B, T, 1)` en float32 :
               mask = attention_mask[..., None].astype(np.float32)
        2. Somme pondérée des vrais tokens sur l'axe temporel (`axis=1`) :
               summed = (token_embeddings * mask).sum(axis=1)
        3. Nombre de vrais tokens par ticket (avec garde-fou `1e-9` contre division par 0) :
               counts = np.maximum(mask.sum(axis=1), 1e-9)
        4. Retourner `(summed / counts).astype(np.float32)`.

    Args:
        token_embeddings: tableau `(B, T, D)` sorti par l'encodeur Transformer.
        attention_mask:   tableau `(B, T)` valant `1` sur les vrais tokens, `0` sur `[PAD]`.

    Returns:
        Tableau `(B, D)` en `float32` représentant chaque ticket entier.
    """
    if token_embeddings.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError(
            f"Formes attendues (B, T, D) et (B, T), reçu {token_embeddings.shape} et {attention_mask.shape}"
        )
    if token_embeddings.shape[:2] != attention_mask.shape:
        raise ValueError("Les dimensions (B, T) des embeddings et du masque doivent correspondre.")

    mask = attention_mask[..., None].astype(np.float32)
    summed = (token_embeddings * mask).sum(axis=1)
    counts = np.maximum(mask.sum(axis=1), 1e-9)
    return (summed / counts).astype(np.float32)


def decode_multitask_logits(
    logits_urgency: np.ndarray,
    logits_subsystem: np.ndarray,
    logits_failure_mode: np.ndarray,
) -> dict[str, Any]:
    """Décode les 3 vecteurs de logits d'un ticket en prédictions + confiance globale.

    Règle de sécurité industrielle pour `confidence` :
    On prend le **minimum** des 3 confiances (`min(conf_u, conf_s, conf_f)`).
    Ainsi, si l'une des 3 têtes hésite (même si les 2 autres sont à 99 %),
    la confiance globale baisse pour signaler qu'une revue humaine peut être utile.

    Indices :
        1. Calculer les probabilités via `_softmax_1d(...)` pour chacune des 3 têtes :
               p_u = _softmax_1d(logits_urgency)
               p_s = _softmax_1d(logits_subsystem)
               p_f = _softmax_1d(logits_failure_mode)
        2. Trouver l'indice gagnant (`int(np.argmax(...))`) et la confiance (`float(...)`) :
               idx_u, conf_u = int(np.argmax(p_u)), float(np.max(p_u))
               idx_s, conf_s = int(np.argmax(p_s)), float(np.max(p_s))
               idx_f, conf_f = int(np.argmax(p_f)), float(np.max(p_f))
        3. Retourner le dictionnaire :
               {
                   "urgency": URGENCY_LABELS[idx_u],
                   "urgency_confidence": conf_u,
                   "subsystem": SUBSYSTEM_LABELS[idx_s],
                   "subsystem_confidence": conf_s,
                   "failure_mode": FAILURE_MODE_LABELS[idx_f],
                   "failure_mode_confidence": conf_f,
                   "confidence": min(conf_u, conf_s, conf_f),
               }

    Args:
        logits_urgency:      vecteur 1D de longueur 4.
        logits_subsystem:    vecteur 1D de longueur 6.
        logits_failure_mode: vecteur 1D de longueur 7.

    Returns:
        Dictionnaire contenant les 3 classes prédites, leurs confiances et le min global.
    """
    if len(logits_urgency) != len(URGENCY_LABELS):
        raise ValueError(f"Attendu {len(URGENCY_LABELS)} logits pour urgency.")
    if len(logits_subsystem) != len(SUBSYSTEM_LABELS):
        raise ValueError(f"Attendu {len(SUBSYSTEM_LABELS)} logits pour subsystem.")
    if len(logits_failure_mode) != len(FAILURE_MODE_LABELS):
        raise ValueError(f"Attendu {len(FAILURE_MODE_LABELS)} logits pour failure_mode.")

    p_u = _softmax_1d(logits_urgency)
    p_s = _softmax_1d(logits_subsystem)
    p_f = _softmax_1d(logits_failure_mode)
    idx_u, conf_u = int(np.argmax(p_u)), float(np.max(p_u))
    idx_s, conf_s = int(np.argmax(p_s)), float(np.max(p_s))
    idx_f, conf_f = int(np.argmax(p_f)), float(np.max(p_f))
    return{
                   "urgency": URGENCY_LABELS[idx_u],
                   "urgency_confidence": conf_u,
                   "subsystem": SUBSYSTEM_LABELS[idx_s],
                   "subsystem_confidence": conf_s,
                   "failure_mode": FAILURE_MODE_LABELS[idx_f],
                   "failure_mode_confidence": conf_f,
                   "confidence": min(conf_u, conf_s, conf_f),
               }


def build_multitask_transformer(
    model_name: str = "xlm-roberta-base",
    dropout: float = 0.2,
    pretrained: bool = True,
) -> Any:
    """Construit le modèle PyTorch `MultiTaskPCBTransformer` (chargé sur Kaggle GPU)."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    from transformers import AutoConfig, AutoModel  # type: ignore[import-not-found]

    class MultiTaskPCBTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if pretrained:
                self.encoder = AutoModel.from_pretrained(model_name)
                hidden_size = int(self.encoder.config.hidden_size)
            else:
                cfg = AutoConfig.from_pretrained(model_name)
                self.encoder = AutoModel.from_config(cfg)
                hidden_size = int(cfg.hidden_size)

            self.dropout = nn.Dropout(dropout)
            self.head_urgency = nn.Linear(hidden_size, len(URGENCY_LABELS))
            self.head_subsystem = nn.Linear(hidden_size, len(SUBSYSTEM_LABELS))
            self.head_failure_mode = nn.Linear(hidden_size, len(FAILURE_MODE_LABELS))

        def forward(
            self,
            input_ids: Any,
            attention_mask: Any,
        ) -> tuple[Any, Any, Any]:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            token_emb = outputs.last_hidden_state  # (B, T, D)

            # Masked Mean Pooling (version PyTorch exacte de masked_mean_pooling_np)
            mask = attention_mask.unsqueeze(-1).to(token_emb.dtype)
            summed = (token_emb * mask).sum(dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = self.dropout(summed / counts)

            return (
                self.head_urgency(pooled),
                self.head_subsystem(pooled),
                self.head_failure_mode(pooled),
            )

    return MultiTaskPCBTransformer()

