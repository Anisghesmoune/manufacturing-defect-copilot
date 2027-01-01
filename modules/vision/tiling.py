"""Découpe d'une carte entière en tuiles, et réunion des boîtes trouvées dans chaque tuile (NumPy seulement).

Le même découpage sert à préparer l'entraînement de YOLO et à l'utiliser : c'est ce qui garantit que le modèle
voit les défauts à la même taille dans les deux cas.
"""

from __future__ import annotations

import numpy as np

TILE = 640
OVERLAP = 160  # un défaut plus petit que ce chevauchement est toujours entier dans au moins une tuile


def _starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    last = length - tile
    return [*range(0, last, tile - overlap), last]


def tile_origins(width: int, height: int, tile: int = TILE, overlap: int = OVERLAP) -> list[tuple[int, int]]:
    """Coin haut-gauche de chaque tuile. La dernière est collée au bord : rien n'est oublié."""
    return [(x, y) for y in _starts(height, tile, overlap) for x in _starts(width, tile, overlap)]


def boxes_in_tile(boxes: np.ndarray, origin: tuple[int, int], tile: int = TILE) -> tuple[np.ndarray, np.ndarray]:
    """Boîtes coupées à la tuile, en coordonnées de la tuile, et part visible de chacune (0 à 1)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    shift = np.array([*origin, *origin], dtype=np.float64)
    local = np.clip(boxes - shift, 0, tile)
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    seen = np.prod(local[:, 2:] - local[:, :2], axis=1)
    return local, seen / np.maximum(area, 1e-9)


def merge_boxes(boxes: np.ndarray, scores: np.ndarray, min_cover: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Réunit les boîtes d'un même défaut vu dans plusieurs tuiles.

    On compare le recouvrement à la plus PETITE des deux boîtes (et non l'IoU) : un morceau de défaut coupé par
    le bord d'une tuile est alors bien rattaché au défaut entier vu dans la tuile voisine.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    kept: list[np.ndarray] = []
    kept_scores: list[float] = []
    for i in np.argsort(-scores, kind="stable"):
        box = boxes[i]
        for k, other in enumerate(kept):
            inter = max(0.0, min(box[2], other[2]) - max(box[0], other[0])) * max(
                0.0, min(box[3], other[3]) - max(box[1], other[1])
            )
            smallest = min((box[2] - box[0]) * (box[3] - box[1]), (other[2] - other[0]) * (other[3] - other[1]))
            if smallest > 0 and inter / smallest >= min_cover:
                kept[k] = np.array([*np.minimum(box[:2], other[:2]), *np.maximum(box[2:], other[2:])])
                break
        else:
            kept.append(box)
            kept_scores.append(float(scores[i]))
    return np.array(kept).reshape(-1, 4), np.array(kept_scores)
