"""Trouve les zones à examiner sur une carte entière, en la comparant à la photo d'une carte saine.

Le CNN classe des gros plans centrés sur un défaut (`build_patches.py`) ; il ne cherche rien sur une carte
entière. Ce module lui prépare ces gros plans. Il suppose que la carte et sa référence se superposent, ce qui
est le cas dans PKU-Market-PCB : ses défauts ont été ajoutés sur la photo de la carte saine. En usine, il
faudrait d'abord aligner les deux photos.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from PIL import Image, ImageChops, ImageFilter

Box = tuple[int, int, int, int]

_THUMB = (96, 80)
_MASK_SCALE = 4


@dataclass(frozen=True)
class LocatedBoard:
    model: Optional[str]  # None si les zones ne viennent pas d'une comparaison à une carte saine
    boxes: list[Box]  # gros plans carrés à donner au CNN, en pixels de l'image
    method: Literal["reference", "yolo"] = "reference"


class BaseBoardLocator(ABC):
    """Trouve les zones suspectes d'une carte entière et rend les gros plans à classer."""

    @abstractmethod
    def locate(self, image: Image.Image) -> Optional[LocatedBoard]:
        """Retourne les zones suspectes, ou `None` si ce modèle de carte est inconnu."""


class FirstLocator(BaseBoardLocator):
    """Essaie chaque méthode dans l'ordre : la comparaison d'abord, YOLO si la carte n'a pas de photo saine."""

    def __init__(self, *locators: BaseBoardLocator) -> None:
        self.locators = locators

    def locate(self, image: Image.Image) -> Optional[LocatedBoard]:
        return next((found for loc in self.locators if (found := loc.locate(image)) is not None), None)


def square_crop(box: Box, size: tuple[int, int], margin: float, min_side: int) -> Box:
    width, height = size
    side = min(max(min_side, round(max(box[2] - box[0], box[3] - box[1]) * margin)), width, height)
    x = max(0, min((box[0] + box[2] - side) // 2, width - side))
    y = max(0, min((box[1] + box[3] - side) // 2, height - side))
    return (x, y, x + side, y + side)


def _components(mask: np.ndarray) -> list[Box]:
    """Boîtes des groupes de pixels voisins (8 voisins)."""
    todo = {(int(y), int(x)) for y, x in zip(*np.nonzero(mask))}
    boxes = []
    while todo:
        queue = deque([todo.pop()])
        y0 = y1 = queue[0][0]
        x0 = x1 = queue[0][1]
        while queue:
            y, x = queue.popleft()
            y0, y1, x0, x1 = min(y0, y), max(y1, y), min(x0, x), max(x1, x)
            for near in ((y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)):
                if near in todo:
                    todo.remove(near)
                    queue.append(near)
        boxes.append((x0, y0, x1 + 1, y1 + 1))
    return sorted(boxes, key=lambda b: (b[1], b[0]))


class ReferenceBoardLocator(BaseBoardLocator):
    def __init__(
        self,
        references_dir: str | Path,
        min_difference: int = 25,
        min_pixels: int = 60,
        margin: float = 3.0,
        min_side: int = 64,
        max_thumb_gap: float = 6.0,
    ) -> None:
        self.paths = {p.stem: p for p in sorted(Path(references_dir).glob("*")) if p.suffix.lower() in {".jpg", ".png"}}
        self.min_difference = min_difference
        self.min_pixels = min_pixels
        self.margin = margin
        self.min_side = min_side
        self.max_thumb_gap = max_thumb_gap
        self._references: dict[str, Image.Image] = {}
        self._thumbs: dict[str, np.ndarray] = {}
        for model, path in self.paths.items():
            with Image.open(path) as opened:
                self._references[model] = opened.convert("RGB")
            self._thumbs[model] = self._thumb(self._references[model])

    @staticmethod
    def _thumb(image: Image.Image) -> np.ndarray:
        return np.asarray(image.resize(_THUMB, Image.Resampling.BOX), dtype=np.float32)

    def _recognize(self, image: Image.Image) -> Optional[str]:
        same_size = [m for m, ref in self._references.items() if ref.size == image.size]
        if not same_size:
            return None
        thumb = self._thumb(image)
        gaps = {m: float(np.abs(thumb - self._thumbs[m]).mean()) for m in same_size}
        best = min(gaps, key=gaps.__getitem__)
        return best if gaps[best] <= self.max_thumb_gap else None

    def locate(self, image: Image.Image) -> Optional[LocatedBoard]:
        model = self._recognize(image)
        if model is None:
            return None
        red, green, blue = ImageChops.difference(image, self._references[model]).split()
        gap = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        changed = gap.point([255 if v > self.min_difference else 0 for v in range(256)])
        # Un pixel isolé est du bruit ; les morceaux proches d'un même défaut sont réunis.
        solid = changed.filter(ImageFilter.BoxBlur(2)).point([255 if v > 127 else 0 for v in range(256)])
        grown = solid.reduce(_MASK_SCALE).point([255 if v else 0 for v in range(256)]).filter(ImageFilter.MaxFilter(3))
        pixels = np.asarray(changed) > 0
        boxes = []
        for box in _components(np.asarray(grown) > 0):
            x0, y0, x1, y1 = (v * _MASK_SCALE for v in box)
            if pixels[y0:y1, x0:x1].sum() < self.min_pixels:
                continue
            tight = (x0 + _MASK_SCALE, y0 + _MASK_SCALE, x1 - _MASK_SCALE, y1 - _MASK_SCALE)
            boxes.append(square_crop(tight, image.size, self.margin, self.min_side))
        return LocatedBoard(model, boxes)
