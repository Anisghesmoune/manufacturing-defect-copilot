"""Trouve les zones suspectes d'une carte entière avec un YOLO à une classe (« défaut »), sans carte saine.

S'utilise quand la carte n'a pas de photo saine : il rend des gros plans, que le CNN nomme ensuite.
Fonctionne avec ONNX Runtime, sans PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from modules.vision.locator import BaseBoardLocator, LocatedBoard, square_crop
from modules.vision.tiling import OVERLAP, TILE, merge_boxes, tile_origins


class YoloBoardLocator(BaseBoardLocator):
    def __init__(
        self,
        onnx_path: str | Path,
        calibration_path: Optional[str | Path] = None,
        threshold: float = 0.25,
        margin: float = 1.8,  # même marge que `build_patches.py` : côté du défaut + 2 x 40 %
        min_side: int = 64,
        max_closeup_px: int = 1000,
        session: Any = None,
    ) -> None:
        self.threshold = threshold
        if calibration_path is not None and Path(calibration_path).exists():
            self.threshold = float(json.loads(Path(calibration_path).read_text(encoding="utf-8"))["threshold"])
        self.margin = margin
        self.min_side = min_side
        self.max_closeup_px = max_closeup_px
        if session is None:
            import onnxruntime as ort  # type: ignore[import-not-found]

            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def _tile_boxes(self, tile: np.ndarray, min_score: float) -> np.ndarray:
        """Boîtes `x1, y1, x2, y2, score` d'une tuile RGB de 640 pixels."""
        tensor = np.transpose(tile.astype(np.float32) / 255.0, (2, 0, 1))[np.newaxis]
        out = np.asarray(self.session.run(None, {self.input_name: tensor})[0])[0]
        if out.shape[-1] == 6:  # YOLO26 : boîtes finales, x1 y1 x2 y2 score classe
            found = out[:, :5]
        else:  # YOLO11 et avant : (5, N), centre x y, largeur, hauteur, score
            cx, cy, w, h, score = out
            found = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score], axis=1)
        return found[found[:, 4] >= min_score]

    def detect(self, image: Image.Image, min_score: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        """Boîtes serrées et scores sur la carte entière, en pixels de l'image."""
        min_score = self.threshold if min_score is None else min_score
        pixels = np.asarray(image.convert("RGB"))
        height, width = pixels.shape[:2]
        found = []
        for x, y in tile_origins(width, height, TILE, OVERLAP):
            part = pixels[y : y + TILE, x : x + TILE]
            tile = np.full((TILE, TILE, 3), 114, dtype=np.uint8)
            tile[: part.shape[0], : part.shape[1]] = part
            found.append(self._tile_boxes(tile, min_score) + np.array([x, y, x, y, 0]))
        rows = np.concatenate(found)
        boxes = np.clip(rows[:, :4], 0, [width, height, width, height])
        return merge_boxes(boxes, rows[:, 4])

    def crops(self, boxes: np.ndarray, size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
        return [square_crop(tuple(int(round(v)) for v in b), size, self.margin, self.min_side) for b in boxes]

    def locate(self, image: Image.Image) -> Optional[LocatedBoard]:
        if max(image.size) <= self.max_closeup_px:
            return None  # déjà un gros plan : le CNN le classe directement
        boxes, _ = self.detect(image)
        return LocatedBoard(None, self.crops(boxes, image.size), "yolo")
