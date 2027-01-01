"""Dessine les images d'illustration de `data/samples` (ce ne sont pas de vraies photos de cartes).

À remplacer par de vrais patchs du jeu de test dès que les images de l'équipe sont disponibles.
"""

from __future__ import annotations

from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"
SIZE, SCALE = 640, 2
COPPER, MASK, BARE = (196, 138, 70), (18, 88, 58), (10, 58, 40)


def board(defect: str, seed: int) -> Image.Image:
    rng = random.Random(seed)
    n = SIZE * SCALE
    image = Image.new("RGB", (n, n), BARE)
    draw = ImageDraw.Draw(image)
    pitch, width = 150, 78
    rows = [60 + i * pitch for i in range(9)]
    for y in rows:
        draw.rectangle([0, y, n, y + width], fill=COPPER)
        for _ in range(90):  # grain du cuivre
            x = rng.randrange(n)
            shade = rng.randrange(-12, 12)
            draw.line([x, y + 4, x + rng.randrange(20, 90), y + 4 + rng.randrange(width - 8)],
                      fill=tuple(c + shade for c in COPPER), width=2)
    for x, row in ((210, 1), (1040, 6)):
        cy = rows[row] + width // 2
        draw.ellipse([x - 62, cy - 62, x + 62, cy + 62], fill=COPPER)
        draw.ellipse([x - 26, cy - 26, x + 26, cy + 26], fill=(16, 18, 20))
    top = rows[3] + width
    cx = 660
    if defect == "short":
        draw.polygon([(cx - 44, top - 2), (cx + 50, top - 2), (cx + 24, top + 36), (cx + 46, rows[4] + 2),
                      (cx - 52, rows[4] + 2), (cx - 22, top + 36)], fill=COPPER)
    elif defect == "mouse_bite":
        for dx, r in ((-34, 26), (4, 34), (42, 24)):
            draw.ellipse([cx + dx - r, top - r, cx + dx + r, top + r], fill=BARE)
    image = image.filter(ImageFilter.GaussianBlur(1.6 if defect != "ambiguous" else 9))
    if defect == "ambiguous":
        ImageDraw.Draw(image).ellipse([cx - 30, top - 14, cx + 30, top + 22], fill=(60, 84, 50))
        image = image.filter(ImageFilter.GaussianBlur(10))
    noise = Image.effect_noise((n, n), 14).convert("RGB")
    return Image.blend(image, noise, 0.07).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for seed, (defect, name) in enumerate(
        (("short", "carte_short"), ("mouse_bite", "carte_mouse_bite"),
         ("ambiguous", "carte_ambiguous"), ("ok", "carte_normal_ok"))
    ):
        board(defect, seed).save(OUT / f"{name}.jpg", quality=90)
        print(f"data/samples/{name}.jpg")


if __name__ == "__main__":
    main()
