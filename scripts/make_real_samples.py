"""Prépare les vraies images de la démo depuis le dataset PKU-Market-PCB.

Les cartes 04 et 06 sont celles du split de test (`--group_by template --seed 42`) : le CNN ne les a
jamais vues. Les photos saines de ces deux modèles vont dans `data/references/`.
Ces deux dossiers sont ignorés par Git : la licence du dataset n'est pas indiquée,
et le registre des données demande de garder ses dérivés privés.

Usage :
    git clone --depth 1 https://github.com/Ironbrotherstyle/PCB-DATASET data/raw/pku_pcb
    python scripts/make_real_samples.py --raw_dir data/raw/pku_pcb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageStat  # noqa: E402

from modules.vision.src.data.build_patches import (  # noqa: E402
    discover_boards,
    sample_normal_crops,
)

OUT = REPO_ROOT / "data" / "samples" / "reel"
REFERENCES = REPO_ROOT / "data" / "references"
# (carte entière, fichier de sortie, cas de samples.json) ; changer ici pour filmer une autre carte
BOARD_CASES = (
    ("04_mouse_bite_09", "04_mouse_bite_09_carte.jpg", "carte_mouse_bite.jpg"),
    ("04_short_11", "04_short_11_carte.jpg", "carte_short.jpg"),
    # Carte douteuse pour la v5 : un court-circuit sur cinq est reconnu à 79 % seulement, sous le seuil.
    ("06_short_05", "06_short_05_carte.jpg", "carte_ambiguous.jpg"),
)
# Ticket propre à une carte, à la place de celui de son cas.
TICKETS = {"06_short_05": "Court-circuit possible (short ?) relevé en sortie gravure ETCH-L2. Lot à isoler."}
# Pas de carte entière conforme : la seule photo saine de chaque modèle sert déjà de référence.
NORMAL_CASE = ("04_mouse_bite_09", "04_normal_ok.jpg", "carte_normal_ok.jpg")
# Images à copier à la main, absentes de PKU. Le gros plan vient des cartes de réglage du CNN (PCB-Defect).
# Les deux cartes entières sont des cartes de test de YOLO et du CNN (PCB-Defect 63-2-3, DefectDet img143) :
# sans photo saine, elles passent par YOLO.
EXTRA_CASES = (
    {
        "image": "reel/pcbdefect_missing_pad.jpg",
        "label": "Pastille absente",
        "ticket": "Pastille absente relevée en sortie gravure ETCH-L2, cuivre mal gravé. Lot à isoler.",
    },
    {
        "image": "reel/pcbdefect_63-2-3_carte.jpg",
        "label": "Carte inconnue, avec YOLO",
        "ticket": "Plusieurs défauts de gravure relevés en sortie ETCH-L2, cuivre mal gravé. Lot à isoler.",
    },
    {
        "image": "reel/defectdet_img143_carte.png",
        "label": "Autre carte inconnue, avec YOLO",
        "ticket": "Défauts de gravure relevés en sortie ETCH-L2. Lot à isoler.",
    },
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw_dir", type=Path, required=True)
    raw_dir = parser.parse_args().raw_dir
    boards = {b.image_id: b for b in discover_boards(raw_dir)}
    texts = {s["image"]: s for s in json.loads((OUT.parent / "samples.json").read_text(encoding="utf-8"))}
    OUT.mkdir(parents=True, exist_ok=True)
    index = []

    def add(name: str, case: str, label: str, **autres: str) -> None:
        index.append({**texts[case], "image": f"reel/{name}", "label": label, **autres})

    for image_id, name, case in BOARD_CASES:
        shutil.copyfile(boards[image_id].image_path, OUT / name)
        add(name, case, texts[case]["label"], **({"ticket": TICKETS[image_id]} if image_id in TICKETS else {}))

    image_id, name, case = NORMAL_CASE
    board = boards[image_id]
    with Image.open(board.image_path) as im:
        rgb = im.convert("RGB")
        crops = sample_normal_crops(rgb, board.boxes, 40, [150], random.Random(42))
        # La zone la plus contrastée montre des pistes, pas un simple aplat vert.
        box = max(crops, key=lambda c: ImageStat.Stat(rgb.crop(c).convert("L")).stddev[0])
        rgb.crop(box).resize((224, 224), Image.Resampling.BICUBIC).save(OUT / name, quality=95)
        add(name, case, "Gros plan conforme")

    index += [case for case in EXTRA_CASES if (OUT.parent / case["image"]).exists()]

    REFERENCES.mkdir(parents=True, exist_ok=True)
    for model in sorted({image_id[:2] for image_id, _, _ in BOARD_CASES}):
        shutil.copyfile(raw_dir / "PCB_USED" / f"{model}.JPG", REFERENCES / f"{model}.jpg")

    (OUT / "samples.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(index)} images dans {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
