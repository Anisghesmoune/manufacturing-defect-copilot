"""Réentraînement du CNN avec des images d'usine (même EfficientNet-B0, mêmes 7 sorties, même export ONNX).

Trois étapes, chacune se lance seule :
    python -m modules.vision.src.train_usine entrainer --jeu JEU --recette avec_pku --out DOSSIER
    python -m modules.vision.src.train_usine choisir   --out DOSSIER
    python -m modules.vision.src.train_usine comparer  --jeu JEU --out DOSSIER

Ce qui change par rapport à `train_cnn.py` :
- les images viennent de trois sources (usine, PKU, synthétique) et le tirage équilibre sources et classes ;
- l'augmentation varie aussi le zoom, la netteté et les couleurs, car les sources diffèrent surtout par là ;
- la température est réglée sur la vraisemblance (NLL).
Le test n'est lu que par `comparer`, une fois le modèle choisi sur la validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from modules.vision.src.calibrate import compute_coverage_and_accuracy, softmax_with_temperature
from modules.vision.src.data.dataset import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RandomGaussianNoise,
    RandomOrthogonalRotation,
)
from modules.vision.src.model import (
    build_cnn_model,
    freeze_backbone,
    load_checkpoint,
    save_checkpoint,
    split_backbone_and_head_params,
    unfreeze_all,
)
from modules.vision.src.train_baseline import compute_ece

NORMAL = CLASS_TO_IDX["normal_ok"]
NOM_FINAL = "efficientnet_b0_v5"
# Part de chaque famille de sources dans une époque.
RECETTES: dict[str, dict[str, Any]] = {
    "sans_pku": {"parts": {"usine": 0.75, "synthetique": 0.25}, "forte": True},
    "avec_pku": {"parts": {"usine": 0.60, "pku": 0.22, "synthetique": 0.18}, "forte": True},
    "avec_pku_aug_simple": {"parts": {"usine": 0.60, "pku": 0.22, "synthetique": 0.18}, "forte": False},
    # Version 4 : on ajoute des gros plans de cartes entières (DefectDet et PCB-Defect).
    "cartes": {"parts": {"usine": 0.42, "pku": 0.16, "cartes": 0.27, "synthetique": 0.15}, "forte": True},
    # Même chose sans changement fort de teinte : sur PCB-Defect, la couleur dit où est le cuivre, plus sombre que le fond.
    "cartes_couleur": {"parts": {"usine": 0.42, "pku": 0.16, "cartes": 0.27, "synthetique": 0.15}, "forte": True, "teinte": False},
    # Version 5 : missing_pad remplace missing_hole, et il n'y a plus aucune image fabriquée.
    "pastille": {"parts": {"usine": 0.48, "pku": 0.18, "cartes": 0.34}, "forte": True},
    "pastille_couleur": {"parts": {"usine": 0.48, "pku": 0.18, "cartes": 0.34}, "forte": True, "teinte": False},
}
REELLES = ("usine", "pku", "cartes")  # familles d'images réelles : elles décident du choix et de la calibration


# ----------------------------------------------------------------------------- données
class ZoomAleatoire:
    """Rapproche ou éloigne la vue. Le défaut est au centre et occupe environ 55 % du recadrage : il reste entier."""

    def __call__(self, img: Image.Image) -> Image.Image:
        cote = img.size[0]
        tirage = random.random()
        if tirage < 0.4:  # rapprocher
            c = int(cote * random.uniform(0.78, 1.0))
            jeu = (cote - c) // 2
            x, y = (jeu + random.randint(-jeu // 2, jeu // 2) for _ in range(2))
            return img.crop((x, y, x + c, y + c))
        if tirage < 0.7:  # éloigner, bords en miroir (la bande recopiée ne touche pas le défaut)
            b = int(cote * random.uniform(0.0, 0.2))
            a = np.pad(np.asarray(img), ((b, b), (b, b), (0, 0)), mode="reflect")
            return Image.fromarray(a)
        return img


class NetteteAleatoire:
    """Réduit puis agrandit l'image : imite les petits recadrages d'usine (64 px agrandis à 224)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            c = random.randint(56, 180)
            return img.resize((c, c), Image.Resampling.BILINEAR)
        return img


class GrisAleatoire:
    """Passe parfois en gris, pour que la couleur de la carte ne serve pas d'indice."""

    def __call__(self, img: Image.Image) -> Image.Image:
        return ImageOps.grayscale(img).convert("RGB") if random.random() < 0.12 else img


def transformations(entrainement: bool, forte: bool = True, teinte: bool = True) -> Any:
    from torchvision import transforms as t

    fin = [t.Resize((224, 224)), t.ToTensor(), t.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not entrainement:
        return t.Compose(fin)
    base = [RandomOrthogonalRotation(), t.RandomHorizontalFlip(), t.RandomVerticalFlip()]
    if forte:
        base += [
            ZoomAleatoire(),
            NetteteAleatoire(),
            t.Resize((224, 224)),
            t.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
        ]
        if teinte:
            base += [t.RandomApply([t.ColorJitter(hue=0.5)], p=0.25), GrisAleatoire()]
    else:
        base += [t.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02)]
    base += [t.RandomApply([t.GaussianBlur(3, (0.1, 1.2))], p=0.25), RandomGaussianNoise(p=0.35)]
    return t.Compose(base + fin)


def fenetre_mobile(img: Image.Image, f: np.ndarray) -> Image.Image:
    """Décale et change un peu la fenêtre, comme le ferait une boîte de YOLO imprécise."""
    cote = (f[2] - f[0]) * random.uniform(0.85, 1.3)
    cx, cy = ((f[k] + f[k + 2]) / 2 + (f[2] - f[0]) * random.uniform(-0.1, 0.1) for k in (0, 1))
    cote = min(cote, *img.size)
    x, y = (min(max(0.0, c - cote / 2), t - cote) for c, t in zip((cx, cy), img.size))
    return img.resize((224, 224), Image.Resampling.BICUBIC, box=(x, y, x + cote, y + cote))


class Patchs:
    """Gros plans. Ceux de cartes entières gardent du contexte autour (x1..y2) : la fenêtre bouge pendant l'entraînement."""

    def __init__(self, jeu: Path, df: pd.DataFrame, transform: Any) -> None:
        self.fenetres = df[["x1", "y1", "x2", "y2"]].to_numpy(float) if "x1" in df else np.full((len(df), 4), np.nan)
        self.chemins = [str(jeu / p) for p in df["chemin"]]
        self.y = [CLASS_TO_IDX[c] for c in df["label"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[Any, int]:
        with Image.open(self.chemins[i]) as im:
            img = im.convert("RGB")
        f = self.fenetres[i]
        if not np.isnan(f[0]):
            img = fenetre_mobile(img, f)
        return self.transform(img), self.y[i]


def poids_de_tirage(df: pd.DataFrame, parts: dict[str, float]) -> np.ndarray:
    """Chaque famille reçoit sa part ; dans une famille, les classes rares sont renforcées (racine carrée)."""
    n = df.groupby(["famille", "label"])["label"].transform("size").to_numpy(float)
    w = 1.0 / np.sqrt(n)
    fam = df["famille"].to_numpy()
    for f, part in parts.items():
        m = fam == f
        w[m] *= part / w[m].sum()
    return w


# ----------------------------------------------------------------------------- mesures
def f1_macro(y: np.ndarray, pred: np.ndarray) -> float:
    """F1 moyen sur les classes présentes dans les vraies étiquettes."""
    notes = []
    for c in np.unique(y):
        vp = np.sum((pred == c) & (y == c))
        notes.append(2 * vp / max(1, np.sum(pred == c) + np.sum(y == c)))
    return float(np.mean(notes))


def note_validation(df: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """Note de choix : moyenne des familles réelles. Le synthétique est affiché, mais ne décide pas."""
    y = df["label"].map(CLASS_TO_IDX).to_numpy()
    r = {f: round(f1_macro(y[m], pred[m]), 4) for f in (*REELLES, "synthetique") if (m := (df["famille"] == f).to_numpy()).any()}
    r["note"] = round(float(np.mean([r[f] for f in REELLES if f in r])), 4)
    return r


def regler_temperature(logits: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    def nll(t: float) -> float:
        p = softmax_with_temperature(logits, t)[np.arange(len(y)), y]
        return float(np.average(-np.log(np.clip(p, 1e-12, 1)), weights=w))

    return round(float(min(np.linspace(0.3, 4.0, 371), key=nll)), 3)


def regler_seuil(y: np.ndarray, probs: np.ndarray, cible: float) -> float:
    """Plus petit seuil qui atteint la justesse visée sur les réponses acceptées, sinon le plus juste."""
    essais = [(float(s), *compute_coverage_and_accuracy(y, probs, float(s))) for s in np.round(np.arange(0.5, 0.991, 0.01), 2)]
    bons = [s for s, couverture, juste in essais if juste >= cible and couverture > 0]
    return bons[0] if bons else max(essais, key=lambda e: (e[2], e[1]))[0]


# ----------------------------------------------------------------------------- entraînement
def entrainer(jeu: Path, recette: str, out: Path, graine: int, echauffement: int, epoques: int,
              tirages: int, lot: int, patience: int, minutes_max: float, workers: int) -> dict[str, Any]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, WeightedRandomSampler

    debut = time.time()
    random.seed(graine), np.random.seed(graine), torch.manual_seed(graine)
    appareil = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = RECETTES[recette]
    df = pd.read_csv(jeu / "manifest.csv")
    tr = df[(df["split"] == "train") & df["famille"].isin(r["parts"])].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    nom = f"{recette}_g{graine}"
    dossier = out / nom
    dossier.mkdir(parents=True, exist_ok=True)
    print(f"[{nom}] {appareil} | train {len(tr)} | val {len(va)}", flush=True)

    tirage = WeightedRandomSampler(torch.as_tensor(poids_de_tirage(tr, r["parts"])), tirages,
                                   generator=torch.Generator().manual_seed(graine))
    options = {"num_workers": workers, "pin_memory": appareil.type == "cuda", "persistent_workers": workers > 0}
    dl_tr = DataLoader(Patchs(jeu, tr, transformations(True, r["forte"], r.get("teinte", True))), lot, sampler=tirage, drop_last=True, **options)
    dl_va = DataLoader(Patchs(jeu, va, transformations(False)), 128, **options)

    modele = build_cnn_model("efficientnet_b0", pretrained=False)
    poids = jeu / "imagenet_efficientnet_b0.pt"
    if poids.exists():
        etat = torch.load(poids, map_location="cpu", weights_only=True)
        etat = {k: v for k, v in etat.items() if not k.startswith("classifier")}
        manque = modele.load_state_dict(etat, strict=False)
        assert all(k.startswith("classifier") for k in manque.missing_keys) and not manque.unexpected_keys, manque
    else:
        modele = build_cnn_model("efficientnet_b0", pretrained=True)
    modele.to(appareil)
    perte = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=appareil.type == "cuda")

    def logits_val() -> np.ndarray:
        modele.eval()
        with torch.no_grad(), torch.amp.autocast(appareil.type, enabled=appareil.type == "cuda"):
            return np.concatenate([modele(x.to(appareil)).float().cpu().numpy() for x, _ in dl_va])

    historique, meilleure, meilleure_epoque = [], -1.0, 0
    for epoque in range(1, echauffement + epoques + 1):
        if epoque == 1:
            freeze_backbone(modele, "efficientnet_b0")
            opt = torch.optim.AdamW([p for p in modele.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
            plan = torch.optim.lr_scheduler.ConstantLR(opt, 1.0, 1)
        if epoque == echauffement + 1:
            unfreeze_all(modele)
            fond, tete = split_backbone_and_head_params(modele, "efficientnet_b0")
            opt = torch.optim.AdamW([{"params": fond, "lr": 3e-4}, {"params": tete, "lr": 1e-3}], weight_decay=1e-2)
            plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoques, eta_min=1e-6)
        modele.train()
        somme = n = 0
        for x, y in dl_tr:
            x, y = x.to(appareil, non_blocking=True), y.to(appareil, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(appareil.type, enabled=appareil.type == "cuda"):
                l = perte(modele(x), y)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            somme += float(l.detach()) * len(y)
            n += len(y)
        plan.step()
        z = logits_val()
        note = note_validation(va, z.argmax(1))
        historique.append({"epoque": epoque, "perte": round(somme / n, 4), **note, "minutes": round((time.time() - debut) / 60, 1)})
        print(f"[{nom}] {historique[-1]}", flush=True)
        if note["note"] > meilleure:
            meilleure, meilleure_epoque = note["note"], epoque
            save_checkpoint(dossier / "best_efficientnet_b0.pt", modele, "efficientnet_b0", 224, 0.2, epoque, note["note"])
            np.save(dossier / "logits_val.npy", z)
        pd.DataFrame(historique).to_csv(dossier / "historique.csv", index=False)
        if epoque - meilleure_epoque >= patience and epoque > echauffement + patience:
            print(f"[{nom}] arrêt : pas de progrès depuis {patience} époques"); break
        if (time.time() - debut) / 60 > minutes_max:
            print(f"[{nom}] arrêt : temps prévu écoulé"); break
    bilan = {"nom": nom, "recette": recette, "graine": graine, "meilleure_epoque": meilleure_epoque,
             **next(h for h in historique if h["epoque"] == meilleure_epoque), "duree_min": round((time.time() - debut) / 60, 1)}
    (dossier / "bilan.json").write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")
    return bilan


def choisir(out: Path) -> Path:
    """Garde l'essai qui a la meilleure note de validation. Aucun test n'est regardé ici."""
    bilans = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*/bilan.json"))]
    pd.DataFrame(bilans).to_csv(out / "essais.csv", index=False)
    gagnant = max(bilans, key=lambda b: b["note"])
    print(pd.DataFrame(bilans)[["nom", *(f for f in (*REELLES, "synthetique") if f in bilans[0]), "note", "duree_min"]].to_string(index=False))
    print("Choisi sur la validation :", gagnant["nom"])
    final = out / NOM_FINAL
    final.mkdir(exist_ok=True)
    for f in ("best_efficientnet_b0.pt", "historique.csv", "logits_val.npy", "bilan.json"):
        shutil.copy2(out / gagnant["nom"] / f, final / (f if f != "bilan.json" else "choix.json"))
    return final


# ----------------------------------------------------------------------------- comparaison
def logits_onnx(onnx: Path, chemins: list[str]) -> np.ndarray:
    """Mêmes calculs que la démo : ONNX Runtime et le prétraitement de `predictor.py`."""
    from concurrent.futures import ThreadPoolExecutor

    import onnxruntime as ort

    from modules.vision.predictor import preprocess_pcb_image

    s = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    sorties = []
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(chemins), 32):
            sorties.append(s.run(["logits"], {"input": np.concatenate(list(pool.map(preprocess_pcb_image, chemins[i : i + 32])))})[0])
    return np.concatenate(sorties)


def aligner(probs: np.ndarray, classes: list[str]) -> np.ndarray:
    """Range les réponses d'un modèle dans l'ordre actuel des classes ; une classe retirée va dans une colonne de plus."""
    noms = noms_etendus(classes)
    sortie = np.zeros((len(probs), len(noms)))
    for i, c in enumerate(classes):
        sortie[:, noms.index(c)] = probs[:, i]
    return sortie


def noms_etendus(classes: list[str]) -> list[str]:
    return [*CLASS_NAMES, *(c for c in classes if c not in CLASS_NAMES)]


def mesurer(df: pd.DataFrame, logits: np.ndarray, cal: dict[str, Any]) -> dict[str, Any]:
    seuil, noms = cal["review_threshold"], noms_etendus(cal["classes"])
    probs = aligner(softmax_with_temperature(logits, cal["temperature"]), cal["classes"])
    y, pred, conf = df["label"].map(CLASS_TO_IDX).to_numpy(), probs.argmax(1), probs.max(1)
    normal, accepte = y == NORMAL, conf >= seuil
    res: dict[str, Any] = {
        "images": len(y), "exactitude": np.mean(pred == y), "f1_macro": f1_macro(y, pred), "ece": compute_ece(y, probs),
        "defauts_reperes": np.mean(pred[~normal] != NORMAL) if (~normal).any() else None,
        "fausses_alertes": np.mean(pred[normal] != NORMAL) if normal.any() else None,
        "revue_humaine": 1 - accepte.mean(), "exactitude_si_accepte": np.mean(pred[accepte] == y[accepte]) if accepte.any() else None,
        "defauts_acceptes_comme_conformes": np.mean((pred[~normal] == NORMAL) & accepte[~normal]) if (~normal).any() else None,
    }
    res = {k: round(float(v), 4) if v is not None and k != "images" else v for k, v in res.items()}
    res["classes"] = {}
    for c in np.unique(y):
        vp = np.sum((pred == c) & (y == c))
        res["classes"][CLASS_NAMES[c]] = {
            "images": int(np.sum(y == c)), "rappel": round(float(vp / np.sum(y == c)), 4),
            "precision": round(float(vp / max(1, np.sum(pred == c))), 4),
            "repere": None if c == NORMAL else round(float(np.mean(pred[y == c] != NORMAL)), 4)}
    res["reponses"] = {CLASS_NAMES[c]: {noms[k]: int(v) for k, v in zip(*np.unique(pred[y == c], return_counts=True))} for c in np.unique(y)}
    return res


REGLE = (
    "Sur la validation seulement. Garder missing_pad si : 1) au moins 80 % sont bien nommés, et au moins 70 % dans chaque source ; "
    "2) au moins 80 % des réponses missing_pad sont justes ; "
    "3) le F1 des six autres classes baisse d'un point au plus face au modèle actuel, dans chaque famille d'images."
)


def decider(va: pd.DataFrame, z: np.ndarray, jeu: Path, ancien_cal: dict[str, Any]) -> dict[str, Any]:
    """Applique REGLE, écrite avant l'entraînement. Les tests ne servent pas ici."""
    pad = CLASS_TO_IDX["missing_pad"]
    y, pred = va["label"].map(CLASS_TO_IDX).to_numpy(), z.argmax(1)
    ancien = aligner(logits_onnx(jeu / "ancien/efficientnet_b0.onnx", [str(jeu / p) for p in va["chemin"]]), ancien_cal["classes"])
    # Les logits d'une classe absente valent zéro dans `aligner` : on l'écarte avant de prendre le maximum.
    ancien[:, [i for i, c in enumerate(noms_etendus(ancien_cal["classes"])) if c not in ancien_cal["classes"]]] = -np.inf
    pred_ancien = ancien.argmax(1)
    vrais = y == pad
    rappel = float(np.mean(pred[vrais] == pad))
    precision = float(np.sum(vrais & (pred == pad)) / max(1, np.sum(pred == pad)))
    par_source = {s: round(float(np.mean(pred[vrais & m] == pad)), 4) for s in va["source"].unique() if (vrais & (m := (va["source"] == s).to_numpy())).any()}
    autres = {}
    for f in REELLES:
        m = (va["famille"] == f).to_numpy() & ~vrais
        if m.any():
            autres[f] = {"ancien": round(f1_macro(y[m], pred_ancien[m]), 4), "nouveau": round(f1_macro(y[m], pred[m]), 4)}
    garder = rappel >= 0.8 and min(par_source.values()) >= 0.7 and precision >= 0.8 and all(v["nouveau"] >= v["ancien"] - 0.01 for v in autres.values())
    return {"regle": REGLE, "remplacer": bool(garder), "validation": {
        "missing_pad_rappel": round(rappel, 4), "missing_pad_precision": round(precision, 4), "missing_pad_par_source": par_source, "f1_autres_classes": autres}}


def comparer(jeu: Path, out: Path, cible: float) -> dict[str, Any]:
    from modules.vision.src.export_onnx import export_to_onnx

    final = out / NOM_FINAL
    onnx = export_to_onnx(final / "best_efficientnet_b0.pt", final / "efficientnet_b0.onnx")
    df = pd.read_csv(jeu / "manifest.csv")
    va = df[df["split"] == "val"].reset_index(drop=True)
    z, y = np.load(final / "logits_val.npy"), va["label"].map(CLASS_TO_IDX).to_numpy()
    # Calibration sur les images réelles seulement, familles à poids égal.
    reel = va["famille"].isin(REELLES).to_numpy()
    w = 1.0 / va.groupby("famille")["label"].transform("size").to_numpy(float)
    temperature = regler_temperature(z[reel], y[reel], w[reel])
    seuil = regler_seuil(y[reel], softmax_with_temperature(z[reel], temperature), cible)
    calibration = {"model_name": "efficientnet_b0", "classes": list(CLASS_NAMES), "temperature": temperature,
                   "review_threshold": seuil, "target_selective_accuracy": cible}
    (final / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    ancien_cal = json.loads((jeu / "ancien/calibration.json").read_text(encoding="utf-8"))

    resultat: dict[str, Any] = {"calibration_nouveau": calibration}
    for groupe, ids in {
        "usine_inconnue_pcbind": df["split"].eq("test") & df["famille"].eq("usine"),
        "usine_fastprint_mise_de_cote": df["split"].eq("controle") & df["famille"].eq("usine"),
        "pku_cartes_de_test": df["split"].eq("test") & df["famille"].eq("pku"),
        "synthetique_mis_de_cote_NON_REEL": df["split"].eq("controle") & df["famille"].eq("synthetique"),
        "pku_trou_retouche_a_part": df["split"].eq("a_part"),
        "cartes_VALIDATION": df["split"].eq("val") & df["famille"].eq("cartes"),
    }.items():
        if not ids.any():
            continue
        g = df[ids].reset_index(drop=True)
        chemins = [str(jeu / p) for p in g["chemin"]]
        resultat[groupe] = {
            "ancien": mesurer(g, logits_onnx(jeu / "ancien/efficientnet_b0.onnx", chemins), ancien_cal),
            "nouveau": mesurer(g, logits_onnx(onnx, chemins), calibration)}
        for m in ("ancien", "nouveau"):
            r = resultat[groupe][m]
            print(f"{groupe:<36}{m:<8} F1 {r['f1_macro']:.3f} | repérés {r['defauts_reperes']} | fausses alertes {r['fausses_alertes']} | revue {r['revue_humaine']}", flush=True)
    resultat.update(decider(va, z, jeu, ancien_cal))
    (final / "comparaison.json").write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Garder missing_pad :", resultat["remplacer"], "|", resultat["regle"])
    print(json.dumps(resultat["validation"], ensure_ascii=False))
    return resultat


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etape", choices=["entrainer", "choisir", "comparer"])
    p.add_argument("--jeu", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recette", choices=list(RECETTES), default="avec_pku")
    p.add_argument("--graine", type=int, default=42)
    p.add_argument("--echauffement", type=int, default=2)
    p.add_argument("--epoques", type=int, default=25)
    p.add_argument("--tirages", type=int, default=12800, help="images tirées par époque")
    p.add_argument("--lot", type=int, default=64)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--minutes_max", type=float, default=60)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cible", type=float, default=0.99, help="justesse visée sur les réponses acceptées sans revue")
    a = p.parse_args()
    if a.etape == "entrainer":
        entrainer(a.jeu, a.recette, a.out, a.graine, a.echauffement, a.epoques, a.tirages, a.lot, a.patience, a.minutes_max, a.workers)
    elif a.etape == "choisir":
        choisir(a.out)
    else:
        comparer(a.jeu, a.out, a.cible)


if __name__ == "__main__":
    main()
