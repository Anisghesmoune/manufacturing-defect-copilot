# Module 1 — Vision (CNN) pour Cartes Électroniques (PCB)

Voir la feuille de route complète dans [Module_Vision_CNN_PCB_Etapes.pdf](../../Module_Vision_CNN_PCB_Etapes.pdf).

## Classes cibles (7)
`missing_hole`, `mouse_bite`, `normal_ok`, `open_circuit`, `short`, `spur`, `spurious_copper`.

---

## Étape 1 & 2 — Préparer les patchs `PKU-Market-PCB` *(Déjà poussé sur Hugging Face)*
Dataset privé versionné : **`inspectra/inspectra-pcb-patches-v1`** (3 445 patchs `224×224`, split anti-fuite par `template`, `leakage_check: PASSED`).

Pour regénérer localement ou sur Kaggle :
```bash
python3 modules/vision/src/data/build_patches.py \
  --raw_dir /kaggle/input \
  --out_dir /kaggle/working/pcb_patches \
  --group_by template \
  --patch_size 224 \
  --seed 42
```

---

## Étape 3 & 4 — DataLoader, Augmentations & Baseline V0 (sur Kaggle)

La Baseline V0 extrait les embeddings 512-D d'un **ResNet18 pré-entraîné gelé** puis entraîne une **Régression Logistique** (avec réglage de `C` uniquement sur `val`). Elle peut aussi sauvegarder la grille visuelle des 20 patchs augmentés (`--save_aug_grid`).

```python
# Cellule Kaggle (après git clone + activation du secret HF_TOKEN)
import os, subprocess
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

subprocess.run([
    "python3",
    "/kaggle/working/manufacturing-defect-copilot/modules/vision/src/train_baseline.py",
    "--hf_repo", "inspectra/inspectra-pcb-patches-v1",
    "--out_dir", "/kaggle/working/reports/baseline_v0",
    "--batch_size", "32",
    "--save_aug_grid",
], check=True)
```

Livrables générés dans `/kaggle/working/reports/baseline_v0/` :
- `augmentation_grid.png` (20 patchs augmentés — Étape 3)
- `baseline_metrics.json` (Précision, Rappel, F1 par classe, F1 macro, ECE sur `val` et `test` — Étape 4)
- `baseline_confusion_matrix.png` (Matrice de confusion sur `test` — Étape 4)

---

## Étape 5 — Fine-tuning CNN en 2 phases (`ResNet-18` vs `EfficientNet-B0`) sur Kaggle

Résultat de référence à battre (Baseline V0) : **`Val F1 = 0.6335`** | **`Test F1 = 0.6891`** | **`Test ECE = 0.1118`**.

```python
# Cellule Kaggle (GPU T4 activé, Internet ON, HF_TOKEN coché)
import os, subprocess
from kaggle_secrets import UserSecretsClient

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

for model_name in ["resnet18", "efficientnet_b0"]:
    subprocess.run([
        "python3",
        "/kaggle/working/manufacturing-defect-copilot/modules/vision/src/train_cnn.py",
        "--hf_repo", "inspectra/inspectra-pcb-patches-v1",
        "--model", model_name,
        "--warmup_epochs", "4",
        "--epochs", "25",
        "--batch_size", "32",
        "--out_dir", f"/kaggle/working/runs/{model_name}",
        "--push_to_hub", "inspectra/inspectra-vision-cnn",
    ], check=True)
```

Artefacts générés pour chaque modèle (et poussés en privé dans `inspectra/inspectra-vision-cnn`) :
- `best_<model>.pt` (meilleur checkpoint selon `val F1 macro`)
- `history_<model>.csv` & `training_curves_<model>.png` (courbes Loss & F1 Train vs Val)
- `metrics_<model>.json` & `confusion_matrix_<model>.png`

---

## Étape suivante
- **Étape 6** : `modules/vision/src/calibrate.py` (Temperature Scaling + seuil τ), `evaluate.py`, `gradcam.py`
