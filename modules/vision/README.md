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

## Étapes suivantes
- **Étape 5** : `modules/vision/src/train_cnn.py` (Fine-tuning ResNet-18/50 & EfficientNet-B0/B2 en 2 phases)
- **Étape 6** : `modules/vision/src/calibrate.py`, `evaluate.py`, `gradcam.py`
