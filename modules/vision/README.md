# Module 1 — Vision (CNN) pour Cartes Électroniques (PCB)

Voir la feuille de route complète dans [Module_Vision_CNN_PCB_Etapes.pdf](../../Module_Vision_CNN_PCB_Etapes.pdf).

## Classes cibles (7)
`missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`, `normal_ok`.

---

## Étape 1 & 2 — Préparer les patchs `PKU-Market-PCB` (Local ou Kaggle)

### Option A — En local
Téléchargez `PKU-Market-PCB` dans `data/raw/pku_pcb/`, puis lancez :
```bash
python modules/vision/src/data/build_patches.py \
  --raw_dir data/raw/pku_pcb \
  --out_dir data/processed/pcb_patches \
  --group_by template \
  --patch_size 224 \
  --seed 42
```

### Option B — Sur Kaggle (recommandé : 0 téléchargement local)
1. Créez un notebook Kaggle et ajoutez le dataset public **PKU-Market-PCB** (`PCB_DATASET`) dans *Add Input*.
2. Ajoutez votre token privé `HF_TOKEN` dans *Kaggle Secrets* (optionnel, pour pousser vers Hugging Face).
3. Exécutez ces 3 cellules :
```bash
# Cellule 1 : Cloner votre repo GitHub
!git clone -b feat/vision-cnn https://github.com/<VOTRE_ORG>/Inspectra_Project.git
%cd Inspectra_Project

# Cellule 2 : Générer les patchs sans fuite + normal_ok (IoU == 0)
!python modules/vision/src/data/build_patches.py \
  --raw_dir /kaggle/input/pcb-defects \
  --out_dir /kaggle/working/pcb_patches \
  --group_by template \
  --patch_size 224 \
  --seed 42

# Cellule 3 (optionnel) : Pousser le dataset propre en PRIVÉ sur Hugging Face Hub
# !pip install -q datasets huggingface-hub
# !HF_TOKEN=$HF_TOKEN python modules/vision/src/data/build_patches.py \
#   --raw_dir /kaggle/input/pcb-defects \
#   --out_dir /kaggle/working/pcb_patches \
#   --group_by template \
#   --push_to_hub <VOTRE_HF_ORG>/inspectra-pcb-patches-v1
```

> **Pourquoi `--group_by template` sur `PKU-Market-PCB` ?**
> Les images de PKU sont générées à partir de **10 cartes modèles** (`01`, `04`, ..., `12`). Le split par `template` garantit qu'une carte modèle vue en `train` n'apparaît jamais en `val` ou `test`, évitant que le CNN ne mémorise le motif de cuivre de fond.

---

## Étapes suivantes (Semaine 2–3)
- **Étape 3** : `modules/vision/src/data/dataset.py` (PyTorch Dataset + augmentations industrielles)
- **Étape 4** : `modules/vision/src/train_baseline.py` (Baseline V0)
- **Étape 5** : `modules/vision/src/train_cnn.py` (ResNet / EfficientNet fine-tuning)
- **Étape 6** : `modules/vision/src/calibrate.py`, `evaluate.py`, `gradcam.py`
