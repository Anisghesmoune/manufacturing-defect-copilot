# Registre des Datasets — Module Vision (PCB)

Suivi obligatoire des sources, volumes, licences et usages permis (Étape 1).

| Dataset | Source / Lien officiel | Structure attendue | Volume approximatif | Licence | Usage permis | Statut |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PKU-Market-PCB** | Open Lab on Human Robot Interaction (PKU) / Kaggle (`PCB_DATASET`) | `images/<Classe>/*.jpg` + `Annotations/<Classe>/*.xml` (Pascal VOC) | 1 386 images (693 originales + 693 rotées), 6 défauts (~2 953 boîtes sur les originales) | Usage académique / recherche (vérifier la notice du miroir utilisé) | Entraînement principal des patchs CNN (`6 défauts + normal_ok`) — **exclure le dossier `rotation/`** pour éviter les fuites | À télécharger |
| **HRIPCB** | Kaggle / GitHub (format YOLO) | `images/` + `labels/` (`train/val/test`) | 693 images haute résolution, 6 défauts | Usage recherche (vérifier la page source) | Complément haute résolution / Détecteur YOLO en Phase 2 | À télécharger |
| **PCB-defect (2025)** | Mendeley Data (Data in Brief, 2025) | Cartes entières annotées | 230 cartes (~7 défauts/image) | CC BY 4.0 (à confirmer sur Mendeley) | Validation réaliste (*hold-out* final) | À télécharger |
| **Images usine** | Interne *(si disponible)* | Caméra de ligne | — | Privé | Validation finale / démo | En attente |

## Notes d'audit importantes pour `PKU-Market-PCB`
1. **Attention aux doublons rotés :** certaines archives contiennent un sous-dossier `rotation/` avec des copies pivotées des mêmes cartes. `build_patches.py` les exclut par défaut (`--exclude_rotated`) car les rotations sont appliquées dynamiquement uniquement sur `train` dans `dataset.py`.
2. **Attention aux 10 cartes modèles (`template_id`) :** les images de `PKU-Market-PCB` sont synthétisées à partir de 10 cartes de base (`01`, `04`, `05`... `12`). Pour le test le plus strict contre le surapprentissage du fond de carte, utilisez `--group_by template`.
3. **Confidentialité Hugging Face :** tout dataset dérivé (`pcb-patches-v1`) poussé sur Hugging Face Hub doit rester en mode **Privé** (`private=True`).
