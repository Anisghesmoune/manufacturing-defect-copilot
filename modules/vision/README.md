# Module 1 — Vision (CNN) pour Cartes Électroniques (PCB)

Feuille de route complète : [Module_Vision_CNN_PCB_Etapes.pdf](../../Module_Vision_CNN_PCB_Etapes.pdf) — **Étapes 1 à 8 complètes**.

## Classes cibles (7)
`missing_hole`, `mouse_bite`, `normal_ok`, `open_circuit`, `short`, `spur`, `spurious_copper`.

---

## Résultats obtenus (MVP PCB — Split strict anti-fuite par carte modèle `template`)

| Modèle / Étape | Val F1 Macro | Test F1 Macro | Test ECE | `sensor_noise` F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline V0** *(ResNet18 gelé + LogReg)* | `63.35 %` | `68.91 %` | `0.1118` | — |
| **EfficientNet-B0 v1** *(sans bruit train)* | `98.12 %` | `98.71 %` | `0.0059` *(T=0.64)* | `4.34 %` |
| **EfficientNet-B0 v2** *(+ `RandomGaussianNoise`, ONNX 15.3 Mo)* | **`98.41 %`** | **`98.06 %`** | **`0.0105`** *(T=0.64, τ=0.71)* | **`96.78 %`** *(+92.4 pts)* |

* **Dataset privé versionné :** `inspectra/inspectra-pcb-patches-v1` (3 445 patchs `224×224`, `leakage_check: PASSED`).
* **Artefacts privés (poids `.pt`, `.onnx`, `calibration.json`, courbes, Grad-CAM) :** `inspectra/inspectra-vision-cnn` (`efficientnet_b0_v2/`).
* **Parité numérique PyTorch vs ONNX :** `max |diff| = 4.05e-06`.

---

## Lancer ton vrai CNN en local sur CPU (sans PyTorch !)

```bash
# 1. Installer les dépendances légères (dans un venv recommandé)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Télécharger uniquement efficientnet_b0.onnx (~15 Mo) + calibration.json
export HF_TOKEN=hf_xxx
python3 scripts/download_models.py --module vision

# 3. Lancer l'API FastAPI (détecte automatiquement ONNXVisionPredictor !)
uvicorn api.main:app --reload
```
* Vérifier `GET http://127.0.0.1:8000/health` → doit afficher `"vision_backend": "ONNXVisionPredictor"`.
* Tester en direct sur **http://127.0.0.1:8000/docs** (`POST /vision/predict` et `POST /analyze`).

---

## Reproduction complète de la chaîne (Kaggle GPU)
1. **Patchs anti-fuite :** `modules/vision/src/data/build_patches.py`
2. **Baseline V0 :** `modules/vision/src/train_baseline.py`
3. **Fine-tuning 2 phases :** `modules/vision/src/train_cnn.py`
4. **Calibration (`T`, `τ`) :** `modules/vision/src/calibrate.py`
5. **Grad-CAM :** `modules/vision/src/gradcam.py`
6. **Tests de robustesse :** `modules/vision/src/evaluate.py`
7. **Export ONNX :** `modules/vision/src/export_onnx.py`
