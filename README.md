# Manufacturing Defect Copilot (Inspectra) — MVP PCB

Assistant industriel multimodal pour cartes électroniques (PCB) enchaînant **4 modules d'IA** derrière un contrat Pydantic partagé :

1. **Vision (`modules/vision/`)** : CNN (*ResNet / EfficientNet*) sur patchs PCB (6 défauts + `normal_ok`), calibration (*Temperature Scaling*), seuil de revue humaine et *Grad-CAM* (+ option Phase 2 YOLO sur `HRIPCB`).
2. **NLP (`modules/nlp/`)** : Classifieur Transformer (*DistilBERT / XLM-RoBERTa*) pour urgence, mode de défaillance et sous-système.
3. **RAG (`modules/rag/`)** : Recherche hybride (embeddings + BM25) sur manuels, SOP PCB et réparations passées avec citations exactes.
4. **LLM (`modules/llm/`)** : LLM compact (*Qwen* + LoRA/QLoRA) rédigeant le rapport de cause racine et de sécurité au format imposé.

> Feuille de route détaillée du module Vision : [Module_Vision_CNN_PCB_Etapes.pdf](Module_Vision_CNN_PCB_Etapes.pdf)

---

## Arborescence

```text
Inspectra_Project/
├── configs/config.yaml         # Configuration globale (classes PCB, seuils, chemins, HF repos)
├── core/
│   ├── config.py               # Chargement de config.yaml
│   ├── schemas.py              # Contrats Pydantic partagés entre les 4 modules
│   └── pipeline.py             # Chaîne déterministe Vision -> NLP -> RAG -> LLM
├── modules/
│   ├── vision/                 # Module 1 : CNN PCB (src/data, train, calibrate, gradcam, predictor)
│   ├── nlp/                    # Module 2 : Transformer tickets
│   ├── rag/                    # Module 3 : Indexation & recherche hybride SOP
│   └── llm/                    # Module 4 : Prompting / LoRA rapport sourcé
├── api/main.py                 # API FastAPI (/health, /vision/predict, /analyze)
├── ui/                         # Page de démonstration, en français ou en anglais (voir ui/README.md)
├── scripts/download_models.py  # Téléchargement des poids depuis Hugging Face Hub
├── data/                       # Données brutes & patchs (ignorés par Git)
├── models_artifacts/           # Poids entraînés .pt/.onnx/LoRA (ignorés par Git)
├── notebooks/                  # EDA et lanceurs GPU (Kaggle / Colab)
├── reports/                    # Métriques, matrices de confusion, graphes ECE
├── outputs/                    # Sorties générées (ex. overlays Grad-CAM)
└── tests/                      # Tests unitaires pytest
```

---

## Démarrage rapide en local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Lancer les tests du contrat et du pipeline complet (mode Mock)
pytest

# Lancer l'API FastAPI en local
uvicorn api.main:app --reload
# Documentation interactive : http://127.0.0.1:8000/docs
```

Sans les poids ni l'index RAG, l'API refuse de démarrer, pour ne pas montrer des résultats simulés sans le dire.
`python scripts/download_models.py --module all` les télécharge depuis Hugging Face ; `INSPECTRA_DEMO=1` accepte des briques
simulées, signalées à l'écran. Sous Windows, `demo.bat` (français) et `demo-en.bat` (anglais) lancent tout : voir
[ui/README.md](ui/README.md).

## Workflow Git + Kaggle/Colab + Hugging Face
1. **Coder et tester localement** dans `modules/<module>/` (jamais toute la logique dans un notebook).
2. **Pousser sur GitHub** (`git push` sur votre branche de module, ex. `feat/vision-cnn`).
3. **Entraîner sur GPU (Kaggle / Colab)** en clonant le repo et en lançant le script `.py`.
4. **Versionner datasets préparés & poids** dans une Organisation privée **Hugging Face Hub**, puis synchroniser localement avec `python scripts/download_models.py`.

