# Interface de démonstration

Une seule page, servie par l'API : photo et ticket, puis les quatre briques l'une après l'autre,
le rapport sourcé et la décision humaine (valider, corriger, rejeter). Aucun fichier n'est chargé
depuis internet pendant la démo.

## Lancer sur Windows

1. Installer [Python 3.11 ou plus](https://www.python.org/downloads/) et [Ollama](https://ollama.com/download).
2. Double-cliquer sur `demo.bat`. Le premier lancement télécharge les bibliothèques et Qwen (environ 3,3 Go).
3. La page s'ouvre sur http://127.0.0.1:8000.

Pour la démo en anglais, double-cliquer sur `demo-en.bat` à la place : page, tickets d'exemple, procédures et rapports sont
alors en anglais, avec un historique à part (`outputs/reviews_en.sqlite3`). Fermer d'abord l'autre version, elles utilisent
la même adresse. Sous Linux ou macOS, ajouter `INSPECTRA_LANG=en` devant la commande.

Sur 208 tickets anglais étiquetés, l'urgence lue par le NLP est fausse 37 fois ; la limite de 70 % en signale 16 et marque
« à confirmer » 33 bonnes réponses sur 171 (ONNX Runtime 1.32.0 : une autre version change les confiances du modèle INT8). Une phrase vague peut donner une mauvaise panne avec une confiance élevée : les
tickets d'exemple anglais nomment le défaut et l'urgence, et ils ont été choisis parmi plusieurs formulations.

Sous Linux ou macOS :

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b-instruct-q8_0
INSPECTRA_DEMO=1 python -m uvicorn api.main:app
```

Si la carte graphique manque de mémoire : `ollama pull qwen2.5:3b-instruct-q4_K_M`, puis mettre ce
modèle en premier dans `llm.ollama_models` (`configs/config.yaml`). `ollama ps` montre si le modèle
tient entièrement sur la carte (`100% GPU`).

## Installer les vrais poids sur Windows

Il faut un accès en lecture à l'organisation Hugging Face `inspectra` et un jeton « Read »
([page des jetons](https://huggingface.co/settings/tokens)), à ne partager avec personne.

1. Lancer `demo.bat` une première fois jusqu'à l'ouverture de la page : c'est lui qui crée `.venv`.
   Fermer ensuite sa fenêtre.
2. Ouvrir PowerShell dans le dossier du projet, puis :

```powershell
$env:HF_TOKEN = "votre_jeton"
.\.venv\Scripts\python scripts\download_models.py --module vision
.\.venv\Scripts\python scripts\download_models.py --module nlp
.\.venv\Scripts\python scripts\download_models.py --module rag
.\.venv\Scripts\python scripts\download_models.py --check
```

   `--check` doit répondre « mêmes fichiers que la démo ». « autre version » veut dire que le modèle marche,
   mais que les résultats peuvent différer de ceux décrits ici.

3. Relancer `.\demo.bat`. Plus rien ne doit être marqué « Simulé ».

Dans l'invite de commandes (`cmd`), la première ligne devient `set HF_TOKEN=votre_jeton`. Le message
« Le module .venv n'a pas pu être chargé » veut dire que l'étape 1 n'a pas été faite.

En haut à droite, « Qwen se charge » devient « Qwen prêt » : attendre ce message avant la première analyse.
Le modèle reste en mémoire 2 heures ; relancer `demo.bat` peu avant une présentation.

## Ce qui est simulé

La page l'affiche en jaune, brique par brique. Sans les poids, l'API ne démarre que si
`INSPECTRA_DEMO=1` :

| Brique | Sans les fichiers de l'équipe | Pour passer au réel |
| --- | --- | --- |
| Image | Le défaut est lu dans le **nom du fichier** | `python scripts/download_models.py --module vision` |
| Ticket | Quelques mots-clés | `python scripts/download_models.py --module nlp` |
| Procédures | Recherche par mots dans les mêmes 59 procédures | `python scripts/download_models.py --module rag`, ou reconstruire l'index (`modules/rag/README.md`) |
| Rédaction | Passages SOP recopiés | Ollama et Qwen installés |

Les 59 procédures (`data/sop/sop_passages_v2.json`) viennent de sources publiques, citées une par une. Elles n'ont pas encore
été relues par une personne du métier, et la page le dit.

## Carte entière ou gros plan

Le CNN de l'équipe classe des gros plans centrés sur un défaut ; donné seul, il ne sait pas lire une carte
entière (il répond « cuivre parasite » pour les 181 cartes de test, et pour les deux cartes saines). Pour une carte entière,
`modules/vision/locator.py` la compare donc à la photo saine du même modèle (`data/references/`), découpe
chaque zone différente, et le CNN la nomme. Cette étape ne fait pas partie du CNN et s'affiche séparément.

Mesuré sur les 181 cartes de test (modèles 04 et 06) : 179 reconnues, 2 refusées ; sur ces 179, les 657 défauts annotés
sont trouvés, 630 sont bien nommés, et 12 fausses alertes touchent 11 cartes. Limite : dans PKU, les défauts sont des retouches de
la photo saine, donc les deux images se superposent parfaitement. Avec de vraies photos, il faudrait les
aligner d'abord et le score serait sans doute plus bas.

**Sans photo saine, YOLO prend le relais** (`modules/vision/yolo_locator.py`, `vision.locator: "reference_then_yolo"`). Il cherche
les défauts sur la carte, par morceaux de 640 pixels, sur le processeur. Le CNN nomme ensuite chaque zone.

- Mesuré sur 302 cartes jamais vues : 1 468 défauts trouvés sur 1 607, et 324 fausses alertes (sur processeur,
  comme la démo ; la mesure faite sur Kaggle donne 1 465 et 327). Le CNN v5 nomme bien
  129 pastilles absentes sur 130, et 1 290 autres défauts sur 1 338.
- YOLO ne libère jamais une carte. S'il ne trouve rien, ou si le CNN juge une zone normale, une personne vérifie.
- Sur processeur (4 cœurs), 31 cartes sans photo saine : 0,6 seconde par carte en moyenne pour YOLO et le CNN, 0,9 au maximum.
- Il a appris sur des cartes nues vues de près et de face. Une carte avec ses composants, ou photographiée de biais, n'a pas été testée.
- Sans le fichier `models_artifacts/vision/yolo_defaut_v1/yolo.onnx`, une carte sans photo saine est refusée, comme avant.

`vision.locator: "reference"` retire YOLO, et `"none"` n'accepte que des gros plans.

Les cas d'exemple utilisent les vraies images de `data/samples/reel/` si elles sont présentes. Elles
viennent du dataset PKU-Market-PCB (cartes de test 04 et 06), de PCB-Defect et de DefectDet. Ni elles ni les cartes saines ne sont dans Git :
`python scripts/make_real_samples.py --help` explique comment les refaire ou en choisir d'autres (il faut
`requirements-dev.txt`). Sans elles, la page montre des images dessinées par `scripts/make_sample_images.py`.

## Règles appliquées par le code

- Carte conforme, confiance suffisante et ticket sans panne : ni recherche ni LLM.
- Image et ticket en désaccord (par exemple morsure de souris et circuit ouvert) : signalé, et contrôle de
  la carte en première action. Panne ou urgence du ticket sous 70 % de confiance : signalée. Ligne ou panne sous 50 % : elles ne guident pas la recherche.
- Aucune SOP trouvée : refus, sans appel au LLM.
- Confiance sous le seuil : revue humaine, et contrôle au microscope en première action.
- Si la carte porte plusieurs types de défauts, le rapport les traite tous, un par partie, du plus grave au moins grave :
  court-circuit, circuit ouvert, pastille absente, puis morsure de souris, éperon, cuivre parasite. Les deux groupes suivent
  Leta, Feliciano et Martins (2008, ABCM, « fatal » et « potential ») ; la source ne nomme ni la pastille absente ni le cuivre
  parasite, et l'ordre dans chaque groupe est un choix de l'équipe. Chaque partie demande une rédaction de plus à Qwen.
- Le ticket est comparé à tous les défauts trouvés : l'alerte de désaccord ne s'affiche que s'il n'en décrit aucun.
- Tout défaut ou refus attend une décision humaine, enregistrée une seule fois dans
  `outputs/reviews.sqlite3` avec la version d'origine et la version corrigée.
- Chaque phrase du LLM est comparée à l'étape citée (`modules/llm/grounding.py`). Un nombre changé ou
  moins de 60 % de mots communs : la phrase est remplacée par le texte de la SOP. Ce contrôle porte sur
  les mots, pas sur le sens ; il ne remplace pas la validation humaine.
