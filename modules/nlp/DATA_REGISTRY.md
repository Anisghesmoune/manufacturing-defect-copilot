# DATA_REGISTRY — Module 2 : NLP (Tickets de maintenance PCB)

## 1. Datasets cibles

| Dataset | Rôle dans Inspectra | Langues | Statut | Accès |
| :--- | :--- | :--- | :--- | :--- |
| **`inspectra/inspectra-pcb-tickets-v1`** | Corpus principal MVP aligné sur les 3 cibles de `NLPOutput` (`urgency`, `subsystem`, `failure_mode`) pour lignes PCB | FR / EN (bilingue + abréviations atelier) | Généré par `modules/nlp/src/prepare_data.py` (v2 anti-raccourci, ~660 tickets) | Privé sur Hugging Face Hub (`inspectra/`) |
| **`karthe05/maintenance-work-order-triage-data`** *(MaintNorm / MaintIE — UWA)* | Co-entraînement auxiliaire réel (`urgency` uniquement via `ignore_index=-100`) + benchmark externe public (1 500 vrais ordres de travail en test) | EN (vrais techniciens industriels) | Intégré via `--aux_hf_repo` dans `train_transformer.py` | Public sur Hugging Face Hub |
| **FMC-MWO2KG** (public, 626 tickets) | Benchmark externe optionnel (maintenance industrielle générale, codes ISO 14224) | EN | Optionnel via `--csv_path` | Public académique (MIT) |

## 2. Taxonomie canonique (`NLPOutput` — `core/schemas.py`)

- **`urgency` (4 classes)** : `low`, `medium`, `high`, `critical`
- **`subsystem` (6 classes)** : `aoi_inspection`, `etching_line`, `cnc_drilling`, `solder_mask`, `reflow_oven`, `general_pcb_line`
- **`failure_mode` (7 classes)** :
  1. `missing_hole_drilling` — Trou manquant / perçage CNC (foret cassé, usé, décalage broche)
  2. `copper_etching_defect` — Défaut gravure cuivre (`mouse_bite`, `spur`, `spurious_copper`, bain chimique)
  3. `short_circuit` — Court-circuit / pont de soudure ou cuivre entre pistes
  4. `open_circuit` — Circuit ouvert / piste coupée / rupture de continuité
  5. `thermal_reflow_fault` — Anomalie thermique four de refusion (surchauffe, profil hors tolérance)
  6. `solder_mask_or_optical_fault` — Défaut vernis épargne (solder mask) ou dérive optique/caméra AOI
  7. `no_fault_routine` — Contrôle de routine, RAS, faux positif vérifié (inclut des cas pièges avec négation)

## 3. Protocole anti-fuite (Data Leakage Prevention)

Tout comme le split `--group_by template` en Vision :
1. **Déduplication stricte** sur `clean_text` (issu de `preprocess.clean_ticket`).
2. **Split groupé par famille de formulation (`group_id`)** : `train` (~67 %), `val` (~17 %), `test` (~17 %). Aucune famille de formulation ni aucun texte nettoyé ne peut apparaître dans deux splits différents.
3. **Transparence scientifique** : la v1 est un corpus curaté dédié PCB pour valider le pipeline multi-tâches ; la v2 en production remplacera ou complétera ce corpus par des journaux réels exportés de la GMAO (CMMS) de l'usine.

