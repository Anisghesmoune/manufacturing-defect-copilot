"""Module 2 (NLP) — Partie 2 : Préparation du corpus de tickets PCB & split anti-fuite (v2).

Construit un dataset bilingue (FR / EN + abréviations atelier) aligné sur les 3 cibles
de `core/schemas.py` (`NLPOutput`) :
- `urgency`      (4 classes) : low, medium, high, critical
- `subsystem`    (6 classes) : aoi_inspection, etching_line, cnc_drilling,
                               solder_mask, reflow_oven, general_pcb_line
- `failure_mode` (7 classes) : missing_hole_drilling, copper_etching_defect,
                               short_circuit, open_circuit, thermal_reflow_fault,
                               solder_mask_or_optical_fault, no_fault_routine

Garanties scientifiques (v2 — durcie suite au diagnostic Baseline V0) :
- Déduplication stricte sur `clean_text`
- Alignement strict texte ↔ `subsystem` (chaque template est couplé à son vrai sous-système)
- Formulations d'urgence disjointes entre `train`, `val` et `test` (zéro raccourci lexical)
- Équilibre FR/EN garanti dans `train` (2 groupes FR + 2 groupes EN par panne)
- Split groupé par `group_id` : `train` / `val` / `test` n'ont AUCUN `clean_text` ni
  AUCUN `group_id` en commun (`leakage_check == PASSED`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.nlp.src.preprocess import clean_ticket

# Taxonomies canoniques figées (alignées sur core/schemas.py & configs/config.yaml)
URGENCY_LABELS: tuple[str, ...] = ("low", "medium", "high", "critical")
SUBSYSTEM_LABELS: tuple[str, ...] = (
    "aoi_inspection",
    "etching_line",
    "cnc_drilling",
    "solder_mask",
    "reflow_oven",
    "general_pcb_line",
)
FAILURE_MODE_LABELS: tuple[str, ...] = (
    "missing_hole_drilling",
    "copper_etching_defect",
    "short_circuit",
    "open_circuit",
    "thermal_reflow_fault",
    "solder_mask_or_optical_fault",
    "no_fault_routine",
)

# Vocabulaire de variations réalistes d'usine (lignes, équipes, lots, équipements)
_LINES = ("L1", "L2", "L3", "L4")
_SHIFTS_FR = ("poste matin", "poste après-midi", "poste nuit", "équipe B", "équipe A")
_SHIFTS_EN = ("morning shift", "night shift", "shift A", "shift B", "day shift")
_LOTS = ("lot #104", "lot #218", "lot #309", "lot #442", "lot #517", "lot #623", "lot #781")
_CNC_IDS = ("CNC-01", "CNC-02", "CNC-03", "CNC-04")
_OVEN_IDS = ("FOUR-01", "FOUR-02", "REFLOW-A", "REFLOW-B")
_AOI_IDS = ("AOI-01", "AOI-02", "AOI-L3", "CAM-AOI-2")
_ETCH_IDS = ("GRAV-01", "GRAV-02", "BAIN-FE3", "ETCH-L2")
_MASK_IDS = ("MASK-01", "MASK-02", "UV-MASK-A", "VERNIS-L1")

# Formulations d'urgence STRICTEMENT DISJOINTES par split (`train`, `val`, `test`)
# pour empêcher tout raccourci lexical (shortcut learning) sur la cible `urgency`.
_URGENCY_TAILS_BY_SPLIT: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "train": {
        "fr": {
            "critical": (
                "Arrêt ligne immédiat, lot bloqué !",
                "URG : machine stoppée, intervention immédiate requise.",
                "Mise à l'arrêt d'urgence déclenchée pour sécurité.",
                "Blocage critique de la production, station hors service !",
                "Alerte rouge : ligne à l'arrêt complet, intervention de suite.",
                "Défaut critique bloquant, lot mis en quarantaine immédiatement.",
                "Panne bloquante majeure, production arrêtée jusqu'à remise en état.",
                "Danger qualité niveau 1 : arrêt immédiat demandé au chef de ligne.",
            ),
            "high": (
                "Défaut récurrent en série, intervention rapide demandée.",
                "Taux de rebut en hausse sur plusieurs cartes, priorité haute.",
                "Rejets répétés sur le lot, besoin technicien rapidement.",
                "Plusieurs cartes défectueuses à la suite, dépannage prioritaire sans arrêt total.",
                "Non-conformités fréquentes sur cette série, correction rapide nécessaire.",
                "Rendement en forte baisse, intervention maintenance requise aujourd'hui.",
                "Échec répété au contrôle qualité, priorité élevée sur le poste.",
                "Escalade maintenance demandée vite, série de cartes impactées.",
            ),
            "medium": (
                "Dérive modérée constatée, à planifier en maint préventive.",
                "Reprise nécessaire sur quelques pcs, production maintenue.",
                "Anomalie intermittente, surveillance renforcée demandée.",
                "Écart modéré à corriger au prochain changement de série.",
                "Petit défaut ponctuel tolérable, maintenance à programmer cette semaine.",
                "Dégradation légère observée, suivi opérateur maintenu pendant le poste.",
                "Réglage mineur à prévoir lors du prochain arrêt planifié.",
                "Incident non bloquant, la chaîne continue sous vigilance.",
            ),
            "low": (
                "Contrôle de routine terminé, RAS.",
                "Aucune action urgente, simple suivi de poste.",
                "Observation mineure notée pour le prochain entretien.",
                "Fonctionnement normal confirmé, aucune intervention requise.",
                "Tout est conforme, simple enregistrement dans le journal de bord.",
                "État normal de la station, rien à signaler pour la maintenance.",
                "Vérification périodique réussie, production nominale.",
                "Passage validé sans défaut, suivi standard uniquement.",
            ),
        },
        "en": {
            "critical": (
                "Immediate line stop, batch quarantined!",
                "CRITICAL: equipment halted, urgent intervention required.",
                "Severe yield loss, emergency shutdown triggered.",
                "Hard stop on production line, station offline until fixed!",
                "Safety / quality red alert: shut down immediately and hold lot.",
                "Major blocking breakdown, immediate technician dispatch required.",
                "Line stopped right now, critical containment active.",
                "Severe failure halted operations, fix immediately.",
            ),
            "high": (
                "Recurring defect across multiple boards, fast action needed.",
                "Scrap rate rising on batch, high priority ticket.",
                "Repeated rejects detected, technician requested soon.",
                "Multiple consecutive failures, fix today without full shutdown.",
                "Yield dropping fast on this lot, high-priority repair required.",
                "Frequent defects logged on line, prompt maintenance support needed.",
                "Escalated quality issue, needs urgent adjustment today.",
                "Ongoing defect streak across boards, rapid intervention requested.",
            ),
            "medium": (
                "Moderate drift observed, schedule preventive maintenance.",
                "Minor rework needed on a few pcs, line still running.",
                "Intermittent issue logged for next scheduled check.",
                "Slight deviation to adjust during next planned changeover.",
                "Non-blocking anomaly, monitor closely and plan repair this week.",
                "Small sporadic fault acceptable for now, production continues.",
                "Moderate wear noticed, include in upcoming maintenance window.",
                "Minor calibration needed soon, output remains stable.",
            ),
            "low": (
                "Routine inspection passed, no action required.",
                "Normal operation confirmed, shift log entry only.",
                "Minor note recorded for standard handover.",
                "All checks passed, station healthy and running normally.",
                "No defect found, logged purely for routine traceability.",
                "Standard audit OK, nothing to escalate to maintenance.",
                "Nominal status verified, continue monitoring as usual.",
                "Everything green on line, no follow-up intervention needed.",
            ),
        },
    },
    "val": {
        "fr": {
            "critical": (
                "Fabrication figée sur-le-champ, confinement intégral des cartes.",
                "Disjonction sécuritaire enclenchée, spécialiste attendu dans la minute.",
            ),
            "high": (
                "Cadence fortement pénalisée par des rebuts successifs, dépannage pressant.",
                "Alerte chef d'atelier : dérive importante à traiter avant la fin du quart.",
            ),
            "medium": (
                "Fluctuation bénigne relevée, ajustement calé sur la pause technique.",
                "Symptôme isolé sans gravité, poursuite d'activité sous contrôle visuel.",
            ),
            "low": (
                "Bilan opératoire satisfaisant, paramètres nominaux.",
                "Compte rendu habituel de relève, aucune anomalie à escalader.",
            ),
        },
        "en": {
            "critical": (
                "Operations frozen on the spot, full lot isolation underway.",
                "Safety interlock tripped, specialist summoned at once.",
            ),
            "high": (
                "Output hit by back-to-back scrap units, swift troubleshooting requested.",
                "Supervisor alerted: recurring fault must be resolved before shift ends.",
            ),
            "medium": (
                "Mild fluctuation spotted, fine-tuning queued for scheduled break.",
                "Single isolated hiccup, assembly moves forward under visual watch.",
            ),
            "low": (
                "Operational sign-off satisfactory, parameters within spec.",
                "Routine handover remark, nothing unusual to flag.",
            ),
        },
    },
    "test": {
        "fr": {
            "critical": (
                "Chaîne immobilisée sur l'instant, isolement total du stock en cours !",
                "Sinistre critique : équipement consigné jusqu'au dépannage complet.",
            ),
            "high": (
                "Cascade de défauts détectés sur la tournée, renfort technique pressé.",
                "Chute brutale de conformité, intervention attendue avant la relève.",
            ),
            "medium": (
                "Légère instabilité tolérée provisoirement, calage prévu demain matin.",
                "Micro-défaut épisodique sans blocage, contrôle renforcé en cours.",
            ),
            "low": (
                "Inspection concluante, simple mention d'archivage pour la relève.",
                "Comportement irréprochable, aucun dépannage à prévoir.",
            ),
        },
        "en": {
            "critical": (
                "Assembly immobilized instantaneously, complete inventory freeze enforced!",
                "Severe breakdown: machine locked out pending full restoration.",
            ),
            "high": (
                "Wave of faulty boards hitting throughput, hurried engineering assistance.",
                "Sharp compliance drop, corrective work expected prior to handover.",
            ),
            "medium": (
                "Mild instability tolerated temporarily, recalibration booked tomorrow morning.",
                "Sporadic minor glitch without stoppage, closer watch underway.",
            ),
            "low": (
                "Inspection conclusive, archival remark recorded for shift records.",
                "Flawless station behavior, zero troubleshooting anticipated.",
            ),
        },
    },
}

# 6 familles distinctes par `failure_mode` (EXACTEMENT 3 FR + 3 EN = 42 groupes).
# Chaque template est un tuple `(template_text, true_subsystem)` garantissant une
# cohérence 100 % entre le texte du ticket et l'étiquette `subsystem`.
_GROUP_SPECS: list[dict[str, Any]] = [
    # --- 1. missing_hole_drilling (3 FR + 3 EN) ---
    {
        "group_id": "drill_fr_foret",
        "failure_mode": "missing_hole_drilling",
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            ("Foret cassé sur {cnc} ({line}, {lot}) : plusieurs trous manquants sur les PCB. {tail}", "cnc_drilling"),
            ("Rupture de mèche détectée sur {cnc} pendant {shift}, perçage incomplet sur {lot}. {tail}", "cnc_drilling"),
            ("Usure foret {cnc} ({line}) provoquant absence de via sur les cartes du {lot}. {tail}", "cnc_drilling"),
        ),
    },
    {
        "group_id": "drill_fr_broche",
        "failure_mode": "missing_hole_drilling",
        "urgencies": ("high", "critical", "medium"),
        "lang": "fr",
        "templates": (
            ("Décalage broche sur {cnc} ({shift}) : trous non percés sur le bord de carte ({lot}). {tail}", "cnc_drilling"),
            ("Pb mécanique tête de perçage {cnc} ({line}), cycle perçage sauté sur plusieurs pcs. {tail}", "cnc_drilling"),
            ("Alarme caméra {aoi} ({line}) : 6 trous manquants détectés au contrôle optique sur {lot}. {tail}", "aoi_inspection"),
        ),
    },
    {
        "group_id": "drill_fr_abbrev",
        "failure_mode": "missing_hole_drilling",
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            ("Def perçage repéré par caméra {aoi} sur {line} : trous manquants sur {lot}. {tail}", "aoi_inspection"),
            ("Vérif post-perçage {cnc} : chgt foret requis, 4 trous absents sur {lot}. {tail}", "cnc_drilling"),
            ("Err programme perçage {cnc} ({shift}) : pastilles non percées sur {line}. {tail}", "cnc_drilling"),
        ),
    },
    {
        "group_id": "drill_en_bit",
        "failure_mode": "missing_hole_drilling",
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            ("Broken drill bit on {cnc} ({line}, {lot}): missing holes on multiple PCBs. {tail}", "cnc_drilling"),
            ("Spindle tool wear on {cnc} during {shift} caused un-drilled vias on {lot}. {tail}", "cnc_drilling"),
            ("Missing hole defects flagged by optical station {aoi} on {line} ({lot}). {tail}", "aoi_inspection"),
        ),
    },
    {
        "group_id": "drill_en_spindle",
        "failure_mode": "missing_hole_drilling",
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            ("CNC spindle Z-axis slip on {cnc} ({shift}): skipped drilling coordinates on {lot}. {tail}", "cnc_drilling"),
            ("Operator reported missing mounting holes from {cnc} ({line}) during insp. {tail}", "cnc_drilling"),
            ("Drill head feed fault on {cnc} ({lot}), incomplete via matrix on boards. {tail}", "cnc_drilling"),
        ),
    },
    {
        "group_id": "drill_en_aoi",
        "failure_mode": "missing_hole_drilling",
        "urgencies": ("high", "critical", "medium"),
        "lang": "en",
        "templates": (
            ("Optical alarm on {aoi}: missing hole pattern rejected on {line} ({lot}). {tail}", "aoi_inspection"),
            ("Drill tool magazine jam on {cnc} ({shift}) left connector holes un-drilled ({lot}). {tail}", "cnc_drilling"),
            ("Insp camera {aoi} caught missing via matrix across 5 boards on {line}. {tail}", "aoi_inspection"),
        ),
    },
    # --- 2. copper_etching_defect (3 FR + 3 EN) ---
    {
        "group_id": "etch_fr_bain",
        "failure_mode": "copper_etching_defect",
        "urgencies": ("high", "medium", "critical"),
        "lang": "fr",
        "templates": (
            ("Bain de gravure {etch} sous-concentré ({line}, {lot}) : résidus de cuivre parasite entre pistes. {tail}", "etching_line"),
            ("Sur-gravure chimique sur {etch} ({shift}) provoquant des morsures de souris sur {lot}. {tail}", "etching_line"),
            ("Dérive pression buses {etch} ({line}) : éperons de cuivre visibles sur les pistes fines. {tail}", "etching_line"),
        ),
    },
    {
        "group_id": "etch_fr_pistes",
        "failure_mode": "copper_etching_defect",
        "urgencies": ("medium", "high", "critical"),
        "lang": "fr",
        "templates": (
            ("Défaut bord de piste (mouse bite) relevé en sortie gravure {etch} sur {lot} ({shift}). {tail}", "etching_line"),
            ("Excès de cuivre non gravé (spurious copper) détecté au ctrl optique {aoi} sur {line}. {tail}", "aoi_inspection"),
            ("Bavures métalliques / éperons sur bus de données, ligne gravure {etch} ({lot}). {tail}", "etching_line"),
        ),
    },
    {
        "group_id": "etch_fr_abbrev",
        "failure_mode": "copper_etching_defect",
        "urgencies": ("high", "medium", "critical"),
        "lang": "fr",
        "templates": (
            ("Pb gravure chimique {etch} ({line}) : def cuivre parasite signalé par op sur {lot}. {tail}", "etching_line"),
            ("Vérif {etch} ({shift}) : vitesse convoyeur bain trop lente, morsure piste sur pcs {lot}. {tail}", "etching_line"),
            ("Alerte caméra {aoi} ({line}) : présence d'éperons cuivre et bavures sur {lot}. {tail}", "aoi_inspection"),
        ),
    },
    {
        "group_id": "etch_en_chem",
        "failure_mode": "copper_etching_defect",
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            ("Etching tank {etch} chemistry drift on {line} ({lot}): spurious copper islands left on board. {tail}", "etching_line"),
            ("Over-etching on {etch} during {shift} created mouse bites along signal traces ({lot}). {tail}", "etching_line"),
            ("Nozzle clogging on {etch} ({line}) causing copper spurs across fine-pitch pads. {tail}", "etching_line"),
        ),
    },
    {
        "group_id": "etch_en_traces",
        "failure_mode": "copper_etching_defect",
        "urgencies": ("medium", "high", "critical"),
        "lang": "en",
        "templates": (
            ("AOI station {aoi} flagged irregular trace edges and copper spurs on {lot} ({line}). {tail}", "aoi_inspection"),
            ("Residual copper specks found after {etch} chemical bath on {line} ({shift}). {tail}", "etching_line"),
            ("Trace narrowing and edge bites observed on {lot}, {etch} spray imbalance confirmed. {tail}", "etching_line"),
        ),
    },
    {
        "group_id": "etch_en_rinse",
        "failure_mode": "copper_etching_defect",
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            ("Poor chemical rinse in {etch} ({line}) left spurious copper residue on {lot}. {tail}", "etching_line"),
            ("Camera {aoi} ({shift}) rejected 8 boards for mouse bite copper notches on {lot}. {tail}", "aoi_inspection"),
            ("Etch rate instability on {etch} ({line}) generating metallic spurs along power traces. {tail}", "etching_line"),
        ),
    },
    # --- 3. short_circuit (3 FR + 3 EN) ---
    {
        "group_id": "short_fr_pont",
        "failure_mode": "short_circuit",
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            ("Court-circuit franc sur {line} ({lot}) : pont de soudure entre broches en sortie four {oven}. {tail}", "reflow_oven"),
            ("Pont de cuivre reliant deux pistes adjacentes en sortie gravure {etch} ({shift}), CC franc. {tail}", "etching_line"),
            ("CC repéré par station optique {aoi} sur connecteur principal ({lot}, {line}). {tail}", "aoi_inspection"),
        ),
    },
    {
        "group_id": "short_fr_elec",
        "failure_mode": "short_circuit",
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            ("Défaut vernis épargne {mask} ayant laissé un pont d'étain créant un court-circuit ({shift}). {tail}", "solder_mask"),
            ("Bavure gravure {etch} provoquant un court-circuit entre rail 5V et masse sur {lot}. {tail}", "etching_line"),
            ("Pont de soudure en sortie refusion {oven} ({line}) : CC entre deux broches QFN. {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "short_fr_abbrev",
        "failure_mode": "short_circuit",
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            ("URG CC détecté en sortie four {oven} ({line}, {lot}) : pont soudure sur CI. {tail}", "reflow_oven"),
            ("Pb court-circuit signalé par caméra {aoi} ({shift}) : deux pads collés sur {lot}. {tail}", "aoi_inspection"),
            ("Def CC récurrent sur bain {etch} ({lot}) : pistes collées sur couche supérieure. {tail}", "etching_line"),
        ),
    },
    {
        "group_id": "short_en_bridge",
        "failure_mode": "short_circuit",
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            ("Solder bridge causing short circuit between IC pins after reflow {oven} on {line} ({lot}). {tail}", "reflow_oven"),
            ("Copper bridge shorting adjacent traces after etching bath {etch} on {line} ({shift}). {tail}", "etching_line"),
            ("Optical check {aoi} caught dead short between power and ground pads on {lot}. {tail}", "aoi_inspection"),
        ),
    },
    {
        "group_id": "short_en_mask",
        "failure_mode": "short_circuit",
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            ("Missing solder dam on {mask} caused pad-to-pad short circuit on {lot} ({line}). {tail}", "solder_mask"),
            ("Reflow soldering on {oven} ({shift}) created bridged leads and shorts across BGA pads. {tail}", "reflow_oven"),
            ("Short circuit alarms spiking at {aoi} inspection station on {lot} ({line}). {tail}", "aoi_inspection"),
        ),
    },
    {
        "group_id": "short_en_test",
        "failure_mode": "short_circuit",
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            ("Incomplete copper removal in {etch} ({lot}) created short circuit on outer layer. {tail}", "etching_line"),
            ("Solder mask void from {mask} ({shift}) allowed tin bridge and short on {line}. {tail}", "solder_mask"),
            ("Reflow oven {oven} excess wetting produced electrical short on 5 boards ({lot}). {tail}", "reflow_oven"),
        ),
    },
    # --- 4. open_circuit (3 FR + 3 EN) ---
    {
        "group_id": "open_fr_piste",
        "failure_mode": "open_circuit",
        "urgencies": ("high", "critical", "medium"),
        "lang": "fr",
        "templates": (
            ("Piste coupée après gravure {etch} sur {line} ({lot}) : circuit ouvert sur piste fine. {tail}", "etching_line"),
            ("Caméra {aoi} détecte une rupture de continuité / piste interrompue ({shift}, {lot}). {tail}", "aoi_inspection"),
            ("CO repéré après bain {etch} sur {line} : micro-fissure coupant la piste cuivre. {tail}", "etching_line"),
        ),
    },
    {
        "group_id": "open_fr_soudure",
        "failure_mode": "open_circuit",
        "urgencies": ("high", "medium", "critical"),
        "lang": "fr",
        "templates": (
            ("Soudure sèche en sortie four {oven} ({lot}) créant un circuit ouvert sur patte composant. {tail}", "reflow_oven"),
            ("Via métallisé fissuré après perçage {cnc} ({shift}) : perte de continuité entre couches. {tail}", "cnc_drilling"),
            ("Soudure froide après refusion {oven} ({line}, {lot}) : composant ouvert non connecté au pad. {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "open_fr_abbrev",
        "failure_mode": "open_circuit",
        "urgencies": ("high", "critical", "medium"),
        "lang": "fr",
        "templates": (
            ("Def CO détecté par station optique {aoi} sur {lot} ({line}) : piste interrompue. {tail}", "aoi_inspection"),
            ("Pb circuit ouvert en sortie gravure {etch} ({shift}) : résistance infinie entre J1 et U3. {tail}", "etching_line"),
            ("Via ouvert après perçage {cnc} ({lot}) : continuité rompue sur bus d'adresse. {tail}", "cnc_drilling"),
        ),
    },
    {
        "group_id": "open_en_trace",
        "failure_mode": "open_circuit",
        "urgencies": ("high", "critical", "medium"),
        "lang": "en",
        "templates": (
            ("Open circuit on {line} ({lot}): broken copper trace after {etch} etching stage. {tail}", "etching_line"),
            ("Micro-crack interrupting signal trace flagged by optical camera {aoi} on {line} ({lot}). {tail}", "aoi_inspection"),
            ("Over-etch in {etch} during {shift} caused open trace on signal bus ({lot}). {tail}", "etching_line"),
        ),
    },
    {
        "group_id": "open_en_joint",
        "failure_mode": "open_circuit",
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            ("Cold solder joint after reflow {oven} ({lot}) left component pin electrically open. {tail}", "reflow_oven"),
            ("Barrel crack in plated hole from {cnc} ({shift}) caused open circuit between layers. {tail}", "cnc_drilling"),
            ("Insufficient reflow wetting in {oven} ({line}) left open connection on resistor pad. {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "open_en_probe",
        "failure_mode": "open_circuit",
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            ("AOI camera {aoi} ({line}) flagged severed clock trace and open circuit on {lot}. {tail}", "aoi_inspection"),
            ("Open net found on 4 boards exiting reflow {oven} ({shift}) due to non-wetting pad. {tail}", "reflow_oven"),
            ("Drilling misalignment on {cnc} ({lot}) cut inner pad ring causing open circuit. {tail}", "cnc_drilling"),
        ),
    },
    # --- 5. thermal_reflow_fault (3 FR + 3 EN) ---
    {
        "group_id": "reflow_fr_surchauffe",
        "failure_mode": "thermal_reflow_fault",
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            ("Surchauffe zone 4 sur four {oven} ({line}, {lot}) : temp à 285°C, risque délaminage PCB ! {tail}", "reflow_oven"),
            ("Pic de température anormal sur {oven} pendant {shift}, cartes brunies sur {lot}. {tail}", "reflow_oven"),
            ("Alarme thermocouple zone pic {oven} ({line}) : profil thermique hors spécification. {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "reflow_fr_profil",
        "failure_mode": "thermal_reflow_fault",
        "urgencies": ("medium", "high", "critical"),
        "lang": "fr",
        "templates": (
            ("Dérive lente de temp zone préchauffage sur four {oven} ({shift}), rampe thermique trop faible. {tail}", "reflow_oven"),
            ("Ventilateur convection bruyant sur {oven} ({line}, {lot}), refroidissement irrégulier. {tail}", "reflow_oven"),
            ("Écart de 15°C entre consigne et mesure sur four {oven} ({lot}), recalibration requise. {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "reflow_fr_abbrev",
        "failure_mode": "thermal_reflow_fault",
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            ("URG pb temp sur four {oven} ({line}) : surchauffe détectée en zone 3 sur {lot}. {tail}", "reflow_oven"),
            ("Vérif profil {oven} ({shift}) : err régulation PID, temp instable de +/- 18°C. {tail}", "reflow_oven"),
            ("Maint demandée sur {oven} ({line}) : résistance chauffante zone 2 défaillante ({lot}). {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "reflow_en_spike",
        "failure_mode": "thermal_reflow_fault",
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            ("Thermal spike in peak zone of {oven} ({line}, {lot}): temp exceeded 275C, boards scorched. {tail}", "reflow_oven"),
            ("Reflow profile out of tolerance on {oven} during {shift}, cooling fan speed dropped. {tail}", "reflow_oven"),
            ("Heater zone 3 fault on {oven} ({line}): uneven reflow temperature across {lot}. {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "reflow_en_sensor",
        "failure_mode": "thermal_reflow_fault",
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            ("Thermocouple reading drift on {oven} ({shift}): soak zone running 14C too cold on {lot}. {tail}", "reflow_oven"),
            ("Over-temperature alarm triggered on reflow {oven} ({line}), heater bank shut down. {tail}", "reflow_oven"),
            ("Nitrogen flow and temp oscillation logged on {oven} ({lot}), thermal profile unstable. {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "reflow_en_heater",
        "failure_mode": "thermal_reflow_fault",
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            ("Peak zone over-temp fault on {oven} ({line}) during {shift}: thermal curve out of spec. {tail}", "reflow_oven"),
            ("Reflow soak zone under-heating on {oven} ({lot}), solder paste melting incomplete. {tail}", "reflow_oven"),
            ("Faulty thermal probe inside {oven} ({line}) causing erratic oven temperature readings. {tail}", "reflow_oven"),
        ),
    },
    # --- 6. solder_mask_or_optical_fault (3 FR + 3 EN) ---
    {
        "group_id": "mask_fr_vernis",
        "failure_mode": "solder_mask_or_optical_fault",
        "urgencies": ("medium", "high", "critical"),
        "lang": "fr",
        "templates": (
            ("Décollement du vernis épargne en sortie {mask} ({line}, {lot}) : bulles visibles en surface. {tail}", "solder_mask"),
            ("Décalage d'alignement du solder mask sur {mask} ({shift}), vernis déborde sur pastilles. {tail}", "solder_mask"),
            ("Erreur calibration optique {aoi} ({line}) : fiduciaux mal reconnus en début de {lot}. {tail}", "aoi_inspection"),
        ),
    },
    {
        "group_id": "aoi_fr_optique",
        "failure_mode": "solder_mask_or_optical_fault",
        "urgencies": ("medium", "high", "low"),
        "lang": "fr",
        "templates": (
            ("Dérive éclairage LED sur caméra {aoi} ({line}, {lot}) : taux de faux rejets à 35%. {tail}", "aoi_inspection"),
            ("Objectif caméra {aoi} sale ou décalibré ({shift}), images floues sur {lot}. {tail}", "aoi_inspection"),
            ("Polymérisation UV insuffisante sur {mask} ({line}) : vernis collant et rayé sur {lot}. {tail}", "solder_mask"),
        ),
    },
    {
        "group_id": "mask_fr_abbrev",
        "failure_mode": "solder_mask_or_optical_fault",
        "urgencies": ("medium", "high", "critical"),
        "lang": "fr",
        "templates": (
            ("Pb alignement vernis {mask} ({line}) : def solder mask sur pads BGA du {lot}. {tail}", "solder_mask"),
            ("Vérif caméra {aoi} ({shift}) : éclairage annulaire clignotant, ctrl optique instable. {tail}", "aoi_inspection"),
            ("Err exposition UV sur {mask} ({lot}) : zones sans vernis protecteur sur face B. {tail}", "solder_mask"),
        ),
    },
    {
        "group_id": "mask_en_peeling",
        "failure_mode": "solder_mask_or_optical_fault",
        "urgencies": ("medium", "high", "critical"),
        "lang": "en",
        "templates": (
            ("Solder mask peeling and blistering after {mask} curing on {line} ({lot}). {tail}", "solder_mask"),
            ("Mask registration offset on {mask} during {shift}: green mask encroaching onto pads. {tail}", "solder_mask"),
            ("Fiducial alignment failure on {aoi} ({lot}), optical sensor lens dust suspected. {tail}", "aoi_inspection"),
        ),
    },
    {
        "group_id": "aoi_en_camera",
        "failure_mode": "solder_mask_or_optical_fault",
        "urgencies": ("medium", "high", "low"),
        "lang": "en",
        "templates": (
            ("Camera focus drift on {aoi} ({line}, {lot}): blurred capture causing excessive false calls. {tail}", "aoi_inspection"),
            ("Ring-light intensity drop on {aoi} during {shift}, optical calibration needed. {tail}", "aoi_inspection"),
            ("UV exposure under-cure on {mask} ({lot}), solder resist flaking off during handling. {tail}", "solder_mask"),
        ),
    },
    {
        "group_id": "mask_en_coat",
        "failure_mode": "solder_mask_or_optical_fault",
        "urgencies": ("medium", "high", "low"),
        "lang": "en",
        "templates": (
            ("Uneven solder resist coating thickness on {mask} ({line}, {lot}), bare copper patches exposed. {tail}", "solder_mask"),
            ("Overexposed optical capture on {aoi} ({shift}): LED ring calibration required. {tail}", "aoi_inspection"),
            ("Solder mask pinholes found after UV curing on {mask} ({lot}). {tail}", "solder_mask"),
        ),
    },
    # --- 7. no_fault_routine (3 FR + 3 EN, avec pièges à négation !) ---
    {
        "group_id": "ok_fr_negation_cc",
        "failure_mode": "no_fault_routine",
        "urgencies": ("low",),
        "lang": "fr",
        "templates": (
            ("Vérif caméra {aoi} sur {line} ({lot}) : pas de court-circuit ni de piste coupée, cartes conformes. {tail}", "aoi_inspection"),
            ("Contrôle post-gravure {etch} ({shift}) : aucun défaut cuivre, pas de CC détecté sur {lot}. {tail}", "etching_line"),
            ("Contrôle convoyeur général {line} ({shift}) : pas de surchauffe ni anomalie alimentation. {tail}", "general_pcb_line"),
        ),
    },
    {
        "group_id": "ok_fr_negation_drill",
        "failure_mode": "no_fault_routine",
        "urgencies": ("low",),
        "lang": "fr",
        "templates": (
            ("Ctrl perçage {cnc} ({line}, {lot}) : pas de trou manquant, foret en bon état et propre. {tail}", "cnc_drilling"),
            ("Vérif vernis {mask} ({shift}) : aucune bulle, pas de décalage sur {lot}, production conforme. {tail}", "solder_mask"),
            ("Passage convoyeur général {line} ({lot}) : pas de pb signalé, aucun défaut mécanique. {tail}", "general_pcb_line"),
        ),
    },
    {
        "group_id": "ok_fr_routine",
        "failure_mode": "no_fault_routine",
        "urgencies": ("low",),
        "lang": "fr",
        "templates": (
            ("Bilan général de fin de {shift} sur ligne {line} : convoyeur et alimentation stables, rendement 99.6%. {tail}", "general_pcb_line"),
            ("Nettoyage préventif convoyeur général {line} terminé ({shift}), ligne opérationnelle sans anomalie. {tail}", "general_pcb_line"),
            ("Audit ESD et propreté générale atelier {line} ({lot}) : succès complet, sans défaut. {tail}", "general_pcb_line"),
        ),
    },
    {
        "group_id": "ok_en_negation",
        "failure_mode": "no_fault_routine",
        "urgencies": ("low",),
        "lang": "en",
        "templates": (
            ("Inspection on {aoi} ({line}, {lot}): no short circuit and no open circuit found, batch OK. {tail}", "aoi_inspection"),
            ("Manual check after {cnc} ({shift}): not a single missing hole on {lot}, false alarm cleared. {tail}", "cnc_drilling"),
            ("General workshop conveyor audit on {line} ({lot}): no copper defect and no power fault. {tail}", "general_pcb_line"),
        ),
    },
    {
        "group_id": "ok_en_routine",
        "failure_mode": "no_fault_routine",
        "urgencies": ("low",),
        "lang": "en",
        "templates": (
            ("General line handover ({shift}, {line}): conveyor and ESD checks nominal on {lot}, zero rejects. {tail}", "general_pcb_line"),
            ("Routine check on solder mask {mask} ({line}): mask alignment within spec, no defect observed. {tail}", "solder_mask"),
            ("Reflow oven {oven} ({shift}) verified: no thermal drift, temperature profile nominal. {tail}", "reflow_oven"),
        ),
    },
    {
        "group_id": "ok_en_line_health",
        "failure_mode": "no_fault_routine",
        "urgencies": ("low",),
        "lang": "en",
        "templates": (
            ("Daily preventive check on general line conveyor {line} completed successfully, all green. {tail}", "general_pcb_line"),
            ("Shift summary for workshop line {line} ({lot}): power supply and conveyor healthy, no issues. {tail}", "general_pcb_line"),
            ("General PCB line {line} ({shift}) audit passed: zero downtime, no electrical or mechanical fault. {tail}", "general_pcb_line"),
        ),
    },
]


def compute_group_split_map(seed: int = 42) -> dict[str, str]:
    """Assigne chaque `group_id` à `train`, `val` ou `test` en équilibrant FR et EN.

    Pour chacun des 7 `failure_mode` (3 groupes FR + 3 groupes EN) :
    - 2 groupes FR + 2 groupes EN → `train`
    - 1 groupe restant → `val`
    - 1 groupe restant → `test`
    """
    rng = random.Random(seed)
    group_to_split: dict[str, str] = {}

    for fm in FAILURE_MODE_LABELS:
        fr_groups = sorted(s["group_id"] for s in _GROUP_SPECS if s["failure_mode"] == fm and s["lang"] == "fr")
        en_groups = sorted(s["group_id"] for s in _GROUP_SPECS if s["failure_mode"] == fm and s["lang"] == "en")
        rng.shuffle(fr_groups)
        rng.shuffle(en_groups)

        # 2 FR + 2 EN dans train (le modèle voit toujours les 2 langues pour chaque panne)
        for g in fr_groups[:2] + en_groups[:2]:
            group_to_split[g] = "train"

        # Les 2 groupes restants (1 FR + 1 EN) vont dans val et test aléatoirement
        held_out = [fr_groups[2], en_groups[2]]
        rng.shuffle(held_out)
        group_to_split[held_out[0]] = "val"
        group_to_split[held_out[1]] = "test"

    return group_to_split


def generate_pcb_ticket_corpus(
    samples_per_group: int = 12,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Génère un corpus bilingue réaliste de tickets PCB (42 groupes, zéro raccourci)."""
    rng = random.Random(seed)
    group_split_map = compute_group_split_map(seed=seed)
    records: list[dict[str, str]] = []
    ticket_idx = 0

    for spec in _GROUP_SPECS:
        lang = spec["lang"]
        split_name = group_split_map[spec["group_id"]]
        tails_map = _URGENCY_TAILS_BY_SPLIT[split_name][lang]
        shifts = _SHIFTS_FR if lang == "fr" else _SHIFTS_EN
        templates = spec["templates"]

        for i in range(samples_per_group):
            tpl_text, true_subsystem = templates[i % len(templates)]
            urgency = spec["urgencies"][i % len(spec["urgencies"])]
            tail = tails_map[urgency][i % len(tails_map[urgency])]

            text = tpl_text.format(
                line=rng.choice(_LINES),
                shift=rng.choice(shifts),
                lot=rng.choice(_LOTS),
                cnc=rng.choice(_CNC_IDS),
                oven=rng.choice(_OVEN_IDS),
                aoi=rng.choice(_AOI_IDS),
                etch=rng.choice(_ETCH_IDS),
                mask=rng.choice(_MASK_IDS),
                tail=tail,
            )
            ticket_idx += 1
            records.append(
                {
                    "ticket_id": f"PCB-TKT-{ticket_idx:04d}",
                    "text": text,
                    "urgency": urgency,
                    "subsystem": true_subsystem,
                    "failure_mode": spec["failure_mode"],
                    "group_id": spec["group_id"],
                    "lang": lang,
                }
            )

    return records


def deduplicate_records(records: list[dict[str, str]]) -> list[dict[str, str]]:
    """Nettoie chaque ticket via `clean_ticket` et supprime les doublons exacts.

    Étapes à implémenter :
        1. Créer `seen: set[str] = set()` et `unique: list[dict[str, str]] = []`.
        2. Pour chaque dictionnaire `rec` dans `records` :
           - Calculer `cleaned = clean_ticket(rec["text"])`.
           - Si `cleaned` est vide (`not cleaned`) ou déjà dans `seen`, passer (`continue`).
           - Ajouter `cleaned` dans `seen`.
           - Copier le dictionnaire (`item = dict(rec)`), ajouter `item["clean_text"] = cleaned`,
             et l'ajouter à `unique`.
        3. Retourner `unique`.

    Args:
        records: Liste brute de tickets (chacun contient au moins la clé `"text"`).

    Returns:
        Liste dédupliquée où chaque élément possède une clé `"clean_text"` unique.
    """
    seen: set[str] = set()
    unique: list[dict[str, str]] = []

    for rec in records:
        cleaned = clean_ticket(rec["text"])

        if not cleaned or cleaned in seen:
            continue

        seen.add(cleaned)

        item = dict(rec)
        item["clean_text"] = cleaned
        unique.append(item)

    return unique


def assign_group_splits(
    records: list[dict[str, str]],
    seed: int = 42,
) -> pd.DataFrame:
    """Attribue `train` (~67%), `val` (~17%), `test` (~17%) par `group_id` sans fuite."""
    df = pd.DataFrame(records)
    canonical_map = compute_group_split_map(seed=seed)

    if set(df["group_id"].unique()).issubset(set(canonical_map.keys())):
        df["split"] = df["group_id"].map(canonical_map)
    else:
        rng = random.Random(seed)
        group_to_split: dict[str, str] = {}
        for fm in FAILURE_MODE_LABELS:
            fm_groups = sorted(df.loc[df["failure_mode"] == fm, "group_id"].unique().tolist())
            if len(fm_groups) < 3:
                raise ValueError(f"Il faut au moins 3 groupes pour '{fm}', trouvé {len(fm_groups)}")
            rng.shuffle(fm_groups)
            group_to_split[fm_groups[0]] = "test"
            group_to_split[fm_groups[1]] = "val"
            for g in fm_groups[2:]:
                group_to_split[g] = "train"
        df["split"] = df["group_id"].map(group_to_split)

    if df["split"].isna().any():
        raise ValueError("Certains groupes n'ont pas reçu de split.")
    return df.reset_index(drop=True)


def check_no_leakage(df: pd.DataFrame) -> None:
    """Vérifie qu'il n'existe AUCUNE fuite entre `train`, `val` et `test`.

    Règles strictes à vérifier (pour chaque paire de splits `("train", "val")`,
    `("train", "test")`, `("val", "test")`) :
        1. Aucun `clean_text` commun entre deux splits différents.
        2. Aucun `group_id` commun entre deux splits différents.

    Raises:
        ValueError: si au moins un texte nettoyé ou un `group_id` est partagé entre 2 splits.
    """
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for s1, s2 in pairs:
        for col in ("clean_text", "group_id"):
            set1 = set(df.loc[df["split"] == s1, col])
            set2 = set(df.loc[df["split"] == s2, col])
            overlap = set1 & set2
            if overlap:
                raise ValueError(f"Fuite détectée sur '{col}' entre {s1} et {s2} : {len(overlap)}")


def build_nlp_dataset(
    out_dir: str | Path,
    samples_per_group: int = 12,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construit le corpus, déduplique, sépare sans fuite, vérifie et sauvegarde."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw_records = generate_pcb_ticket_corpus(samples_per_group=samples_per_group, seed=seed)
    unique_records = deduplicate_records(raw_records)
    df = assign_group_splits(unique_records, seed=seed)
    check_no_leakage(df)

    # Vérification de la couverture des labels
    for col, allowed in (
        ("urgency", URGENCY_LABELS),
        ("subsystem", SUBSYSTEM_LABELS),
        ("failure_mode", FAILURE_MODE_LABELS),
    ):
        unknown = set(df[col].unique()) - set(allowed)
        if unknown:
            raise ValueError(f"Labels inconnus dans '{col}' : {unknown}")

    manifest_path = out / "tickets_manifest.csv"
    df.to_csv(manifest_path, index=False)

    summary: dict[str, Any] = {
        "out_dir": str(out),
        "seed": seed,
        "raw_count": len(raw_records),
        "deduplicated_count": len(df),
        "leakage_check": "PASSED",
        "splits": {},
    }
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        summary["splits"][split_name] = {
            "num_tickets": int(len(sub)),
            "num_groups": int(sub["group_id"].nunique()),
            "lang_counts": {k: int(v) for k, v in sub["lang"].value_counts().sort_index().items()},
            "urgency_counts": {k: int(v) for k, v in sub["urgency"].value_counts().sort_index().items()},
            "subsystem_counts": {k: int(v) for k, v in sub["subsystem"].value_counts().sort_index().items()},
            "failure_mode_counts": {k: int(v) for k, v in sub["failure_mode"].value_counts().sort_index().items()},
        }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return df, summary


def push_dataset_to_hub(df: pd.DataFrame, repo_id: str, token: str | None = None) -> None:
    """Publie le dataset en privé sur Hugging Face Hub (ex. inspectra/inspectra-pcb-tickets-v1)."""
    from datasets import Dataset, DatasetDict  # type: ignore[import-not-found]

    hf_token = token or os.getenv("HF_TOKEN")
    ds_dict = DatasetDict(
        {
            "train": Dataset.from_pandas(df[df["split"] == "train"].reset_index(drop=True), preserve_index=False),
            "validation": Dataset.from_pandas(df[df["split"] == "val"].reset_index(drop=True), preserve_index=False),
            "test": Dataset.from_pandas(df[df["split"] == "test"].reset_index(drop=True), preserve_index=False),
        }
    )
    ds_dict.push_to_hub(repo_id, private=True, token=hf_token)
    print(f"[HF Hub] Dataset poussé en privé sur : {repo_id}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prépare le dataset NLP PCB (anti-fuite).")
    parser.add_argument("--out_dir", type=str, default="data/processed/pcb_tickets")
    parser.add_argument("--samples_per_group", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push_to_hub", type=str, default=None, help="Ex: inspectra/inspectra-pcb-tickets-v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, summary = build_nlp_dataset(
        out_dir=args.out_dir,
        samples_per_group=args.samples_per_group,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nManifest sauvegardé : {Path(args.out_dir) / 'tickets_manifest.csv'} ({len(df)} tickets)")

    if args.push_to_hub:
        push_dataset_to_hub(df, repo_id=args.push_to_hub)


if __name__ == "__main__":
    main()
