"""Module 2 (NLP) — Partie 2 : Préparation du corpus de tickets PCB & split anti-fuite.

Construit un dataset bilingue (FR / EN + abréviations atelier) aligné sur les 3 cibles
de `core/schemas.py` (`NLPOutput`) :
- `urgency`      (4 classes) : low, medium, high, critical
- `subsystem`    (6 classes) : aoi_inspection, etching_line, cnc_drilling,
                               solder_mask, reflow_oven, general_pcb_line
- `failure_mode` (7 classes) : missing_hole_drilling, copper_etching_defect,
                               short_circuit, open_circuit, thermal_reflow_fault,
                               solder_mask_or_optical_fault, no_fault_routine

Garanties scientifiques (parallèle exact de `build_patches.py` en Vision) :
- Déduplication stricte sur `clean_text`
- Split groupé par famille de formulation (`group_id`) : `train` / `val` / `test`
  n'ont AUCUN texte ni AUCUNE famille de formulation en commun (`leakage_check == PASSED`).
- Présence de tickets « pièges à négation » (ex. "pas de court-circuit, RAS").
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

# Modulateurs d'urgence réalistes (liés à l'impact ligne : arrêt immédiat vs reprise mineure)
_URGENCY_TAILS_FR: dict[str, tuple[str, ...]] = {
    "critical": (
        "Arrêt ligne immédiat, lot bloqué !",
        "URG : machine stoppée, intervention immédiate requise.",
        "Sécurité / rebut massif, arrêt d'urgence déclenché.",
    ),
    "high": (
        "Défaut récurrent en série, intervention rapide demandée.",
        "Taux de rebut en hausse sur plusieurs cartes, priorité haute.",
        "Blocage partiel du lot, besoin technicien rapidement.",
    ),
    "medium": (
        "Dérive modérée constatée, à planifier en maint préventive.",
        "Reprise nécessaire sur quelques pcs, production maintenue.",
        "Anomalie intermittente, surveillance renforcée demandée.",
    ),
    "low": (
        "Contrôle de routine terminé, RAS.",
        "Aucune action urgente, simple suivi de poste.",
        "Observation mineure notée pour le prochain entretien.",
    ),
}

_URGENCY_TAILS_EN: dict[str, tuple[str, ...]] = {
    "critical": (
        "Immediate line stop, batch quarantined!",
        "CRITICAL: equipment halted, urgent intervention required.",
        "Severe yield loss, emergency shutdown triggered.",
    ),
    "high": (
        "Recurring defect across multiple boards, fast action needed.",
        "Scrap rate rising on batch, high priority ticket.",
        "Repeated rejects detected, technician requested soon.",
    ),
    "medium": (
        "Moderate drift observed, schedule preventive maintenance.",
        "Minor rework needed on a few pcs, line still running.",
        "Intermittent issue logged for next scheduled check.",
    ),
    "low": (
        "Routine inspection passed, no action required.",
        "Normal operation confirmed, shift log entry only.",
        "Minor note recorded for standard handover.",
    ),
}

# 6 familles de formulation distinctes par mode de défaillance (42 groupes au total).
# Chaque famille possède sa propre structure de phrase et son propre vocabulaire :
# en les gardant séparées entre train / val / test, on teste la vraie généralisation.
_GROUP_SPECS: list[dict[str, Any]] = [
    # --- 1. missing_hole_drilling ---
    {
        "group_id": "drill_fr_foret",
        "failure_mode": "missing_hole_drilling",
        "subsystems": ("cnc_drilling", "cnc_drilling", "aoi_inspection"),
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            "Foret cassé sur {cnc} ({line}, {lot}) : plusieurs trous manquants sur les PCB. {tail}",
            "Rupture de mèche détectée sur {cnc} pendant {shift}, perçage incomplet sur {lot}. {tail}",
            "Usure foret {cnc} ({line}) provoquant absence de via sur les cartes du {lot}. {tail}",
        ),
    },
    {
        "group_id": "drill_fr_broche",
        "failure_mode": "missing_hole_drilling",
        "subsystems": ("cnc_drilling", "general_pcb_line"),
        "urgencies": ("high", "critical", "medium"),
        "lang": "fr",
        "templates": (
            "Décalage broche sur {cnc} ({shift}) : trous non percés sur le bord de carte ({lot}). {tail}",
            "Pb mécanique tête de perçage {cnc} ({line}), cycle percage sauté sur plusieurs pcs. {tail}",
            "Op signale vibration anormale broche {cnc} ({lot}) avec trous absents au ctrl. {tail}",
        ),
    },
    {
        "group_id": "drill_fr_abbrev",
        "failure_mode": "missing_hole_drilling",
        "subsystems": ("cnc_drilling", "aoi_inspection"),
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            "Def perçage repéré par {aoi} sur {line} : trous manquants provenant de {cnc} ({lot}). {tail}",
            "Vérif post-perçage {cnc} : chgt foret requis, 4 trous absents sur {lot}. {tail}",
            "Err programme perçage {cnc} ({shift}) : pastilles non percées sur {line}. {tail}",
        ),
    },
    {
        "group_id": "drill_en_bit",
        "failure_mode": "missing_hole_drilling",
        "subsystems": ("cnc_drilling", "aoi_inspection"),
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            "Broken drill bit on {cnc} ({line}, {lot}): missing holes flagged on multiple PCBs. {tail}",
            "Spindle tool wear on {cnc} during {shift} caused un-drilled vias on {lot}. {tail}",
            "Missing hole defects found after {cnc} drilling pass on {line} ({lot}). {tail}",
        ),
    },
    {
        "group_id": "drill_en_spindle",
        "failure_mode": "missing_hole_drilling",
        "subsystems": ("cnc_drilling", "general_pcb_line"),
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            "CNC spindle Z-axis slip on {cnc} ({shift}): skipped drilling coordinates on {lot}. {tail}",
            "Operator reported missing mounting holes from {cnc} ({line}) during insp. {tail}",
            "Drill head feed fault on {cnc} ({lot}), incomplete via matrix detected. {tail}",
        ),
    },
    {
        "group_id": "drill_mixed_aoi",
        "failure_mode": "missing_hole_drilling",
        "subsystems": ("cnc_drilling", "aoi_inspection"),
        "urgencies": ("high", "critical", "medium"),
        "lang": "fr",
        "templates": (
            "Alarme {aoi} : missing hole détecté en série après passage {cnc} sur {line} ({lot}). {tail}",
            "Rejet {aoi} ({shift}) pour absence de perçage sur connecteur, origine {cnc}. {tail}",
            "Contrôle {lot} ({line}) : 6 cartes sans trou de fixation suite dérive {cnc}. {tail}",
        ),
    },
    # --- 2. copper_etching_defect ---
    {
        "group_id": "etch_fr_bain",
        "failure_mode": "copper_etching_defect",
        "subsystems": ("etching_line", "etching_line", "aoi_inspection"),
        "urgencies": ("high", "medium", "critical"),
        "lang": "fr",
        "templates": (
            "Bain de gravure {etch} sous-concentré ({line}, {lot}) : résidus de cuivre parasite entre pistes. {tail}",
            "Sur-gravure chimique sur {etch} ({shift}) provoquant des morsures de souris sur {lot}. {tail}",
            "Dérive pression buses {etch} ({line}) : éperons de cuivre visibles sur les pistes fines. {tail}",
        ),
    },
    {
        "group_id": "etch_fr_pistes",
        "failure_mode": "copper_etching_defect",
        "subsystems": ("etching_line", "aoi_inspection"),
        "urgencies": ("medium", "high", "critical"),
        "lang": "fr",
        "templates": (
            "Défaut bord de piste (mouse bite) relevé en sortie {etch} sur {lot} ({shift}). {tail}",
            "Excès de cuivre non gravé (spurious copper) détecté par {aoi} après {etch} ({line}). {tail}",
            "Bavures métalliques / éperons sur bus de données, origine ligne gravure {etch} ({lot}). {tail}",
        ),
    },
    {
        "group_id": "etch_fr_abbrev",
        "failure_mode": "copper_etching_defect",
        "subsystems": ("etching_line", "general_pcb_line"),
        "urgencies": ("high", "medium", "critical"),
        "lang": "fr",
        "templates": (
            "Pb gravure chimique {etch} ({line}) : def cuivre parasite signalé par op sur {lot}. {tail}",
            "Vérif {etch} ({shift}) : vitesse convoyeur trop lente, morsure bord piste sur pcs {lot}. {tail}",
            "Ctrl qualité sortie {etch} : présence d'éperons cuivre sur zone alimentation ({line}). {tail}",
        ),
    },
    {
        "group_id": "etch_en_chem",
        "failure_mode": "copper_etching_defect",
        "subsystems": ("etching_line", "aoi_inspection"),
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            "Etching tank {etch} chemistry drift on {line} ({lot}): spurious copper islands left on board. {tail}",
            "Over-etching on {etch} during {shift} created mouse bites along signal traces ({lot}). {tail}",
            "Nozzle clogging on {etch} ({line}) causing copper spurs across fine-pitch pads. {tail}",
        ),
    },
    {
        "group_id": "etch_en_traces",
        "failure_mode": "copper_etching_defect",
        "subsystems": ("etching_line", "aoi_inspection"),
        "urgencies": ("medium", "high", "critical"),
        "lang": "en",
        "templates": (
            "AOI {aoi} flagged irregular trace edges and copper spurs from {etch} ({lot}). {tail}",
            "Residual copper specks found after {etch} bath on {line} ({shift}). {tail}",
            "Trace narrowing and edge bites observed on {lot}, suspected {etch} spray imbalance. {tail}",
        ),
    },
    {
        "group_id": "etch_mixed_quality",
        "failure_mode": "copper_etching_defect",
        "subsystems": ("etching_line", "aoi_inspection"),
        "urgencies": ("high", "medium", "critical"),
        "lang": "fr",
        "templates": (
            "Alerte {aoi} sur {line} : spurious copper et bavures gravure repérés sur {lot} ({etch}). {tail}",
            "Sortie {etch} ({shift}) : pistes rongées type mouse bite sur 8 cartes du {lot}. {tail}",
            "Anomalie rinçage après gravure {etch} ({line}) laissant des dépôts de cuivre parasites. {tail}",
        ),
    },
    # --- 3. short_circuit ---
    {
        "group_id": "short_fr_pont",
        "failure_mode": "short_circuit",
        "subsystems": ("reflow_oven", "etching_line", "aoi_inspection"),
        "urgencies": ("critical", "high", "high"),
        "lang": "fr",
        "templates": (
            "Court-circuit franc détecté sur {line} ({lot}) : pont de soudure entre broches après {oven}. {tail}",
            "Pont de cuivre reliant deux pistes adjacentes en sortie {etch} ({shift}), test continuité KO. {tail}",
            "CC repéré par {aoi} sur connecteur principal ({lot}, {line}), risque destruction carte. {tail}",
        ),
    },
    {
        "group_id": "short_fr_elec",
        "failure_mode": "short_circuit",
        "subsystems": ("etching_line", "solder_mask", "reflow_oven"),
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            "Test électrique en défaut : court-circuit entre rail 5V et masse sur {lot} ({line}). {tail}",
            "Défaut vernis {mask} ayant laissé passer un pont d'étain créant un CC ({shift}). {tail}",
            "Bavure métallique provoquant un court-circuit sur les pistes d'horloge ({etch}, {lot}). {tail}",
        ),
    },
    {
        "group_id": "short_fr_abbrev",
        "failure_mode": "short_circuit",
        "subsystems": ("aoi_inspection", "reflow_oven", "etching_line"),
        "urgencies": ("critical", "high"),
        "lang": "fr",
        "templates": (
            "URG CC détecté en série sur {line} ({lot}) après {oven}, op demande arrêt. {tail}",
            "Pb court-circuit sur QFN sortie {oven} ({shift}), vérif {aoi} confirme pont soudure. {tail}",
            "Def CC récurrent sur {lot} ({etch}) : deux pistes collées sur couche supérieure. {tail}",
        ),
    },
    {
        "group_id": "short_en_bridge",
        "failure_mode": "short_circuit",
        "subsystems": ("reflow_oven", "aoi_inspection", "etching_line"),
        "urgencies": ("critical", "high"),
        "lang": "en",
        "templates": (
            "Solder bridge causing short circuit between IC pins after {oven} on {line} ({lot}). {tail}",
            "Electrical test failed: dead short between power and ground rails on {lot} ({shift}). {tail}",
            "Copper bridge shorting adjacent traces flagged by {aoi} after {etch} ({line}). {tail}",
        ),
    },
    {
        "group_id": "short_en_mask",
        "failure_mode": "short_circuit",
        "subsystems": ("solder_mask", "reflow_oven", "general_pcb_line"),
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            "Missing solder dam from {mask} resulted in pad-to-pad short during {oven} pass ({lot}). {tail}",
            "Short circuit alarms spiking on {line} ({shift}) across fine-pitch BGA pads. {tail}",
            "Bridged leads detected at {aoi} station on {lot}, suspected excess paste before {oven}. {tail}",
        ),
    },
    {
        "group_id": "short_mixed_test",
        "failure_mode": "short_circuit",
        "subsystems": ("aoi_inspection", "etching_line", "reflow_oven"),
        "urgencies": ("critical", "high"),
        "lang": "fr",
        "templates": (
            "Banc de test signale short circuit sur {lot} ({line}) : pont métallique visible sous {aoi}. {tail}",
            "Rejet critique {aoi} ({shift}) : court-circuit franc sortie {oven} sur 5 cartes. {tail}",
            "Alerte CC couche externe ({etch}, {lot}) : liaison parasite entre deux signaux. {tail}",
        ),
    },
    # --- 4. open_circuit ---
    {
        "group_id": "open_fr_piste",
        "failure_mode": "open_circuit",
        "subsystems": ("etching_line", "aoi_inspection", "reflow_oven"),
        "urgencies": ("high", "critical", "medium"),
        "lang": "fr",
        "templates": (
            "Piste coupée détectée par {aoi} sur {line} ({lot}) : circuit ouvert après passage {etch}. {tail}",
            "Rupture de continuité électrique sur piste fine ({shift}, {lot}), signal interrompu. {tail}",
            "CO repéré au test sonde volante sur {line} : micro-fissure piste cuivre ({etch}). {tail}",
        ),
    },
    {
        "group_id": "open_fr_soudure",
        "failure_mode": "open_circuit",
        "subsystems": ("reflow_oven", "cnc_drilling", "general_pcb_line"),
        "urgencies": ("high", "medium", "critical"),
        "lang": "fr",
        "templates": (
            "Soudure sèche en sortie {oven} ({lot}) créant un circuit ouvert sur patte composant. {tail}",
            "Via métallisé fissuré après perçage {cnc} ({shift}) : perte de continuité entre couches. {tail}",
            "Défaut continuité ouvert constaté sur {line} ({lot}), composant non connecté au pad. {tail}",
        ),
    },
    {
        "group_id": "open_fr_abbrev",
        "failure_mode": "open_circuit",
        "subsystems": ("etching_line", "aoi_inspection"),
        "urgencies": ("high", "critical", "medium"),
        "lang": "fr",
        "templates": (
            "Def CO détecté par {aoi} sur {lot} ({line}) : piste interrompue suite sur-gravure {etch}. {tail}",
            "Pb circuit ouvert signalé par op ({shift}) : résistance infinie entre bornes J1 et U3. {tail}",
            "Vérif électrique KO ({lot}) : plusieurs CO sur bus d'adresse après {etch}. {tail}",
        ),
    },
    {
        "group_id": "open_en_trace",
        "failure_mode": "open_circuit",
        "subsystems": ("etching_line", "aoi_inspection"),
        "urgencies": ("high", "critical", "medium"),
        "lang": "en",
        "templates": (
            "Open circuit detected on {line} ({lot}): broken copper trace after {etch} stage. {tail}",
            "Continuity test failed with open trace on signal bus during {shift} ({lot}). {tail}",
            "Micro-crack interrupting trace path flagged by {aoi} on {line} ({lot}). {tail}",
        ),
    },
    {
        "group_id": "open_en_joint",
        "failure_mode": "open_circuit",
        "subsystems": ("reflow_oven", "cnc_drilling", "general_pcb_line"),
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            "Cold solder joint after {oven} ({lot}) left component pin electrically open. {tail}",
            "Barrel crack in plated through-hole from {cnc} ({shift}) caused open net on {line}. {tail}",
            "Missing trace continuity reported at flying probe test on {lot}, suspected {etch} over-etch. {tail}",
        ),
    },
    {
        "group_id": "open_mixed_probe",
        "failure_mode": "open_circuit",
        "subsystems": ("aoi_inspection", "etching_line", "reflow_oven"),
        "urgencies": ("high", "medium", "critical"),
        "lang": "fr",
        "templates": (
            "Alarme {aoi} ({line}) : open circuit sur piste horloge après {etch} ({lot}). {tail}",
            "Test continuité ({shift}) révèle un CO net sur 4 cartes sorties de {oven}. {tail}",
            "Piste sectionnée repérée sur {lot} ({line}) : pas de continuité entre U2 et R14. {tail}",
        ),
    },
    # --- 5. thermal_reflow_fault ---
    {
        "group_id": "reflow_fr_surchauffe",
        "failure_mode": "thermal_reflow_fault",
        "subsystems": ("reflow_oven", "reflow_oven", "general_pcb_line"),
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            "Surchauffe zone 4 sur {oven} ({line}, {lot}) : temp à 285°C, risque délaminage PCB ! {tail}",
            "Pic de température anormal sur {oven} pendant {shift}, cartes brunies sur {lot}. {tail}",
            "Alarme thermocouple zone pic {oven} ({line}) : profil thermique hors spécification. {tail}",
        ),
    },
    {
        "group_id": "reflow_fr_profil",
        "failure_mode": "thermal_reflow_fault",
        "subsystems": ("reflow_oven", "general_pcb_line"),
        "urgencies": ("medium", "high", "critical"),
        "lang": "fr",
        "templates": (
            "Dérive lente de temp zone préchauffage sur {oven} ({shift}), rampe thermique trop faible. {tail}",
            "Ventilateur convection bruyant sur {oven} ({line}, {lot}), refroidissement irrégulier. {tail}",
            "Écart de 15°C entre consigne et mesure sur {oven} ({lot}), recalibration profil requise. {tail}",
        ),
    },
    {
        "group_id": "reflow_fr_abbrev",
        "failure_mode": "thermal_reflow_fault",
        "subsystems": ("reflow_oven",),
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            "URG pb temp sur {oven} ({line}) : surchauffe détectée en zone 3 sur {lot}. {tail}",
            "Vérif profil {oven} ({shift}) : err régulation PID, temp instable de +/- 18°C. {tail}",
            "Maint demandée sur {oven} ({line}) : résistance chauffante zone 2 défaillante ({lot}). {tail}",
        ),
    },
    {
        "group_id": "reflow_en_spike",
        "failure_mode": "thermal_reflow_fault",
        "subsystems": ("reflow_oven", "general_pcb_line"),
        "urgencies": ("critical", "high", "medium"),
        "lang": "en",
        "templates": (
            "Thermal spike in peak zone of {oven} ({line}, {lot}): temp exceeded 275C, boards scorched. {tail}",
            "Reflow profile out of tolerance on {oven} during {shift}, cooling fan speed dropped. {tail}",
            "Heater zone 3 fault on {oven} ({line}): uneven reflow temperature across {lot}. {tail}",
        ),
    },
    {
        "group_id": "reflow_en_sensor",
        "failure_mode": "thermal_reflow_fault",
        "subsystems": ("reflow_oven",),
        "urgencies": ("high", "medium", "critical"),
        "lang": "en",
        "templates": (
            "Thermocouple reading drift on {oven} ({shift}): soak zone running 14C too cold on {lot}. {tail}",
            "Over-temperature alarm triggered on {oven} ({line}), conveyor stopped automatically. {tail}",
            "Nitrogen flow and temp oscillation logged on {oven} ({lot}), thermal profile unstable. {tail}",
        ),
    },
    {
        "group_id": "reflow_mixed_alarm",
        "failure_mode": "thermal_reflow_fault",
        "subsystems": ("reflow_oven", "general_pcb_line"),
        "urgencies": ("critical", "high", "medium"),
        "lang": "fr",
        "templates": (
            "Alarme over-temp sur {oven} ({line}) pendant {shift} : zone refusion hors tolérance ({lot}). {tail}",
            "Défaut chauffage {oven} ({lot}) : temp trop basse en zone soak, refusion incomplète. {tail}",
            "Sonde thermique {oven} défectueuse sur {line}, dérive profil reflow constatée par op. {tail}",
        ),
    },
    # --- 6. solder_mask_or_optical_fault ---
    {
        "group_id": "mask_fr_vernis",
        "failure_mode": "solder_mask_or_optical_fault",
        "subsystems": ("solder_mask", "solder_mask", "aoi_inspection"),
        "urgencies": ("medium", "high", "critical"),
        "lang": "fr",
        "templates": (
            "Décollement du vernis épargne en sortie {mask} ({line}, {lot}) : bulles visibles sur la surface. {tail}",
            "Décalage d'alignement du solder mask sur {mask} ({shift}), vernis déborde sur les pastilles. {tail}",
            "Polymérisation UV insuffisante sur {mask} ({line}) : vernis collant et rayé sur {lot}. {tail}",
        ),
    },
    {
        "group_id": "aoi_fr_optique",
        "failure_mode": "solder_mask_or_optical_fault",
        "subsystems": ("aoi_inspection", "aoi_inspection", "general_pcb_line"),
        "urgencies": ("medium", "high", "low"),
        "lang": "fr",
        "templates": (
            "Dérive éclairage LED sur caméra {aoi} ({line}, {lot}) : taux de faux rejets à 35%. {tail}",
            "Objectif caméra {aoi} sale ou décalibré ({shift}), images floues sur {lot}. {tail}",
            "Erreur calibration optique {aoi} ({line}) : fiduciaux mal reconnus en début de lot. {tail}",
        ),
    },
    {
        "group_id": "mask_fr_abbrev",
        "failure_mode": "solder_mask_or_optical_fault",
        "subsystems": ("solder_mask", "aoi_inspection"),
        "urgencies": ("medium", "high"),
        "lang": "fr",
        "templates": (
            "Pb alignement {mask} ({line}) : def vernis épargne sur pads BGA du {lot}. {tail}",
            "Vérif {aoi} ({shift}) : éclairage annulaire clignotant, ctrl optique instable. {tail}",
            "Err exposition UV sur {mask} ({lot}) : zones sans vernis protecteur sur face B. {tail}",
        ),
    },
    {
        "group_id": "mask_en_peeling",
        "failure_mode": "solder_mask_or_optical_fault",
        "subsystems": ("solder_mask", "aoi_inspection"),
        "urgencies": ("medium", "high", "critical"),
        "lang": "en",
        "templates": (
            "Solder mask peeling and blistering after {mask} curing on {line} ({lot}). {tail}",
            "Mask registration offset on {mask} during {shift}: green mask encroaching onto copper pads. {tail}",
            "UV exposure under-cure on {mask} ({lot}), solder resist flaking off during handling. {tail}",
        ),
    },
    {
        "group_id": "aoi_en_camera",
        "failure_mode": "solder_mask_or_optical_fault",
        "subsystems": ("aoi_inspection", "general_pcb_line"),
        "urgencies": ("medium", "high", "low"),
        "lang": "en",
        "templates": (
            "Camera focus drift on {aoi} ({line}, {lot}): blurred capture causing excessive false calls. {tail}",
            "Ring-light intensity drop on {aoi} during {shift}, optical calibration needed. {tail}",
            "Fiducial alignment failure on {aoi} ({lot}), sensor lens dust suspected. {tail}",
        ),
    },
    {
        "group_id": "mask_mixed_insp",
        "failure_mode": "solder_mask_or_optical_fault",
        "subsystems": ("solder_mask", "aoi_inspection"),
        "urgencies": ("medium", "high"),
        "lang": "fr",
        "templates": (
            "Inspection {aoi} signale défaut solder mask (bulles + décalage) issu de {mask} sur {lot}. {tail}",
            "Caméra {aoi} ({shift}, {line}) surexposée : besoin recalibration éclairage et focus. {tail}",
            "Vernis épargne trop fin sur {mask} ({lot}), couverture incomplète détectée au ctrl. {tail}",
        ),
    },
    # --- 7. no_fault_routine (inclut des pièges à négation FR + EN !) ---
    {
        "group_id": "ok_fr_negation_cc",
        "failure_mode": "no_fault_routine",
        "subsystems": ("aoi_inspection", "etching_line", "reflow_oven"),
        "urgencies": ("low",),
        "lang": "fr",
        "templates": (
            "Vérif {aoi} sur {line} ({lot}) : pas de court-circuit ni de piste coupée, cartes conformes. {tail}",
            "Contrôle post-gravure {etch} ({shift}) : aucun défaut cuivre, pas de CC détecté sur {lot}. {tail}",
            "Relecture op sur {aoi} : fausse alerte, sans court-circuit et temp {oven} normale. {tail}",
        ),
    },
    {
        "group_id": "ok_fr_negation_drill",
        "failure_mode": "no_fault_routine",
        "subsystems": ("cnc_drilling", "solder_mask", "general_pcb_line"),
        "urgencies": ("low",),
        "lang": "fr",
        "templates": (
            "Ctrl {cnc} ({line}, {lot}) : pas de trou manquant, foret en bon état et perçage propre. {tail}",
            "Vérif vernis {mask} ({shift}) : aucune bulle, pas de décalage sur {lot}, production conforme. {tail}",
            "Passage ligne {line} ({lot}) : pas de pb signalé, aucun défaut mécanique ni électrique. {tail}",
        ),
    },
    {
        "group_id": "ok_fr_routine",
        "failure_mode": "no_fault_routine",
        "subsystems": ("general_pcb_line", "reflow_oven", "aoi_inspection"),
        "urgencies": ("low",),
        "lang": "fr",
        "templates": (
            "Rapport de fin de {shift} ({line}) : production stable sur {lot}, rendement 99.6%. {tail}",
            "Vérif quotidienne {oven} et {aoi} effectuée : paramètres conformes, succès du test. {tail}",
            "Nettoyage préventif convoyeur {line} terminé ({shift}), ligne opérationnelle sans anomalie. {tail}",
        ),
    },
    {
        "group_id": "ok_en_negation",
        "failure_mode": "no_fault_routine",
        "subsystems": ("aoi_inspection", "etching_line", "cnc_drilling"),
        "urgencies": ("low",),
        "lang": "en",
        "templates": (
            "Inspection on {aoi} ({line}, {lot}): no short circuit and no open circuit found, batch OK. {tail}",
            "Manual check after {cnc} ({shift}): not a single missing hole on {lot}, false alarm cleared. {tail}",
            "Post-{etch} audit on {line}: no copper defect, traces clean without spurs or mouse bites. {tail}",
        ),
    },
    {
        "group_id": "ok_en_routine",
        "failure_mode": "no_fault_routine",
        "subsystems": ("general_pcb_line", "reflow_oven", "solder_mask"),
        "urgencies": ("low",),
        "lang": "en",
        "templates": (
            "Shift handover ({shift}, {line}): {oven} thermal profile nominal on {lot}, zero rejects. {tail}",
            "Routine check on {mask} ({line}): mask alignment within spec, no defect observed. {tail}",
            "Daily preventive verification on {line} completed successfully, all stations healthy. {tail}",
        ),
    },
    {
        "group_id": "ok_mixed_false_alarm",
        "failure_mode": "no_fault_routine",
        "subsystems": ("aoi_inspection", "general_pcb_line", "reflow_oven"),
        "urgencies": ("low",),
        "lang": "fr",
        "templates": (
            "Faux positif {aoi} vérifié ({lot}) : pas de short, pas de CO, carte validée OK sur {line}. {tail}",
            "Vérif {oven} ({shift}) : pas de surchauffe, temp stable à 245°C, aucune anomalie. {tail}",
            "Audit qualité {line} ({lot}) : succès complet, sans défaut de perçage ni de gravure. {tail}",
        ),
    },
]


def generate_pcb_ticket_corpus(
    samples_per_group: int = 12,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Génère un corpus bilingue réaliste de tickets PCB (42 groupes distincts)."""
    rng = random.Random(seed)
    records: list[dict[str, str]] = []
    ticket_idx = 0

    for spec in _GROUP_SPECS:
        lang = spec["lang"]
        tails_map = _URGENCY_TAILS_FR if lang == "fr" else _URGENCY_TAILS_EN
        shifts = _SHIFTS_FR if lang == "fr" else _SHIFTS_EN
        templates = spec["templates"]

        for i in range(samples_per_group):
            tpl = templates[i % len(templates)]
            subsystem = spec["subsystems"][i % len(spec["subsystems"])]
            urgency = spec["urgencies"][i % len(spec["urgencies"])]
            tail = tails_map[urgency][i % len(tails_map[urgency])]

            text = tpl.format(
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
                    "subsystem": subsystem,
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
    """Attribue `train` (~67%), `val` (~17%), `test` (~17%) par `group_id` sans fuite.

    Stratifie par `failure_mode` : pour chaque mode de défaillance (6 groupes),
    4 groupes vont dans `train`, 1 groupe dans `val`, et 1 groupe dans `test`.
    """
    rng = random.Random(seed)
    df = pd.DataFrame(records)

    group_to_split: dict[str, str] = {}
    for fm in FAILURE_MODE_LABELS:
        fm_groups = sorted(df.loc[df["failure_mode"] == fm, "group_id"].unique().tolist())
        if len(fm_groups) < 3:
            raise ValueError(f"Il faut au moins 3 groupes pour '{fm}', trouvé {len(fm_groups)}")
        rng.shuffle(fm_groups)
        # 1 groupe pour test, 1 groupe pour val, le reste pour train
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

    Indices :
        pairs = [("train", "val"), ("train", "test"), ("val", "test")]
        for s1, s2 in pairs:
            for col in ("clean_text", "group_id"):
                set1 = set(df.loc[df["split"] == s1, col])
                set2 = set(df.loc[df["split"] == s2, col])
                overlap = set1 & set2
                if overlap:
                    raise ValueError(f"Fuite détectée sur '{col}' entre {s1} et {s2} : {len(overlap)}")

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
    parser.add_argument("--samples_per_group", type=int, default=12)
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

