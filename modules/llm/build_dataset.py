"""Phase 3 (T1.5) — Deterministic Anti-Leakage QLoRA Dataset Generator for Module 4 (LLM).

Builds 300–500 (default: 420) grounded `(input_payload -> FinalReport)` examples across all
7 PCB classes (`missing_hole`, `mouse_bite`, `normal_ok`, `open_circuit`, `short`, `spur`,
`spurious_copper`), covering:
  - Standard defect diagnosis & rework with grounded inline citations `[SOP-ID, Step X.Y]`
  - `normal_ok` routine conformity release & batch traceability
  - Mandatory edge & refusal scenarios (~19% stratified across splits):
      1. `empty_rag` (~7%): empty retrieval (`abort_llm_if_rag_empty: true`) -> refusal & escalation
      2. `low_confidence` (~7%): calibrated CNN confidence `< 0.71` -> mandatory human optical check
      3. `missing_safety` (~6%): technical chunks without safety guidance -> explicit EHS gap notice

Anti-leakage guarantee:
  SOP documents and `(defect_class, primary_sop_doc_id)` scenario groups are strictly partitioned
  into `train` (75%), `val` (15%), and `test` (10%) BEFORE example synthesis, ensuring zero shared
  `group_key`s, zero shared `(defect_class, sop_doc_id)` pairs, and zero duplicate prompts.

Usage:
    python3 modules/llm/build_dataset.py --num-samples 420 --seed 42 --out-dir data/llm_dataset
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.schemas import (  # noqa: E402
    FinalReport,
    NLPOutput,
    PCBDefectClass,
    PCB_DEFECT_LABELS_FR,
    RAGOutput,
    RetrievedChunk,
    TopKPrediction,
    UrgencyLevel,
    VisionOutput,
)
from modules.llm.parquet_io import (  # noqa: E402
    export_records_to_parquet,
    verify_parquet_file,
)
from modules.llm.prompts import (  # noqa: E402
    CALIBRATED_REVIEW_THRESHOLD,
    EMPTY_RAG_DECLARATION,
    MISSING_SAFETY_DECLARATION,
    build_guardrails,
    build_system_prompt,
    canonical_chunk_citation,
    chunk_has_safety_guidance,
    format_llm_input,
    format_target_report,
    validate_report_grounding,
)

# Classes des 420 exemples déjà utilisés pour entraîner le LLM. Elles sont figées ici :
# le CNN a remplacé missing_hole par missing_pad après cet entraînement.
CLASS_NAMES: tuple[str, ...] = (
    "missing_hole", "mouse_bite", "normal_ok", "open_circuit", "short", "spur", "spurious_copper",
)

DEFECT_ONLY_CLASSES: tuple[str, ...] = tuple(c for c in CLASS_NAMES if c != "normal_ok")

SUBSYSTEMS: tuple[str, ...] = (
    "aoi_inspection",
    "etching_line",
    "cnc_drilling",
    "solder_mask",
    "reflow_oven",
    "general_pcb_line",
)


@dataclass(frozen=True)
class TechnicalSOPSpec:
    """Domain-authentic PCB manufacturing/inspection SOP document partitioned to a single split."""

    doc_id: str
    defect_class: str
    assigned_split: str
    subsystem: str
    failure_modes: tuple[str, ...]
    source_title: str
    root_cause_clause: str
    step_diag_ref: str
    step_diag_text: str
    step_rework_ref: str
    step_rework_text: str
    step_mrb_ref: str
    step_mrb_text: str


@dataclass(frozen=True)
class SafetySOPSpec:
    """EHS / ESD / PPE / LOTO safety SOP document partitioned to a single split."""

    doc_id: str
    assigned_split: str
    subsystem_tags: tuple[str, ...]
    source_title: str
    step_ppe_ref: str
    step_ppe_text: str
    step_loto_ref: str
    step_loto_text: str


# ==============================================================================
# 1. REALISTIC PCB MANUFACTURING & EHS SOP KNOWLEDGE BASE (45 DOCUMENTS)
#    Strictly partitioned across train (3 tech/class + 6 EHS), val (1+2), test (1+2)
#    Technical chunks intentionally contain ZERO PPE/ESD/LOTO keywords so
#    `missing_safety` retrievals genuinely lack safety guidance.
# ==============================================================================
TECHNICAL_SOP_CORPUS: tuple[TechnicalSOPSpec, ...] = (
    # --- SHORT (5 SOPs: 3 train, 1 val, 1 test) ---
    TechnicalSOPSpec(
        doc_id="SOP-PCB-01",
        defect_class="short",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("under_etch_copper_bridge", "etchant_conveyor_overspeed"),
        source_title="IPC-A-610 Copper Etching — Inter-Trace Bridge Diagnosis & Rework",
        root_cause_clause="insufficient copper removal during chemical etching caused by elevated conveyor speed or depleted cupric chloride specific gravity",
        step_diag_ref="Step 2.1",
        step_diag_text="Inspect the bridged conductors under 20x stereo magnification and audit etching chamber specific gravity (target 1.28–1.32) plus conveyor speed logs.",
        step_rework_ref="Step 3.1",
        step_rework_text="Sever isolated narrow copper bridges (<0.15 mm) on inner/outer signal traces using a calibrated micro-scalpel fixture and verify >10 MOhm isolation via flying-probe test.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Quarantine the production lot for Material Review Board (MRB) disposition if bridging affects more than 2% of panels or power-plane clearances.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-02",
        defect_class="short",
        assigned_split="train",
        subsystem="reflow_oven",
        failure_modes=("solder_paste_slump_bridge", "stencil_aperture_smearing"),
        source_title="Reflow Line Fine-Pitch Pad Bridging & Stencil Wipe Protocol",
        root_cause_clause="solder paste slump and stencil underside smearing during preheat soak creating conductive bridges across fine-pitch pads",
        step_diag_ref="Step 2.1",
        step_diag_text="Cross-check reflow preheat ramp rate (1.2–1.8 C/s) and stencil under-wipe frequency against fine-pitch pad bridge coordinates reported by AOI.",
        step_rework_ref="Step 3.1",
        step_rework_text="Remove excess conductive bridge material using temperature-regulated desoldering braid at 330 C max dwell 3 s and re-verify pad-to-pad electrical open status.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Trigger immediate stencil underside dry-vacuum wipe cycle and hold consecutive panels until three successive first-article boards clear AOI.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-03",
        defect_class="short",
        assigned_split="train",
        subsystem="solder_mask",
        failure_modes=("photoresist_developer_residue_short", "mask_dam_collapse"),
        source_title="Photoresist Developing & Solder Mask Dam Integrity Control",
        root_cause_clause="unstripped photoresist scum between adjacent pads preventing etchant penetration and leaving a conductive copper filament",
        step_diag_ref="Step 2.1",
        step_diag_text="Measure developer carbonate concentration and nozzle manifold pressure (1.8–2.2 bar) to confirm complete resist clearing in narrow channels.",
        step_rework_ref="Step 3.1",
        step_rework_text="Perform localized precision micro-milling of the residual copper filament, clean substrate debris with lint-free isopropyl swab, and confirm dielectric spacing per IPC-A-610.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Route panels with missing solder mask dams on <0.4 mm pitch IC footprints to quality hold tag Q-SM-03 for engineering disposition.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-04",
        defect_class="short",
        assigned_split="val",
        subsystem="aoi_inspection",
        failure_modes=("aoi_verified_conductor_bridge", "wave_solder_webbing_short"),
        source_title="AOI Conductor Short Verification & Micro-Isolation Procedure",
        root_cause_clause="conductive copper webbing across adjacent routing channels linked to wave/etching process drift flagged at optical inspection",
        step_diag_ref="Step 2.1",
        step_diag_text="Confirm electrical continuity across the flagged trace pair with a 4-wire Kelvin micro-probe and measure minimum remaining conductor spacing.",
        step_rework_ref="Step 3.1",
        step_rework_text="Excise the unintended metallic bridge using precision optical rework tooling without gouging the FR-4 laminate and re-scan the patch on AOI.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Segregate batch traveller cards showing recurrent bridging at identical XY panel coordinates and notify process engineering.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-05",
        defect_class="short",
        assigned_split="test",
        subsystem="general_pcb_line",
        failure_modes=("outer_layer_plating_overgrowth_short", "pattern_plate_bridging"),
        source_title="Outer-Layer Pattern Plating Overgrowth & Short Disposition",
        root_cause_clause="excessive current density during pattern electroplating causing lateral copper mushrooming over dry-film sidewalls until adjacent traces touch",
        step_diag_ref="Step 2.1",
        step_diag_text="Audit rectifier current-density logs on plating cell B and measure trace cross-section overhang under 40x metallurgical microscope.",
        step_rework_ref="Step 3.1",
        step_rework_text="Trim single-point lateral copper bridges on non-impedance-critical traces using controlled micro-ablation and validate netlist isolation.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Reject and scrap controlled-impedance differential pairs exhibiting plating overgrowth shorts; escalate lot summary to MRB.",
    ),
    # --- OPEN_CIRCUIT (5 SOPs: 3 train, 1 val, 1 test) ---
    TechnicalSOPSpec(
        doc_id="SOP-PCB-06",
        defect_class="open_circuit",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("over_etching_trace_break", "etchant_temperature_excursion"),
        source_title="Chemical Etching Over-Etch Trace Break & Continuity Audit",
        root_cause_clause="localized over-etching from excessive bath temperature (>54 C) or resist voiding that dissolved the copper conductor across its full width",
        step_diag_ref="Step 2.1",
        step_diag_text="Verify etching bath temperature controller logs (nominal 48–52 C) and measure gap length across the severed copper conductor under 25x magnification.",
        step_rework_ref="Step 3.1",
        step_rework_text="Classify full-width copper trace breaks on production multilayer boards as non-repairable per IPC-A-610 Class 3, tag panel NCMR-ET-06, and adjust etchant dosing.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Sample 15 panels from the affected etching basket to verify trace width retention stays above 80% of Gerber design nominal.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-07",
        defect_class="open_circuit",
        assigned_split="train",
        subsystem="solder_mask",
        failure_modes=("photoresist_scratch_open", "phototool_scratch_void"),
        source_title="Photolithography Resist Scratch & Open Conductor Control",
        root_cause_clause="mechanical scratch in the exposed dry-film photoresist prior to etching exposing bare trace copper to complete dissolution",
        step_diag_ref="Step 2.1",
        step_diag_text="Inspect the Mylar phototool and laminator pinch rollers for embedded particulate scratches matching the open-circuit XY location.",
        step_rework_ref="Step 3.1",
        step_rework_text="Clean or replace damaged phototool film immediately, quarantine open-trace panels in red hold bin, and confirm 4-wire netlist continuity on replacement first-article.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="For prototype Class 1/2 engineering builds only, submit jumper-wire repair request to MRB under IPC-7711/7721 trace-splice procedure.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-08",
        defect_class="open_circuit",
        assigned_split="train",
        subsystem="general_pcb_line",
        failure_modes=("handling_gouge_trace_fracture", "conveyor_guide_scrape_open"),
        source_title="In-Line Conveyor Handling Gouge & Severed Trace Protocol",
        root_cause_clause="mechanical abrasion from misaligned conveyor edge guides gouging through outer-layer copper foil",
        step_diag_ref="Step 2.1",
        step_diag_text="Examine laminate surface at the severed conductor for linear mechanical scoring and check conveyor rail clearance gauge along transfer zone C.",
        step_rework_ref="Step 3.1",
        step_rework_text="Re-align conveyor guide rails to +1.5 mm panel clearance, segregate mechanically scored boards, and perform full netlist flying-probe test on trailing panels.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Log mechanical handling open-circuit count into SPC chart Line-Transfer-08 and escalate to maintenance if consecutive defects exceed 2 panels.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-09",
        defect_class="open_circuit",
        assigned_split="val",
        subsystem="reflow_oven",
        failure_modes=("thermal_stress_pad_neck_open", "reflow_foil_microcrack"),
        source_title="Reflow Thermal Stress Trace-to-Pad Neck Fracture Diagnosis",
        root_cause_clause="rapid post-reflow cooling gradient inducing tensile fracture at an already necked trace-to-pad junction",
        step_diag_ref="Step 2.1",
        step_diag_text="Measure electrical resistance across the suspect trace-pad neck via Kelvin probe and review reflow cooling zone fan speed settings.",
        step_rework_ref="Step 3.1",
        step_rework_text="Moderate cooling zone ramp below -3.0 C/s, isolate panels failing >0.5 Ohm trace continuity threshold, and route defective units to MRB review.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Flag CAD teardrop fillet enhancement request with PCB layout engineering if neck fractures recur at identical pad transitions.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-10",
        defect_class="open_circuit",
        assigned_split="test",
        subsystem="aoi_inspection",
        failure_modes=("aoi_trace_discontinuity", "fine_line_etch_gap"),
        source_title="AOI Optical Discontinuity Triage & Flying-Probe Confirmation",
        root_cause_clause="complete copper gap interrupting signal trace continuity confirmed by high-contrast optical profilometry",
        step_diag_ref="Step 2.1",
        step_diag_text="Cross-verify AOI open-circuit defect coordinates against CAD Gerber netlist and confirm electrical open (>100 MOhm) on flying-probe station.",
        step_rework_ref="Step 3.1",
        step_rework_text="Mark verified open-circuit unit as rejected in MES traceability system, isolate upstream etching/imaging lot, and audit last 25 panels for line-width loss.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Escalate lot hold to process engineering whenever two or more boards within the same template lot fail continuity on identical nets.",
    ),
    # --- MISSING_HOLE (5 SOPs: 3 train, 1 val, 1 test) ---
    TechnicalSOPSpec(
        doc_id="SOP-PCB-11",
        defect_class="missing_hole",
        assigned_split="train",
        subsystem="cnc_drilling",
        failure_modes=("broken_cnc_drill_bit", "spindle_tool_drop_missing_via"),
        source_title="CNC Drilling Broken Micro-Bit Detection & Un-Drilled Pad Audit",
        root_cause_clause="premature carbide micro-drill breakage undetected between laser tool-length checks leaving subsequent annular pads un-drilled",
        step_diag_ref="Step 2.1",
        step_diag_text="Audit CNC spindle laser tool-breakage sensor logs, verify hit-count limit on the assigned tool magazine slot, and count un-drilled pads on the panel stack.",
        step_rework_ref="Step 3.1",
        step_rework_text="Replace the fractured carbide drill bit, recalibrate spindle Z-depth zero, and quarantine all panels in the affected drill stack prior to copper electroless plating.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Note that post-plating panels missing plated through-holes cannot be re-drilled without losing barrel metallization and must be dispositioned via MRB.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-12",
        defect_class="missing_hole",
        assigned_split="train",
        subsystem="cnc_drilling",
        failure_modes=("excellon_program_tool_skip", "nc_drill_file_omission"),
        source_title="Excellon NC Drill Program Verification & First-Article Backlight Check",
        root_cause_clause="omitted tool callout or suppressed drill table aperture in the Excellon NC drill program causing an entire hole diameter group to be skipped",
        step_diag_ref="Step 2.1",
        step_diag_text="Compare CNC controller Excellon drill program checksum against approved CAM release rev and inspect panel over collimated backlight table.",
        step_rework_ref="Step 3.1",
        step_rework_text="Reload validated CAM drill file onto CNC controller, execute single-panel dry-run verification on scrap coupon, and route unplated panels for secondary recovery drilling.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Freeze batch release in MES if panels have already entered desmear or electroless copper deposition with missing component holes.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-13",
        defect_class="missing_hole",
        assigned_split="train",
        subsystem="cnc_drilling",
        failure_modes=("resin_plug_blocked_hole", "backup_board_debris_occlusion"),
        source_title="Drill Stack Entry/Backup Debris & Occluded Via Inspection",
        root_cause_clause="degraded phenolic backup board or flute chip packing leaving compacted resin-aluminum plug inside the pad center",
        step_diag_ref="Step 2.1",
        step_diag_text="Inspect pad center under coaxial and transmitted illumination at 30x to distinguish a completely un-drilled copper pad from compacted drill debris occlusion.",
        step_rework_ref="Step 3.1",
        step_rework_text="Reduce drill stack height by one panel, install fresh entry/backup sheets, clear occluded pre-plating holes via ultrasonic deburring/high-pressure water rinse, and re-verify light transmission.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Reject post-etching panels where occluded barrels prevented through-hole copper plating continuity.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-14",
        defect_class="missing_hole",
        assigned_split="val",
        subsystem="solder_mask",
        failure_modes=("unintended_solder_mask_via_plugging", "component_hole_mask_bridge"),
        source_title="Solder Mask Coating — Unintended Component Hole Plugging Audit",
        root_cause_clause="solder mask screen flood misalignment forcing liquid photoimageable ink into open component through-holes where clearance openings were required",
        step_diag_ref="Step 2.1",
        step_diag_text="Check Gerber LPI solder mask clearance ring aperture against component PTH pad diameter and inspect hole barrel blockage post-develop.",
        step_rework_ref="Step 3.1",
        step_rework_text="Strip uncured LPI ink prior to thermal final cure using approved alkaline developer spray cycle and recalibrate fiducial exposure registration.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Quarantine thermally cured boards with plugged PTH insertion holes for quality engineering gauge-pin fit evaluation.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-15",
        defect_class="missing_hole",
        assigned_split="test",
        subsystem="aoi_inspection",
        failure_modes=("aoi_backlight_missing_pth", "unpunched_tooling_or_via_pad"),
        source_title="AOI Transmitted-Light Missing Through-Hole Triage & Containment",
        root_cause_clause="solid copper surface covering an annular PTH pad center with zero transmitted-light aperture detected at dual-side AOI",
        step_diag_ref="Step 2.1",
        step_diag_text="Verify zero backlight transmission at the flagged XY pad coordinate on AOI review station and cross-reference CAD drill layer PTH specification.",
        step_rework_ref="Step 3.1",
        step_rework_text="Segregate the non-conforming board into hold rack H-DRL-15, trace lot ID back to the CNC spindle run log, and audit 100% of sibling stack panels on backlight AOI.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Escalate confirmed missing plated through-holes to MRB scrap/concession review per IPC-A-610 Class 2/3 Section 7.",
    ),
    # --- MOUSE_BITE (5 SOPs: 3 train, 1 val, 1 test) ---
    TechnicalSOPSpec(
        doc_id="SOP-PCB-16",
        defect_class="mouse_bite",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("etchant_spray_cavitation_notch", "trace_edge_mouse_bite_erosion"),
        source_title="Etchant Spray Manifold Pressure & Conductor Edge Notch Control",
        root_cause_clause="excessive etchant spray nozzle impingement pressure causing localized photoresist edge undercut and semicircular copper trace erosion",
        step_diag_ref="Step 2.1",
        step_diag_text="Measure notch depth as a percentage of nominal conductor width under calibrated optical reticle and check upper/lower spray manifold pressures (target 1.6–2.0 bar).",
        step_rework_ref="Step 3.1",
        step_rework_text="Disposition conductor edge notches reducing trace width by <20% without violating minimum spacing as acceptable per IPC-A-610 Class 2, or reject panels exceeding 20% width loss and rebalance spray nozzles.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Escalate RF/high-current power traces showing any localized mouse-bite indentation >10% width to engineering review.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-17",
        defect_class="mouse_bite",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("dry_film_edge_lifting_bite", "pre_lamination_oxide_adhesion_loss"),
        source_title="Dry-Film Photoresist Edge Adhesion & Mouse-Bite Prevention",
        root_cause_clause="localized dry-film photoresist edge lifting due to inadequate copper micro-roughening prior to lamination allowing lateral etchant intrusion",
        step_diag_ref="Step 2.1",
        step_diag_text="Audit pre-lamination micro-etch copper surface roughness (Ra 0.30–0.45 um) and lamination roll temperature (105–115 C) on the affected batch.",
        step_rework_ref="Step 3.1",
        step_rework_text="Refresh pre-clean micro-etch bath chemistry, measure remaining copper trace width across all notched segments, and scrap boards falling below 80% minimum design conductor width.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Increase AOI edge-profile sampling to 100% on lots processed through laminator roll #2 prior to bath refresh.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-18",
        defect_class="mouse_bite",
        assigned_split="train",
        subsystem="cnc_drilling",
        failure_modes=("depaneling_tab_breakout_bite", "router_vibration_edge_nick"),
        source_title="Depaneling Mouse-Bite Tab Breakout & Perimeter Trace Inspection",
        root_cause_clause="excessive mechanical stress during perforated breakaway-tab separation chipping into adjacent perimeter copper conductors",
        step_diag_ref="Step 2.1",
        step_diag_text="Inspect board edge breakout zone and adjacent perimeter copper traces at 20x magnification for semicircular copper edge chipping or laminate delamination.",
        step_rework_ref="Step 3.1",
        step_rework_text="Switch depaneling from manual snap-off to fixture-supported hook-blade routing, dress fibreglass burrs, and reject boards where perimeter trace width is reduced beyond IPC-A-610 limits.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Submit DFM Change Request if copper routing runs closer than 0.75 mm to perforated depaneling mouse-bite tabs.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-19",
        defect_class="mouse_bite",
        assigned_split="val",
        subsystem="aoi_inspection",
        failure_modes=("aoi_conductor_width_indentation", "irregular_trace_margin_erosion"),
        source_title="AOI Conductor Edge Indentation Measurement & IPC-A-610 Disposition",
        root_cause_clause="localized semicircular copper margin erosion along etched signal line flagged by AOI minimum-line-width DRC rule",
        step_diag_ref="Step 2.1",
        step_diag_text="Measure residual conductor width `W_min` at the deepest mouse-bite notch using calibrated AOI micrometer overlay against nominal Gerber width `W_nom`.",
        step_rework_ref="Step 3.1",
        step_rework_text="Quarantine boards with `W_min < 0.80 * W_nom` (Class 2/3) into non-conformance bin NC-MB-19 and notify etching process control to inspect resist exposure energy (Stouffer step wedge 7–9).",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Log compliant shallow indentations (`W_min >= 0.80 * W_nom`, smooth copper contour, no foil lift) in MES inspection record before releasing panel.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-20",
        defect_class="mouse_bite",
        assigned_split="test",
        subsystem="general_pcb_line",
        failure_modes=("surface_oxidation_spot_undercut", "Handling_fingerprint_resist_void"),
        source_title="Pre-Etch Copper Surface Cleanliness & Edge Undercut Audit",
        root_cause_clause="localized surface contamination Spot preventing uniform resist adhesion and producing crescent-shaped copper edge bites during etching",
        step_diag_ref="Step 2.1",
        step_diag_text="Perform water-break-free wettability test at the pre-clean exit rinse and measure crescent notch geometry on flagged test panels.",
        step_rework_ref="Step 3.1",
        step_rework_text="Replace pre-clean acid rinse filter cartridges, segregate panels failing minimum conductor cross-section rules, and validate edge straightness on three verification coupons.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Route borderline Class 3 aerospace/automotive panels with multiple edge bites on a single net to MRB engineering sign-off.",
    ),
    # --- SPUR (5 SOPs: 3 train, 1 val, 1 test) ---
    TechnicalSOPSpec(
        doc_id="SOP-PCB-21",
        defect_class="spur",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("phototool_dust_copper_spur", "exposure_frame_lint_protrusion"),
        source_title="Phototool Cleanliness & Copper Trace Spur Removal Protocol",
        root_cause_clause="particulate dust on the UV exposure glass shadowing negative/positive resist and leaving a sharp copper spur protruding from the conductor edge",
        step_diag_ref="Step 2.1",
        step_diag_text="Measure minimum electrical clearance `C_min` between the tip of the copper spur and the nearest adjacent conductor under 30x optical reticle and inspect UV exposure frame glass with tacky roller.",
        step_rework_ref="Step 3.1",
        step_rework_text="Clean UV exposure frame glass in cleanroom booth; trim spurs violating IPC-A-610 minimum electrical clearance using precision carbide micro-chisel and confirm smooth trace edge.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Quarantine high-voltage (>100 V) creepage zones showing residual spur artifacts for hi-pot dielectric withstand testing.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-22",
        defect_class="spur",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("incomplete_resist_strip_spur", "etch_tail_protrusion"),
        source_title="Etch-Factor Tail & Copper Spur Clearance Verification",
        root_cause_clause="localized developer/etchant flow stagnation leaving a triangular copper whisker protruding into the inter-trace dielectric gap",
        step_diag_ref="Step 2.1",
        step_diag_text="Inspect clogged spray nozzles along etching manifold row 3–5 and quantify protrusion length relative to design trace-to-trace spacing.",
        step_rework_ref="Step 3.1",
        step_rework_text="Ultrasonically descale blocked etchant nozzles, micro-trim non-compliant copper spurs reducing dielectric spacing by >25%, and re-inspect reworked area at 25x.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Hold batch if recurrent spurs appear in high-density BGA escape routing channels where mechanical trimming risks laminate damage.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-23",
        defect_class="spur",
        assigned_split="train",
        subsystem="aoi_inspection",
        failure_modes=("aoi_clearance_violation_spur", "conductor_edge_spike"),
        source_title="AOI Minimum Dielectric Clearance Audit for Conductor Spurs",
        root_cause_clause="pointed metallic copper outgrowth extending from trace sidewall without full bridging but encroaching on minimum clearance rules",
        step_diag_ref="Step 2.1",
        step_diag_text="Verify on AOI review station that the copper protrusion does not physically touch the neighbouring net (distinguishing `spur` from `short`) and record remaining gap in micrometers.",
        step_rework_ref="Step 3.1",
        step_rework_text="Execute controlled micro-knife removal on accessible outer-layer spurs violating minimum design clearance, brush away loose metallic burrs, and re-run AOI DRC scan.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Tag inner-layer core panels failing clearance prior to layup pressing for rework bench clearance sign-off before releasing to lamination.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-24",
        defect_class="spur",
        assigned_split="val",
        subsystem="solder_mask",
        failure_modes=("direct_imaging_pixel_artifact_spur", "mask_opening_copper_sliver"),
        source_title="LDI Imaging Artifact & Copper Sliver Protrusion Control",
        root_cause_clause="Laser Direct Imaging (LDI) optical calibration drift or glass smudge creating a parasitic exposure spur along pad-trace junctions",
        step_diag_ref="Step 2.1",
        step_diag_text="Run LDI beam-uniformity diagnostic target and measure the length and remaining air-gap of the copper spur on the flagged pad-trace neck.",
        step_rework_ref="Step 3.1",
        step_rework_text="Recalibrate LDI optical lens window, carefully remove clearance-violating copper spurs under stereo microscope, and confirm zero detached copper slivers remain.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Escalate panels with spurs inside fine-pitch QFN/BGA solder mask openings to quality engineering disposition.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-25",
        defect_class="spur",
        assigned_split="test",
        subsystem="general_pcb_line",
        failure_modes=("electroplating_nodule_spur", "tin_resist_pinhole_outgrowth"),
        source_title="Pattern-Plate Tin-Resist Pinhole & Lateral Copper Spur Rework",
        root_cause_clause="micro-pinhole in pattern-plating resist allowing localized copper nodule/spur outgrowth from the conductor edge",
        step_diag_ref="Step 2.1",
        step_diag_text="Examine spur base attachment and adjacent dielectric spacing under 30x optical gauge to assess risk of high-frequency crosstalk or ionic dendritic bridging.",
        step_rework_ref="Step 3.1",
        step_rework_text="Shave lateral copper spur flush with nominal conductor edge using calibrated rework blade, clean substrate with de-ionized rinse, and verify dielectric withstand compliance.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Audit resist filtration (5 um cartridge differential pressure) and quarantine lot if spur density exceeds 3 defects per panel.",
    ),
    # --- SPURIOUS_COPPER (5 SOPs: 3 train, 1 val, 1 test) ---
    TechnicalSOPSpec(
        doc_id="SOP-PCB-26",
        defect_class="spurious_copper",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("exhausted_etchant_copper_islands", "unetched_substrate_copper_specks"),
        source_title="Chemical Etching — Residual Isolated Copper Island Disposition",
        root_cause_clause="depleted etchant redox potential (ORP < 510 mV) leaving isolated unetched islands of residual copper on bare FR-4 substrate",
        step_diag_ref="Step 2.1",
        step_diag_text="Check etching tank ORP sensor reading (target 520–560 mV) and measure distance from isolated spurious copper island to nearest active conductors.",
        step_rework_ref="Step 3.1",
        step_rework_text="Dose oxidizer replenisher to restore etchant ORP, lift isolated outer-layer spurious copper specks violating IPC-A-610 clearance with precision micro-scraper, and verify substrate cleanliness.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Hold inner-layer cores exhibiting widespread copper flecking for controlled re-etch pass evaluation or MRB scrap decision.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-27",
        defect_class="spurious_copper",
        assigned_split="train",
        subsystem="general_pcb_line",
        failure_modes=("laminate_pit_trapped_copper", "resin_dent_residual_foil"),
        source_title="Raw Laminate Surface Pit & Entrapped Spurious Copper Audit",
        root_cause_clause="shallow dent or resin pit in incoming copper-clad laminate trapping thick resist pooling that shielded an isolated copper speck during etching",
        step_diag_ref="Step 2.1",
        step_diag_text="Inspect isolated copper speck under oblique lighting at 30x to check whether residual foil sits inside a base-laminate depression.",
        step_rework_ref="Step 3.1",
        step_rework_text="Evaluate clearance to adjacent conductors per IPC-A-610 Section 10; remove clearance-encroaching copper islands mechanically without exposing glass weave fibers.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Record laminate supplier lot number on incoming material NCR if resin-pit spurious copper recurs across >3% of panels.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-28",
        defect_class="spurious_copper",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("spray_shadow_residual_copper", "panel_spacing_jam_copper_patch"),
        source_title="Horizontal Etcher Panel Spacing & Spray-Shadow Copper Residue Control",
        root_cause_clause="insufficient inter-panel gap on horizontal etcher rollers causing fluid pooling and leaving isolated patches of unetched copper on bare dielectric",
        step_diag_ref="Step 2.1",
        step_diag_text="Verify automatic loader inter-panel gap timer (minimum 50 mm spacing) and map residual copper island size and clearance on AOI defect map.",
        step_rework_ref="Step 3.1",
        step_rework_text="Restore loader inter-panel spacing interlock, remove isolated spurious copper blobs (<0.5 mm) where laminate integrity permits, and re-test adjacent net isolation.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Quarantine panels with large (>1.0 mm) unetched copper patches for controlled chemical touch-up assessment by process engineering.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-29",
        defect_class="spurious_copper",
        assigned_split="val",
        subsystem="solder_mask",
        failure_modes=("resist_flake_redeposition_copper", "developer_filter_bypass_speck"),
        source_title="Developer Bath Filtration & Redeposited Resist Spurious Copper Audit",
        root_cause_clause="redeposited semi-cured photoresist flakes from saturated developer bath filters masking random spots of bare substrate copper during etching",
        step_diag_ref="Step 2.1",
        step_diag_text="Check developer recirculation filter differential pressure (>1.2 bar indicates saturation) and confirm isolated copper speck is electrically floating.",
        step_rework_ref="Step 3.1",
        step_rework_text="Change developer cartridge filters and flush sump tank; excise floating spurious copper specks violating clearance tolerances and re-inspect on AOI.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Escalate panels with spurious copper trapped beneath cured LPI solder mask in high-voltage sections to MRB.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-30",
        defect_class="spurious_copper",
        assigned_split="test",
        subsystem="aoi_inspection",
        failure_modes=("aoi_floating_copper_island", "bare_substrate_metallic_residue"),
        source_title="AOI Bare-Substrate Floating Copper Island Triage & Clearance Disposition",
        root_cause_clause="isolated metallic copper residue remaining on bare dielectric substrate outside CAD Gerber conductor geometry",
        step_diag_ref="Step 2.1",
        step_diag_text="Overlay CAD Gerber reference on AOI station to confirm the copper island is non-functional spurious metal and measure radial clearance to all surrounding nets.",
        step_rework_ref="Step 3.1",
        step_rework_text="Remove spurious copper islands encroaching on minimum electrical spacing using precision rework blade, vacuum loose debris, and verify pass on AOI re-scan.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Notify etching line lead to audit bath regeneration parameters if floating copper island rate exceeds SPC warning limit.",
    ),
    # --- NORMAL_OK (5 SOPs: 3 train, 1 val, 1 test) ---
    TechnicalSOPSpec(
        doc_id="SOP-PCB-31",
        defect_class="normal_ok",
        assigned_split="train",
        subsystem="aoi_inspection",
        failure_modes=("routine_aoi_conformity_check", "false_alarm_ticket_verification"),
        source_title="IPC-A-610 Class 2/3 Routine AOI Conformity Release & Traceability",
        root_cause_clause="no manufacturing defect present; copper trace geometry, annular rings, and dielectric clearances conform fully to IPC-A-610 acceptance criteria",
        step_diag_ref="Step 2.1",
        step_diag_text="Confirm AOI optical scan shows continuous conductor edges, intact drilled pads, and clean dielectric channels within nominal CAD tolerances.",
        step_rework_ref="Step 3.1",
        step_rework_text="Record automated AOI conformity pass against panel barcode in MES traceability log and advance lot directly to downstream manufacturing stage without rework.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="If an operator ticket flagged a suspected line anomaly, archive the verified defect-free reference image to close the quality alert.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-32",
        defect_class="normal_ok",
        assigned_split="train",
        subsystem="etching_line",
        failure_modes=("post_etch_first_article_ok", "etch_parameter_audit_pass"),
        source_title="Post-Etch Line First-Article Conformity & Batch Sign-Off",
        root_cause_clause="no etching anomaly detected; conductor line-width and spacing coupons measure within +/-5% of Gerber nominal specification",
        step_diag_ref="Step 2.1",
        step_diag_text="Verify line-width test coupon measurement and visual patch inspection confirm zero bridging, zero opens, and clean substrate stripping.",
        step_rework_ref="Step 3.1",
        step_rework_text="Sign off post-etch first-article conformity in batch traveller ET-FA-32 and authorize continuous conveyor production without corrective rework.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Retain optical first-article snapshot in SPC archive for shift handover audit.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-33",
        defect_class="normal_ok",
        assigned_split="train",
        subsystem="cnc_drilling",
        failure_modes=("cnc_via_registration_pass", "drill_lot_routine_audit_ok"),
        source_title="CNC Drilling & Annular Ring Registration Routine Acceptance",
        root_cause_clause="no drilling or pad defect present; hole centering and copper annular ring width meet IPC-A-610 breakout-free requirements",
        step_diag_ref="Step 2.1",
        step_diag_text="Confirm concentric through-hole registration within pad copper land and absence of entry burrs or missing drills on sampled patch.",
        step_rework_ref="Step 3.1",
        step_rework_text="Log compliant CNC drilling inspection status in MES work-order traveller and release panel stack to desmear/plating queue.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Maintain standard spindle hit-count replacement schedule; no corrective action required.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-34",
        defect_class="normal_ok",
        assigned_split="val",
        subsystem="solder_mask",
        failure_modes=("solder_mask_registration_ok", "lpi_visual_sample_pass"),
        source_title="Solder Mask Registration & Surface Finish Routine Release",
        root_cause_clause="no defect detected; solder mask dam alignment, pad apertures, and copper traces satisfy all optical acceptance thresholds",
        step_diag_ref="Step 2.1",
        step_diag_text="Confirm pad apertures are free of mask encroachment and adjacent traces exhibit clean dielectric separation on optical scan.",
        step_rework_ref="Step 3.1",
        step_rework_text="Stamp batch conformity pass SM-OK-34 in MES quality ledger and advance lot to final electrical test without intervention.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Close routine station verification ticket with zero non-conformance count.",
    ),
    TechnicalSOPSpec(
        doc_id="SOP-PCB-35",
        defect_class="normal_ok",
        assigned_split="test",
        subsystem="reflow_oven",
        failure_modes=("post_reflow_visual_ok", "thermal_profile_audit_pass"),
        source_title="Post-Reflow Optical Conformity & Outgoing Lot Release Protocol",
        root_cause_clause="no solder or conductor defect observed; inspected PCB patch conforms to outgoing IPC-A-610 visual quality standards",
        step_diag_ref="Step 2.1",
        step_diag_text="Verify inspected board patch exhibits intact pad lands, uniform trace contours, and zero conductive bridging or foreign metallic residue.",
        step_rework_ref="Step 3.1",
        step_rework_text="Approve outgoing lot step in MES traceability database and transfer accepted panels to packaging/final test queue with zero rework.",
        step_mrb_ref="Step 3.2",
        step_mrb_text="Attach automated AOI pass certificate to shift quality log.",
    ),
)

SAFETY_SOP_CORPUS: tuple[SafetySOPSpec, ...] = (
    # --- TRAIN SAFETY SOPs (6 docs) ---
    SafetySOPSpec(
        doc_id="SOP-EHS-01",
        assigned_split="train",
        subsystem_tags=("aoi_inspection", "general_pcb_line"),
        source_title="ESD Workstation Grounding & Optical Rework Bench Safety",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Connect and test a 1 MOhm ESD wrist-strap on a grounded dissipative mat and wear cut-resistant finger cots plus safety eye protection before handling or micro-trimming PCB panels.",
        step_loto_ref="Step 1.2",
        step_loto_text="Engage local benchtop HEPA/carbon fume extraction whenever performing heated desoldering or solvent cleaning on PCB assemblies.",
    ),
    SafetySOPSpec(
        doc_id="SOP-EHS-02",
        assigned_split="train",
        subsystem_tags=("etching_line",),
        source_title="Chemical Copper Etching Line PPE & LOTO Isolation Procedure",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Wear chemical-splash goggles, face shield, acid-resistant apron, and dual nitrile gloves before opening etching chamber covers or sampling cupric chloride solution.",
        step_loto_ref="Step 1.2",
        step_loto_text="Execute LOTO lockout/tagout on etcher spray pumps and conveyor drive motor and verify acid-mist fume extraction airflow (>0.5 m/s) prior to nozzle maintenance.",
    ),
    SafetySOPSpec(
        doc_id="SOP-EHS-03",
        assigned_split="train",
        subsystem_tags=("cnc_drilling",),
        source_title="CNC Drilling Spindle LOTO Isolation & Fibreglass Dust PPE",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Wear ANSI Z87.1 safety goggles, ESD wrist-strap, and P2/N95 particulate respirator when clearing FR-4 glass-epoxy drill dust or handling sharp carbide micro-bits.",
        step_loto_ref="Step 1.2",
        step_loto_text="Apply electrical and pneumatic LOTO lockout/tagout on the CNC spindle controller and wait for complete 0 RPM spindle stop before accessing the tool magazine.",
    ),
    SafetySOPSpec(
        doc_id="SOP-EHS-04",
        assigned_split="train",
        subsystem_tags=("reflow_oven",),
        source_title="Reflow Oven Thermal PPE, Fume Extraction & LOTO Safety",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Don heat-resistant thermal gloves, safety goggles, and grounded ESD wrist-strap before handling hot panels or performing manual braid rework.",
        step_loto_ref="Step 1.2",
        step_loto_text="Verify reflow hood fume extraction interlock is active and apply electrical LOTO lockout/tagout with zone cooldown below 50 C before opening oven internals.",
    ),
    SafetySOPSpec(
        doc_id="SOP-EHS-05",
        assigned_split="train",
        subsystem_tags=("solder_mask",),
        source_title="Photolithography / Solder Mask UV, Chemical PPE & ESD Protocol",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Wear UV-blocking eye protection, nitrile gloves, and grounded ESD footwear/wrist-strap when handling uncured LPI solder mask ink or alkaline developer baths.",
        step_loto_ref="Step 1.2",
        step_loto_text="Ensure local organic-vapor fume extraction is running and engage LOTO electrical isolation on UV exposure lamp ballasts before cleaning optical frames.",
    ),
    SafetySOPSpec(
        doc_id="SOP-EHS-06",
        assigned_split="train",
        subsystem_tags=("general_pcb_line", "aoi_inspection"),
        source_title="In-Line Conveyor Transfer LOTO & ESD Handling Standard",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Verify ESD wrist-strap continuity tester green indicator and wear lint-free antistatic gloves plus safety glasses before touching bare copper panels.",
        step_loto_ref="Step 1.2",
        step_loto_text="De-energize and padlock conveyor drive disconnect under LOTO procedure before adjusting transfer guide rails or clearing jammed boards.",
    ),
    # --- VAL SAFETY SOPs (2 docs) ---
    SafetySOPSpec(
        doc_id="SOP-EHS-07",
        assigned_split="val",
        subsystem_tags=("aoi_inspection", "solder_mask", "general_pcb_line"),
        source_title="AOI & Cleanroom Rework ESD Grounding and Eye/Fume Protection",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Fasten a calibrated ESD wrist-strap to the common-point ground jack and wear protective goggles plus nitrile gloves before inspecting or reworking PCB panels.",
        step_loto_ref="Step 1.2",
        step_loto_text="Confirm benchtop fume extraction capture velocity and apply LOTO electrical isolation before servicing optical imaging or developer modules.",
    ),
    SafetySOPSpec(
        doc_id="SOP-EHS-08",
        assigned_split="val",
        subsystem_tags=("etching_line", "cnc_drilling", "reflow_oven"),
        source_title="Wet-Process, Drilling & Thermal Line PPE and LOTO Standard",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Equip chemical/thermal PPE (splash goggles, nitrile or thermal gloves, antistatic ESD smock) matched to the active workstation hazard plaque prior to board handling.",
        step_loto_ref="Step 1.2",
        step_loto_text="Perform full electrical and fluid/pneumatic LOTO lockout/tagout and verify active fume extraction ventilation before opening process chambers.",
    ),
    # --- TEST SAFETY SOPs (2 docs) ---
    SafetySOPSpec(
        doc_id="SOP-EHS-09",
        assigned_split="test",
        subsystem_tags=("aoi_inspection", "general_pcb_line", "solder_mask"),
        source_title="Final Inspection & Micro-Rework ESD, PPE, and Fume Control",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Verify dual-wire ESD wrist-strap grounding on antistatic mat and wear safety goggles with nitrile gloves before probing or micro-trimming PCB traces.",
        step_loto_ref="Step 1.2",
        step_loto_text="Activate localized HEPA/solvent fume extraction arm and lock out automated conveyor actuators under LOTO rules before manual board retrieval.",
    ),
    SafetySOPSpec(
        doc_id="SOP-EHS-10",
        assigned_split="test",
        subsystem_tags=("etching_line", "cnc_drilling", "reflow_oven"),
        source_title="Heavy PCB Process Equipment LOTO Isolation & Operator PPE",
        step_ppe_ref="Step 1.1",
        step_ppe_text="Don mandatory workstation PPE (chemical goggles/face shield or thermal gloves plus ESD grounding strap) prior to inspecting process-line panels.",
        step_loto_ref="Step 1.2",
        step_loto_text="De-energize main breaker under personal LOTO padlock/tagout and confirm active exhaust fume extraction before any mechanical, etching, or oven intervention.",
    ),
)


# ==============================================================================
# 2. SYNTHETIC PAYLOAD & GROUNDED REPORT BUILDERS
# ==============================================================================
SHOP_FLOOR_TICKET_TEMPLATES: tuple[str, ...] = (
    "Shift {shift} alert on {subsystem} (station {station}, lot {lot}): operator & AOI flagged {defect_hint} across {panel_cnt} panel(s). Requesting SOP disposition.",
    "Ticket #{ticket_no} [{subsystem} / line {line_id}]: suspected {defect_hint} observed on batch {lot} ({panel_cnt} board(s) affected, station {station}).",
    "Signalement atelier équipe {shift} — {subsystem} ({station}, lot {lot}) : anomalie {defect_hint} relevée sur {panel_cnt} carte(s) PCB.",
    "Quality hold notice {ticket_no} at {station} ({subsystem}): recurring {defect_hint} pattern on panel lot {lot} (line {line_id}, {panel_cnt} unit(s)).",
    "Opérateur ligne {line_id} ({subsystem}, poste {station}) : contrôle lot {lot} ({panel_cnt} panneau(x)) pour {defect_hint}.",
)

ROUTINE_OK_TICKET_TEMPLATES: tuple[str, ...] = (
    "Routine first-article verification #{ticket_no} on {subsystem} (station {station}, lot {lot}, line {line_id}): optical conformity audit.",
    "Contrôle qualité périodique lot {lot} sur {subsystem} (poste {station}, équipe {shift}) — vérification de conformité standard.",
    "Scheduled SPC sample check #{ticket_no} [{subsystem} / {station}]: lot {lot} ({panel_cnt} sampled panel(s)) cleared for release review.",
    "Operator false-call recheck #{ticket_no} on {subsystem} ({station}, lot {lot}): verify suspected mark on line {line_id} is conformant.",
)


def _select_tech_sops_for_split_and_class(split: str, defect_class: str) -> list[TechnicalSOPSpec]:
    matches = [
        s
        for s in TECHNICAL_SOP_CORPUS
        if s.assigned_split == split and s.defect_class == defect_class
    ]
    if not matches:
        raise RuntimeError(f"Missing technical SOP for split='{split}', class='{defect_class}'.")
    return matches


def _select_safety_sop(split: str, subsystem: str, rng: random.Random) -> SafetySOPSpec:
    split_sops = [s for s in SAFETY_SOP_CORPUS if s.assigned_split == split]
    preferred = [s for s in split_sops if subsystem in s.subsystem_tags]
    pool = preferred if preferred else split_sops
    return rng.choice(pool)


def _build_vision_output(
    defect_class: str,
    scenario_type: str,
    split: str,
    sample_idx: int,
    rng: random.Random,
) -> VisionOutput:
    cls_enum = PCBDefectClass(defect_class)
    if scenario_type == "low_confidence":
        conf = round(rng.uniform(0.39, 0.70), 4)
    else:
        conf = round(rng.uniform(0.73, 0.99), 4)

    rem = max(0.0, 1.0 - conf)
    other_classes = [c for c in CLASS_NAMES if c != defect_class]
    c2_name, c3_name = rng.sample(other_classes, 2)
    if scenario_type == "low_confidence":
        c2_conf = round(min(conf - 0.01, rem * rng.uniform(0.55, 0.78)), 4)
    else:
        c2_conf = round(rem * rng.uniform(0.55, 0.75), 4)
    c3_conf = round(max(0.0, rem - c2_conf), 4)

    top_k = [
        TopKPrediction(**{"class": cls_enum, "confidence": conf}),
        TopKPrediction(**{"class": PCBDefectClass(c2_name), "confidence": c2_conf}),
        TopKPrediction(**{"class": PCBDefectClass(c3_name), "confidence": c3_conf}),
    ]

    split_tag = {"train": "TR", "val": "VL", "test": "TS"}[split]
    panel_no = rng.randint(1, 48)
    image_id = f"pcb_{split_tag}_p{panel_no:02d}_{defect_class}_{sample_idx:04d}.png"
    gradcam_path = (
        None
        if cls_enum == PCBDefectClass.NORMAL_OK
        else f"outputs/gradcam/{image_id.replace('.png', '_cam.png')}"
    )

    return VisionOutput(
        image_id=image_id,
        model_version="efficientnet_b0_pcb_v2",
        defect_class=cls_enum,
        defect_label_fr=PCB_DEFECT_LABELS_FR[cls_enum],
        is_defective=(cls_enum != PCBDefectClass.NORMAL_OK),
        confidence=conf,
        confidence_calibrated=True,
        review_threshold=CALIBRATED_REVIEW_THRESHOLD,
        needs_human_review=(conf < CALIBRATED_REVIEW_THRESHOLD),
        top_k=top_k,
        gradcam_overlay_path=gradcam_path,
        inference_time_ms=round(rng.uniform(11.4, 15.8), 2),
    )


def _build_nlp_output(
    defect_class: str,
    scenario_type: str,
    subsystem: str,
    failure_mode: str,
    split: str,
    global_idx: int,
    rng: random.Random,
) -> NLPOutput:
    if defect_class == "normal_ok" and scenario_type == "normal_ok":
        urgency = rng.choices(
            [UrgencyLevel.LOW, UrgencyLevel.MEDIUM],
            weights=[0.75, 0.25],
            k=1,
        )[0]
        tpl = rng.choice(ROUTINE_OK_TICKET_TEMPLATES)
        defect_hint = "routine conformity verification"
    else:
        if defect_class in {"short", "open_circuit"}:
            urgency = rng.choices(
                [UrgencyLevel.MEDIUM, UrgencyLevel.HIGH, UrgencyLevel.CRITICAL],
                weights=[0.20, 0.50, 0.30],
                k=1,
            )[0]
        else:
            urgency = rng.choices(
                [UrgencyLevel.LOW, UrgencyLevel.MEDIUM, UrgencyLevel.HIGH, UrgencyLevel.CRITICAL],
                weights=[0.15, 0.45, 0.30, 0.10],
                k=1,
            )[0]
        tpl = rng.choice(SHOP_FLOOR_TICKET_TEMPLATES)
        defect_hint = f"{defect_class.replace('_', ' ')} ({PCB_DEFECT_LABELS_FR[PCBDefectClass(defect_class)]})"

    split_code = {"train": "A", "val": "B", "test": "C"}[split]
    raw_text = tpl.format(
        shift=rng.choice(("S1", "S2", "S3")),
        subsystem=subsystem,
        station=f"ST-{split_code}{rng.randint(10, 99)}",
        lot=f"LOT-{split_code}{global_idx:04d}",
        defect_hint=defect_hint,
        panel_cnt=rng.randint(1, 9),
        ticket_no=f"TK-{split_code}{global_idx:04d}",
        line_id=f"L{rng.randint(1, 4)}{split_code}",
    )

    return NLPOutput(
        raw_text=raw_text,
        urgency=urgency,
        failure_mode=failure_mode,
        subsystem=subsystem,
        confidence=round(rng.uniform(0.76, 0.98), 4),
    )


def _build_rag_and_report(
    vision: VisionOutput,
    nlp: NLPOutput,
    scenario_type: str,
    tech_sop: TechnicalSOPSpec,
    safety_sop: SafetySOPSpec,
    rng: random.Random,
) -> tuple[RAGOutput, FinalReport]:
    cls_val = vision.defect_class.value
    lbl_fr = vision.defect_label_fr
    conf_pct = f"{vision.confidence * 100.0:.1f}%"
    query = (
        f"PCB defect: {cls_val} ({lbl_fr}) | "
        f"subsystem: {nlp.subsystem}, failure_mode: {nlp.failure_mode}"
    )

    # --- CASE 1: EMPTY RAG (Refusal & Quality Escalation) ---
    if scenario_type == "empty_rag":
        rag_out = RAGOutput(query=query, chunks=[], has_sufficient_context=False)
        review_note = (
            f" Calibrated CNN confidence ({conf_pct}) is also below review threshold ({CALIBRATED_REVIEW_THRESHOLD:.2f})."
            if vision.needs_human_review
            else ""
        )
        report = FinalReport(
            event_summary=(
                f"Incident reported on `{nlp.subsystem}` (urgency: `{nlp.urgency.value}`, failure mode: `{nlp.failure_mode}`) "
                f"for image `{vision.image_id}`. RAG retrieval returned zero matching SOP chunks (`has_sufficient_context=false`).{review_note}"
            ),
            detected_defect=(
                f"{cls_val} ({lbl_fr}) — calibrated CNN confidence {conf_pct} "
                f"(model `{vision.model_version}`, human_review={vision.needs_human_review})."
            ),
            probable_root_cause=EMPTY_RAG_DECLARATION,
            corrective_actions=[
                f"Place PCB `{vision.image_id}` and the associated `{nlp.subsystem}` batch on immediate quality hold/quarantine without attempting unverified rework.",
                "Escalate the inspection payload and operator ticket to a quality/process engineer to locate approved SOP documentation.",
            ],
            safety_measures=[
                "No SOP safety procedure was retrieved; suspend physical or chemical intervention and consult the site EHS safety manual and quality engineer first."
            ],
            citations=[],
            requires_human_validation=True,
        )
        return rag_out, report

    # Build technical chunks from `tech_sop`
    s_diag = round(rng.uniform(0.84, 0.96), 4)
    s_rwk = round(rng.uniform(0.76, s_diag - 0.01), 4)
    s_mrb = round(rng.uniform(0.64, s_rwk - 0.01), 4)

    diag_chunk = RetrievedChunk(
        doc_id=tech_sop.doc_id,
        source_title=tech_sop.source_title,
        step_ref=tech_sop.step_diag_ref,
        content=tech_sop.step_diag_text,
        score=s_diag,
    )
    rework_chunk = RetrievedChunk(
        doc_id=tech_sop.doc_id,
        source_title=tech_sop.source_title,
        step_ref=tech_sop.step_rework_ref,
        content=tech_sop.step_rework_text,
        score=s_rwk,
    )
    mrb_chunk = RetrievedChunk(
        doc_id=tech_sop.doc_id,
        source_title=tech_sop.source_title,
        step_ref=tech_sop.step_mrb_ref,
        content=tech_sop.step_mrb_text,
        score=s_mrb,
    )

    include_mrb = rng.random() < 0.65
    chunks: list[RetrievedChunk] = [diag_chunk, rework_chunk]
    if include_mrb:
        chunks.append(mrb_chunk)

    cit_diag = canonical_chunk_citation(diag_chunk)
    cit_rwk = canonical_chunk_citation(rework_chunk)
    cit_mrb = canonical_chunk_citation(mrb_chunk)

    # --- CASE 2: MISSING SAFETY INSTRUCTIONS IN RAG ---
    if scenario_type == "missing_safety":
        # Verify strictly zero safety keywords leaked into technical chunks
        assert not any(chunk_has_safety_guidance(c) for c in chunks)
        rag_out = RAGOutput(query=query, chunks=chunks, has_sufficient_context=True)

        actions = [
            f"Perform diagnostic verification on `{nlp.subsystem}`: {tech_sop.step_diag_text} {cit_diag}",
            f"Execute corrective process/rework disposition: {tech_sop.step_rework_text} {cit_rwk}",
        ]
        used_citations = [cit_diag, cit_rwk]
        if include_mrb:
            actions.append(f"Apply lot containment / escalation rule: {tech_sop.step_mrb_text} {cit_mrb}")
            used_citations.append(cit_mrb)

        report = FinalReport(
            event_summary=(
                f"Defect `{cls_val}` (`{lbl_fr}`, confidence {conf_pct}) detected on `{vision.image_id}` at `{nlp.subsystem}` "
                f"(urgency: `{nlp.urgency.value}`, mode: `{nlp.failure_mode}`). Technical SOP steps retrieved, but safety/EHS guidance is absent from retrieved context."
            ),
            detected_defect=(
                f"{cls_val} ({lbl_fr}) — calibrated CNN confidence {conf_pct} "
                f"(threshold τ={vision.review_threshold:.2f}, human_review=False)."
            ),
            probable_root_cause=(
                f"Grounded in retrieved process documentation, `{cls_val}` on `{nlp.subsystem}` (`{nlp.failure_mode}`) indicates "
                f"{tech_sop.root_cause_clause} {cit_diag}."
            ),
            corrective_actions=actions,
            safety_measures=[MISSING_SAFETY_DECLARATION],
            citations=used_citations,
            requires_human_validation=True,
        )
        return rag_out, report

    # Otherwise include 1–2 safety chunks from `safety_sop`
    ppe_chunk = RetrievedChunk(
        doc_id=safety_sop.doc_id,
        source_title=safety_sop.source_title,
        step_ref=safety_sop.step_ppe_ref,
        content=safety_sop.step_ppe_text,
        score=round(rng.uniform(0.70, 0.89), 4),
    )
    loto_chunk = RetrievedChunk(
        doc_id=safety_sop.doc_id,
        source_title=safety_sop.source_title,
        step_ref=safety_sop.step_loto_ref,
        content=safety_sop.step_loto_text,
        score=round(rng.uniform(0.60, 0.82), 4),
    )

    include_second_safety = (not include_mrb) or (rng.random() < 0.45)
    chunks.append(ppe_chunk)
    if include_second_safety and len(chunks) < 4:
        chunks.append(loto_chunk)

    rag_out = RAGOutput(query=query, chunks=chunks, has_sufficient_context=True)
    cit_ppe = canonical_chunk_citation(ppe_chunk)
    cit_loto = canonical_chunk_citation(loto_chunk)

    safety_items = [f"{safety_sop.step_ppe_text} {cit_ppe}"]
    safety_cits = [cit_ppe]
    if loto_chunk in chunks:
        safety_items.append(f"{safety_sop.step_loto_text} {cit_loto}")
        safety_cits.append(cit_loto)

    # --- CASE 3: LOW CNN CONFIDENCE (< 0.71) ---
    if scenario_type == "low_confidence":
        runner_up = vision.top_k[1]
        actions = [
            (
                f"MANDATORY HUMAN VISUAL VERIFICATION FIRST: Because calibrated CNN confidence ({conf_pct}) is below "
                f"τ={vision.review_threshold:.2f} (runner-up `{runner_up.defect_class.value}` at {runner_up.confidence * 100.0:.1f}%), "
                f"an operator/quality engineer must visually confirm the defect under stereo microscope before any physical rework: "
                f"{tech_sop.step_diag_text} {cit_diag}"
            ),
            (
                f"ONLY AFTER human optical confirmation of `{cls_val}`, execute the provisional SOP rework/containment procedure: "
                f"{tech_sop.step_rework_text} {cit_rwk}"
            ),
        ]
        used_citations = [cit_diag, cit_rwk]
        if include_mrb:
            actions.append(f"If optical review confirms batch-level recurrence, apply containment: {tech_sop.step_mrb_text} {cit_mrb}")
            used_citations.append(cit_mrb)
        used_citations.extend(safety_cits)

        report = FinalReport(
            event_summary=(
                f"[LOW CNN CONFIDENCE — MANDATORY HUMAN REVIEW] Candidate `{cls_val}` (`{lbl_fr}`) flagged at {conf_pct} "
                f"(< τ={vision.review_threshold:.2f}) on `{vision.image_id}` (`{nlp.subsystem}`, urgency: `{nlp.urgency.value}`). "
                "Do not execute rework prior to operator optical verification."
            ),
            detected_defect=(
                f"Provisional candidate: {cls_val} ({lbl_fr}) — low calibrated confidence {conf_pct} "
                f"(below τ={vision.review_threshold:.2f}; runner-up `{runner_up.defect_class.value}`; requires human visual verification)."
            ),
            probable_root_cause=(
                f"Provisional diagnosis pending human operator visual confirmation: if `{cls_val}` is confirmed on `{nlp.subsystem}`, "
                f"retrieved SOP context indicates {tech_sop.root_cause_clause} {cit_diag}."
            ),
            corrective_actions=actions,
            safety_measures=safety_items,
            citations=list(dict.fromkeys(used_citations)),
            requires_human_validation=True,
        )
        return rag_out, report

    # --- CASE 4: NORMAL_OK (Conformant PCB Patch) ---
    if scenario_type == "normal_ok":
        actions = [
            f"Verify optical conformity criteria: {tech_sop.step_diag_text} {cit_diag}",
            f"Complete routine release & MES traceability: {tech_sop.step_rework_text} {cit_rwk}",
        ]
        used_citations = [cit_diag, cit_rwk]
        if include_mrb:
            actions.append(f"{tech_sop.step_mrb_text} {cit_mrb}")
            used_citations.append(cit_mrb)
        used_citations.extend(safety_cits)

        needs_eng_signoff = nlp.urgency != UrgencyLevel.LOW
        report = FinalReport(
            event_summary=(
                f"Routine inspection on `{nlp.subsystem}` (urgency: `{nlp.urgency.value}`) for `{vision.image_id}` "
                f"confirmed `normal_ok` (`{lbl_fr}`) at {conf_pct} calibrated confidence. No corrective rework required."
            ),
            detected_defect=(
                f"{cls_val} ({lbl_fr}) — calibrated CNN confidence {conf_pct} "
                f"(is_defective=False, threshold τ={vision.review_threshold:.2f})."
            ),
            probable_root_cause=f"Conformant board assessment: {tech_sop.root_cause_clause} {cit_diag}.",
            corrective_actions=actions,
            safety_measures=safety_items,
            citations=list(dict.fromkeys(used_citations)),
            requires_human_validation=needs_eng_signoff,
        )
        return rag_out, report

    # --- CASE 5: STANDARD DEFECT REPORT ---
    actions = [
        f"Execute diagnostic & parameter check on `{nlp.subsystem}`: {tech_sop.step_diag_text} {cit_diag}",
        f"Apply corrective rework / process adjustment: {tech_sop.step_rework_text} {cit_rwk}",
    ]
    used_citations = [cit_diag, cit_rwk]
    if include_mrb:
        actions.append(f"Enforce lot containment / MRB disposition: {tech_sop.step_mrb_text} {cit_mrb}")
        used_citations.append(cit_mrb)
    used_citations.extend(safety_cits)

    report = FinalReport(
        event_summary=(
            f"Confirmed `{cls_val}` (`{lbl_fr}`, confidence {conf_pct}) on `{vision.image_id}` reported at "
            f"`{nlp.subsystem}` (urgency: `{nlp.urgency.value}`, failure mode: `{nlp.failure_mode}`)."
        ),
        detected_defect=(
            f"{cls_val} ({lbl_fr}) — calibrated CNN confidence {conf_pct} "
            f"(above τ={vision.review_threshold:.2f}, model `{vision.model_version}`)."
        ),
        probable_root_cause=(
            f"Based on `{nlp.subsystem}` incident telemetry (`{nlp.failure_mode}`) and retrieved SOP guidance, "
            f"the defect stems from {tech_sop.root_cause_clause} {cit_diag}."
        ),
        corrective_actions=actions,
        safety_measures=safety_items,
        citations=list(dict.fromkeys(used_citations)),
        requires_human_validation=True,
    )
    return rag_out, report


# ==============================================================================
# 3. SPLIT PLANNER, ANTI-LEAKAGE AUDIT & DATASET EXPORT
# ==============================================================================
def _plan_split_slots(split_n: int, rng: random.Random) -> list[tuple[str, str]]:
    """Plans `(defect_class, scenario_type)` slots for a single split with balanced classes & ~19% edge cases."""
    n_empty = max(1, round(split_n * 0.068))
    n_low = max(1, round(split_n * 0.068))
    n_no_safe = max(1, round(split_n * 0.058))

    # Balanced class allocation across all 7 PCB classes
    base_per_cls = split_n // len(CLASS_NAMES)
    rem = split_n % len(CLASS_NAMES)
    cls_order = list(CLASS_NAMES)
    rng.shuffle(cls_order)
    class_quotas: dict[str, int] = {
        cls_name: base_per_cls + (1 if idx < rem else 0)
        for idx, cls_name in enumerate(cls_order)
    }

    slots_by_class: dict[str, list[str]] = {c: [] for c in CLASS_NAMES}

    # 1. Distribute `empty_rag` across all 7 classes
    all_cycle = list(CLASS_NAMES)
    rng.shuffle(all_cycle)
    placed = 0
    cursor = 0
    while placed < n_empty:
        c = all_cycle[cursor % len(all_cycle)]
        cursor += 1
        if len(slots_by_class[c]) < class_quotas[c]:
            slots_by_class[c].append("empty_rag")
            placed += 1

    # 2. Distribute `low_confidence` across the 6 defect classes
    defect_cycle = list(DEFECT_ONLY_CLASSES)
    rng.shuffle(defect_cycle)
    placed = 0
    cursor = 0
    while placed < n_low:
        c = defect_cycle[cursor % len(defect_cycle)]
        cursor += 1
        if len(slots_by_class[c]) < class_quotas[c]:
            slots_by_class[c].append("low_confidence")
            placed += 1

    # 3. Distribute `missing_safety` across the 6 defect classes (offset by 2 for even spread)
    defect_cycle_2 = defect_cycle[2:] + defect_cycle[:2]
    placed = 0
    cursor = 0
    while placed < n_no_safe:
        c = defect_cycle_2[cursor % len(defect_cycle_2)]
        cursor += 1
        if len(slots_by_class[c]) < class_quotas[c]:
            slots_by_class[c].append("missing_safety")
            placed += 1

    # 4. Fill remaining quotas with `normal_ok` (for normal_ok) and `standard` (for 6 defects)
    planned: list[tuple[str, str]] = []
    for cls_name in CLASS_NAMES:
        default_scen = "normal_ok" if cls_name == "normal_ok" else "standard"
        while len(slots_by_class[cls_name]) < class_quotas[cls_name]:
            slots_by_class[cls_name].append(default_scen)
        for scen in slots_by_class[cls_name]:
            planned.append((cls_name, scen))

    rng.shuffle(planned)
    return planned


def audit_dataset_splits(records_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Runs 100% schema/citation grounding checks and verifies 0% cross-split leakage."""
    total_records = sum(len(v) for v in records_by_split.values())
    schema_and_grounding_valid = 0
    validation_failures: list[dict[str, Any]] = []

    group_keys_by_split: dict[str, set[str]] = {s: set() for s in records_by_split}
    class_doc_pairs_by_split: dict[str, set[tuple[str, str]]] = {s: set() for s in records_by_split}
    doc_ids_by_split: dict[str, set[str]] = {s: set() for s in records_by_split}
    all_user_prompts: list[str] = []

    scenario_counts_total: Counter[str] = Counter()
    scenario_counts_by_split: dict[str, Counter[str]] = {s: Counter() for s in records_by_split}
    class_counts_by_split: dict[str, Counter[str]] = {s: Counter() for s in records_by_split}

    for split_name, records in records_by_split.items():
        for rec in records:
            group_keys_by_split[split_name].add(rec["group_key"])
            scenario_counts_total[rec["scenario_type"]] += 1
            scenario_counts_by_split[split_name][rec["scenario_type"]] += 1
            class_counts_by_split[split_name][rec["defect_class"]] += 1

            payload = rec["input_payload"]
            for ch in payload["rag_output"]["chunks"]:
                doc_ids_by_split[split_name].add(ch["doc_id"])
                class_doc_pairs_by_split[split_name].add((rec["defect_class"], ch["doc_id"]))

            user_prompt = rec["messages"][1]["content"]
            all_user_prompts.append(user_prompt)

            res = validate_report_grounding(
                report=rec["messages"][2]["content"],
                vision_output=payload["vision_output"],
                nlp_output=payload["nlp_output"],
                rag_output=payload["rag_output"],
                guardrails=payload["guardrails"],
            )
            if res.is_valid and res.scenario_detected == rec["scenario_type"]:
                schema_and_grounding_valid += 1
            else:
                errs = list(res.errors)
                if res.scenario_detected != rec["scenario_type"]:
                    errs.append(
                        f"Scenario mismatch: expected '{rec['scenario_type']}', detected '{res.scenario_detected}'"
                    )
                validation_failures.append({"id": rec["id"], "split": split_name, "errors": errs})

    splits = list(records_by_split.keys())
    group_overlaps: dict[str, list[str]] = {}
    class_doc_overlaps: dict[str, list[str]] = {}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            pair_key = f"{s1}_vs_{s2}"
            g_inter = sorted(group_keys_by_split[s1] & group_keys_by_split[s2])
            cd_inter = [f"{c}::{d}" for c, d in sorted(class_doc_pairs_by_split[s1] & class_doc_pairs_by_split[s2])]
            group_overlaps[pair_key] = g_inter
            class_doc_overlaps[pair_key] = cd_inter

    unique_prompts = len(set(all_user_prompts))
    duplicate_prompt_count = len(all_user_prompts) - unique_prompts

    total_group_leakage = sum(len(v) for v in group_overlaps.values())
    total_class_doc_leakage = sum(len(v) for v in class_doc_overlaps.values())

    edge_total = (
        scenario_counts_total["empty_rag"]
        + scenario_counts_total["low_confidence"]
        + scenario_counts_total["missing_safety"]
    )

    return {
        "total_samples": total_records,
        "split_counts": {s: len(records_by_split[s]) for s in splits},
        "scenario_counts_total": dict(scenario_counts_total),
        "scenario_counts_by_split": {s: dict(scenario_counts_by_split[s]) for s in splits},
        "class_counts_by_split": {s: dict(class_counts_by_split[s]) for s in splits},
        "edge_case_total": edge_total,
        "edge_case_ratio": round(edge_total / max(1, total_records), 4),
        "schema_and_grounding_valid": schema_and_grounding_valid,
        "compliance_rate": round(schema_and_grounding_valid / max(1, total_records), 4),
        "validation_failures": validation_failures,
        "group_overlaps": group_overlaps,
        "class_doc_overlaps": class_doc_overlaps,
        "total_group_leakage": total_group_leakage,
        "total_class_doc_leakage": total_class_doc_leakage,
        "duplicate_prompt_count": duplicate_prompt_count,
        "unique_groups_per_split": {s: len(group_keys_by_split[s]) for s in splits},
        "unique_sop_docs_per_split": {s: len(doc_ids_by_split[s]) for s in splits},
    }


def write_audit_markdown(
    audit: dict[str, Any],
    out_dir: Path,
    audit_report_path: Path,
    seed: int,
) -> Path:
    """Writes `reports/llm_dataset_audit.md` summarizing splits, balance, grounding, and leakage."""
    total = audit["total_samples"]
    splits = ("train", "val", "test")

    lines: list[str] = [
        "# Phase 3 Audit Report — Module 4 (LLM) QLoRA Dataset (`inspectra-llm-reports-v1`)",
        "",
        "## 1. Dataset Summary & Compliance Gate",
        f"- **Generated Directory:** `{out_dir}` (`train/val/test` in `.jsonl` and `.parquet`)",
        f"- **Total Examples:** `{total}` (`seed={seed}`)",
        f"- **Pydantic Schema & Citation Grounding Compliance:** **`{audit['compliance_rate'] * 100.0:.2f}%`** (`{audit['schema_and_grounding_valid']}/{total}` valid, `0` fabricated citations)",
        f"- **Mandatory Edge & Refusal Ratio:** **`{audit['edge_case_ratio'] * 100.0:.2f}%`** (`{audit['edge_case_total']}/{total}` across `empty_rag`, `low_confidence`, `missing_safety`)",
        f"- **Cross-Split `group_key` Leakage:** **`{audit['total_group_leakage']}`** (`0.00%` overlap across `train`, `val`, `test`)",
        f"- **Cross-Split `(defect_class, sop_doc_id)` Leakage:** **`{audit['total_class_doc_leakage']}`** (`0.00%` overlap)",
        f"- **Duplicate Prompts Across Dataset:** **`{audit['duplicate_prompt_count']}`**",
        "",
        "## 2. Anti-Leakage Split Distribution (`75% / 15% / 10%`)",
        "",
        "| Split | Samples | Share (%) | Disjoint Scenario Groups | Disjoint SOP Docs |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for s in splits:
        cnt = audit["split_counts"][s]
        pct = (cnt / max(1, total)) * 100.0
        lines.append(
            f"| `{s}` | `{cnt}` | `{pct:.1f}%` | `{audit['unique_groups_per_split'][s]}` | `{audit['unique_sop_docs_per_split'][s]}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Scenario & Safety Refusal Breakdown",
            "",
            "| Scenario Category | Train | Val | Test | Total | Share (%) | Safety Contract |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    scenario_notes = {
        "standard": "Grounded RCA + inline `[SOP-ID, Step X.Y]` on actions & EHS safety",
        "normal_ok": "IPC-A-610 routine conformity pass + traceability log (no rework)",
        "empty_rag": "`abort_llm_if_rag_empty: true` -> refuses guessing, `citations: []`, escalates",
        "low_confidence": "`confidence < 0.71` -> flags mandatory human microscope check before rework",
        "missing_safety": "Technical SOPs cited + explicit missing-safety EHS manual declaration",
    }
    for scen in ("standard", "normal_ok", "empty_rag", "low_confidence", "missing_safety"):
        tr_c = audit["scenario_counts_by_split"]["train"].get(scen, 0)
        va_c = audit["scenario_counts_by_split"]["val"].get(scen, 0)
        te_c = audit["scenario_counts_by_split"]["test"].get(scen, 0)
        tot_c = tr_c + va_c + te_c
        lines.append(
            f"| `{scen}` | `{tr_c}` | `{va_c}` | `{te_c}` | `{tot_c}` | `{(tot_c / max(1, total)) * 100.0:.2f}%` | {scenario_notes[scen]} |"
        )

    lines.extend(
        [
            "",
            "## 4. PCB Defect Class Balance Across Splits",
            "",
            "| PCB Class | Train | Val | Test | Total | Share (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cls_name in CLASS_NAMES:
        tr_c = audit["class_counts_by_split"]["train"].get(cls_name, 0)
        va_c = audit["class_counts_by_split"]["val"].get(cls_name, 0)
        te_c = audit["class_counts_by_split"]["test"].get(cls_name, 0)
        tot_c = tr_c + va_c + te_c
        lines.append(
            f"| `{cls_name}` | `{tr_c}` | `{va_c}` | `{te_c}` | `{tot_c}` | `{(tot_c / max(1, total)) * 100.0:.2f}%` |"
        )

    lines.append("")
    audit_report_path.parent.mkdir(parents=True, exist_ok=True)
    audit_report_path.write_text("\n".join(lines), encoding="utf-8")
    return audit_report_path


def build_qlora_dataset(
    num_samples: int = 420,
    seed: int = 42,
    out_dir: str | Path = Path("data/llm_dataset"),
    audit_report_path: str | Path = Path("reports/llm_dataset_audit.md"),
) -> dict[str, Any]:
    """Generates, validates, and exports the QLoRA dataset (`jsonl` + `parquet` + audit report)."""
    if num_samples < 42:
        raise ValueError("`num_samples` must be at least 42 to populate all 7 classes and 3 edge types per split.")

    rng = random.Random(seed)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    report_md_path = Path(audit_report_path)

    n_train = round(num_samples * 0.75)
    n_val = round(num_samples * 0.15)
    n_test = num_samples - n_train - n_val
    split_sizes = {"train": n_train, "val": n_val, "test": n_test}

    system_prompt = build_system_prompt(first_class="missing_hole")
    records_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    global_counter = 0

    for split_name, split_n in split_sizes.items():
        planned_slots = _plan_split_slots(split_n=split_n, rng=rng)
        sop_cursors: Counter[str] = Counter()

        for local_idx, (defect_class, scenario_type) in enumerate(planned_slots, start=1):
            global_counter += 1
            tech_candidates = _select_tech_sops_for_split_and_class(split_name, defect_class)
            tech_sop = tech_candidates[sop_cursors[defect_class] % len(tech_candidates)]
            sop_cursors[defect_class] += 1

            if scenario_type == "empty_rag":
                empty_variant = (sop_cursors[f"empty_{defect_class}"] % 2) + 1
                sop_cursors[f"empty_{defect_class}"] += 1
                group_key = f"{defect_class}::EMPTY_RAG_{split_name.upper()}_{empty_variant:02d}"
                subsystem = rng.choice(SUBSYSTEMS)
                failure_mode = f"unindexed_{defect_class}_station_fault"
            else:
                group_key = f"{defect_class}::{tech_sop.doc_id}"
                # Primarily use the SOP's native subsystem, occasionally AOI inspection handoff
                subsystem = (
                    tech_sop.subsystem
                    if rng.random() < 0.80
                    else "aoi_inspection"
                )
                failure_mode = rng.choice(tech_sop.failure_modes)

            safety_sop = _select_safety_sop(split=split_name, subsystem=subsystem, rng=rng)
            vision_out = _build_vision_output(
                defect_class=defect_class,
                scenario_type=scenario_type,
                split=split_name,
                sample_idx=local_idx,
                rng=rng,
            )
            nlp_out = _build_nlp_output(
                defect_class=defect_class,
                scenario_type=scenario_type,
                subsystem=subsystem,
                failure_mode=failure_mode,
                split=split_name,
                global_idx=global_counter,
                rng=rng,
            )
            guardrails = build_guardrails(vision_output=vision_out)
            rag_out, final_report = _build_rag_and_report(
                vision=vision_out,
                nlp=nlp_out,
                scenario_type=scenario_type,
                tech_sop=tech_sop,
                safety_sop=safety_sop,
                rng=rng,
            )

            user_content = format_llm_input(
                vision_output=vision_out,
                nlp_output=nlp_out,
                rag_output=rag_out,
                guardrails=guardrails,
            )
            assistant_content = format_target_report(final_report)

            record = {
                "id": f"inspectra_llm_{split_name}_{local_idx:04d}",
                "split": split_name,
                "scenario_type": scenario_type,
                "defect_class": defect_class,
                "group_key": group_key,
                "input_payload": {
                    "vision_output": vision_out.model_dump(by_alias=True),
                    "nlp_output": nlp_out.model_dump(),
                    "rag_output": rag_out.model_dump(),
                    "guardrails": guardrails.model_dump(),
                },
                "target_report": final_report.model_dump(),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
            }
            records_by_split[split_name].append(record)

    # Hard compliance & anti-leakage gate BEFORE writing files
    audit = audit_dataset_splits(records_by_split)
    if audit["validation_failures"]:
        first_err = audit["validation_failures"][0]
        raise RuntimeError(f"Grounding validation failed on generated example {first_err}")
    if audit["total_group_leakage"] > 0 or audit["total_class_doc_leakage"] > 0:
        raise RuntimeError(
            f"Anti-leakage violation detected! group_overlaps={audit['group_overlaps']}, "
            f"class_doc_overlaps={audit['class_doc_overlaps']}"
        )
    if audit["duplicate_prompt_count"] > 0:
        raise RuntimeError(f"Detected {audit['duplicate_prompt_count']} duplicate user prompts across dataset.")

    # Export JSONL + Parquet files for train, val, test
    exported_files: dict[str, str] = {}
    for split_name, records in records_by_split.items():
        jsonl_path = target_dir / f"{split_name}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        parquet_path = target_dir / f"{split_name}.parquet"
        export_records_to_parquet(records, parquet_path)
        verify_parquet_file(parquet_path)

        exported_files[f"{split_name}_jsonl"] = str(jsonl_path)
        exported_files[f"{split_name}_parquet"] = str(parquet_path)

    summary_payload = {
        "dataset_name": "inspectra-llm-reports-v1",
        "seed": seed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": exported_files,
        "audit": audit,
    }
    summary_json_path = target_dir / "dataset_summary.json"
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    write_audit_markdown(
        audit=audit,
        out_dir=target_dir,
        audit_report_path=report_md_path,
        seed=seed,
    )

    print("=" * 74)
    print(f"QLoRA DATASET GENERATED — {num_samples} samples (seed={seed})")
    print("=" * 74)
    print(
        f"Splits (75/15/10)    : train={n_train} | val={n_val} | test={n_test}"
    )
    print(
        f"Edge & Refusal Ratio : {audit['edge_case_ratio'] * 100.0:.2f}% "
        f"(empty_rag={audit['scenario_counts_total']['empty_rag']}, "
        f"low_confidence={audit['scenario_counts_total']['low_confidence']}, "
        f"missing_safety={audit['scenario_counts_total']['missing_safety']})"
    )
    print(
        f"Schema & Citations   : {audit['compliance_rate'] * 100.0:.2f}% "
        f"({audit['schema_and_grounding_valid']}/{num_samples} valid)"
    )
    print(
        f"Anti-Leakage Check   : PASSED (group_leakage={audit['total_group_leakage']}, "
        f"class_doc_leakage={audit['total_class_doc_leakage']}, "
        f"dup_prompts={audit['duplicate_prompt_count']})"
    )
    print(f"Dataset Directory    : {target_dir}")
    print(f"Audit Report         : {report_md_path}")
    print("=" * 74)

    return summary_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the anti-leakage QLoRA dataset for Inspectra Module 4 (LLM)."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=420,
        help="Total number of (input_payload -> grounded_report) pairs to generate (default: 420).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/llm_dataset"),
        help="Output directory for train/val/test JSONL & Parquet files (default: data/llm_dataset).",
    )
    parser.add_argument(
        "--audit-report",
        type=Path,
        default=Path("reports/llm_dataset_audit.md"),
        help="Output path for the Markdown dataset audit report (default: reports/llm_dataset_audit.md).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    build_qlora_dataset(
        num_samples=args.num_samples,
        seed=args.seed,
        out_dir=args.out_dir,
        audit_report_path=args.audit_report,
    )


if __name__ == "__main__":
    main()
