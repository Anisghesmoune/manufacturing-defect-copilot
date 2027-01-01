# Phase 3 Audit Report — Module 4 (LLM) QLoRA Dataset (`inspectra-llm-reports-v1`)

## 1. Dataset Summary & Compliance Gate
- **Generated Directory:** `data/llm_dataset` (`train/val/test` in `.jsonl` and `.parquet`)
- **Total Examples:** `420` (`seed=42`)
- **Pydantic Schema & Citation Grounding Compliance:** **`100.00%`** (`420/420` valid, `0` fabricated citations)
- **Mandatory Edge & Refusal Ratio:** **`19.05%`** (`80/420` across `empty_rag`, `low_confidence`, `missing_safety`)
- **Cross-Split `group_key` Leakage:** **`0`** (`0.00%` overlap across `train`, `val`, `test`)
- **Cross-Split `(defect_class, sop_doc_id)` Leakage:** **`0`** (`0.00%` overlap)
- **Duplicate Prompts Across Dataset:** **`0`**

## 2. Anti-Leakage Split Distribution (`75% / 15% / 10%`)

| Split | Samples | Share (%) | Disjoint Scenario Groups | Disjoint SOP Docs |
| :--- | :---: | :---: | :---: | :---: |
| `train` | `315` | `75.0%` | `35` | `27` |
| `val` | `63` | `15.0%` | `11` | `9` |
| `test` | `42` | `10.0%` | `10` | `9` |

## 3. Scenario & Safety Refusal Breakdown

| Scenario Category | Train | Val | Test | Total | Share (%) | Safety Contract |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `standard` | `213` | `43` | `29` | `285` | `67.86%` | Grounded RCA + inline `[SOP-ID, Step X.Y]` on actions & EHS safety |
| `normal_ok` | `42` | `8` | `5` | `55` | `13.10%` | IPC-A-610 routine conformity pass + traceability log (no rework) |
| `empty_rag` | `21` | `4` | `3` | `28` | `6.67%` | `abort_llm_if_rag_empty: true` -> refuses guessing, `citations: []`, escalates |
| `low_confidence` | `21` | `4` | `3` | `28` | `6.67%` | `confidence < 0.71` -> flags mandatory human microscope check before rework |
| `missing_safety` | `18` | `4` | `2` | `24` | `5.71%` | Technical SOPs cited + explicit missing-safety EHS manual declaration |

## 4. PCB Defect Class Balance Across Splits

| PCB Class | Train | Val | Test | Total | Share (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `missing_hole` | `45` | `9` | `6` | `60` | `14.29%` |
| `mouse_bite` | `45` | `9` | `6` | `60` | `14.29%` |
| `normal_ok` | `45` | `9` | `6` | `60` | `14.29%` |
| `open_circuit` | `45` | `9` | `6` | `60` | `14.29%` |
| `short` | `45` | `9` | `6` | `60` | `14.29%` |
| `spur` | `45` | `9` | `6` | `60` | `14.29%` |
| `spurious_copper` | `45` | `9` | `6` | `60` | `14.29%` |
