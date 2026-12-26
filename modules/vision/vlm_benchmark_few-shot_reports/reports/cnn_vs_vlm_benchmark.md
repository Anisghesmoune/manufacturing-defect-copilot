# Phase 2 Benchmark — Specialized CNN vs. General-Purpose VLM (PCB Inspection)

## 1. Benchmark Scope & Reproducibility
- **Dataset:** `inspectra/inspectra-pcb-patches-v1` (`test` split — strict anti-leakage grouping by template board)
- **Evaluated Samples:** `776` patches (`224×224` RGB, 7 classes: 6 PCB defects + `normal_ok`)
- **Evaluated VLM:** `Qwen/Qwen3-VL-4B-Instruct` (`mode=few-shot`, `dtype=float16`, `seed=42`)
- **Hardware Device:** `Tesla T4` (Peak VRAM: `5.24 GB` / `5360 MB`)

## 2. Head-to-Head Comparison (Same PCB Test Split)

| Model | Architecture & Deployment | Test Macro F1 ↑ | Test ECE ↓ | Avg Latency ↓ | Peak GPU VRAM ↓ | JSON Parse Failure ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline V0** | Frozen ResNet18 + LogisticRegression | `68.91%` | `0.1118` | — | — | `0.00%` (native) |
| **EfficientNet-B0 v2** | EfficientNet-B0 v2 (T=0.64, τ=0.71) — ONNX Runtime CPU (15.3 MB, no PyTorch) | **`98.06%`** | **`0.0105`** | **`~13 ms/img`** *(CPU)* | **`0.00 GB`** *(CPU)* | **`0.00%`** *(native)* |
| **Qwen3-VL-4B-Instruct** *(few-shot)* | Hugging Face VLM (`float16`) | `9.66%` | `0.8135` | `2373.8 ms/img` | `5.24 GB` | `0.00%` |

## 3. VLM Per-Class Breakdown (`test`)

| PCB Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `missing_hole` | `0.7143` | `0.0901` | `0.1600` | `111` |
| `mouse_bite` | `0.6316` | `0.1071` | `0.1832` | `112` |
| `normal_ok` | `0.1514` | `1.0000` | `0.2630` | `111` |
| `open_circuit` | `0.0000` | `0.0000` | `0.0000` | `109` |
| `short` | `0.0000` | `0.0000` | `0.0000` | `114` |
| `spur` | `0.8000` | `0.0367` | `0.0702` | `109` |
| `spurious_copper` | `0.0000` | `0.0000` | `0.0000` | `110` |

## 4. Visual Artifacts
- Head-to-head chart: [`cnn_vs_vlm_comparison.png`](cnn_vs_vlm_comparison.png)
- VLM 7×7 confusion matrix: [`vlm_confusion_matrix.png`](vlm_confusion_matrix.png)
- Raw machine-readable metrics: [`vlm_benchmark_metrics.json`](vlm_benchmark_metrics.json)

## 5. Engineering Conclusion
On the anti-leakage PCB test split, our domain-specialized **EfficientNet-B0 v2** outperforms `Qwen3-VL-4B-Instruct` (few-shot) by **+88.40 percentage points** in Macro F1 (`98.06%` vs. `9.66%`), achieves **77.5× lower calibration error** (`ECE = 0.0105` vs. `0.8135`), enabling reliable confidence thresholding (`τ = 0.71`) for selective human review, and runs **182.6× faster** (`~13 ms/image` on CPU via a `15.3 MB` ONNX graph vs. `2373.8 ms/image` requiring `5.24 GB` GPU VRAM) with **0% schema parse risk** (vs. `0.00%` VLM JSON parse failures). General-purpose VLMs struggle with fine-grained sub-millimeter copper topology distinctions (such as `spur` vs. `short` or `mouse_bite` vs. `open_circuit`) and verbalized confidence calibration without task-specific fine-tuning. This quantitatively validates Inspectra's modular architecture: deploy the lightweight calibrated ONNX CNN on the factory edge for deterministic, real-time Stage-1 defect detection, and reserve compact language models downstream (Stage 4) for SOP-grounded root-cause and safety report synthesis.
