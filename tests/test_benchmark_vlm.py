"""Fast CPU-only unit tests for Phase 2 VLM vs. CNN benchmark (`modules/vision/benchmark_vlm.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from modules.vision.benchmark_vlm import (
    DEFAULT_MODEL_ID,
    SampleRecord,
    build_vlm_messages,
    compute_classification_metrics,
    compute_vlm_ece,
    parse_args,
    parse_vlm_json_response,
    predictions_to_prob_matrix,
    run_benchmark,
    summarize_split_predictions,
)
from modules.vision.src.data.dataset import CLASS_NAMES, CLASS_TO_IDX
from modules.vision.src.train_baseline import compute_ece


def test_parse_vlm_json_valid_and_clamped() -> None:
    res = parse_vlm_json_response('{"predicted_class": "short", "confidence": 0.94}')
    assert res.predicted_class == "short"
    assert res.predicted_idx == CLASS_TO_IDX["short"]
    assert np.isclose(res.confidence, 0.94)
    assert res.parse_failed is False
    assert res.parse_method == "strict_json"

    high = parse_vlm_json_response('{"predicted_class": "open_circuit", "confidence": 1.45}')
    low = parse_vlm_json_response('{"predicted_class": "open_circuit", "confidence": -0.3}')
    assert high.confidence == 1.0
    assert low.confidence == 0.0


def test_parse_vlm_json_markdown_fenced_and_thinking_trace() -> None:
    fenced = (
        "<think>Could it be spur? Looking closely at the trace edge, it is a notch.</think>\n"
        "Here is the classification:\n"
        "```json\n"
        '{\n  "predicted_class": "mouse_bite",\n  "confidence": 0.87\n}\n'
        "```"
    )
    res = parse_vlm_json_response(fenced)
    assert res.predicted_class == "mouse_bite"
    assert np.isclose(res.confidence, 0.87)
    assert res.parse_failed is False
    assert res.parse_method == "fenced_json"


def test_parse_vlm_json_regex_fallback_and_malformed_fallback() -> None:
    # Single-quoted / trailing-comma pseudo-JSON rescued via regex (spurious_copper != spur)
    quasi_json = "{'predicted_class': 'spurious_copper', 'confidence': '82%',}"
    rescued = parse_vlm_json_response(quasi_json)
    assert rescued.predicted_class == "spurious_copper"
    assert np.isclose(rescued.confidence, 0.82)
    assert rescued.parse_failed is False
    assert rescued.parse_method == "regex_fallback"

    # Unparseable / hallucinated defect class -> safe fallback without crashing
    for bad_output in [
        "",
        "I cannot determine the PCB defect from this image.",
        '{"predicted_class": "burnt_capacitor", "confidence": 0.91}',
        '{"unexpected_key": 123}',
    ]:
        failed = parse_vlm_json_response(bad_output, fallback_class="normal_ok")
        assert failed.parse_failed is True
        assert failed.parse_method == "fallback"
        assert failed.predicted_class == "normal_ok"
        assert failed.predicted_idx == CLASS_TO_IDX["normal_ok"]
        assert failed.confidence == 0.0


def test_metrics_and_ece_match_repo_calibration_formula() -> None:
    num_classes = len(CLASS_NAMES)
    # 14 synthetic predictions (2 per class): first 7 right, next 7 shifted by 1 class
    y_true = np.array([i % num_classes for i in range(14)], dtype=np.int64)
    y_pred = np.array(
        [i if i < 7 else (i + 1) % num_classes for i in range(14)],
        dtype=np.int64,
    )
    confidences = np.array(
        [0.92, 0.88, 0.95, 0.85, 0.90, 0.86, 0.91, 0.80, 0.75, 0.82, 0.78, 0.84, 0.79, 0.77],
        dtype=np.float64,
    )

    probs = predictions_to_prob_matrix(y_pred, confidences, num_classes=num_classes)
    expected_ece = compute_ece(y_true, probs, n_bins=10)
    actual_ece = compute_vlm_ece(y_true, y_pred, confidences, n_bins=10)
    assert np.isclose(actual_ece, expected_ece, atol=1e-12)

    metrics = compute_classification_metrics(y_true=y_true, y_pred=y_pred, confidences=confidences)
    assert np.isclose(metrics["accuracy"], 0.5)
    assert np.isclose(metrics["f1_macro"], 0.5)
    assert np.isclose(metrics["ece"], round(expected_ece, 4))

    cm = np.array(metrics["confusion_matrix"])
    assert cm.shape == (7, 7)
    assert cm.sum() == 14
    for cls_name in CLASS_NAMES:
        assert metrics["per_class"][cls_name]["support"] == 2
        assert np.isclose(metrics["per_class"][cls_name]["f1"], 0.5)


def test_summarize_split_predictions_tracks_parse_failure_rate() -> None:
    dummy_img = Image.new("RGB", (224, 224), color=(30, 110, 50))
    samples = [
        SampleRecord("p0", dummy_img, CLASS_TO_IDX["short"], "short"),
        SampleRecord("p1", dummy_img, CLASS_TO_IDX["spur"], "spur"),
        SampleRecord("p2", dummy_img, CLASS_TO_IDX["normal_ok"], "normal_ok"),
        SampleRecord("p3", dummy_img, CLASS_TO_IDX["missing_hole"], "missing_hole"),
    ]
    preds = [
        parse_vlm_json_response('{"predicted_class": "short", "confidence": 0.95}'),
        parse_vlm_json_response('{"predicted_class": "spur", "confidence": 0.90}'),
        parse_vlm_json_response("UNPARSEABLE GARBAGE OUTPUT"),
        parse_vlm_json_response('{"predicted_class": "open_circuit", "confidence": 0.85}'),
    ]
    latencies = [410.0, 430.0, 390.0, 450.0]

    summary = summarize_split_predictions(
        samples=samples,
        predictions=preds,
        latencies_ms=latencies,
        peak_vram_bytes=4 * (1024**3),
        device_name="Tesla T4",
    )
    assert summary["parsing"]["total_samples"] == 4
    assert summary["parsing"]["parse_failures"] == 1
    assert np.isclose(summary["parsing"]["parse_failure_rate"], 0.25)
    assert np.isclose(summary["parsing"]["parse_failure_rate_pct"], 25.0)
    assert np.isclose(summary["latency"]["avg_ms_per_image"], 420.0)
    assert np.isclose(summary["vram"]["peak_vram_gb"], 4.0)


def test_build_vlm_messages_zero_shot_and_few_shot() -> None:
    img = Image.new("RGB", (224, 224), color=(20, 80, 30))
    zero_msgs = build_vlm_messages(img, mode="zero-shot")
    assert len(zero_msgs) == 2
    zero_images = [b for b in zero_msgs[1]["content"] if b["type"] == "image"]
    assert len(zero_images) == 1

    refs = [
        SampleRecord(f"ref_{idx}", img, idx, cls_name)
        for idx, cls_name in enumerate(CLASS_NAMES)
    ]
    few_msgs = build_vlm_messages(img, mode="few-shot", few_shot_examples=refs)
    few_images = [b for b in few_msgs[1]["content"] if b["type"] == "image"]
    assert len(few_images) == len(CLASS_NAMES) + 1

    with pytest.raises(ValueError):
        build_vlm_messages(img, mode="invalid-mode")


def test_end_to_end_benchmark_generates_all_reports_in_tmp_path(tmp_path: Path) -> None:
    data_dir = tmp_path / "synthetic_pcb"
    rows = ["patch_id,patch_path,rel_path,image_id,template_id,group_id,split,label"]

    # Encode class index in the red channel so our stub VLM can inspect the image deterministically
    for split_name in ("train", "test"):
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            for sample_num in range(2):
                rel = Path(split_name) / cls_name / f"{split_name}_{cls_name}_{sample_num}.png"
                full_p = data_dir / rel
                full_p.parent.mkdir(parents=True, exist_ok=True)
                img = Image.new("RGB", (224, 224), color=(cls_idx * 30 + 15, 120, 80))
                img.save(full_p)
                pid = f"{split_name}_{cls_idx}_{sample_num}"
                rows.append(f"{pid},{full_p},{rel},board_{split_name},01,01,{split_name},{cls_name}")

    manifest_csv = data_dir / "manifest.csv"
    manifest_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    call_counter = {"count": 0}

    def fake_vlm_generate(image: Image.Image, mode: str, few_shot_examples: object) -> str:
        call_counter["count"] += 1
        assert mode == "few-shot"
        assert few_shot_examples is not None
        # Emit one deliberate malformed output every 7th call to verify parse_failure tracking
        if call_counter["count"] % 7 == 0:
            return "MALFORMED_OUTPUT_WITHOUT_CLASS"
        r_mean = float(np.asarray(image, dtype=np.float32)[:, :, 0].mean())
        guessed_idx = int(np.clip(round((r_mean - 15.0) / 30.0), 0, len(CLASS_NAMES) - 1))
        cls_name = CLASS_NAMES[guessed_idx]
        return f"```json\n{{\"predicted_class\": \"{cls_name}\", \"confidence\": 0.88}}\n```"

    reports_dir = tmp_path / "reports"
    result = run_benchmark(
        model_id="Qwen/Qwen3-VL-4B-Instruct",
        manifest_path=manifest_csv,
        split="test",
        mode="few-shot",
        eval_corruptions=True,
        out_dir=reports_dir,
        seed=42,
        generate_fn=fake_vlm_generate,
        show_progress=False,
    )

    metrics_json = reports_dir / "vlm_benchmark_metrics.json"
    cm_png = reports_dir / "vlm_confusion_matrix.png"
    cmp_png = reports_dir / "cnn_vs_vlm_comparison.png"
    md_report = reports_dir / "cnn_vs_vlm_benchmark.md"

    for artifact in (metrics_json, cm_png, cmp_png, md_report):
        assert artifact.exists(), f"Missing benchmark artifact: {artifact}"
        assert artifact.stat().st_size > 0

    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert payload["model_metadata"]["model_id"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert payload["model_metadata"]["num_samples"] == 14
    assert set(payload["clean_test"]["per_class"].keys()) == set(CLASS_NAMES)
    assert set(payload["corruptions"].keys()) == {
        "low_light",
        "overexposed",
        "gaussian_blur",
        "sensor_noise",
    }
    assert result["clean_test"]["parsing"]["parse_failures"] == 2

    with Image.open(cm_png) as im_cm, Image.open(cmp_png) as im_cmp:
        assert im_cm.size[0] > 200 and im_cm.size[1] > 200
        assert im_cmp.size[0] > 400 and im_cmp.size[1] > 200

    md_text = md_report.read_text(encoding="utf-8")
    assert "Baseline V0" in md_text
    assert "EfficientNet-B0 v2" in md_text
    assert "Qwen3-VL-4B-Instruct" in md_text
    assert "Industrial Robustness Under Factory Corruptions" in md_text
    assert "Engineering Conclusion" in md_text


def test_cli_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.model_id == DEFAULT_MODEL_ID
    assert args.mode == "zero-shot"
    assert args.max_samples is None
    assert args.out_dir == Path("reports")
