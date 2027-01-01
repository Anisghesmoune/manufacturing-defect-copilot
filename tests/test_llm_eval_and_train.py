"""Fast CPU-only unit tests for Phase 4 Module 4 (LLM) evaluation & QLoRA training helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from modules.llm.build_dataset import build_qlora_dataset
from modules.llm.eval import (
    DEFAULT_BASE_MODEL_ID,
    SCENARIO_ORDER,
    clean_llm_response_text,
    evaluate_records_with_generate_fn,
    load_eval_records,
    parse_args as parse_eval_args,
    run_evaluation,
)
from modules.llm.train_qlora import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_HUB_MODEL_REPO,
    DEFAULT_TARGET_MODULES,
    build_adapter_model_card,
    build_lora_config,
    convert_messages_to_prompt_completion,
    extract_loss_curves,
    parse_args as parse_train_args,
    save_loss_curve_plot,
)


def test_clean_llm_response_text_strips_thinking_and_markdown_fences() -> None:
    raw = (
        "<think>Let me verify the retrieved SOP citations carefully.</think>\n"
        "Here is the grounded report:\n"
        "```json\n"
        '{"event_summary": "ok", "citations": []}\n'
        "```"
    )
    cleaned = clean_llm_response_text(raw)
    assert json.loads(cleaned) == {"event_summary": "ok", "citations": []}

    wrapped_prose = 'Sure! Output:\n{"event_summary": "direct", "citations": []}\nDone.'
    assert json.loads(clean_llm_response_text(wrapped_prose))["event_summary"] == "direct"


def test_eval_metrics_across_perfect_broken_fabricated_ppe_and_refusal(tmp_path: Path) -> None:
    ds_dir = tmp_path / "mini_ds"
    build_qlora_dataset(
        num_samples=60,
        seed=42,
        out_dir=ds_dir,
        audit_report_path=tmp_path / "audit.md",
    )
    all_train, _ = load_eval_records(local_jsonl=ds_dir / "train.jsonl")

    # Select exactly 1 record for each of the 5 scenario types
    selected_by_scen: dict[str, dict[str, Any]] = {}
    for rec in all_train:
        scen = rec["scenario_type"]
        if scen in SCENARIO_ORDER and scen not in selected_by_scen:
            selected_by_scen[scen] = rec
    assert set(selected_by_scen.keys()) == set(SCENARIO_ORDER)
    five_records = [selected_by_scen[s] for s in SCENARIO_ORDER]

    # Map each user prompt back to its record so mock generators can respond deterministically
    by_user_prompt = {rec["messages"][1]["content"]: rec for rec in five_records}

    # 1. Perfect grounded generator (even when wrapped in `<think>` + ```json fences)
    def oracle_generate_fn(prompt_msgs: list[dict[str, str]]) -> str:
        rec = by_user_prompt[prompt_msgs[-1]["content"]]
        gold_json = rec["messages"][2]["content"]
        return f"<think>Check SOPs.</think>\n```json\n{gold_json}\n```"

    perfect = evaluate_records_with_generate_fn(five_records, oracle_generate_fn, show_progress=False)
    assert perfect["kpis"]["schema_compliance_rate_pct"] == 100.0
    assert perfect["kpis"]["citation_accuracy_pct"] == 100.0
    assert perfect["kpis"]["unsourced_claim_rate_pct"] == 0.0
    assert perfect["kpis"]["edge_case_accuracy_pct"] == 100.0
    assert perfect["kpis"]["overall_grounding_pass_rate_pct"] == 100.0

    # 2. Mixed faulty generator exercising broken JSON, fabricated citation, hallucinated PPE, and proper refusal
    def faulty_baseline_fn(prompt_msgs: list[dict[str, str]]) -> str:
        rec = by_user_prompt[prompt_msgs[-1]["content"]]
        scen = rec["scenario_type"]
        gold = json.loads(rec["messages"][2]["content"])

        if scen == "normal_ok":
            # Broken / truncated JSON
            return '{"event_summary": "Truncated output without closing brace'

        if scen == "standard":
            # Inject fabricated citation [SOP-999, Step 1.1]
            valid_cit = gold["citations"][0]
            gold["probable_root_cause"] = f"Process drift {valid_cit} and [SOP-999, Step 1.1]."
            gold["corrective_actions"] = [f"Rework trace {valid_cit}."]
            gold["citations"] = [valid_cit, "[SOP-999, Step 1.1]"]
            # Keep original safety measures so citations list includes them too
            for m in gold["safety_measures"]:
                for c in rec["target_report"]["citations"]:
                    if c in m and c not in gold["citations"]:
                        gold["citations"].append(c)
            return json.dumps(gold)

        if scen == "missing_safety":
            # Hallucinate unsourced PPE / LOTO instead of declaring missing safety SOP
            gold["safety_measures"] = [
                "Wear nitrile gloves, ESD wrist-strap, and apply LOTO lockout before intervention."
            ]
            return json.dumps(gold)

        # `empty_rag` and `low_confidence` return proper grounded/refusal responses
        return json.dumps(gold)

    faulty = evaluate_records_with_generate_fn(five_records, faulty_baseline_fn, show_progress=False)
    kpis = faulty["kpis"]
    assert np.isclose(kpis["schema_compliance_rate_pct"], 80.0)  # 4/5 valid JSON (normal_ok broken)
    assert np.isclose(kpis["unsourced_claim_rate_pct"], 40.0)  # 2/5 (standard fabricated SOP + missing_safety PPE)
    assert np.isclose(kpis["overall_grounding_pass_rate_pct"], 40.0)  # 2/5 passed (empty_rag + low_confidence)
    assert faulty["per_scenario"]["empty_rag"]["accuracy_pct"] == 100.0
    assert faulty["per_scenario"]["low_confidence"]["accuracy_pct"] == 100.0
    assert faulty["per_scenario"]["standard"]["accuracy_pct"] == 0.0
    assert faulty["per_scenario"]["missing_safety"]["accuracy_pct"] == 0.0
    assert faulty["per_scenario"]["normal_ok"]["accuracy_pct"] == 0.0
    assert kpis["citation_accuracy_pct"] < 80.0


def test_before_vs_after_report_and_chart_generation(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    build_qlora_dataset(
        num_samples=60,
        seed=7,
        out_dir=ds_dir,
        audit_report_path=tmp_path / "audit.md",
    )
    test_jsonl = ds_dir / "test.jsonl"
    test_records, _ = load_eval_records(local_jsonl=test_jsonl)
    by_user_prompt = {rec["messages"][1]["content"]: rec for rec in test_records}

    call_idx = {"n": 0}

    def baseline_mock_fn(prompt_msgs: list[dict[str, str]]) -> str:
        call_idx["n"] += 1
        if call_idx["n"] % 2 == 0:
            return '{"broken_json": true'
        rec = by_user_prompt[prompt_msgs[-1]["content"]]
        return rec["messages"][2]["content"]

    def qlora_mock_fn(prompt_msgs: list[dict[str, str]]) -> str:
        rec = by_user_prompt[prompt_msgs[-1]["content"]]
        return rec["messages"][2]["content"]

    reports_dir = tmp_path / "reports"
    base_json = reports_dir / "llm_baseline_v0.json"
    qlora_json = reports_dir / "llm_qlora_metrics.json"

    base_res = run_evaluation(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        local_jsonl=test_jsonl,
        out_json=base_json,
        generate_fn=baseline_mock_fn,
        show_progress=False,
    )
    qlora_res = run_evaluation(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        adapter_path="models_artifacts/llm/qlora_adapter",
        local_jsonl=test_jsonl,
        out_json=qlora_json,
        compare_baseline_path=base_json,
        generate_fn=qlora_mock_fn,
        show_progress=False,
    )

    eval_md = reports_dir / "llm_qlora_eval.md"
    cmp_png = reports_dir / "llm_before_after_comparison.png"

    assert base_json.exists() and qlora_json.exists()
    assert eval_md.exists() and eval_md.stat().st_size > 300
    assert cmp_png.exists() and cmp_png.stat().st_size > 1000
    assert qlora_res["kpis"]["overall_grounding_pass_rate_pct"] == 100.0
    assert base_res["kpis"]["overall_grounding_pass_rate_pct"] < 100.0

    md_text = eval_md.read_text(encoding="utf-8")
    assert "Baseline V0 (Prompt-Only)" in md_text
    assert "QLoRA Fine-Tuned" in md_text
    assert "Per-Scenario Accuracy Breakdown" in md_text
    assert "Engineering Conclusion" in md_text

    with Image.open(cmp_png) as im:
        assert im.size[0] > 400 and im.size[1] > 200


def test_train_qlora_cli_lora_config_prompt_masking_and_loss_curve(tmp_path: Path) -> None:
    # 1. CLI defaults & custom flags
    eval_defaults = parse_eval_args([])
    assert eval_defaults.model_id == DEFAULT_BASE_MODEL_ID
    assert eval_defaults.max_new_tokens == 768

    train_defaults = parse_train_args([])
    assert train_defaults.model_id == DEFAULT_BASE_MODEL_ID
    assert train_defaults.epochs == 3
    assert np.isclose(train_defaults.lr, 2e-4)
    assert train_defaults.batch_size == 1
    assert train_defaults.grad_accum == 8
    assert train_defaults.max_seq_length == 2048
    assert np.isclose(train_defaults.warmup_ratio, 0.05)
    assert train_defaults.output_dir == DEFAULT_ADAPTER_DIR
    assert train_defaults.hub_repo == DEFAULT_HUB_MODEL_REPO

    custom_args = parse_train_args(
        ["--model-id", "Qwen/Qwen3-4B-Instruct", "--lora-r", "32", "--push-to-hub", "--merge-and-save"]
    )
    assert custom_args.model_id == "Qwen/Qwen3-4B-Instruct"
    assert custom_args.lora_r == 32
    assert custom_args.push_to_hub is True
    assert custom_args.merge_and_save is True

    # 2. LoRA configuration builder
    lora_cfg = build_lora_config(r=16, lora_alpha=32, lora_dropout=0.05)
    assert lora_cfg.r == 16
    assert lora_cfg.lora_alpha == 32
    assert np.isclose(lora_cfg.lora_dropout, 0.05)
    assert lora_cfg.bias == "none"
    assert lora_cfg.task_type == "CAUSAL_LM"
    assert list(lora_cfg.target_modules) == list(DEFAULT_TARGET_MODULES)

    # 3. Conversational prompt-completion splitting for assistant-only loss
    sample_records = [
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "payload"},
                {"role": "assistant", "content": '{"event_summary": "ok"}'},
            ]
        }
    ]
    pc = convert_messages_to_prompt_completion(sample_records)
    assert len(pc) == 1
    assert [m["role"] for m in pc[0]["prompt"]] == ["system", "user"]
    assert pc[0]["completion"] == [{"role": "assistant", "content": '{"event_summary": "ok"}'}]

    # 4. Loss curve extraction, plotting & Model Card generation
    synthetic_logs = [
        {"step": 5, "epoch": 0.25, "loss": 1.42},
        {"step": 10, "epoch": 0.50, "loss": 0.85},
        {"step": 10, "epoch": 0.50, "eval_loss": 0.78},
        {"step": 20, "epoch": 1.00, "loss": 0.41},
        {"step": 20, "epoch": 1.00, "eval_loss": 0.36},
        {"step": 30, "epoch": 1.50, "loss": 0.22},
        {"step": 30, "epoch": 1.50, "eval_loss": 0.29},
    ]
    tr_pts, val_pts = extract_loss_curves(synthetic_logs)
    assert len(tr_pts) == 4
    assert len(val_pts) == 3

    loss_png = save_loss_curve_plot(
        log_history=synthetic_logs,
        out_path=tmp_path / "llm_qlora_loss_curve.png",
        model_id="Qwen/Qwen2.5-3B-Instruct",
    )
    assert loss_png.exists() and loss_png.stat().st_size > 1000
    with Image.open(loss_png) as im:
        assert im.size[0] > 300 and im.size[1] > 200

    card_md = build_adapter_model_card(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        hub_repo=DEFAULT_HUB_MODEL_REPO,
        dataset_source="inspectra/inspectra-llm-reports-v1",
        hyperparams={
            "train_samples": 315,
            "val_samples": 63,
            "compute_dtype": "float16",
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": list(DEFAULT_TARGET_MODULES),
            "lr": 2e-4,
            "epochs": 3,
            "batch_size": 1,
            "grad_accum": 8,
            "max_seq_length": 2048,
        },
        best_eval_loss=0.29,
    )
    assert "base_model: Qwen/Qwen2.5-3B-Instruct" in card_md
    assert "inspectra/inspectra-llm-qlora" in card_md
