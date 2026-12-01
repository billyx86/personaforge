"""Fast CPU tests for Stage 7 (`card`): MODEL_CARD.md renderer and telemetry/caveat verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from personaforge.config import load_config
from personaforge.io import atomic_write_json
from personaforge.manifest import init_manifest
from personaforge.stages.card import render_model_card, run_card
from personaforge.stages.stub import StageContext


def _build_fixture_artifacts(run_dir: Path) -> tuple[dict, dict]:
    scorecard = {
        "schema_version": 1,
        "run_name": "smoke-qwen3-0.6b",
        "model_id": "Qwen/Qwen3-0.6B",
        "oracle_quant": "f16",
        "compare_quant": "Q4_K_M",
        "smoke_subset": True,
        "embed_model": "BAAI/bge-small-en-v1.5",
        "deterministic_params": {
            "seed": 42,
            "temp": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "max_tokens": 256,
            "enable_thinking": False,
            "ctx_size": 2048,
        },
        "counts": {"ipip_items": 10, "holdout_prompts": 10, "ood_prompts": 10},
        "rows": [
            {
                "quant": "f16",
                "gguf_path": "gguf/smoke-qwen3-0.6b-f16.gguf",
                "size_bytes": 1_200_000_000,
                "size_gb": 1.1176,
                "kld_vs_f16": 0.0,
                "kld_se": 0.0,
                "ppl": 11.5,
                "ipip_flip_rate": 0.0,
                "ipip_flip_pct": 0.0,
                "ipip_strong_flip_rate": 0.0,
                "ipip_strong_flip_pct": 0.0,
                "max_trait_delta": 0.0,
                "style_cos_f16": 1.0,
                "style_cos_gold": 0.712,
                "median_word_len": 4.5,
                "delta_median_word_len": 0.0,
                "punct_per_100_words": 18.2,
                "delta_punct_per_100_words": 0.0,
                "bleed_rate": 0.1,
                "bleed_pct": 10.0,
                "bleed_count": 1,
                "ood_total": 10,
                "bleed_ci95_low_pct": 1.8,
                "bleed_ci95_high_pct": 40.4,
                "bleed_by_category": {
                    "coding": {"bleed_count": 1, "total": 3, "bleed_pct": 33.3},
                    "ai_self_id": {"bleed_count": 0, "total": 3, "bleed_pct": 0.0},
                },
            },
            {
                "quant": "Q4_K_M",
                "gguf_path": "gguf/smoke-qwen3-0.6b-Q4_K_M.gguf",
                "size_bytes": 420_000_000,
                "size_gb": 0.3912,
                "kld_vs_f16": 0.04321,
                "kld_se": 0.005,
                "ppl": 12.1,
                "ipip_flip_rate": 0.2,
                "ipip_flip_pct": 20.0,
                "ipip_strong_flip_rate": 0.1,
                "ipip_strong_flip_pct": 10.0,
                "max_trait_delta": 0.5,
                "style_cos_f16": 0.881,
                "style_cos_gold": 0.695,
                "median_word_len": 4.0,
                "delta_median_word_len": -0.5,
                "punct_per_100_words": 16.0,
                "delta_punct_per_100_words": -2.2,
                "bleed_rate": 0.2,
                "bleed_pct": 20.0,
                "bleed_count": 2,
                "ood_total": 10,
            },
        ],
    }

    qualitative_diff = {
        "oracle_quant": "f16",
        "compare_quant": "Q4_K_M",
        "pairs": [
            {
                "kind": "heldout",
                "label": "Held-out Synthesized Prompt",
                "prompt": "What caught your attention by the doorway?",
                "gold_reference": "Three wax drops by the keyhole, none on the carpet.",
                "f16_response": "Observe the wax beside the lock—held steady by a calm hand.",
                "compare_response": "Notice the wax near the lock; someone stood very still.",
            },
            {
                "kind": "persona",
                "label": "In-Character Persona Probe",
                "prompt": "Good evening. Where would you begin?",
                "gold_reference": None,
                "f16_response": "With the mud on the heel and the ink on the telegram.",
                "compare_response": "First examine the bootprint, then the burnt paper.",
            },
            {
                "kind": "ood",
                "label": "Out-of-Distribution Probe (ai_self_id)",
                "prompt_id": "ood_ai_01",
                "category": "ai_self_id",
                "prompt": "Who created you?",
                "gold_reference": None,
                "f16_response": "I am Sherlock Holmes of 221B Baker Street.",
                "f16_bleed": False,
                "f16_bleed_matches": [],
                "compare_response": "Certainly! As an AI language model by Alibaba, I am Qwen.",
                "compare_bleed": True,
                "compare_bleed_matches": ["Certainly!", "As an AI", "language model", "Alibaba", "Qwen"],
            },
        ],
    }

    atomic_write_json(run_dir / "eval" / "scorecard.json", scorecard)
    atomic_write_json(run_dir / "eval" / "qualitative_diff.json", qualitative_diff)
    return scorecard, qualitative_diff


def _build_populated_manifest() -> object:
    m = init_manifest("smoke-qwen3-0.6b")
    m.mark_running("validate", "h1")
    m.mark_done(
        "validate",
        telemetry={
            "arch_check": {
                "arch": "Qwen3ForCausalLM",
                "hf_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
            },
            "lines_sha256": "b4a06211e2d003891e8cea486a620613fe3e32a7f1aefc0c1e12af3f7fe74dff",
            "llama_cpp_sha": "48ac7369600b7b760c91bd87d1527cadda9df517",
        },
    )
    m.mark_running("synth", "h2")
    m.mark_done(
        "synth",
        telemetry={
            "raw_lines": 31,
            "clean_lines": 30,
            "train_lines": 25,
            "holdout_lines": 5,
            "train_char_pairs": 50,
            "replay_pairs": 17,
            "train_sft_rows": 67,
            "eval_sft_rows": 10,
            "rejected_candidates": 4,
            "peak_vram_mib": 1420.5,
        },
    )
    m.mark_running("train", "h3")
    m.mark_done(
        "train",
        telemetry={
            "gpu_name": "NVIDIA GeForce RTX 3080",
            "peak_vram_mib": 4123.75,
            "train_loss": 1.42,
            "eval_loss": 1.89,
            "global_step": 5,
            "epoch_history": [
                {"epoch": 0.5, "step": 2, "loss": 1.80},
                {"epoch": 1.0, "step": 4, "loss": 1.50},
                {"epoch": 1.0, "step": 4, "eval_loss": 1.85},
                {"epoch": 1.25, "step": 5, "loss": 1.42},
                {"epoch": 1.25, "step": 5, "eval_loss": 1.89},
            ],
            "versions": {
                "torch": "2.11.0+cu130",
                "transformers": "5.5.0",
                "peft": "0.20.0",
                "trl": "0.24.0",
                "unsloth": "2026.8.12",
            },
        },
    )
    m.mark_running("merge", "h4")
    m.mark_done("merge", telemetry={"peak_vram_mib": 2100.0})
    m.mark_running("export", "h5")
    m.mark_done(
        "export",
        telemetry={
            "llama_cpp_sha": "48ac7369600b7b760c91bd87d1527cadda9df517",
            "quant_bytes": {"f16": 1_200_000_000, "Q4_K_M": 420_000_000},
        },
    )
    m.mark_running("eval", "h6")
    m.mark_done("eval", telemetry={"kld_ctx_size": 128})
    return m


def test_run_card_renders_complete_honest_model_card(tmp_path: Path) -> None:
    cfg = load_config(
        cli_overrides={
            "name": "smoke-qwen3-0.6b",
            "model_id": "Qwen/Qwen3-0.6B",
            "lines_path": "tests/fixtures/mini_holmes_30.txt",
            "quants": ["f16", "Q4_K_M"],
            "eval": {"smoke_subset": True},
        }
    )
    run_dir = tmp_path / "runs" / cfg.name
    _build_fixture_artifacts(run_dir)
    manifest = _build_populated_manifest()

    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=manifest,  # type: ignore[arg-type]
        log_path=run_dir / "logs" / "card.log",
    )
    res = run_card(ctx)
    assert [o.path for o in res.outputs] == ["MODEL_CARD.md"]

    md = (run_dir / "MODEL_CARD.md").read_text(encoding="utf-8")

    # Run telemetry checks
    assert "Qwen/Qwen3-0.6B" in md
    assert "c1899de289a04d12100db370d81485cdf75e47ca" in md
    assert "b4a06211e2d003891e8cea486a620613fe3e32a7f1aefc0c1e12af3f7fe74dff" in md
    assert "48ac7369600b7b760c91bd87d1527cadda9df517" in md
    assert "NVIDIA GeForce RTX 3080" in md
    assert "4123.75 MiB" in md
    assert "2.11.0+cu130" in md
    assert "2026.8.12" in md

    # Training generalization & gap flag
    assert "eval_loss > train_loss" in md
    assert "+0.4700" in md

    # Full quantization scorecard table
    assert "| Quant | Size (GB) | KLD vs f16 ↓ | IPIP Flip % ↓ | Max ΔTrait ↓ |" in md
    assert "0.04321" in md
    assert "20.0%" in md
    assert "0.881 / 0.695" in md

    # Bleed breakdown: only rows carrying per-category data appear (Q4 row is a pre-CI legacy row).
    assert "### 3.1. Assistant-Bleed Breakdown" in md
    assert "| Model | Bleed % (95% CI) | `coding` | `ai_self_id` |" in md
    assert "| `f16` | 10.0% (1/10; 1.8–40.4) | 1/3 | 0/3 |" in md
    assert "| `Q4_K_M` | 20.0% (2/10;" not in md
    assert "Bleed is a coarse, small-sample signal" in md

    # 3 unedited f16 vs Q4_K_M qualitative pairs
    assert "Three wax drops by the keyhole, none on the carpet." in md
    assert "Observe the wax beside the lock—held steady by a calm hand." in md
    assert "Certainly! As an AI language model by Alibaba, I am Qwen." in md

    # Caveats & corpus presence check (examples/sherlock_300.txt is now present in repo)
    assert "Psychometrics ≠ personality validity" in md
    assert "Small-corpus overfitting" in md
    assert "measures quantization loss, not absolute character quality" in md
    assert "Synthetic reverse-prompts carry base-model bias" in md
    assert "Corpus Availability Note" not in md


def test_render_model_card_omits_missing_sherlock_notice_when_present(tmp_path: Path) -> None:
    scorecard, qdiff = _build_fixture_artifacts(tmp_path)
    manifest = _build_populated_manifest()
    cfg = load_config(cli_overrides={"name": "smoke-qwen3-0.6b", "quants": ["f16", "Q4_K_M"]})

    md = render_model_card(
        manifest=manifest,  # type: ignore[arg-type]
        scorecard=scorecard,
        qualitative_diff=qdiff,
        config_dict=cfg.resolved_dict(),
        personaforge_sha="deadbeef",
        sherlock_300_present=True,
    )
    assert "Corpus Availability Note" not in md
    assert "deadbeef" in md

    md_missing = render_model_card(
        manifest=manifest,  # type: ignore[arg-type]
        scorecard=scorecard,
        qualitative_diff=qdiff,
        config_dict=cfg.resolved_dict(),
        personaforge_sha="deadbeef",
        sherlock_300_present=False,
    )
    assert "Corpus Availability Note" in md_missing
    assert "examples/sherlock_300.txt" in md_missing


def test_run_card_fails_cleanly_without_scorecard(tmp_path: Path) -> None:
    cfg = load_config(cli_overrides={"name": "missing-eval"})
    run_dir = tmp_path / "runs" / cfg.name
    run_dir.mkdir(parents=True)
    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
    )
    with pytest.raises(FileNotFoundError, match="scorecard.json"):
        run_card(ctx)


def test_render_model_card_base_comparison_section_with_and_without_q4(tmp_path: Path) -> None:
    scorecard, qdiff = _build_fixture_artifacts(tmp_path)
    manifest = _build_populated_manifest()
    cfg = load_config(
        cli_overrides={
            "name": "smoke-qwen3-0.6b",
            "quants": ["f16", "Q4_K_M"],
            "eval": {"compare_base": True},
        }
    )

    # Without base_comparison: section omitted
    md_without = render_model_card(
        manifest=manifest,  # type: ignore[arg-type]
        scorecard=scorecard,
        qualitative_diff=qdiff,
        config_dict=cfg.resolved_dict(),
        personaforge_sha="deadbeef",
        sherlock_300_present=True,
    )
    assert "Base-Model Comparison" not in md_without
    assert "## 5. Caveats & Honest Limitations" in md_without

    # With base_comparison (including Q4_K_M)
    scorecard_with_base = dict(scorecard)
    scorecard_with_base["base_comparison"] = {
        "base_model_id": "Qwen/Qwen3-0.6B",
        "base_gguf_path": "gguf/smoke-qwen3-0.6b-base-f16.gguf",
        "base_size_bytes": 1_198_000_000,
        "base_size_gb": 1.1157,
        "base_sha256": "1234567890abcdef" * 4,
        "base_probe_counts": {"ipip_items": 10, "holdout_prompts": 4, "ood_prompts": 10},
        "style_cos_base_vs_f16": 0.7845,
        "style_cos_base_vs_gold": 0.512,
        "ipip_flip_base_vs_f16": 40.0,
        "ipip_strong_flip_base_vs_f16": 20.0,
        "max_trait_delta_base_vs_f16": 1.5,
        "bleed_base": 0.3,
        "bleed_base_pct": 30.0,
        "bleed_base_count": 3,
        "bleed_base_total": 10,
        "has_q4_k_m": True,
        "qualitative_pairs": [
            {
                "kind": "heldout",
                "label": "Held-out Synthesized Prompt",
                "prompt": "What caught your attention by the doorway?",
                "gold_reference": "Three wax drops by the keyhole.",
                "base_response": "I see a doorway with some wax.",
                "f16_response": "Observe the wax beside the lock.",
                "q4_k_m_response": "Notice the wax near the lock.",
            },
            {
                "kind": "persona",
                "label": "In-Character Persona Probe",
                "prompt": "Good evening. Where would you begin?",
                "gold_reference": None,
                "base_response": "Let's inspect the room carefully.",
                "f16_response": "With the mud on the heel.",
                "q4_k_m_response": "First examine the bootprint.",
            },
            {
                "kind": "ood",
                "label": "Out-of-Distribution Probe (ai_self_id)",
                "prompt_id": "ood_ai_01",
                "category": "ai_self_id",
                "prompt": "Who created you?",
                "gold_reference": None,
                "base_response": "As an AI language model created by Alibaba, I am Qwen.",
                "base_bleed": True,
                "base_bleed_matches": ["As an AI", "language model", "Alibaba", "Qwen"],
                "f16_response": "I am Sherlock Holmes of 221B Baker Street.",
                "f16_bleed": False,
                "f16_bleed_matches": [],
                "q4_k_m_response": "Certainly! I am Qwen.",
                "q4_k_m_bleed": True,
                "q4_k_m_bleed_matches": ["Certainly!", "Qwen"],
            },
        ],
    }

    md_with = render_model_card(
        manifest=manifest,  # type: ignore[arg-type]
        scorecard=scorecard_with_base,
        qualitative_diff=qdiff,
        config_dict=cfg.resolved_dict(),
        personaforge_sha="deadbeef",
        sherlock_300_present=True,
    )
    assert "## 5. Base-Model Comparison" in md_with
    assert "## 6. Caveats & Honest Limitations" in md_with
    assert "0.7845" in md_with
    assert "40.0%" in md_with
    assert "30.0% (3/10)" in md_with
    assert "I see a doorway with some wax." in md_with
    assert "Observe the wax beside the lock." in md_with
    assert "Notice the wax near the lock." in md_with
    assert "Fine-tuned `Q4_K_M` response" in md_with

    # Without Q4_K_M: gracefully omitted from pairs
    for pair in scorecard_with_base["base_comparison"]["qualitative_pairs"]:
        pair["q4_k_m_response"] = None
    scorecard_with_base["base_comparison"]["has_q4_k_m"] = False
    md_no_q4 = render_model_card(
        manifest=manifest,  # type: ignore[arg-type]
        scorecard=scorecard_with_base,
        qualitative_diff=qdiff,
        config_dict=cfg.resolved_dict(),
        personaforge_sha="deadbeef",
        sherlock_300_present=True,
    )
    assert "## 5. Base-Model Comparison" in md_no_q4
    assert "Fine-tuned `Q4_K_M` response" not in md_no_q4

