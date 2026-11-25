"""Tests for pydantic v2 RunConfig loading, precedence, modality/arch seam, and import cleanliness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from personaforge.config import (
    SUPPORTED_TEXT_ARCH,
    RunConfig,
    check_model_arch,
    config_slice_for_stage,
    load_config,
    save_resolved_config,
)
from personaforge.manifest import STAGE_ORDER

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_default_demo_yaml_loads_cleanly() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "sherlock_qwen3_8b.yaml")
    assert cfg.name == "sherlock-qwen3-8b"
    assert cfg.model_id == "Qwen/Qwen3-8B"
    assert cfg.modality == "text"
    assert cfg.seed == 42
    assert cfg.gpu_id == 0
    assert cfg.llama_cpp_dir == "~/llama.cpp"
    assert cfg.quants == ["f16", "Q8_0", "Q5_K_M", "Q4_K_M"]
    assert cfg.synth.k_prompts == 2
    assert cfg.synth.replay_ratio == 0.25
    assert cfg.train.load_in_4bit is True
    assert cfg.train.lora_r == 16
    assert cfg.train.max_steps == -1
    assert cfg.eval.embed_model == "BAAI/bge-small-en-v1.5"
    assert cfg.eval.smoke_subset is False


def test_precedence_cli_over_yaml_over_defaults(tmp_path: Path) -> None:
    yaml_file = tmp_path / "run.yaml"
    yaml_file.write_text(
        "name: from-yaml\ngpu_id: 1\nseed: 7\ntrain:\n  epochs: 5\n  max_steps: 10\n",
        encoding="utf-8",
    )

    cfg = load_config(
        yaml_file,
        cli_overrides={
            "name": "from-cli",
            "gpu_id": None,  # None must NOT clobber YAML value
            "train": {"max_steps": 5},
        },
    )
    assert cfg.name == "from-cli"  # CLI > YAML
    assert cfg.gpu_id == 1  # YAML > default (None CLI ignored)
    assert cfg.seed == 7  # YAML > default
    assert cfg.train.epochs == 5  # nested YAML preserved
    assert cfg.train.max_steps == 5  # nested CLI > YAML
    assert cfg.train.lora_r == 16  # default preserved


def test_config_is_frozen_and_forbids_extras(tmp_path: Path) -> None:
    cfg = RunConfig()
    with pytest.raises(ValidationError):
        cfg.seed = 99  # type: ignore[misc]

    bad_top = tmp_path / "bad_top.yaml"
    bad_top.write_text("unknown_key: 123\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad_top)

    bad_nested = tmp_path / "bad_nested.yaml"
    bad_nested.write_text("train:\n  unknown_param: true\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad_nested)


def test_modality_seam_rejects_non_text() -> None:
    with pytest.raises(ValidationError, match="modality='text'"):
        load_config(cli_overrides={"modality": "multimodal"})


def test_quants_validation_requires_f16_and_known_targets() -> None:
    with pytest.raises(ValidationError, match="f16"):
        load_config(cli_overrides={"quants": ["Q4_K_M"]})

    with pytest.raises(ValidationError, match="Unknown quantization target"):
        load_config(cli_overrides={"quants": ["f16", "Q99_INVALID"]})


def test_check_model_arch_local_text_passes(tmp_path: Path) -> None:
    model_dir = tmp_path / "qwen3_local"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": [SUPPORTED_TEXT_ARCH], "model_type": "qwen3"}),
        encoding="utf-8",
    )
    info = check_model_arch(str(model_dir), modality="text")
    assert info["status"] == "verified_local"
    assert info["arch"] == SUPPORTED_TEXT_ARCH


def test_check_model_arch_local_large_config_first_1kb(tmp_path: Path) -> None:
    model_dir = tmp_path / "qwen3_large_cfg"
    model_dir.mkdir()
    payload = {
        "architectures": [SUPPORTED_TEXT_ARCH],
        "model_type": "qwen3",
        "padding": "x" * 2048,
    }
    (model_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    info = check_model_arch(str(model_dir), modality="text")
    assert info["status"] == "verified_local"
    assert info["arch"] == SUPPORTED_TEXT_ARCH


def test_check_model_arch_local_vlm_rejected(tmp_path: Path) -> None:
    model_dir = tmp_path / "vlm_local"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen2_5_VLForConditionalGeneration"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Qwen3ForCausalLM"):
        check_model_arch(str(model_dir), modality="text")


def test_check_model_arch_remote_deferred_without_network() -> None:
    info = check_model_arch("Qwen/Qwen3-8B", modality="text")
    assert info["status"] == "deferred_remote"
    assert info["expected_arch"] == SUPPORTED_TEXT_ARCH


def test_resolved_config_roundtrip_and_stage_slices(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "sherlock_qwen3_8b.yaml")
    out = save_resolved_config(cfg, tmp_path / "config.resolved.yaml")
    reloaded = load_config(out)
    assert reloaded == cfg

    for stage in STAGE_ORDER:
        sl = config_slice_for_stage(cfg, stage)
        assert isinstance(sl, dict) and sl

    with pytest.raises(ValueError):
        config_slice_for_stage(cfg, "nonexistent")


def test_core_modules_do_not_import_gpu_stack() -> None:
    code = (
        "import sys\n"
        "import personaforge.cli\n"
        "import personaforge.config\n"
        "import personaforge.device\n"
        "import personaforge.io\n"
        "import personaforge.manifest\n"
        "import personaforge.stager\n"
        "import personaforge.stages\n"
        "import personaforge.stages.validate\n"
        "import personaforge.stages.synth\n"
        "import personaforge.stages.train\n"
        "import personaforge.stages.merge\n"
        "import personaforge.stages.export\n"
        "import personaforge.stages.eval\n"
        "import personaforge.stages.card\n"
        "forbidden = {'torch', 'transformers', 'peft', 'trl', 'unsloth'}\n"
        "leaked = sorted(forbidden.intersection(sys.modules))\n"
        "assert not leaked, f'Forbidden ML modules imported: {leaked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_mini_holmes_smoke_fixture_contract() -> None:
    fixture = REPO_ROOT / "tests" / "fixtures" / "mini_holmes_30.txt"
    lines = fixture.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("#")
    assert "SYNTHETIC test fixture, not real quotes" in lines[0]
    dialogue = [line.strip() for line in lines[1:] if line.strip() and not line.startswith("#")]
    assert len(dialogue) == 30
    assert all(len(line.split()) >= 4 for line in dialogue)
