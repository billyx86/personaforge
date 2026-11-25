"""Pydantic v2 configuration schema, precedence loading, and modality/arch seam."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from personaforge.io import atomic_write_yaml

SUPPORTED_MODALITY = "text"
SUPPORTED_TEXT_ARCH = "Qwen3ForCausalLM"
DEFAULT_QUANTS: tuple[str, ...] = ("f16", "Q8_0", "Q5_K_M", "Q4_K_M")
KNOWN_QUANTS: frozenset[str] = frozenset(
    {"f16", "bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0"}
)


class SynthConfig(BaseModel):
    """Synthesis stage configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k_prompts: int = Field(default=2, ge=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_retries: int = Field(default=2, ge=0)
    replay_dataset: str = "HuggingFaceH4/ultrachat_200k"
    replay_ratio: float = Field(default=0.25, ge=0.0, lt=1.0)
    replay_system_prompt: str = "You are a helpful assistant."


class TrainConfig(BaseModel):
    """QLoRA / LoRA training stage configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    load_in_4bit: bool = True
    max_seq_length: int = Field(default=2048, ge=128)
    lora_r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=16, ge=1)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    lr: float = Field(default=2.0e-4, gt=0.0)
    epochs: int = Field(default=3, ge=1)
    max_steps: int = -1
    batch_size: int = Field(default=2, ge=1)
    grad_accum: int = Field(default=8, ge=1)


class EvalConfig(BaseModel):
    """Evaluation stage configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ctx_size: int = Field(default=2048, ge=128)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    smoke_subset: bool = False


class RunConfig(BaseModel):
    """Top-level run configuration (frozen, extra='forbid')."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = "sherlock-qwen3-8b"
    model_id: str = "Qwen/Qwen3-8B"
    lines_path: str = "examples/sherlock_300.txt"
    system_prompt: str = (
        "You are Sherlock Holmes of 221B Baker Street. Respond strictly in character."
    )
    replay_system_prompt: str = "You are a helpful assistant."
    gpu_id: int = Field(default=0, ge=0)
    seed: int = Field(default=42, ge=0)
    llama_cpp_dir: str = "~/llama.cpp"
    modality: str = SUPPORTED_MODALITY
    quants: list[str] = Field(default_factory=lambda: list(DEFAULT_QUANTS))
    synth: SynthConfig = Field(default_factory=SynthConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must be a non-empty string")
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
            raise ValueError("name must not contain path separators or '..'")
        return cleaned

    @field_validator("model_id", "lines_path", "llama_cpp_dir")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("value must be a non-empty string")
        return value.strip()

    @field_validator("modality")
    @classmethod
    def _validate_modality(cls, value: str) -> str:
        if value != SUPPORTED_MODALITY:
            raise ValueError(
                f"Unsupported modality {value!r}: v1 supports only modality='text' "
                "(multimodal is reserved as a future additive arm)."
            )
        return value

    @field_validator("quants")
    @classmethod
    def _validate_quants(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("quants must contain at least one target (including 'f16')")
        seen: set[str] = set()
        result: list[str] = []
        for q in value:
            if q not in KNOWN_QUANTS:
                raise ValueError(
                    f"Unknown quantization target {q!r}; supported: {sorted(KNOWN_QUANTS)}"
                )
            if q in seen:
                raise ValueError(f"Duplicate quantization target {q!r}")
            seen.add(q)
            result.append(q)
        if "f16" not in seen:
            raise ValueError("quants must include 'f16' (required as export base and eval oracle)")
        return result

    def resolved_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serializable dictionary of the resolved config."""
        return self.model_dump(mode="json")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base``, skipping ``None`` leaf overrides."""
    merged = dict(base)
    for key, val in override.items():
        if val is None:
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(
    yaml_path: Path | str | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> RunConfig:
    """Load a ``RunConfig`` with precedence: CLI > YAML > defaults."""
    data: dict[str, Any] = {}
    if yaml_path is not None:
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config YAML must be a mapping, got {type(raw).__name__}")
        data = raw

    if cli_overrides:
        data = _deep_merge(data, cli_overrides)

    return RunConfig.model_validate(data)


def save_resolved_config(cfg: RunConfig, path: Path | str) -> Path:
    """Atomically write ``config.resolved.yaml``."""
    return atomic_write_yaml(path, cfg.resolved_dict())


def config_slice_for_stage(cfg: RunConfig, stage: str) -> dict[str, Any]:
    """Return the config subset that invalidates ``stage`` when changed."""
    d = cfg.resolved_dict()
    if stage == "validate":
        return {
            "name": d["name"],
            "model_id": d["model_id"],
            "lines_path": d["lines_path"],
            "modality": d["modality"],
            "llama_cpp_dir": d["llama_cpp_dir"],
            "quants": d["quants"],
        }
    if stage == "synth":
        return {
            "model_id": d["model_id"],
            "lines_path": d["lines_path"],
            "system_prompt": d["system_prompt"],
            "replay_system_prompt": d["replay_system_prompt"],
            "seed": d["seed"],
            "llama_cpp_dir": d["llama_cpp_dir"],
            "synth": d["synth"],
        }
    if stage == "train":
        return {
            "model_id": d["model_id"],
            "seed": d["seed"],
            "modality": d["modality"],
            "train": d["train"],
        }
    if stage == "merge":
        return {
            "model_id": d["model_id"],
            "system_prompt": d["system_prompt"],
            "modality": d["modality"],
            "train": {"max_seq_length": d["train"]["max_seq_length"]},
        }
    if stage == "export":
        return {
            "name": d["name"],
            "llama_cpp_dir": d["llama_cpp_dir"],
            "modality": d["modality"],
            "quants": d["quants"],
        }
    if stage == "eval":
        return {
            "name": d["name"],
            "system_prompt": d["system_prompt"],
            "seed": d["seed"],
            "llama_cpp_dir": d["llama_cpp_dir"],
            "quants": d["quants"],
            "eval": d["eval"],
        }
    if stage == "card":
        return {
            "name": d["name"],
            "model_id": d["model_id"],
            "quants": d["quants"],
        }
    raise ValueError(f"Unknown stage name: {stage!r}")


def check_model_arch(model_id: str, *, modality: str = SUPPORTED_MODALITY) -> dict[str, Any]:
    """Capability seam check for model architecture (text-only v1, no network).

    If ``model_id`` resolves to a local path (a directory containing ``config.json``
    or a ``config.json`` file itself), reads the first 1KB and asserts
    ``Qwen3ForCausalLM`` is declared. Remote Hugging Face IDs are deferred without
    network access at scaffold time.
    """
    if modality != SUPPORTED_MODALITY:
        raise ValueError(
            f"Unsupported modality {modality!r}: only {SUPPORTED_MODALITY!r} is supported in v1."
        )

    candidate = Path(model_id).expanduser()
    if candidate.exists():
        cfg_file = candidate / "config.json" if candidate.is_dir() else candidate
        if not cfg_file.is_file():
            raise FileNotFoundError(
                f"Local model path {candidate} does not contain config.json"
            )
        head_bytes = cfg_file.read_bytes()[:1024]
        head_text = head_bytes.decode("utf-8", errors="replace")

        architectures: list[str] | None = None
        try:
            parsed = json.loads(head_text)
            if isinstance(parsed, dict) and isinstance(parsed.get("architectures"), list):
                architectures = [str(a) for a in parsed["architectures"]]
        except json.JSONDecodeError:
            # config.json exceeds 1KB; inspect architectures array in the first 1KB.
            match = re.search(r'"architectures"\s*:\s*\[([^\]]*)\]', head_text, re.DOTALL)
            if match:
                architectures = re.findall(r'"([^"]+)"', match.group(1))

        if architectures is None or SUPPORTED_TEXT_ARCH not in architectures:
            raise ValueError(
                f"Model at {cfg_file} is not a dense Qwen3 text model: "
                f"expected architecture {SUPPORTED_TEXT_ARCH!r}, found {architectures!r}."
            )

        return {
            "status": "verified_local",
            "modality": modality,
            "arch": SUPPORTED_TEXT_ARCH,
            "architectures": architectures,
            "config_path": str(cfg_file),
        }

    # Remote HF ID: no network call in scaffold; validate basic identifier shape.
    if not model_id or any(ch.isspace() for ch in model_id):
        raise ValueError(f"Invalid model_id: {model_id!r}")

    return {
        "status": "deferred_remote",
        "modality": modality,
        "expected_arch": SUPPORTED_TEXT_ARCH,
        "model_id": model_id,
    }
