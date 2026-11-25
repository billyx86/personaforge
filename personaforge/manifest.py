"""Run manifest schema, status machine, atomic persistence, and resume checks."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from personaforge import __version__
from personaforge.io import atomic_write_json, sha256_file, sha256_json

STAGE_ORDER: tuple[str, ...] = (
    "validate",
    "synth",
    "train",
    "merge",
    "export",
    "eval",
    "card",
)


class StageStatus(str, Enum):
    """Allowed stage states in manifest.json."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class OutputArtifact(BaseModel):
    """Single tracked output produced by a stage."""

    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str
    bytes: int = Field(ge=0)

    @classmethod
    def from_path(cls, path: Path | str, *, base_dir: Path | None = None) -> "OutputArtifact":
        """Build an ``OutputArtifact`` by hashing an existing file on disk."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Output artifact does not exist: {file_path}")
        rel = str(file_path.relative_to(base_dir)) if base_dir is not None else str(file_path)
        return cls(
            path=rel,
            sha256=sha256_file(file_path),
            bytes=file_path.stat().st_size,
        )


class StageRecord(BaseModel):
    """Execution record for a single pipeline stage."""

    model_config = ConfigDict(extra="forbid")

    status: StageStatus = StageStatus.PENDING
    input_hash: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    duration_s: float | None = None
    outputs: list[OutputArtifact] = Field(default_factory=list)
    telemetry: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts)


class Manifest(BaseModel):
    """Persistent run manifest stored at ``runs/<name>/manifest.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    run_name: str
    personaforge_version: str = __version__
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)
    stages: dict[str, StageRecord] = Field(
        default_factory=lambda: {name: StageRecord() for name in STAGE_ORDER}
    )

    def _get_record(self, stage: str) -> StageRecord:
        if stage not in self.stages:
            raise KeyError(f"Unknown stage {stage!r}; expected one of {STAGE_ORDER}")
        return self.stages[stage]

    def mark_running(self, stage: str, input_hash: str) -> StageRecord:
        """Transition ``stage`` to ``running``."""
        now = _utc_now()
        rec = self._get_record(stage)
        rec.status = StageStatus.RUNNING
        rec.input_hash = input_hash
        rec.started_at = now
        rec.finished_at = None
        rec.duration_s = None
        rec.error = None
        self.updated_at = now
        return rec

    def mark_done(
        self,
        stage: str,
        *,
        outputs: list[OutputArtifact] | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> StageRecord:
        """Transition ``stage`` to ``done`` and record outputs/telemetry."""
        now = _utc_now()
        rec = self._get_record(stage)
        started = _parse_iso(rec.started_at)
        finished = _parse_iso(now)
        rec.status = StageStatus.DONE
        rec.finished_at = now
        rec.duration_s = (
            round((finished - started).total_seconds(), 4)
            if started is not None and finished is not None
            else 0.0
        )
        rec.outputs = list(outputs) if outputs is not None else []
        rec.telemetry = dict(telemetry) if telemetry is not None else {}
        rec.error = None
        self.updated_at = now
        return rec

    def mark_failed(
        self,
        stage: str,
        error: str,
        *,
        telemetry: dict[str, Any] | None = None,
    ) -> StageRecord:
        """Transition ``stage`` to ``failed`` with an honest error message."""
        now = _utc_now()
        rec = self._get_record(stage)
        started = _parse_iso(rec.started_at)
        finished = _parse_iso(now)
        rec.status = StageStatus.FAILED
        rec.finished_at = now
        rec.duration_s = (
            round((finished - started).total_seconds(), 4)
            if started is not None and finished is not None
            else 0.0
        )
        if telemetry is not None:
            rec.telemetry = dict(telemetry)
        rec.error = error
        self.updated_at = now
        return rec


def manifest_path(run_dir: Path | str) -> Path:
    """Return canonical path ``<run_dir>/manifest.json``."""
    return Path(run_dir) / "manifest.json"


def init_manifest(run_name: str) -> Manifest:
    """Create a fresh ``Manifest`` with all 7 stages set to ``pending``."""
    return Manifest(run_name=run_name)


def load_manifest(path: Path | str) -> Manifest:
    """Load and validate a ``Manifest`` from JSON on disk."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return Manifest.model_validate(raw)


def save_manifest(manifest: Manifest, path: Path | str) -> Path:
    """Atomically write ``manifest`` to ``path``."""
    return atomic_write_json(path, manifest.model_dump(mode="json"))


def load_or_init_manifest(run_dir: Path | str, run_name: str) -> Manifest:
    """Load existing manifest if present, otherwise initialize a new one."""
    mpath = manifest_path(run_dir)
    if mpath.exists():
        return load_manifest(mpath)
    return init_manifest(run_name)


def compute_input_hash(
    config_slice: dict[str, Any],
    upstream_outputs: dict[str, list[OutputArtifact]],
) -> str:
    """Compute SHA-256 over a stage's config slice and upstream output hashes."""
    payload = {
        "config": config_slice,
        "upstream": {
            stage: [{"path": o.path, "sha256": o.sha256} for o in outputs]
            for stage, outputs in sorted(upstream_outputs.items())
        },
    }
    return sha256_json(payload)


def _resolve_output_path(output_path: str, run_dir: Path) -> Path:
    p = Path(output_path)
    return p if p.is_absolute() else (run_dir / p)


def can_skip_stage(
    manifest: Manifest,
    stage: str,
    expected_input_hash: str,
    run_dir: Path | str,
) -> bool:
    """Return True iff ``stage`` is done, its ``input_hash`` matches, and outputs exist."""
    rec = manifest.stages.get(stage)
    if rec is None or rec.status != StageStatus.DONE:
        return False
    if rec.input_hash != expected_input_hash:
        return False

    base = Path(run_dir)
    for art in rec.outputs:
        target = _resolve_output_path(art.path, base)
        if not target.exists():
            return False
        if target.is_file() and sha256_file(target) != art.sha256:
            return False
    return True
