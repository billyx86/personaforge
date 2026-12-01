"""Stage contracts and honest stub implementation for unimplemented stages."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from personaforge.config import RunConfig
from personaforge.manifest import Manifest, OutputArtifact


class StageNotImplementedError(NotImplementedError):
    """Raised when an honest stub stage is invoked outside dry-run."""


@dataclass(frozen=True)
class StageContext:
    """Runtime context passed to every stage callable."""

    config: RunConfig
    run_dir: Path
    manifest: Manifest
    dry_run: bool = False
    log_path: Path | None = None
    backend: str | None = None


@dataclass
class StageResult:
    """Outputs and telemetry produced by a completed stage."""

    outputs: list[OutputArtifact] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)


StageFn = Callable[[StageContext], StageResult]


class StubStage:
    """Honest stub stage: reports 'not implemented' and fails loudly."""

    is_stub: bool = True

    def __init__(self, stage_name: str) -> None:
        self.stage_name = stage_name

    def __call__(self, ctx: StageContext) -> StageResult:
        msg = f"Stage '{self.stage_name}' is not implemented yet."
        print(f"[personaforge] {msg}", file=sys.stderr)
        raise StageNotImplementedError(msg)


def make_stub(stage_name: str) -> StubStage:
    """Construct an honest stub stage for ``stage_name``."""
    return StubStage(stage_name)
