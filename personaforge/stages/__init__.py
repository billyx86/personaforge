"""Stage registry mapping the 7 pipeline stages to their implementations."""

from __future__ import annotations

from personaforge.manifest import STAGE_ORDER
from personaforge.stages.stub import (
    StageContext,
    StageFn,
    StageNotImplementedError,
    StageResult,
    StubStage,
    make_stub,
)
from personaforge.stages.validate import run_validate

_REGISTRY: dict[str, StageFn] = {
    "validate": run_validate,
    "synth": make_stub("synth"),
    "train": make_stub("train"),
    "merge": make_stub("merge"),
    "export": make_stub("export"),
    "eval": make_stub("eval"),
    "card": make_stub("card"),
}


def get(stage_name: str) -> StageFn:
    """Return the registered stage callable for ``stage_name``."""
    if stage_name not in _REGISTRY:
        raise KeyError(
            f"Unknown stage {stage_name!r}; valid stages: {', '.join(STAGE_ORDER)}"
        )
    return _REGISTRY[stage_name]


def is_stub(stage_name: str) -> bool:
    """Return True if ``stage_name`` is currently backed by an honest stub."""
    fn = get(stage_name)
    return bool(getattr(fn, "is_stub", False))


def list_stages() -> tuple[str, ...]:
    """Return the canonical ordered tuple of stage names."""
    return STAGE_ORDER


__all__ = [
    "STAGE_ORDER",
    "StageContext",
    "StageFn",
    "StageNotImplementedError",
    "StageResult",
    "StubStage",
    "get",
    "is_stub",
    "list_stages",
]
