"""Shared fixtures: keep backend auto-resolution hermetic across Linux CI and Apple-silicon dev boxes."""

from __future__ import annotations

import pytest

from personaforge import device


@pytest.fixture(autouse=True)
def _no_ambient_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend MLX is absent unless a test passes ``mlx_available=`` explicitly.

    Without this, ``backend='auto'`` resolves to ``'mlx'`` on a Mac with the ``[mlx]`` extra
    installed, which would make CUDA/CPU fallback tests machine-dependent.
    """
    monkeypatch.setattr(device, "_probe_mlx_available", lambda: False)
