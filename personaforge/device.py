"""Backend resolution helper with auto CUDA VRAM threshold check and CPU fallback.

Import-clean: never imports ``torch`` or any ML stack library at module import time.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

VALID_BACKENDS: frozenset[str] = frozenset({"auto", "cuda", "cpu"})
DEFAULT_MIN_FREE_MIB: int = 4096


def _append_log(log_path: Path | str | None, message: str) -> None:
    if log_path is None:
        return
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(message.rstrip() + "\n")
        fh.flush()


def _probe_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _probe_free_mib(gpu_id: int) -> int | None:
    """Query free GPU VRAM in MiB via ``torch.cuda.mem_get_info`` (returns None on failure)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        count = int(torch.cuda.device_count())
        if count <= 0:
            return None
        # If CUDA_VISIBLE_DEVICES already pinned a single visible GPU, ordinal 0 maps to it.
        device_idx = gpu_id
        if device_idx >= count and count == 1 and os.environ.get("CUDA_VISIBLE_DEVICES"):
            device_idx = 0
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device_idx)
        return int(free_bytes // (1024 * 1024))
    except Exception:
        return None


def resolve_backend(
    *,
    explicit: str = "auto",
    gpu_id: int = 0,
    min_free_mib: int = DEFAULT_MIN_FREE_MIB,
    free_mib: int | None = None,
    cuda_available: bool | None = None,
    log_path: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve execution backend (``'cuda'`` or ``'cpu'``) with free-VRAM threshold check.

    Logic:
    - ``explicit == 'cpu'``: always returns ``'cpu'`` (never probes CUDA, never raises).
    - ``explicit == 'cuda'``: requires CUDA availability; raises ``RuntimeError`` if unavailable.
    - ``explicit == 'auto'``: chooses ``'cuda'`` iff ``cuda_available`` is True AND
      ``free_mib >= min_free_mib``; otherwise falls back cleanly to ``'cpu'`` without raising.

    Returns ``{'backend': 'cuda'|'cpu', 'free_mib': int|None, 'reason': str}``.
    """
    mode = explicit.strip().lower() if isinstance(explicit, str) else ""
    if mode not in VALID_BACKENDS:
        raise ValueError(
            f"Invalid backend {explicit!r}; expected one of {sorted(VALID_BACKENDS)}"
        )

    if mode == "cpu":
        resolved_free = int(free_mib) if free_mib is not None else None
        result: dict[str, Any] = {
            "backend": "cpu",
            "free_mib": resolved_free,
            "reason": "explicit backend 'cpu' selected",
        }
        _append_log(log_path, f"[device] backend=cpu ({result['reason']})")
        return result

    is_cuda = bool(cuda_available) if cuda_available is not None else _probe_cuda_available()

    if mode == "cuda":
        if not is_cuda:
            msg = (
                f"Explicit backend 'cuda' requested (gpu_id={gpu_id}), "
                "but CUDA is not available."
            )
            _append_log(log_path, f"[device] ERROR {msg}")
            raise RuntimeError(msg)
        detected_free = int(free_mib) if free_mib is not None else _probe_free_mib(gpu_id)
        free_desc = f"{detected_free} MiB free" if detected_free is not None else "free VRAM unknown"
        result = {
            "backend": "cuda",
            "free_mib": detected_free,
            "reason": f"explicit backend 'cuda' selected on gpu_id={gpu_id} ({free_desc})",
        }
        _append_log(log_path, f"[device] backend=cuda ({result['reason']})")
        return result

    # mode == "auto"
    if not is_cuda:
        result = {
            "backend": "cpu",
            "free_mib": None,
            "reason": "auto: CUDA unavailable; falling back to CPU",
        }
        _append_log(log_path, f"[device] backend=cpu ({result['reason']})")
        return result

    detected_free = int(free_mib) if free_mib is not None else _probe_free_mib(gpu_id)
    if detected_free is not None and detected_free >= min_free_mib:
        result = {
            "backend": "cuda",
            "free_mib": detected_free,
            "reason": (
                f"auto: CUDA gpu_id={gpu_id} has {detected_free} MiB free "
                f"(>= {min_free_mib} MiB threshold)"
            ),
        }
        _append_log(log_path, f"[device] backend=cuda ({result['reason']})")
        return result

    if detected_free is None:
        reason = (
            f"auto: CUDA gpu_id={gpu_id} free VRAM could not be queried "
            f"(need >= {min_free_mib} MiB); falling back to CPU"
        )
    else:
        reason = (
            f"auto: CUDA gpu_id={gpu_id} has only {detected_free} MiB free "
            f"(< {min_free_mib} MiB threshold); falling back to CPU"
        )
    result = {
        "backend": "cpu",
        "free_mib": detected_free,
        "reason": reason,
    }
    _append_log(log_path, f"[device] backend=cpu ({result['reason']})")
    return result
