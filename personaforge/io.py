"""Atomic filesystem writes, directory replacement, and SHA-256 helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml


def _fsync_dir(dir_path: Path) -> None:
    """Best-effort fsync of a directory descriptor (POSIX)."""
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Atomically write bytes to ``path`` via ``<path>.tmp`` + fsync + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        _fsync_dir(target.parent)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def atomic_write_text(path: Path | str, text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to ``path``."""
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path | str, obj: Any, *, indent: int = 2) -> Path:
    """Atomically write deterministically formatted JSON to ``path``."""
    serialized = json.dumps(obj, indent=indent, sort_keys=True) + "\n"
    return atomic_write_text(path, serialized)


def atomic_write_yaml(path: Path | str, obj: Any) -> Path:
    """Atomically write YAML to ``path``."""
    serialized = yaml.safe_dump(obj, sort_keys=False)
    return atomic_write_text(path, serialized)


def atomic_write_jsonl(path: Path | str, records: list[Any]) -> Path:
    """Atomically write JSON Lines (UTF-8, one JSON object per line) to ``path``."""
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    payload = ("\n".join(lines) + "\n") if lines else ""
    return atomic_write_text(path, payload)


def atomic_replace_file(src_tmp: Path | str, dst: Path | str) -> Path:
    """Fsync ``src_tmp`` and atomically replace ``dst``, then fsync parent dir."""
    src = Path(src_tmp)
    target = Path(dst)
    if not src.is_file():
        raise FileNotFoundError(f"Temporary file does not exist: {src}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(src), os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)
    os.replace(src, target)
    _fsync_dir(target.parent)
    return target


def atomic_dir_replace(src_tmp_dir: Path | str, dst_dir: Path | str) -> Path:
    """Fsync contents of ``src_tmp_dir`` and replace ``dst_dir`` cleanly."""
    src = Path(src_tmp_dir)
    dst = Path(dst_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    # Fsync every regular file and directory inside src before rename.
    for root, _, files in os.walk(src):
        root_path = Path(root)
        for name in files:
            file_path = root_path / name
            try:
                fd = os.open(str(file_path), os.O_RDONLY)
            except OSError:
                continue
            try:
                os.fsync(fd)
            except OSError:
                pass
            finally:
                os.close(fd)
        _fsync_dir(root_path)

    backup: Path | None = None
    if dst.exists():
        backup = dst.with_name(f"{dst.name}.bak.tmp")
        if backup.exists():
            shutil.rmtree(backup)
        os.replace(dst, backup)

    try:
        os.replace(src, dst)
        _fsync_dir(dst.parent)
    except BaseException:
        if backup is not None and backup.exists() and not dst.exists():
            os.replace(backup, dst)
        raise

    if backup is not None and backup.exists():
        shutil.rmtree(backup)

    return dst


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Return hex SHA-256 digest of a file on disk."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_json(obj: Any) -> str:
    """Return hex SHA-256 digest of a canonical JSON serialization."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canonical)
