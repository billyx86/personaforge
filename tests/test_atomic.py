"""Tests for atomic filesystem writes, directory replacement, and hashing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from personaforge.io import (
    atomic_dir_replace,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    atomic_write_yaml,
    sha256_bytes,
    sha256_file,
    sha256_json,
)


def test_atomic_write_bytes_and_no_leftover_tmp(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "data.bin"
    payload = b"\x00\x01personaforge\xff"
    written = atomic_write_bytes(target, payload)
    assert written == target
    assert target.read_bytes() == payload
    assert not (target.parent / "data.bin.tmp").exists()
    assert sha256_file(target) == sha256_bytes(payload)


def test_atomic_write_text_overwrites_existing(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    atomic_write_text(target, "version 1\n")
    atomic_write_text(target, "version 2\n")
    assert target.read_text(encoding="utf-8") == "version 2\n"
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_json_and_yaml_roundtrip(tmp_path: Path) -> None:
    obj = {"b": 2, "a": [1, 2, 3]}
    jpath = tmp_path / "sample.json"
    ypath = tmp_path / "sample.yaml"

    atomic_write_json(jpath, obj)
    atomic_write_yaml(ypath, obj)

    assert json.loads(jpath.read_text(encoding="utf-8")) == obj
    assert yaml.safe_load(ypath.read_text(encoding="utf-8")) == obj
    assert not jpath.with_name("sample.json.tmp").exists()
    assert not ypath.with_name("sample.yaml.tmp").exists()


def test_failed_atomic_write_preserves_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "manifest.json"
    atomic_write_json(target, {"status": "good"})

    # Non-JSON-serializable object fails before replacing target; existing file stays intact.
    with pytest.raises(TypeError):
        atomic_write_json(target, {"bad": object()})

    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "good"}
    assert not target.with_name("manifest.json.tmp").exists()


def test_atomic_dir_replace_creates_and_replaces(tmp_path: Path) -> None:
    src1 = tmp_path / "merged.tmp"
    src1.mkdir()
    (src1 / "config.json").write_text('{"v": 1}', encoding="utf-8")

    dst = tmp_path / "merged"
    atomic_dir_replace(src1, dst)
    assert not src1.exists()
    assert (dst / "config.json").read_text(encoding="utf-8") == '{"v": 1}'

    src2 = tmp_path / "merged2.tmp"
    src2.mkdir()
    (src2 / "config.json").write_text('{"v": 2}', encoding="utf-8")

    atomic_dir_replace(src2, dst)
    assert not src2.exists()
    assert (dst / "config.json").read_text(encoding="utf-8") == '{"v": 2}'
    assert not (tmp_path / "merged.bak.tmp").exists()


def test_sha256_json_is_key_order_independent() -> None:
    h1 = sha256_json({"a": 1, "b": {"y": 2, "x": 3}})
    h2 = sha256_json({"b": {"x": 3, "y": 2}, "a": 1})
    assert h1 == h2
