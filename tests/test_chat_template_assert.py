"""Synthetic CPU tests for Stage 4 (`merge`) chat-template round-trip and artifact checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from personaforge.stages.merge import (
    REQUIRED_MERGED_FILES,
    assert_chat_template_roundtrip,
    capture_special_token_ids,
    verify_merged_artifacts,
)


class _FakeChatMLTokenizer:
    """Minimal ChatML tokenizer stub exercising the exact merge round-trip contract."""

    def __init__(
        self,
        *,
        token_ids: dict[str, int] | None = None,
        eos_token_id: int = 151645,
        unk_token_id: int = 0,
        leak_think: bool = False,
        corrupt_order: bool = False,
    ) -> None:
        self._token_ids = token_ids or {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
        }
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id
        self._leak_think = leak_think
        self._corrupt_order = corrupt_order

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._token_ids.get(token, -1)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        seq = list(reversed(messages)) if self._corrupt_order else messages
        for msg in seq:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if self._leak_think or enable_thinking:
                parts.append("<think>\n\n</think>\n")
        return "".join(parts)


def test_chat_template_roundtrip_passes_and_preserves_special_ids() -> None:
    tok = _FakeChatMLTokenizer()
    ref_ids = capture_special_token_ids(tok)
    assert ref_ids == {
        "<|im_start|>": 151644,
        "<|im_end|>": 151645,
        "eos_token_id": 151645,
    }

    report = assert_chat_template_roundtrip(
        tok,
        "You are Sherlock Holmes of 221B Baker Street.",
        reference_special_tokens=ref_ids,
    )
    assert report["ok"] is True
    assert report["thinking_tags_absent"] is True
    assert report["special_token_ids"] == ref_ids


def test_chat_template_roundtrip_fails_on_think_leakage() -> None:
    tok = _FakeChatMLTokenizer(leak_think=True)
    with pytest.raises(AssertionError, match="<think>"):
        assert_chat_template_roundtrip(tok, "System prompt.")


def test_chat_template_roundtrip_fails_on_corrupted_marker_order() -> None:
    tok = _FakeChatMLTokenizer(corrupt_order=True)
    with pytest.raises(AssertionError, match="expected marker"):
        assert_chat_template_roundtrip(tok, "System prompt.")


def test_chat_template_roundtrip_fails_on_special_token_id_drift() -> None:
    base_tok = _FakeChatMLTokenizer()
    ref_ids = capture_special_token_ids(base_tok)

    drifted_tok = _FakeChatMLTokenizer(
        token_ids={"<|im_start|>": 151644, "<|im_end|>": 999999}
    )
    with pytest.raises(AssertionError, match="drifted"):
        assert_chat_template_roundtrip(
            drifted_tok,
            "System prompt.",
            reference_special_tokens=ref_ids,
        )


def test_capture_special_token_ids_rejects_missing_or_unk_tokens() -> None:
    broken_tok = _FakeChatMLTokenizer(token_ids={"<|im_start|>": 0, "<|im_end|>": 151645})
    with pytest.raises(ValueError, match="required special token"):
        capture_special_token_ids(broken_tok)


def test_verify_merged_artifacts_checks_presence_and_non_empty(tmp_path: Path) -> None:
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()
    for name in REQUIRED_MERGED_FILES:
        (merged_dir / name).write_text("{}", encoding="utf-8")

    assert verify_merged_artifacts(merged_dir) == list(REQUIRED_MERGED_FILES)

    # Empty file must fail
    (merged_dir / "tokenizer.json").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="empty"):
        verify_merged_artifacts(merged_dir)

    # Missing file must fail
    (merged_dir / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        verify_merged_artifacts(merged_dir)
