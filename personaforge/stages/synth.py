"""Stage 2 (`synth`): corpus cleaning, stratified split, in-process reverse-prompting, and ChatML packing.

Design note (in-process generation vs llama-server):
Reverse-prompt generation runs IN-PROCESS on the base model rather than spawning
a separate ``llama-server`` process. A single process reuses the project
training environment and GPU allocation, avoids managing a
background HTTP server lifecycle per stage, and guarantees that no persistent
daemon process remains after ``synth`` completes or fails. On CUDA hosts, the
base model is loaded via ``unsloth.FastLanguageModel`` (imported before
``transformers``/``torch``) solely for inference; on CPU-only hosts, it falls
back cleanly to ``transformers.AutoModelForCausalLM``.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from personaforge.device import mlx_peak_memory_mib, release_cuda_memory, release_mlx_memory, resolve_backend
from personaforge.io import atomic_write_jsonl, atomic_write_text
from personaforge.manifest import OutputArtifact
from personaforge.stages.stub import StageContext, StageResult

# Meta-prompt rejection regex for reverse-prompt candidates.
META_PROMPT_RE = re.compile(
    r"(?i)\b(character|roleplay|act as|pretend|persona|quote|write a line|as an ai|sherlock)\b"
)

_STAGE_DIRECTION_RE = re.compile(r"\[[^\]]*\]")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_OUTER_QUOTE_CHARS = "\"'`\u201c\u201d\u2018\u2019"

INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "again",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def _append_log(log_path: Path | None, message: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(message.rstrip() + "\n")
        fh.flush()


def alnum_tokens(text: str) -> list[str]:
    """Extract lowercased alphanumeric unigrams from ``text``."""
    return _ALNUM_TOKEN_RE.findall(text.lower())


def clean_line(raw: str, *, min_words: int = 3) -> str | None:
    """NFKC-normalize, strip ``[stage directions]`` and outer quotes/whitespace.

    Returns ``None`` if the line is empty, a comment, or shorter than ``min_words``.
    """
    stripped = raw.strip()
    if not stripped or stripped.startswith("#"):
        return None

    text = unicodedata.normalize("NFKC", stripped)
    text = _STAGE_DIRECTION_RE.sub(" ", text)
    text = " ".join(text.split())

    # Iteratively strip outer quotes and surrounding whitespace.
    prev = None
    while text and text != prev:
        prev = text
        text = text.strip()
        if len(text) >= 2 and text[0] in _OUTER_QUOTE_CHARS and text[-1] in _OUTER_QUOTE_CHARS:
            text = text[1:-1].strip()
        elif text and text[0] in _OUTER_QUOTE_CHARS:
            text = text[1:].strip()
        elif text and text[-1] in _OUTER_QUOTE_CHARS:
            text = text[:-1].strip()

    text = " ".join(text.split())
    if len(text.split()) < min_words:
        return None
    return text


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    """Compute set Jaccard similarity between two token sets."""
    if not tokens_a and not tokens_b:
        return 1.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def clean_and_dedup_lines(
    raw_lines: Iterable[str],
    *,
    jaccard_threshold: float = 0.85,
    min_words: int = 3,
) -> list[str]:
    """Clean, exact-dedup, deterministically sort, and Jaccard near-dedup lines."""
    exact_map: dict[str, str] = {}
    for raw in raw_lines:
        cleaned = clean_line(raw, min_words=min_words)
        if cleaned is None:
            continue
        toks = alnum_tokens(cleaned)
        if not toks:
            continue
        exact_key = " ".join(toks)
        # Keep lexicographically smallest canonical representation for determinism.
        if exact_key not in exact_map or cleaned < exact_map[exact_key]:
            exact_map[exact_key] = cleaned

    sorted_candidates = sorted(exact_map.values())
    kept: list[str] = []
    kept_token_sets: list[set[str]] = []

    for line in sorted_candidates:
        tset = set(alnum_tokens(line))
        if any(jaccard_similarity(tset, prev) >= jaccard_threshold for prev in kept_token_sets):
            continue
        kept.append(line)
        kept_token_sets.append(tset)

    return kept


def stratified_split(
    lines: list[str],
    *,
    holdout_ratio: float = 0.15,
    n_buckets: int = 5,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deterministic 85/15 split stratified by word-count quantile buckets.

    Lines are sorted by ``(word_count, text)``, partitioned into ``n_buckets``
    (default 5) equal-rank quantile buckets, shuffled deterministically with
    ``seed``, and split via largest-remainder allocation so every bucket
    contributes proportionally to ``holdout``.
    """
    n = len(lines)
    if n == 0:
        return [], []
    if n == 1:
        return list(lines), []

    ranked = sorted(lines, key=lambda s: (len(s.split()), s))
    k_buckets = min(max(1, n_buckets), n)
    buckets: list[list[str]] = [[] for _ in range(k_buckets)]
    for idx, line in enumerate(ranked):
        bucket_idx = (idx * k_buckets) // n
        buckets[bucket_idx].append(line)

    target_holdout = max(1, min(n - 1, int(n * holdout_ratio + 0.5)))

    # Largest-remainder allocation across buckets, never taking an entire bucket if avoidable.
    raw_quotas = [len(b) * target_holdout / n for b in buckets]
    holdout_counts = [int(q) for q in raw_quotas]
    remainder = target_holdout - sum(holdout_counts)

    # Tie-break deterministically by (-fractional_part, bucket_index).
    order = sorted(
        range(k_buckets),
        key=lambda i: (-(raw_quotas[i] - holdout_counts[i]), i),
    )
    for i in order:
        if remainder <= 0:
            break
        if holdout_counts[i] < len(buckets[i]):
            holdout_counts[i] += 1
            remainder -= 1

    rng = random.Random(seed)
    train_lines: list[str] = []
    holdout_lines: list[str] = []

    for b_idx, bucket in enumerate(buckets):
        shuffled = list(bucket)
        rng.shuffle(shuffled)
        h_count = holdout_counts[b_idx]
        holdout_lines.extend(shuffled[:h_count])
        train_lines.extend(shuffled[h_count:])

    train_lines.sort()
    holdout_lines.sort()
    return train_lines, holdout_lines


def stopword_stripped_overlap(candidate: str, target_line: str) -> float:
    """Compute stopword-stripped unigram overlap of ``candidate`` against ``target_line``."""
    cand_tokens = {t for t in alnum_tokens(candidate) if t not in STOPWORDS}
    if not cand_tokens:
        return 0.0
    target_tokens = {t for t in alnum_tokens(target_line) if t not in STOPWORDS}
    if not target_tokens:
        return 0.0
    return len(cand_tokens & target_tokens) / len(cand_tokens)


def evaluate_candidate_prompt(
    candidate: str,
    target_line: str,
    *,
    seen_normalized: set[str] | None = None,
    min_words: int = 4,
    max_overlap: float = 0.6,
) -> tuple[bool, str | None]:
    """Validate a synthesized reverse-prompt candidate.

    Returns ``(True, None)`` if accepted, else ``(False, rejection_reason)``.
    """
    text = " ".join(unicodedata.normalize("NFKC", candidate).strip().split())
    if not text:
        return False, "empty"
    if len(text.split()) < min_words:
        return False, "too_short"
    if META_PROMPT_RE.search(text):
        return False, "meta_prompt"
    overlap = stopword_stripped_overlap(text, target_line)
    if overlap > max_overlap:
        return False, f"high_overlap:{overlap:.3f}"
    norm_key = " ".join(alnum_tokens(text))
    if seen_normalized is not None and norm_key in seen_normalized:
        return False, "duplicate"
    return True, None


def parse_prompts_json(raw_text: str) -> list[str]:
    """Parse ``{"prompts": [str, ...]}`` from model output with regex recovery."""
    if not raw_text:
        return []

    cleaned = raw_text.strip()
    # Strip markdown code fences if present.
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    def _extract_list(obj: Any) -> list[str]:
        if isinstance(obj, dict) and isinstance(obj.get("prompts"), list):
            return [str(p).strip() for p in obj["prompts"] if isinstance(p, str) and p.strip()]
        return []

    # 1. Strict JSON parse.
    try:
        parsed = json.loads(cleaned)
        prompts = _extract_list(parsed)
        if prompts:
            return prompts
    except json.JSONDecodeError:
        pass

    # 2. Extract outermost JSON object containing "prompts".
    obj_match = re.search(r'\{[^{}]*"prompts"\s*:\s*\[[^\]]*\][^{}]*\}', cleaned, re.DOTALL)
    if obj_match:
        try:
            parsed = json.loads(obj_match.group(0))
            prompts = _extract_list(parsed)
            if prompts:
                return prompts
        except json.JSONDecodeError:
            pass

    # 3. Regex recovery for `{prompts: [...]}` (quoted or unquoted key).
    arr_match = re.search(r'["\']?prompts["\']?\s*:\s*\[([^\]]*)\]', cleaned, re.DOTALL)
    if arr_match:
        inner = arr_match.group(1)
        items = re.findall(r'"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\'', inner)
        recovered: list[str] = []
        for dbl, sgl in items:
            raw_item = dbl if dbl else sgl
            try:
                val = json.loads(f'"{raw_item}"') if dbl else raw_item
            except json.JSONDecodeError:
                val = raw_item
            val = val.strip()
            if val:
                recovered.append(val)
        if recovered:
            return recovered

    return []


def format_chatml(system_prompt: str, user_prompt: str, assistant_text: str) -> str:
    """Render a single-turn ChatML training example with no ``<think>`` block."""
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_text}<|im_end|>\n"
    )


def pack_chatml_sample(
    system_prompt: str,
    user_prompt: str,
    assistant_text: str,
    *,
    tokenizer: Any = None,
) -> str:
    """Pack a (system, user, assistant) turn into ChatML screened with ``enable_thinking=False``."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    rendered: str | None = None
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

    if not rendered:
        rendered = format_chatml(system_prompt, user_prompt, assistant_text)

    # Qwen3's official Jinja template injects an empty closed <think>\n\n</think>\n\n block
    # on assistant turns even with enable_thinking=False; strip that empty marker while still
    # failing loudly on any non-empty or malformed <think> leakage.
    rendered = rendered.replace("<think>\n\n</think>\n\n", "")

    if "<think>" in rendered or "</think>" in rendered:
        raise ValueError("Packed ChatML sample leaked <think> tags despite enable_thinking=False")
    if INSTRUCTION_PART not in rendered or RESPONSE_PART not in rendered:
        raise ValueError("Packed ChatML sample is missing expected user/assistant ChatML markers")
    return rendered


def build_holdout_eval_text(
    holdout_samples: list[dict[str, Any]],
    *,
    max_tokens: int = 4000,
    tokenizer: Any = None,
) -> tuple[str, int]:
    """Assemble ``eval/holdout_eval.txt`` (~2-4K tokens of held-out ChatML turns for KLD)."""
    chunks: list[str] = []
    total_tokens = 0

    for sample in holdout_samples:
        text = sample["text"]
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            tok_count = len(tokenizer.encode(text, add_special_tokens=False))
        else:
            # Deterministic word-based fallback (~1.3 tokens per whitespace word).
            tok_count = max(1, int(round(len(text.split()) * 1.3)))

        if chunks and total_tokens + tok_count > max_tokens:
            break
        chunks.append(text.rstrip("\n"))
        total_tokens += tok_count

    return ("\n\n".join(chunks) + "\n") if chunks else "", total_tokens


def _build_reverse_prompt_messages(target_line: str, k_prompts: int) -> list[dict[str, str]]:
    sys_msg = (
        "You generate natural, in-world conversational user utterances that would "
        "prompt a speaker to reply with a given line verbatim. Output ONLY valid JSON "
        'matching {"prompts": ["...", "..."]} with no extra prose or markdown. '
        "Never mention roleplay, characters, personas, quotes, AI, or character names."
    )
    user_msg = (
        f"Write exactly {k_prompts} distinct, natural user turns (each at least 5 words, "
        "avoiding repeating words from the reply) to which the following reply would be "
        "a natural direct response.\n\n"
        f"Reply: {target_line}\n\n"
        'Return strict JSON: {"prompts": [...]}'
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


class _InProcessReversePromptGenerator:
    """Context-managed in-process reverse-prompt generator (no persistent daemon).

    Uses ``unsloth.FastLanguageModel`` on CUDA GPUs (imported before
    ``transformers``/``torch``), ``mlx_lm`` on Apple silicon (backend ``mlx``),
    or ``transformers.AutoModelForCausalLM`` on CPU.
    """

    def __init__(
        self,
        *,
        model_id: str,
        gpu_id: int,
        max_seq_length: int,
        load_in_4bit: bool,
        backend: str = "auto",
        seed: int | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.seed = seed
        self.gpu_id = gpu_id
        self.max_seq_length = max_seq_length
        self.load_in_4bit = load_in_4bit
        self.requested_backend = backend
        self.log_path = log_path
        self.model: Any = None
        self.tokenizer: Any = None
        self.backend: str = "uninitialized"
        self.resolved_backend: str = "cpu"
        self.peak_vram_mib: float | None = None
        self._torch: Any = None
        self._mlx: Any = None

    def __enter__(self) -> _InProcessReversePromptGenerator:
        backend_info = resolve_backend(
            explicit=self.requested_backend,
            gpu_id=self.gpu_id,
            log_path=self.log_path,
        )
        chosen = backend_info["backend"]
        self.resolved_backend = chosen
        _append_log(
            self.log_path,
            f"[synth] resolved backend={chosen} "
            f"(free_mib={backend_info['free_mib']}, reason={backend_info['reason']})",
        )

        if chosen == "mlx":
            from personaforge.stages.mlx_backend import MLXGenerator

            self._mlx = MLXGenerator(self.model_id, seed=self.seed, log_path=self.log_path)
            self.model = self._mlx.model
            self.tokenizer = self._mlx.tokenizer
            self.backend = "mlx"
        elif chosen == "cuda":
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)

            # Import unsloth BEFORE transformers/torch when running on CUDA.
            unsloth_mod = None
            try:
                import unsloth as _unsloth  # noqa: F401

                unsloth_mod = _unsloth
            except ImportError:
                unsloth_mod = None

            import torch

            self._torch = torch
            if unsloth_mod is not None:
                torch.cuda.reset_peak_memory_stats()
                _append_log(
                    self.log_path,
                    f"[synth] loading base model in-process via unsloth.FastLanguageModel "
                    f"(model={self.model_id}, gpu={self.gpu_id}, 4bit={self.load_in_4bit})",
                )
                self.model, self.tokenizer = unsloth_mod.FastLanguageModel.from_pretrained(
                    model_name=self.model_id,
                    max_seq_length=self.max_seq_length,
                    dtype=torch.bfloat16,
                    load_in_4bit=self.load_in_4bit,
                )
                unsloth_mod.FastLanguageModel.for_inference(self.model)
                self.backend = "unsloth_gpu"
            else:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                torch.cuda.reset_peak_memory_stats()
                _append_log(
                    self.log_path,
                    f"[synth] loading base model in-process via transformers.AutoModelForCausalLM "
                    f"(model={self.model_id}, device=cuda)",
                )
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                )
                self.model.eval()
                self.backend = "transformers_cuda"
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._torch = torch
            _append_log(
                self.log_path,
                f"[synth] loading base model in-process via transformers.AutoModelForCausalLM "
                f"(model={self.model_id}, device=cpu, dtype=float32)",
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float32,
                device_map=None,
            )
            self.model.eval()
            self.backend = "transformers_cpu"

        return self

    def generate(
        self,
        target_line: str,
        *,
        k_prompts: int = 2,
        temperature: float = 0.7,
        max_new_tokens: int = 128,
        timeout_s: float = 300.0,
    ) -> str:
        """Generate raw JSON candidate text for ``target_line`` with a 300s cap."""
        messages = _build_reverse_prompt_messages(target_line, k_prompts)
        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        if self._mlx is not None:
            text, mlx_elapsed = self._mlx.generate(
                prompt_text,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
            )
            if mlx_elapsed >= timeout_s:
                _append_log(
                    self.log_path,
                    f"[synth] WARNING: generation hit {timeout_s:.0f}s timeout ({mlx_elapsed:.1f}s)",
                )
            return text

        from transformers import MaxTimeCriteria, StoppingCriteriaList

        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[-1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.eos_token_id,
            "stopping_criteria": StoppingCriteriaList([MaxTimeCriteria(max_time=timeout_s)]),
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        t0 = time.monotonic()
        with self._torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        elapsed = time.monotonic() - t0
        if elapsed >= timeout_s:
            _append_log(
                self.log_path,
                f"[synth] WARNING: generation hit {timeout_s:.0f}s timeout ({elapsed:.1f}s)",
            )

        new_tokens = output_ids[0][input_len:]
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.resolved_backend == "cuda" and self._torch is not None and self._torch.cuda.is_available():
            try:
                self.peak_vram_mib = round(
                    self._torch.cuda.max_memory_allocated() / (1024 * 1024), 2
                )
            except Exception:
                pass
        if self._mlx is not None:
            self.peak_vram_mib = mlx_peak_memory_mib()
            self._mlx.close()
            self._mlx = None
            self.model = None
            self.tokenizer = None
            release_mlx_memory(log_path=self.log_path)
            return
        self.model = None
        self.tokenizer = None
        self._torch = None
        release_cuda_memory(log_path=self.log_path)


def _load_replay_pairs(
    *,
    dataset_id: str,
    n_replay: int,
    seed: int,
    max_tokens: int = 512,
    tokenizer: Any = None,
    log_path: Path | None = None,
) -> list[dict[str, str]]:
    """Stream up to ``n_replay`` first-turn (user, assistant) pairs <= 512 tokens."""
    if n_replay <= 0:
        return []

    from datasets import load_dataset

    _append_log(
        log_path,
        f"[synth] sampling {n_replay} replay rows from {dataset_id} (streaming, seed={seed})",
    )
    ds = load_dataset(dataset_id, split="train_sft", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=1000)

    collected: list[dict[str, str]] = []
    for row in ds:
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            continue
        user_msg = None
        asst_msg = None
        for msg in messages:
            role = msg.get("role")
            content = str(msg.get("content", "")).strip()
            if role == "user" and user_msg is None and content:
                user_msg = content
            elif role == "assistant" and user_msg is not None and asst_msg is None and content:
                asst_msg = content
                break
        if not user_msg or not asst_msg:
            continue

        combined = f"{user_msg}\n{asst_msg}"
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            tok_len = len(tokenizer.encode(combined, add_special_tokens=False))
        else:
            tok_len = int(round(len(combined.split()) * 1.3))
        if tok_len > max_tokens:
            continue

        collected.append({"user": user_msg, "assistant": asst_msg})
        if len(collected) >= n_replay:
            break

    return collected


def synthesize_reverse_prompts(
    lines: list[dict[str, Any]],
    *,
    generate_fn: Callable[[str, int, float], str],
    k_prompts: int = 2,
    temperature: float = 0.7,
    max_retries: int = 2,
    log_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run reverse-prompt generation + candidate filtering + retries over ``lines``.

    Every accepted pair preserves the character line VERBATIM as ``assistant``.
    """
    accepted_pairs: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []

    for item in lines:
        line_id = item["id"]
        target_line = item["text"]
        split_name = item["split"]
        seen_norm: set[str] = set()
        line_prompts: list[str] = []

        for attempt in range(max_retries + 1):
            needed = k_prompts - len(line_prompts)
            if needed <= 0:
                break
            try:
                raw_out = generate_fn(target_line, max(k_prompts, needed), temperature)
            except Exception as exc:
                msg = f"generation_error:{type(exc).__name__}:{exc}"
                _append_log(
                    log_path,
                    f"[synth] line_id={line_id} attempt={attempt} failed: {msg}",
                )
                rejected_records.append(
                    {
                        "line_id": line_id,
                        "split": split_name,
                        "target_line": target_line,
                        "candidate": "",
                        "reason": msg,
                        "attempt": attempt,
                    }
                )
                continue

            candidates = parse_prompts_json(raw_out)
            if not candidates:
                rejected_records.append(
                    {
                        "line_id": line_id,
                        "split": split_name,
                        "target_line": target_line,
                        "candidate": raw_out[:300],
                        "reason": "json_parse_failed",
                        "attempt": attempt,
                    }
                )
                continue

            for cand in candidates:
                if len(line_prompts) >= k_prompts:
                    break
                ok, reason = evaluate_candidate_prompt(
                    cand,
                    target_line,
                    seen_normalized=seen_norm,
                )
                if ok:
                    clean_cand = " ".join(unicodedata.normalize("NFKC", cand).strip().split())
                    seen_norm.add(" ".join(alnum_tokens(clean_cand)))
                    line_prompts.append(clean_cand)
                else:
                    rejected_records.append(
                        {
                            "line_id": line_id,
                            "split": split_name,
                            "target_line": target_line,
                            "candidate": cand,
                            "reason": reason or "rejected",
                            "attempt": attempt,
                        }
                    )

        for p_idx, prompt_text in enumerate(line_prompts):
            accepted_pairs.append(
                {
                    "line_id": line_id,
                    "prompt_idx": p_idx,
                    "split": split_name,
                    "user": prompt_text,
                    "assistant": target_line,  # VERBATIM character line
                }
            )

    return accepted_pairs, rejected_records


def run_synth(
    ctx: StageContext,
    *,
    generator_fn: Callable[[str, int, float], str] | None = None,
    replay_loader: Callable[[int], list[dict[str, str]]] | None = None,
    tokenizer: Any = None,
) -> StageResult:
    """Execute Stage 2 (`synth`) with atomic JSONL/text outputs and manifest telemetry."""
    cfg = ctx.config
    lines_file = Path(cfg.lines_path).expanduser()
    if not lines_file.is_file():
        raise FileNotFoundError(f"Character lines file not found: {lines_file}")

    raw_lines = lines_file.read_text(encoding="utf-8").splitlines()
    clean_lines = clean_and_dedup_lines(raw_lines)
    if len(clean_lines) < 2:
        raise ValueError(
            f"Corpus at {lines_file} produced only {len(clean_lines)} clean line(s); "
            "need at least 2 lines to build train/holdout splits."
        )

    train_texts, holdout_texts = stratified_split(
        clean_lines,
        holdout_ratio=0.15,
        n_buckets=5,
        seed=cfg.seed,
    )
    assert set(train_texts).isdisjoint(set(holdout_texts)), "Holdout leaked into train split!"

    data_dir = ctx.run_dir / "data"
    eval_dir = ctx.run_dir / "eval"
    data_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    clean_records = [
        {"id": idx, "text": txt, "word_count": len(txt.split())}
        for idx, txt in enumerate(clean_lines)
    ]
    id_by_text = {rec["text"]: rec["id"] for rec in clean_records}
    train_records = [
        {"id": id_by_text[txt], "text": txt, "word_count": len(txt.split()), "split": "train"}
        for txt in train_texts
    ]
    holdout_records = [
        {"id": id_by_text[txt], "text": txt, "word_count": len(txt.split()), "split": "holdout"}
        for txt in holdout_texts
    ]

    clean_path = atomic_write_jsonl(data_dir / "clean_lines.jsonl", clean_records)
    train_lines_path = atomic_write_jsonl(data_dir / "train_lines.jsonl", train_records)
    holdout_lines_path = atomic_write_jsonl(data_dir / "holdout_lines.jsonl", holdout_records)

    _append_log(
        ctx.log_path,
        f"[synth] cleaned={len(clean_records)} train_lines={len(train_records)} "
        f"holdout_lines={len(holdout_records)} (seed={cfg.seed})",
    )

    all_split_records = train_records + holdout_records
    backend = "injected"
    peak_vram_mib: float | None = None
    active_tokenizer = tokenizer

    try:
        if generator_fn is not None:
            pairs, rejected = synthesize_reverse_prompts(
                all_split_records,
                generate_fn=generator_fn,
                k_prompts=cfg.synth.k_prompts,
                temperature=cfg.synth.temperature,
                max_retries=cfg.synth.max_retries,
                log_path=ctx.log_path,
            )
        else:
            with _InProcessReversePromptGenerator(
                model_id=cfg.model_id,
                gpu_id=cfg.gpu_id,
                max_seq_length=cfg.train.max_seq_length,
                load_in_4bit=cfg.train.load_in_4bit,
                backend=ctx.backend or cfg.backend,
                seed=cfg.seed,
                log_path=ctx.log_path,
            ) as gen:
                backend = gen.backend
                active_tokenizer = gen.tokenizer

                def _gen_call(line_text: str, k: int, temp: float) -> str:
                    return gen.generate(
                        line_text,
                        k_prompts=k,
                        temperature=temp,
                        max_new_tokens=128,
                        timeout_s=300.0,
                    )

                pairs, rejected = synthesize_reverse_prompts(
                    all_split_records,
                    generate_fn=_gen_call,
                    k_prompts=cfg.synth.k_prompts,
                    temperature=cfg.synth.temperature,
                    max_retries=cfg.synth.max_retries,
                    log_path=ctx.log_path,
                )
            peak_vram_mib = gen.peak_vram_mib

        train_char_pairs = [p for p in pairs if p["split"] == "train"]
        holdout_char_pairs = [p for p in pairs if p["split"] == "holdout"]
        if not train_char_pairs:
            raise RuntimeError(
                "Synthesis produced 0 accepted training pairs. Inspect data/synth_rejected.jsonl."
            )

        # Replay mixing: N_replay = round(N_char * r / (1 - r)) -> round(N_char / 3) for r=0.25.
        replay_ratio = cfg.synth.replay_ratio
        n_replay = (
            round(len(train_char_pairs) * replay_ratio / (1.0 - replay_ratio))
            if replay_ratio > 0.0
            else 0
        )
        replay_sys = cfg.synth.replay_system_prompt or cfg.replay_system_prompt
        if replay_loader is not None:
            replay_pairs = replay_loader(n_replay)
        else:
            replay_pairs = _load_replay_pairs(
                dataset_id=cfg.synth.replay_dataset,
                n_replay=n_replay,
                seed=cfg.seed,
                max_tokens=512,
                tokenizer=active_tokenizer,
                log_path=ctx.log_path,
            )

        mask_markers = {
            "instruction_part": INSTRUCTION_PART,
            "response_part": RESPONSE_PART,
        }

        train_sft_rows: list[dict[str, Any]] = []
        for p in train_char_pairs:
            packed = pack_chatml_sample(
                cfg.system_prompt,
                p["user"],
                p["assistant"],
                tokenizer=active_tokenizer,
            )
            train_sft_rows.append(
                {
                    "text": packed,
                    "messages": [
                        {"role": "system", "content": cfg.system_prompt},
                        {"role": "user", "content": p["user"]},
                        {"role": "assistant", "content": p["assistant"]},
                    ],
                    "source": "character",
                    "line_id": str(p["line_id"]),
                    "assistant_mask_markers": mask_markers,
                }
            )

        for idx, rp in enumerate(replay_pairs):
            packed = pack_chatml_sample(
                replay_sys,
                rp["user"],
                rp["assistant"],
                tokenizer=active_tokenizer,
            )
            train_sft_rows.append(
                {
                    "text": packed,
                    "messages": [
                        {"role": "system", "content": replay_sys},
                        {"role": "user", "content": rp["user"]},
                        {"role": "assistant", "content": rp["assistant"]},
                    ],
                    "source": "replay",
                    "line_id": f"replay-{idx}",
                    "assistant_mask_markers": mask_markers,
                }
            )

        rng = random.Random(cfg.seed)
        rng.shuffle(train_sft_rows)

        eval_sft_rows: list[dict[str, Any]] = []
        for p in holdout_char_pairs:
            packed = pack_chatml_sample(
                cfg.system_prompt,
                p["user"],
                p["assistant"],
                tokenizer=active_tokenizer,
            )
            eval_sft_rows.append(
                {
                    "text": packed,
                    "messages": [
                        {"role": "system", "content": cfg.system_prompt},
                        {"role": "user", "content": p["user"]},
                        {"role": "assistant", "content": p["assistant"]},
                    ],
                    "source": "holdout",
                    "line_id": str(p["line_id"]),
                    "assistant_mask_markers": mask_markers,
                }
            )

        # Holdout KLD evaluation corpus (~2-4K tokens of held-out ChatML turns, NEVER trained on).
        holdout_eval_text, holdout_eval_tokens = build_holdout_eval_text(
            eval_sft_rows,
            max_tokens=4000,
            tokenizer=active_tokenizer,
        )

        pairs_path = atomic_write_jsonl(data_dir / "synth_pairs.jsonl", pairs)
        rejected_path = atomic_write_jsonl(data_dir / "synth_rejected.jsonl", rejected)
        train_sft_path = atomic_write_jsonl(data_dir / "train_sft.jsonl", train_sft_rows)
        eval_sft_path = atomic_write_jsonl(data_dir / "eval_sft.jsonl", eval_sft_rows)
        holdout_eval_path = atomic_write_text(eval_dir / "holdout_eval.txt", holdout_eval_text)

        _append_log(
            ctx.log_path,
            f"[synth] DONE backend={backend} train_char_pairs={len(train_char_pairs)} "
            f"replay_pairs={len(replay_pairs)} eval_pairs={len(eval_sft_rows)} "
            f"rejected={len(rejected)} holdout_eval_tokens={holdout_eval_tokens} "
            f"peak_vram_mib={peak_vram_mib}",
        )

        artifact_paths = [
            clean_path,
            train_lines_path,
            holdout_lines_path,
            pairs_path,
            rejected_path,
            train_sft_path,
            eval_sft_path,
            holdout_eval_path,
        ]
        outputs = [OutputArtifact.from_path(p, base_dir=ctx.run_dir) for p in artifact_paths]
    finally:
        active_tokenizer = None
        release_cuda_memory(log_path=ctx.log_path)
    return StageResult(
        outputs=outputs,
        telemetry={
            "backend": backend,
            "raw_lines": len(raw_lines),
            "clean_lines": len(clean_records),
            "train_lines": len(train_records),
            "holdout_lines": len(holdout_records),
            "train_char_pairs": len(train_char_pairs),
            "holdout_char_pairs": len(holdout_char_pairs),
            "replay_pairs": len(replay_pairs),
            "train_sft_rows": len(train_sft_rows),
            "eval_sft_rows": len(eval_sft_rows),
            "rejected_candidates": len(rejected),
            "holdout_eval_tokens": holdout_eval_tokens,
            "peak_vram_mib": peak_vram_mib,
        },
    )
