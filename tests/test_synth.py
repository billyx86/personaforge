"""Fast CPU tests for Stage 2 (`synth`): cleaning, dedup, stratified split, filtering, packing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from personaforge.config import load_config
from personaforge.manifest import init_manifest
from personaforge.stages.stub import StageContext
from personaforge.stages.synth import (
    INSTRUCTION_PART,
    META_PROMPT_RE,
    RESPONSE_PART,
    clean_and_dedup_lines,
    clean_line,
    evaluate_candidate_prompt,
    parse_prompts_json,
    run_synth,
    stopword_stripped_overlap,
    stratified_split,
    synthesize_reverse_prompts,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_clean_line_nfkc_stage_directions_quotes_and_min_words() -> None:
    assert clean_line("# comment line ignored") is None
    assert clean_line("   ") is None
    assert clean_line("Too short") is None
    assert clean_line('  "Red clay on your boot heel."  ') == "Red clay on your boot heel."
    assert (
        clean_line("\u201c[leans forward] Look at the cuffs\u2014ink on the sleeve.\u201d")
        == "Look at the cuffs\u2014ink on the sleeve."
    )
    # Fullwidth NFKC normalization
    assert clean_line("\uff27\uff4f\uff4f\uff44 morning my dear friend.") == "Good morning my dear friend."


def test_clean_and_dedup_exact_near_and_order_independent() -> None:
    lines = [
        "# header",
        "Red clay on your boot heel today.",
        '"red clay on your boot heel today!"',  # exact alnum dup
        "Red clay on your boot heel today please",  # 7/8 = 0.875 >= 0.85 Jaccard near-dup
        "Fetch my lens and the telegraph timetable immediately.",
        "Too brief",
        "[sighs] Silence for a moment while I think.",
    ]
    cleaned1 = clean_and_dedup_lines(lines)
    cleaned2 = clean_and_dedup_lines(list(reversed(lines)))

    assert cleaned1 == cleaned2
    assert len(cleaned1) == 3
    assert cleaned1 == sorted(cleaned1)


def test_stratified_split_is_deterministic_disjoint_and_85_15() -> None:
    fixture = REPO_ROOT / "tests" / "fixtures" / "mini_holmes_30.txt"
    clean = clean_and_dedup_lines(fixture.read_text(encoding="utf-8").splitlines())
    assert len(clean) == 30

    train1, hold1 = stratified_split(clean, holdout_ratio=0.15, n_buckets=5, seed=42)
    train2, hold2 = stratified_split(clean, holdout_ratio=0.15, n_buckets=5, seed=42)

    assert train1 == train2
    assert hold1 == hold2
    assert set(train1).isdisjoint(set(hold1))
    assert len(train1) + len(hold1) == 30
    assert len(hold1) == 5  # 1 per quintile bucket of 6
    assert len(train1) == 25

    # Larger synthetic corpus checks exact 85/15 ratio (300 -> 255/45)
    big = [f"Line number {i} " + "word " * (3 + (i % 15)) for i in range(300)]
    big_train, big_hold = stratified_split(big, holdout_ratio=0.15, n_buckets=5, seed=42)
    assert len(big_train) == 255
    assert len(big_hold) == 45
    assert set(big_train).isdisjoint(set(big_hold))


@pytest.mark.parametrize(
    "bad_prompt",
    [
        "Stay in character and tell me what you see.",
        "Let us roleplay a Victorian detective scene now.",
        "Please act as a detective investigating this room.",
        "Pretend we are standing on Baker Street tonight.",
        "Keep your persona strict when answering my question.",
        "Can you give me a quote about mud?",
        "Write a line about footprints in the hallway.",
        "As an AI, what do you deduce here?",
        "Hey Sherlock, where did this mud come from?",
    ],
)
def test_meta_prompt_regex_rejects_all_forbidden_patterns(bad_prompt: str) -> None:
    assert META_PROMPT_RE.search(bad_prompt) is not None
    ok, reason = evaluate_candidate_prompt(
        bad_prompt,
        "Red clay on your boot heel. You walked from Hampstead before dawn.",
    )
    assert not ok
    assert reason == "meta_prompt"


def test_candidate_filter_length_overlap_and_duplicates() -> None:
    target = "Red clay on your boot heel. You walked from Hampstead before dawn."

    ok_short, r_short = evaluate_candidate_prompt("What is that?", target)
    assert not ok_short and r_short == "too_short"

    # High stopword-stripped overlap (>0.6)
    high_overlap_prompt = "Did red clay stay on your boot heel from Hampstead?"
    assert stopword_stripped_overlap(high_overlap_prompt, target) > 0.6
    ok_ov, r_ov = evaluate_candidate_prompt(high_overlap_prompt, target)
    assert not ok_ov and (r_ov or "").startswith("high_overlap")

    # Good natural prompt passes
    good = "How can you possibly tell where I came from this morning?"
    seen: set[str] = set()
    ok_good, r_good = evaluate_candidate_prompt(good, target, seen_normalized=seen)
    assert ok_good and r_good is None

    seen.add("how can you possibly tell where i came from this morning")
    ok_dup, r_dup = evaluate_candidate_prompt(good, target, seen_normalized=seen)
    assert not ok_dup and r_dup == "duplicate"


def test_parse_prompts_json_strict_and_recovery() -> None:
    assert parse_prompts_json('{"prompts": ["First question here?", "Second question here?"]}') == [
        "First question here?",
        "Second question here?",
    ]
    assert parse_prompts_json(
        '```json\n{"prompts": ["Prompt inside code fence?"]}\n```'
    ) == ["Prompt inside code fence?"]
    assert parse_prompts_json(
        'Sure! Here you go: {"prompts": ["Recovered from noisy prose?"]} thanks'
    ) == ["Recovered from noisy prose?"]
    assert parse_prompts_json(
        "{prompts: ['Single quoted recovery one?', 'Single quoted recovery two?']}"
    ) == ["Single quoted recovery one?", "Single quoted recovery two?"]
    assert parse_prompts_json("completely unparseable garbage without brackets") == []


def test_synthesize_retries_and_preserves_verbatim_assistant_line() -> None:
    target = "Ash from a Trichinopoly cigar falls in flakes; this gray dust is cheap Virginia shag."
    lines = [{"id": 0, "text": target, "split": "train"}]

    calls = 0

    def fake_gen(_target: str, _k: int, _temp: float) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            # First attempt has one meta-prompt and one too-short -> both rejected!
            return json.dumps({"prompts": ["Hey Sherlock what ash?", "Too short"]})
        return json.dumps(
            {
                "prompts": [
                    "What makes you doubt the tobacconist's testimony about this room?",
                    "Can you tell anything useful from the fireplace grate?",
                ]
            }
        )

    pairs, rejected = synthesize_reverse_prompts(
        lines,
        generate_fn=fake_gen,
        k_prompts=2,
        max_retries=2,
    )
    assert calls == 2
    assert len(pairs) == 2
    assert all(p["assistant"] == target for p in pairs)
    reasons = [r["reason"] for r in rejected]
    assert "meta_prompt" in reasons
    assert "too_short" in reasons


def test_run_synth_end_to_end_cpu_mocked(tmp_path: Path) -> None:
    cfg = load_config(
        REPO_ROOT / "configs" / "smoke_qwen3_0.6b.yaml",
        cli_overrides={"name": "synth-unit"},
    )
    run_dir = tmp_path / "synth-unit"
    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
        log_path=run_dir / "logs" / "synth.log",
    )

    counter = 0

    def fake_gen(_line: str, k: int, _temp: float) -> str:
        nonlocal counter
        counter += 1
        return json.dumps(
            {
                "prompts": [
                    f"Good evening sir, what detail caught your eye in case {counter}?",
                    f"Could you explain your deduction regarding incident {counter} please?",
                ][:k]
            }
        )

    def fake_replay(n_replay: int) -> list[dict[str, str]]:
        return [
            {
                "user": f"Explain general topic number {i} concisely.",
                "assistant": f"Here is a brief explanation of topic {i}.",
            }
            for i in range(n_replay)
        ]

    res = run_synth(ctx, generator_fn=fake_gen, replay_loader=fake_replay)
    expected_rel = {
        "data/clean_lines.jsonl",
        "data/train_lines.jsonl",
        "data/holdout_lines.jsonl",
        "data/synth_pairs.jsonl",
        "data/synth_rejected.jsonl",
        "data/train_sft.jsonl",
        "data/eval_sft.jsonl",
        "eval/holdout_eval.txt",
    }
    assert {art.path for art in res.outputs} == expected_rel

    train_sft = [
        json.loads(line)
        for line in (run_dir / "data" / "train_sft.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    eval_sft = [
        json.loads(line)
        for line in (run_dir / "data" / "eval_sft.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    holdout_lines = {
        json.loads(line)["text"]
        for line in (run_dir / "data" / "holdout_lines.jsonl").read_text(encoding="utf-8").splitlines()
    }

    # Verify holdout NEVER enters train_sft
    train_assistants = {row["messages"][2]["content"] for row in train_sft}
    assert holdout_lines.isdisjoint(train_assistants)

    # Verify replay count is round(50 / 3) = 17 (~25% of total)
    char_rows = [r for r in train_sft if r["source"] == "character"]
    replay_rows = [r for r in train_sft if r["source"] == "replay"]
    assert len(char_rows) == 50
    assert len(replay_rows) == round(50 / 3)

    # Verify ChatML structure, no <think>, and assistant mask markers
    for row in train_sft + eval_sft:
        assert "<think>" not in row["text"]
        assert INSTRUCTION_PART in row["text"]
        assert RESPONSE_PART in row["text"]
        assert row["assistant_mask_markers"]["instruction_part"] == INSTRUCTION_PART
        assert row["assistant_mask_markers"]["response_part"] == RESPONSE_PART

    holdout_eval = (run_dir / "eval" / "holdout_eval.txt").read_text(encoding="utf-8")
    assert "<|im_start|>system\n" in holdout_eval
    assert "<think>" not in holdout_eval
