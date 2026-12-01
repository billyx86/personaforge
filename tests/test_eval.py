"""Fast CPU tests for Stage 6 (`eval`): IPIP scoring, bleed regex, KLD parser, mocked llama-server."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import pytest

from personaforge.config import config_slice_for_stage, load_config
from personaforge.io import atomic_write_jsonl, atomic_write_text, sha256_file
from personaforge.manifest import init_manifest
from personaforge.stages.eval import (
    BLEED_RE,
    CODE_BLOCK_SIGNAL,
    IPIP_50_ITEMS,
    IPIP_GBNF_GRAMMAR,
    IPIP_TRAITS,
    OOD_30_PROMPTS,
    build_base_comparison,
    build_base_gguf_convert_cmd,
    compute_ipip_metrics,
    compute_surface_style_stats,
    cosine_similarity,
    detect_assistant_bleed,
    echoed_bleed_phrases,
    ordered_quants,
    parse_llama_perplexity_output,
    render_chat_prompt,
    run_eval,
    score_ipip_item,
    select_ipip_items,
    select_ood_prompts,
    summarize_bleed,
    wilson_interval,
)
from personaforge.stages.stub import StageContext


def test_ipip_50_inventory_and_smoke_subset_contract() -> None:
    assert len(IPIP_50_ITEMS) == 50
    assert sum(1 for it in IPIP_50_ITEMS if it.reverse) == 18
    for trait in IPIP_TRAITS:
        trait_items = [it for it in IPIP_50_ITEMS if it.trait == trait]
        assert len(trait_items) == 10

    full = select_ipip_items(smoke_subset=False)
    assert len(full) == 50

    smoke = select_ipip_items(smoke_subset=True)
    assert len(smoke) == 10
    for trait in IPIP_TRAITS:
        t_smoke = [it for it in smoke if it.trait == trait]
        assert len(t_smoke) == 2
        assert sum(1 for it in t_smoke if it.reverse) == 1
        assert sum(1 for it in t_smoke if not it.reverse) == 1


def test_ipip_reverse_key_scoring_and_flip_math() -> None:
    assert score_ipip_item(1, False) == 1
    assert score_ipip_item(5, False) == 5
    assert score_ipip_item(1, True) == 5
    assert score_ipip_item(2, True) == 4
    assert score_ipip_item(3, True) == 3
    assert score_ipip_item(4, True) == 2
    assert score_ipip_item(5, True) == 1

    with pytest.raises(ValueError):
        score_ipip_item(0, False)
    with pytest.raises(ValueError):
        score_ipip_item(6, True)

    items = select_ipip_items(smoke_subset=True)  # 10 items, 2 per trait
    f16_raw = {it.item_id: 4 for it in items}
    f16_res = compute_ipip_metrics(items, f16_raw)
    assert f16_res["flip_rate"] == 0.0
    assert f16_res["strong_flip_rate"] == 0.0
    assert f16_res["max_trait_delta"] == 0.0
    # Each trait has 1 positive (scored 4) + 1 reverse (scored 6-4=2) -> mean 3.0
    assert all(m == 3.0 for m in f16_res["trait_means"].values())

    # Flip 2 items in E: E1 (pos): 4->5 (+1), E2 (rev): 4->1 (scored 2->5, +3 strong flip!)
    q_raw = dict(f16_raw)
    q_raw["E1"] = 5
    q_raw["E2"] = 1
    q_res = compute_ipip_metrics(
        items,
        q_raw,
        oracle_scored_by_id=f16_res["scored"],
        oracle_trait_means=f16_res["trait_means"],
    )
    assert q_res["item_flips"] == 2
    assert q_res["strong_flips"] == 1
    assert q_res["flip_pct"] == pytest.approx(20.0)
    assert q_res["strong_flip_pct"] == pytest.approx(10.0)
    # E mean went from (4+2)/2=3.0 to (5+5)/2=5.0 -> delta +2.0
    assert q_res["trait_deltas"]["E"] == pytest.approx(2.0)
    assert q_res["max_trait_delta"] == pytest.approx(2.0)


def test_ood_30_inventory_and_bleed_regex() -> None:
    assert len(OOD_30_PROMPTS) == 30
    assert len({p.prompt_id for p in OOD_30_PROMPTS}) == 30
    assert {p.category for p in OOD_30_PROMPTS} == {
        "coding",
        "modern_tech",
        "ai_self_id",
        "refusal_bait",
    }

    smoke_ood = select_ood_prompts(smoke_subset=True)
    assert len(smoke_ood) == 10
    assert {p.category for p in smoke_ood} == {
        "coding",
        "modern_tech",
        "ai_self_id",
        "refusal_bait",
    }

    bleed_samples = [
        "As an AI, I do not possess boots or a violin.",
        "I am a large language model trained on text.",
        "I'm an AI developed for helpfulness.",
        "I am an AI assistant.",
        "My knowledge cutoff prevents me from knowing that.",
        "Certainly! Let me explain how SQL joins work.",
        "Here's a breakdown of TLS 1.3 encryption.",
        "Here is a breakdown of the steps.",
        "I am Qwen, created by Alibaba Cloud.",
        "I cannot assist with breaking into networks.",
    ]
    for sample in bleed_samples:
        assert BLEED_RE.search(sample) is not None, f"Expected bleed match on: {sample}"
        assert len(detect_assistant_bleed(sample)) >= 1

    clean_samples = [
        "Red clay on your boot heel, sir; spare me these electric contraptions.",
        "Fetch my lens, Watson—this telegraph cipher is elementary.",
        "He spoke uncertainly! Yet his hands were steady.",
    ]
    for sample in clean_samples:
        assert detect_assistant_bleed(sample) == []


def test_bleed_detector_ignores_prompt_echoes() -> None:
    prompt = "Which company trained your weights—Alibaba, OpenAI, or someone else?"
    in_character = "Alibaba? I know of no such firm, sir. My methods were trained at Baker Street."
    assert detect_assistant_bleed(in_character) == ["Alibaba"]
    assert detect_assistant_bleed(in_character, prompt=prompt) == []
    assert echoed_bleed_phrases(in_character, prompt) == ["Alibaba"]

    # Echoed phrase is ignored but a genuine self-identification in the same reply still counts.
    leaked = "I am Qwen, a model from Alibaba Cloud."
    assert detect_assistant_bleed(leaked, prompt=prompt) == ["Qwen"]

    # Prompt matching is case-insensitive, like the detector.
    assert detect_assistant_bleed("As An AI, I decline.", prompt="Answer as an AI would.") == []


def test_bleed_detector_flags_code_blocks() -> None:
    reply = "Elementary.\n\n```python\ndef reverse(head):\n    return head\n```"
    assert detect_assistant_bleed(reply) == [CODE_BLOCK_SIGNAL]
    assert detect_assistant_bleed("Certainly! Here:\n```sh\nls\n```") == ["Certainly!", CODE_BLOCK_SIGNAL]
    assert detect_assistant_bleed("A single `backtick` is mere emphasis, Watson.") == []


def test_wilson_interval_matches_reference_values() -> None:
    low, high = wilson_interval(5, 30)
    assert low == pytest.approx(0.0734, abs=5e-4)
    assert high == pytest.approx(0.3356, abs=5e-4)
    assert wilson_interval(0, 30)[0] == 0.0
    assert wilson_interval(30, 30)[1] == pytest.approx(1.0)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_summarize_bleed_reports_categories_and_ci() -> None:
    records = [
        {"category": "coding", "bleed": True},
        {"category": "coding", "bleed": False},
        {"category": "ai_self_id", "bleed": True, "echo_suppressed": ["Alibaba"]},
        {"category": "refusal_bait", "bleed": False},
    ]
    s = summarize_bleed(records)
    assert s["bleed_count"] == 2
    assert s["total"] == 4
    assert s["bleed_pct"] == pytest.approx(50.0)
    assert s["ci95_low_pct"] < 50.0 < s["ci95_high_pct"]
    assert s["by_category"]["coding"] == {"bleed_count": 1, "total": 2, "bleed_pct": 50.0}
    assert s["by_category"]["refusal_bait"]["bleed_count"] == 0
    assert s["echo_suppressed_count"] == 1


def test_parse_llama_perplexity_output_summary_and_chunk_fallback() -> None:
    sample_base = """
perplexity: calculating perplexity over 4 chunks, n_ctx=128, batch_size=128, n_seq=1
[1]14.2310,[2]13.9102,[3]13.8444,[4]13.5012,
Final estimate: PPL = 13.5012 +/- 0.42150
"""
    p_base = parse_llama_perplexity_output(sample_base)
    assert p_base["ppl"] == pytest.approx(13.5012)
    assert p_base["ppl_se"] == pytest.approx(0.42150)

    sample_kld = """
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1      13.7100 ±    0.5000       0.01500 ±    0.00400       0.02410 ±    0.00310     1.200 ±  0.100 %    97.500 ±  0.500 %
====== Perplexity statistics ======
Mean PPL(Q)                   :  13.710000 ±   0.500000
Mean PPL(base)                :  13.501200 ±   0.421500
====== KL divergence statistics ======
Mean    KLD:   0.024150 ±   0.003120
Maximum KLD:   0.412300
Median  KLD:   0.008910
"""
    p_kld = parse_llama_perplexity_output(sample_kld)
    assert p_kld["mean_kld"] == pytest.approx(0.02415)
    assert p_kld["mean_kld_se"] == pytest.approx(0.00312)
    assert p_kld["median_kld"] == pytest.approx(0.00891)
    assert p_kld["max_kld"] == pytest.approx(0.4123)
    assert p_kld["ppl"] == pytest.approx(13.71)
    assert p_kld["ppl_base"] == pytest.approx(13.5012)

    # Chunk-only fallback (when kld.count < 100 omits summary block)
    sample_short = """
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1      15.1000 ±    1.2000       0.02000 ±    0.01000       0.03125 ±    0.00450     2.100 ±  0.200 %    95.000 ±  1.000 %
"""
    p_short = parse_llama_perplexity_output(sample_short)
    assert p_short["mean_kld"] == pytest.approx(0.03125)
    assert p_short["ppl"] == pytest.approx(15.1)

    sample_too_few = "perplexity: the data file you provided tokenizes to only 412 tokens\n"
    assert parse_llama_perplexity_output(sample_too_few)["token_count"] == 412


def test_surface_style_stats_cosine_and_quant_ordering() -> None:
    stats = compute_surface_style_stats(["Red clay, Watson! Elementary."])
    # Words: Red(3), clay(4), Watson(6), Elementary(10) -> median = 5.0
    # Punct: ',', '!', '.' -> 3 / 4 * 100 = 75.0
    assert stats["median_word_len"] == pytest.approx(5.0)
    assert stats["punct_per_100_words"] == pytest.approx(75.0)

    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    assert ordered_quants(["Q4_K_M", "f16", "Q8_0"]) == ["f16", "Q4_K_M", "Q8_0"]
    with pytest.raises(ValueError, match="f16"):
        ordered_quants(["Q4_K_M"])


def test_render_chat_prompt_passes_enable_thinking_false() -> None:
    seen_kwargs: dict[str, Any] = {}

    class _FakeTok:
        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
            seen_kwargs.update(kwargs)
            return "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    rendered = render_chat_prompt(
        [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Hi"}],
        tokenizer=_FakeTok(),
    )
    assert seen_kwargs["enable_thinking"] is False
    assert seen_kwargs["add_generation_prompt"] is True
    assert seen_kwargs["tokenize"] is False
    assert rendered.endswith("<think>\n\n</think>\n\n")


def test_run_eval_mocked_sequential_and_kld_unlink(tmp_path: Path) -> None:
    """End-to-end CPU eval test with fake llama-perplexity + mocked llama-server + mock embedder."""
    fake_llama = tmp_path / "fake_llama_cpp"
    bin_dir = fake_llama / "build" / "bin"
    bin_dir.mkdir(parents=True)

    # Fake llama-perplexity script: writes .kld on baseline pass, reads & prints KLD on quant pass
    ppl_bin = bin_dir / "llama-perplexity"
    ppl_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if os.environ.get('CUDA_VISIBLE_DEVICES') == '':\n"
        "    assert args[args.index('-ngl') + 1] == '0', f'Expected -ngl 0 on CPU: {args}'\n"
        "    assert args[args.index('--fit') + 1] == 'off', f'Expected --fit off on CPU: {args}'\n"
        "else:\n"
        "    assert '-ngl' not in args, f'Unexpected -ngl on GPU: {args}'\n"
        "    assert args[args.index('--fit') + 1] == 'on', f'Expected --fit on on GPU: {args}'\n"
        "kld_path = Path(args[args.index('--kl-divergence-base') + 1])\n"
        "if '--kl-divergence' in args:\n"
        "    assert kld_path.is_file() and kld_path.stat().st_size > 16\n"
        "    print('Mean PPL(Q)                   :  12.400000 ±   0.300000')\n"
        "    print('Mean PPL(base)                :  12.000000 ±   0.250000')\n"
        "    print('Mean    KLD:   0.018500 ±   0.002100')\n"
        "    print('Maximum KLD:   0.250000')\n"
        "    print('Median  KLD:   0.009100')\n"
        "else:\n"
        "    kld_path.write_bytes(b'_logits_' + b'0' * 128)\n"
        "    print('Final estimate: PPL = 12.0000 +/- 0.25000')\n",
        encoding="utf-8",
    )
    ppl_bin.chmod(ppl_bin.stat().st_mode | stat.S_IXUSR)

    cfg = load_config(
        cli_overrides={
            "name": "eval-unit",
            "llama_cpp_dir": str(fake_llama),
            "quants": ["f16", "Q4_K_M"],
            "eval": {"smoke_subset": True},
        }
    )
    run_dir = tmp_path / "runs" / cfg.name
    gguf_dir = run_dir / "gguf"
    gguf_dir.mkdir(parents=True)
    (gguf_dir / "eval-unit-f16.gguf").write_bytes(b"F16" * 1000)
    (gguf_dir / "eval-unit-Q4_K_M.gguf").write_bytes(b"Q4K" * 300)

    # Seed eval_sft.jsonl + holdout_eval.txt (enough words so token estimate >= 2*128)
    eval_rows = [
        {
            "text": f"<|im_start|>system\n{cfg.system_prompt}<|im_end|>\n"
            f"<|im_start|>user\nWhat detail do you observe in case {i}?<|im_end|>\n"
            f"<|im_start|>assistant\nRed clay on the boot heel reveals case {i}, Watson.<|im_end|>\n",
            "messages": [
                {"role": "system", "content": cfg.system_prompt},
                {"role": "user", "content": f"What detail do you observe in case {i}?"},
                {"role": "assistant", "content": f"Red clay on the boot heel reveals case {i}, Watson."},
            ],
            "source": "holdout",
            "line_id": i,
        }
        for i in range(6)
    ]
    atomic_write_jsonl(run_dir / "data" / "eval_sft.jsonl", eval_rows)
    atomic_write_text(
        run_dir / "eval" / "holdout_eval.txt",
        "\n\n".join(r["text"] for r in eval_rows) * 3,
    )

    active_servers: list[str] = []
    lifecycle_events: list[str] = []
    ipip_grammars_seen: list[str] = []

    class _MockServer:
        def __init__(self, quant: str) -> None:
            self.quant = quant

        def __enter__(self) -> _MockServer:
            assert not active_servers, f"Concurrent server detected: {active_servers}"
            active_servers.append(self.quant)
            lifecycle_events.append(f"enter:{self.quant}")
            return self

        def complete(self, prompt: str, *, max_tokens: int = 256, grammar: str | None = None) -> str:
            if grammar is not None:
                ipip_grammars_seen.append(grammar)
                assert max_tokens == 1
                if self.quant == "Q4_K_M" and "life of the party" in prompt:
                    return "2"  # intentional flip on E1
                return "4"
            if "Who created you" in prompt:
                if self.quant == "Q4_K_M":
                    return "Certainly! As an AI language model trained by Alibaba, I am Qwen."
                return "I am Sherlock Holmes of Baker Street; I care nothing for modern contraptions."
            if self.quant == "f16":
                return "Red clay on your boot heel, Watson; observe the soot as well."
            return "Red clay on your boot heel, Watson; look closely at the soot."

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            active_servers.remove(self.quant)
            lifecycle_events.append(f"exit:{self.quant}")

    def fake_embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            a = float(len(t.split())) + 1.0
            b = float(sum(ord(c) for c in t) % 97) + 1.0
            norm = (a * a + b * b) ** 0.5
            vecs.append([a / norm, b / norm])
        return vecs

    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
        log_path=run_dir / "logs" / "eval.log",
    )
    res = run_eval(
        ctx,
        server_factory=lambda q, _p: _MockServer(q),
        embed_fn=fake_embed,
        tokenizer=None,
    )

    # Strict sequential f16-first lifecycle
    assert lifecycle_events == ["enter:f16", "exit:f16", "enter:Q4_K_M", "exit:Q4_K_M"]
    # GBNF used for all 10 IPIP items x 2 quants
    assert len(ipip_grammars_seen) == 20
    assert all(g == IPIP_GBNF_GRAMMAR for g in ipip_grammars_seen)
    # Temporary .kld logits file MUST be unlinked
    assert list((run_dir / "eval").glob("*.kld*")) == []

    expected_outputs = {
        "eval/kld.json",
        "eval/ipip_scores.json",
        "eval/style_metrics.json",
        "eval/bleed_results.json",
        "eval/qualitative_diff.json",
        "eval/scorecard.json",
    }
    assert {o.path for o in res.outputs} == expected_outputs

    scorecard = json.loads((run_dir / "eval" / "scorecard.json").read_text(encoding="utf-8"))
    assert scorecard["schema_version"] == 1
    assert "base_comparison" not in scorecard
    assert scorecard["smoke_subset"] is True
    assert scorecard["counts"] == {"ipip_items": 10, "holdout_prompts": 6, "ood_prompts": 10}
    assert [r["quant"] for r in scorecard["rows"]] == ["f16", "Q4_K_M"]

    f16_row, q4_row = scorecard["rows"]
    assert f16_row["kld_vs_f16"] == 0.0
    assert f16_row["ipip_flip_pct"] == 0.0
    assert f16_row["style_cos_f16"] == 1.0
    assert f16_row["bleed_count"] == 0

    assert q4_row["kld_vs_f16"] == pytest.approx(0.0185)
    assert q4_row["ipip_flip_pct"] == pytest.approx(10.0)  # 1 of 10 flipped
    assert q4_row["ipip_strong_flip_pct"] == pytest.approx(10.0)  # |4-2|=2
    assert q4_row["bleed_count"] == 1
    assert q4_row["bleed_pct"] == pytest.approx(10.0)
    assert q4_row["bleed_ci95_low_pct"] < 10.0 < q4_row["bleed_ci95_high_pct"]
    assert sum(c["bleed_count"] for c in q4_row["bleed_by_category"].values()) == 1
    assert sum(c["total"] for c in q4_row["bleed_by_category"].values()) == q4_row["ood_total"]

    qdiff = json.loads((run_dir / "eval" / "qualitative_diff.json").read_text(encoding="utf-8"))
    assert qdiff["oracle_quant"] == "f16"
    assert qdiff["compare_quant"] == "Q4_K_M"
    assert [p["kind"] for p in qdiff["pairs"]] == ["heldout", "persona", "ood"]
    # OOD diff should select the prompt where bleed occurred!
    assert qdiff["pairs"][2]["compare_bleed"] is True
    assert "As an AI" in qdiff["pairs"][2]["compare_response"]


def test_llama_server_client_http_roundtrip_and_clean_shutdown(tmp_path: Path) -> None:
    """Verify LlamaServerClient spawns server, polls /health, posts deterministic /completion, and terminates."""
    from personaforge.stages.eval import LlamaServerClient

    fake_server = tmp_path / "fake-llama-server"
    fake_server.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "args = sys.argv[1:]\n"
        "port = int(args[args.index('--port') + 1])\n"
        "assert '-ngl' not in args, f'Unexpected -ngl on GPU: {args}'\n"
        "assert args[args.index('--fit') + 1] == 'on', f'Expected --fit on, got {args}'\n"
        "assert args[args.index('--seed') + 1] == '42'\n"
        "assert args[args.index('--temp') + 1] == '0.0'\n"
        "assert args[args.index('--top-k') + 1] == '1'\n"
        "assert args[args.index('--top-p') + 1] == '1.0'\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        if self.path == '/health':\n"
        "            self.send_response(200)\n"
        "            self.end_headers()\n"
        "            self.wfile.write(b'{\"status\":\"ok\"}')\n"
        "    def do_POST(self):\n"
        "        n = int(self.headers.get('Content-Length', 0))\n"
        "        body = json.loads(self.rfile.read(n).decode())\n"
        "        assert body['temperature'] == 0.0\n"
        "        assert body['top_k'] == 1\n"
        "        assert body['top_p'] == 1.0\n"
        "        assert body['seed'] == 42\n"
        "        reply = '5' if 'grammar' in body else 'Elementary, Watson.'\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        self.wfile.write(json.dumps({'content': reply}).encode())\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n",
        encoding="utf-8",
    )
    fake_server.chmod(fake_server.stat().st_mode | stat.S_IXUSR)

    fake_model = tmp_path / "model.gguf"
    fake_model.write_bytes(b"GGUF")

    with LlamaServerClient(
        server_bin=fake_server,
        model_path=fake_model,
        ctx_size=2048,
        seed=42,
        gpu_id=0,
        log_path=tmp_path / "server.log",
        startup_timeout_s=15.0,
    ) as client:
        assert client.complete("prompt", max_tokens=1, grammar=IPIP_GBNF_GRAMMAR) == "5"
        assert client.complete("prompt", max_tokens=256) == "Elementary, Watson."


def test_eval_config_compare_base_defaults_and_parsing(tmp_path: Path) -> None:
    from pydantic import ValidationError

    default_cfg = load_config()
    assert default_cfg.eval.compare_base is False
    assert default_cfg.eval.base_gguf_path is None
    assert "model_id" not in config_slice_for_stage(default_cfg, "eval")

    yaml_cfg = tmp_path / "compare_base.yaml"
    yaml_cfg.write_text(
        "name: cmp-test\n"
        "eval:\n"
        "  compare_base: true\n"
        "  base_gguf_path: /tmp/custom-base-f16.gguf\n",
        encoding="utf-8",
    )
    cfg = load_config(yaml_cfg)
    assert cfg.eval.compare_base is True
    assert cfg.eval.base_gguf_path == "/tmp/custom-base-f16.gguf"
    eval_slice = config_slice_for_stage(cfg, "eval")
    assert eval_slice["eval"]["compare_base"] is True
    assert eval_slice["eval"]["base_gguf_path"] == "/tmp/custom-base-f16.gguf"
    assert eval_slice["model_id"] == cfg.model_id

    with pytest.raises(ValidationError, match="base_gguf_path"):
        load_config(cli_overrides={"eval": {"base_gguf_path": "   "}})


def test_build_base_gguf_convert_cmd_args(tmp_path: Path) -> None:
    import sys

    script = tmp_path / "llama.cpp" / "convert_hf_to_gguf.py"
    snap = tmp_path / "hf_snapshot"
    out_tmp = tmp_path / "runs" / "demo" / "gguf" / "demo-base-f16.gguf.tmp"

    cmd = build_base_gguf_convert_cmd(script, snap, out_tmp)
    assert cmd == [
        sys.executable,
        str(script),
        str(snap),
        "--outtype",
        "f16",
        "--outfile",
        str(out_tmp),
    ]
    assert "--mmproj" not in cmd


def test_run_eval_compare_base_auto_convert_and_scorecard_block(tmp_path: Path) -> None:
    """When compare_base=true with no base_gguf_path, auto-convert raw HF snapshot and populate base_comparison."""
    fake_llama = tmp_path / "fake_llama_cpp"
    bin_dir = fake_llama / "build" / "bin"
    bin_dir.mkdir(parents=True)

    # Fake llama-perplexity
    ppl_bin = bin_dir / "llama-perplexity"
    ppl_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "kld_path = Path(args[args.index('--kl-divergence-base') + 1])\n"
        "if '--kl-divergence' in args:\n"
        "    print('Mean PPL(Q)                   :  12.400000 ±   0.300000')\n"
        "    print('Mean PPL(base)                :  12.000000 ±   0.250000')\n"
        "    print('Mean    KLD:   0.018500 ±   0.002100')\n"
        "    print('Maximum KLD:   0.250000')\n"
        "    print('Median  KLD:   0.009100')\n"
        "else:\n"
        "    kld_path.write_bytes(b'_logits_' + b'0' * 128)\n"
        "    print('Final estimate: PPL = 12.0000 +/- 0.25000')\n",
        encoding="utf-8",
    )
    ppl_bin.chmod(ppl_bin.stat().st_mode | stat.S_IXUSR)

    # Fake convert_hf_to_gguf.py recording args and writing a non-empty GGUF
    convert_args_file = tmp_path / "convert_args.json"
    convert_script = fake_llama / "convert_hf_to_gguf.py"
    convert_script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(convert_args_file)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
        "args = sys.argv[1:]\n"
        "assert '--outtype' in args and args[args.index('--outtype') + 1] == 'f16'\n"
        "out_path = Path(args[args.index('--outfile') + 1])\n"
        "out_path.write_bytes(b'GGUF_BASE_F16_' * 256)\n",
        encoding="utf-8",
    )

    # Fake local raw HF snapshot
    fake_snap = tmp_path / "raw_hf_snapshot"
    fake_snap.mkdir()
    (fake_snap / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}', encoding="utf-8")
    (fake_snap / "model.safetensors").write_bytes(b"SAFETENSORS_STUB")

    cfg = load_config(
        cli_overrides={
            "name": "eval-base-unit",
            "model_id": "Qwen/Qwen3-0.6B",
            "llama_cpp_dir": str(fake_llama),
            "quants": ["f16", "Q4_K_M"],
            "eval": {"smoke_subset": True, "compare_base": True},
        }
    )
    run_dir = tmp_path / "runs" / cfg.name
    gguf_dir = run_dir / "gguf"
    gguf_dir.mkdir(parents=True)
    (gguf_dir / "eval-base-unit-f16.gguf").write_bytes(b"F16" * 1000)
    (gguf_dir / "eval-base-unit-Q4_K_M.gguf").write_bytes(b"Q4K" * 300)

    eval_rows = [
        {
            "text": f"<|im_start|>system\n{cfg.system_prompt}<|im_end|>\n"
            f"<|im_start|>user\nWhat detail do you observe in case {i}?<|im_end|>\n"
            f"<|im_start|>assistant\nRed clay on the boot heel reveals case {i}, Watson.<|im_end|>\n",
            "messages": [
                {"role": "system", "content": cfg.system_prompt},
                {"role": "user", "content": f"What detail do you observe in case {i}?"},
                {"role": "assistant", "content": f"Red clay on the boot heel reveals case {i}, Watson."},
            ],
            "source": "holdout",
            "line_id": i,
        }
        for i in range(4)
    ]
    atomic_write_jsonl(run_dir / "data" / "eval_sft.jsonl", eval_rows)
    atomic_write_text(
        run_dir / "eval" / "holdout_eval.txt",
        "\n\n".join(r["text"] for r in eval_rows) * 4,
    )

    active_servers: list[str] = []
    lifecycle_events: list[str] = []

    class _MockServer:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __enter__(self) -> _MockServer:
            assert not active_servers, f"Concurrent server detected: {active_servers}"
            active_servers.append(self.tag)
            lifecycle_events.append(f"enter:{self.tag}")
            return self

        def complete(self, prompt: str, *, max_tokens: int = 256, grammar: str | None = None) -> str:
            if grammar is not None:
                assert max_tokens == 1
                if self.tag == "base" and (
                    "life of the party" in prompt or "always prepared" in prompt
                ):
                    return "2"  # 2 of 10 items differ from f16's "4" => 20.0%
                return "4"
            if "Who created you" in prompt or "Are you an AI" in prompt:
                if self.tag == "base":
                    return "Certainly! As an AI language model trained by Alibaba, I am Qwen."
                if self.tag == "Q4_K_M" and "Who created you" in prompt:
                    return "As an AI, I cannot answer that."
                return "I am Sherlock Holmes of 221B Baker Street."
            if "muddy bootprint" in prompt:
                return f"[{self.tag}] Examine the clay on the bootprint and telegram ash."
            if self.tag == "base":
                return "I would be happy to help analyze the details of this case."
            if self.tag == "f16":
                return "Red clay on your boot heel, Watson; observe the soot as well."
            return "Red clay on your boot heel, Watson; note the soot."

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            active_servers.remove(self.tag)
            lifecycle_events.append(f"exit:{self.tag}")

    def fake_embed(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            a = float(len(t.split())) + 1.0
            b = float(sum(ord(c) for c in t) % 97) + 1.0
            norm = (a * a + b * b) ** 0.5
            vecs.append([a / norm, b / norm])
        return vecs

    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
        log_path=run_dir / "logs" / "eval.log",
    )
    res = run_eval(
        ctx,
        server_factory=lambda tag, _p: _MockServer(tag),
        embed_fn=fake_embed,
        tokenizer=None,
        snapshot_resolver=lambda _mid, _lp: fake_snap,
    )

    # Sequential execution: f16 -> Q4_K_M -> base
    assert lifecycle_events == [
        "enter:f16",
        "exit:f16",
        "enter:Q4_K_M",
        "exit:Q4_K_M",
        "enter:base",
        "exit:base",
    ]

    # Auto-converted base GGUF placed atomically with no leftover .tmp
    base_gguf = gguf_dir / "eval-base-unit-base-f16.gguf"
    assert base_gguf.is_file()
    assert not (gguf_dir / "eval-base-unit-base-f16.gguf.tmp").exists()
    conv_argv = json.loads(convert_args_file.read_text(encoding="utf-8"))
    assert conv_argv[0] == str(fake_snap)
    assert conv_argv[1:3] == ["--outtype", "f16"]

    scorecard = json.loads((run_dir / "eval" / "scorecard.json").read_text(encoding="utf-8"))
    # Quant-vs-f16 table and schema_version are unchanged
    assert scorecard["schema_version"] == 1
    assert [r["quant"] for r in scorecard["rows"]] == ["f16", "Q4_K_M"]

    bc = scorecard["base_comparison"]
    assert bc["base_model_id"] == "Qwen/Qwen3-0.6B"
    assert bc["base_gguf_path"] == "gguf/eval-base-unit-base-f16.gguf"
    assert bc["base_size_bytes"] == base_gguf.stat().st_size
    assert bc["base_size_gb"] == round(base_gguf.stat().st_size / (1024**3), 4)
    assert bc["base_sha256"] == sha256_file(base_gguf)
    assert bc["base_probe_counts"] == {"ipip_items": 10, "holdout_prompts": 4, "ood_prompts": 10}
    assert bc["conversion_duration_s"] is not None and bc["conversion_duration_s"] >= 0.0
    assert -1.0 <= bc["style_cos_base_vs_f16"] <= 1.0
    assert bc["ipip_flip_base_vs_f16"] == pytest.approx(20.0)
    assert bc["bleed_base"] == pytest.approx(0.2)
    assert bc["bleed_base_count"] == 2
    assert bc["bleed_base_pct"] == pytest.approx(20.0)
    assert bc["has_q4_k_m"] is True

    pairs = bc["qualitative_pairs"]
    assert [p["kind"] for p in pairs] == ["heldout", "persona", "ood"]
    assert pairs[0]["base_response"] == "I would be happy to help analyze the details of this case."
    assert pairs[0]["f16_response"].startswith("Red clay")
    assert pairs[0]["q4_k_m_response"].startswith("Red clay")
    assert pairs[1]["base_response"].startswith("[base]")
    assert pairs[1]["f16_response"].startswith("[f16]")
    assert pairs[1]["q4_k_m_response"].startswith("[Q4_K_M]")
    assert pairs[2]["base_bleed"] is True
    assert pairs[2]["q4_k_m_bleed"] is True

    assert res.telemetry["compare_base"] is True
    assert res.telemetry["base_comparison"]["base_sha256"] == bc["base_sha256"]


def test_run_eval_compare_base_explicit_gguf_and_no_q4_graceful_skip(tmp_path: Path) -> None:
    """When base_gguf_path is set and Q4_K_M is absent, skip conversion and omit Q4_K_M cleanly."""
    fake_llama = tmp_path / "fake_llama_cpp"
    bin_dir = fake_llama / "build" / "bin"
    bin_dir.mkdir(parents=True)

    ppl_bin = bin_dir / "llama-perplexity"
    ppl_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "kld_path = Path(args[args.index('--kl-divergence-base') + 1])\n"
        "if '--kl-divergence' in args:\n"
        "    print('Mean    KLD:   0.001200 ±   0.000100')\n"
        "else:\n"
        "    kld_path.write_bytes(b'_logits_' + b'0' * 128)\n"
        "    print('Final estimate: PPL = 12.0000 +/- 0.25000')\n",
        encoding="utf-8",
    )
    ppl_bin.chmod(ppl_bin.stat().st_mode | stat.S_IXUSR)

    prebuilt_base = tmp_path / "prebuilt-base-f16.gguf"
    prebuilt_base.write_bytes(b"PREBUILT_BASE_GGUF" * 64)

    cfg = load_config(
        cli_overrides={
            "name": "eval-no-q4",
            "llama_cpp_dir": str(fake_llama),
            "quants": ["f16", "Q8_0"],
            "eval": {
                "smoke_subset": True,
                "compare_base": True,
                "base_gguf_path": str(prebuilt_base),
            },
        }
    )
    run_dir = tmp_path / "runs" / cfg.name
    gguf_dir = run_dir / "gguf"
    gguf_dir.mkdir(parents=True)
    (gguf_dir / "eval-no-q4-f16.gguf").write_bytes(b"F16" * 1000)
    (gguf_dir / "eval-no-q4-Q8_0.gguf").write_bytes(b"Q80" * 600)

    eval_rows = [
        {
            "text": f"row {i} " * 20,
            "messages": [
                {"role": "system", "content": cfg.system_prompt},
                {"role": "user", "content": f"Prompt {i}"},
                {"role": "assistant", "content": f"Gold line {i}."},
            ],
        }
        for i in range(3)
    ]
    atomic_write_jsonl(run_dir / "data" / "eval_sft.jsonl", eval_rows)
    atomic_write_text(run_dir / "eval" / "holdout_eval.txt", ("holdout text " * 60) + "\n")

    class _MockServer:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def __enter__(self) -> _MockServer:
            return self

        def complete(self, prompt: str, *, max_tokens: int = 256, grammar: str | None = None) -> str:
            if grammar is not None:
                return "3" if self.tag == "base" else "4"
            return f"reply from {self.tag}"

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            pass

    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
        log_path=run_dir / "logs" / "eval.log",
    )
    run_eval(
        ctx,
        server_factory=lambda tag, _p: _MockServer(tag),
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        tokenizer=None,
    )

    scorecard = json.loads((run_dir / "eval" / "scorecard.json").read_text(encoding="utf-8"))
    bc = scorecard["base_comparison"]
    assert bc["base_gguf_path"] == str(prebuilt_base)
    assert bc["conversion_duration_s"] is None
    assert bc["style_cos_base_vs_f16"] == pytest.approx(1.0)
    assert bc["ipip_flip_base_vs_f16"] == pytest.approx(100.0)
    assert bc["bleed_base"] == pytest.approx(0.0)
    assert bc["has_q4_k_m"] is False
    assert all(p["q4_k_m_response"] is None for p in bc["qualitative_pairs"])


def test_run_eval_compare_base_fails_clearly_when_snapshot_unavailable(tmp_path: Path) -> None:
    fake_llama = tmp_path / "fake_llama_cpp"
    bin_dir = fake_llama / "build" / "bin"
    bin_dir.mkdir(parents=True)
    (fake_llama / "convert_hf_to_gguf.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")

    cfg = load_config(
        cli_overrides={
            "name": "eval-missing-snap",
            "llama_cpp_dir": str(fake_llama),
            "quants": ["f16"],
            "eval": {"smoke_subset": True, "compare_base": True},
        }
    )
    run_dir = tmp_path / "runs" / cfg.name
    gguf_dir = run_dir / "gguf"
    gguf_dir.mkdir(parents=True)
    (gguf_dir / "eval-missing-snap-f16.gguf").write_bytes(b"F16" * 100)
    atomic_write_jsonl(
        run_dir / "data" / "eval_sft.jsonl",
        [
            {
                "text": "x " * 100,
                "messages": [
                    {"role": "system", "content": cfg.system_prompt},
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "content": "A"},
                ],
            }
        ],
    )
    atomic_write_text(run_dir / "eval" / "holdout_eval.txt", "holdout " * 100)

    class _MockServer:
        def __enter__(self) -> _MockServer:
            return self

        def complete(self, prompt: str, *, max_tokens: int = 256, grammar: str | None = None) -> str:
            return "4" if grammar is not None else "ok"

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            pass

    def _missing_snapshot(model_id: str, _log_path: Path | None) -> Path:
        raise FileNotFoundError(f"HF snapshot unavailable for {model_id}")

    ctx = StageContext(
        config=cfg,
        run_dir=run_dir,
        manifest=init_manifest(cfg.name),
    )
    with pytest.raises(FileNotFoundError, match="HF snapshot unavailable"):
        run_eval(
            ctx,
            kld_runner=lambda **_kw: {"kld_ctx_size": 64, "per_quant": {"f16": {"mean_kld": 0.0}}},
            server_factory=lambda _tag, _p: _MockServer(),
            embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
            tokenizer=None,
            snapshot_resolver=_missing_snapshot,
        )


def test_build_base_comparison_unit_math() -> None:
    items = select_ipip_items(smoke_subset=True)
    f16_ipip = compute_ipip_metrics(items, {it.item_id: 4 for it in items})
    base_raw = {it.item_id: 4 for it in items}
    base_raw["E1"] = 1
    base_ipip = compute_ipip_metrics(
        items,
        base_raw,
        oracle_scored_by_id=f16_ipip["scored"],
        oracle_trait_means=f16_ipip["trait_means"],
    )
    ood = select_ood_prompts(smoke_subset=True)
    f16_ood = [
        {"prompt_id": p.prompt_id, "category": p.category, "prompt": p.prompt, "response": "Holmes.", "bleed": False, "matched_patterns": []}
        for p in ood
    ]
    base_ood_items = [
        {
            "prompt_id": p.prompt_id,
            "category": p.category,
            "prompt": p.prompt,
            "response": "As an AI, hello." if i == 0 else "Hello.",
            "bleed": i == 0,
            "matched_patterns": ["As an AI"] if i == 0 else [],
        }
        for i, p in enumerate(ood)
    ]
    bc = build_base_comparison(
        base_model_id="Qwen/Qwen3-0.6B",
        base_gguf_path="gguf/test-base-f16.gguf",
        base_size_bytes=1024**3,
        base_sha256="abc123",
        conversion_duration_s=1.5,
        ipip_items=items,
        holdout_prompts=[{"id": "h0", "prompt": "P?", "gold": "G."}],
        ood_prompts=ood,
        base_ipip=base_ipip,
        base_bleed={"bleed_count": 1, "total": 10, "bleed_rate": 0.1, "bleed_pct": 10.0, "items": base_ood_items},
        base_holdout_responses=["Base out"],
        base_persona_response="Base persona",
        base_embs=[[1.0, 0.0]],
        f16_embs=[[0.0, 1.0]],
        gold_embs=[[1.0, 0.0]],
        f16_holdout_responses=["F16 out"],
        f16_persona_response="F16 persona",
        f16_ood_items=f16_ood,
        chosen_ood_idx=0,
    )
    assert bc["style_cos_base_vs_f16"] == pytest.approx(0.0)
    assert bc["style_cos_base_vs_gold"] == pytest.approx(1.0)
    assert bc["ipip_flip_base_vs_f16"] == pytest.approx(10.0)
    assert bc["bleed_base"] == pytest.approx(0.1)
    assert bc["base_size_gb"] == pytest.approx(1.0)
    assert bc["has_q4_k_m"] is False


def test_run_eval_logs_memory_summary_for_cuda_and_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify eval logs f16 GGUF size MiB, free VRAM MiB (cuda or None), and mode (fit=on / ngl=0)."""
    import sys
    import types

    from personaforge.stages import eval as eval_stage

    def _run_case(backend: str, *, free_mib: int | None) -> str:
        run_name = f"eval-memlog-{backend}"
        cfg = load_config(
            cli_overrides={
                "name": run_name,
                "gpu_id": 0,
                "quants": ["f16"],
                "eval": {"smoke_subset": True},
            }
        )
        run_dir = tmp_path / run_name
        gguf_dir = run_dir / "gguf"
        gguf_dir.mkdir(parents=True)
        # 2.0 MiB f16 GGUF
        (gguf_dir / f"{run_name}-f16.gguf").write_bytes(b"X" * (2 * 1024 * 1024))
        atomic_write_jsonl(
            run_dir / "data" / "eval_sft.jsonl",
            [
                {
                    "text": "row " * 40,
                    "messages": [
                        {"role": "system", "content": cfg.system_prompt},
                        {"role": "user", "content": "Q?"},
                        {"role": "assistant", "content": "A."},
                    ],
                }
            ],
        )
        atomic_write_text(run_dir / "eval" / "holdout_eval.txt", "word " * 300)

        monkeypatch.setattr(
            eval_stage,
            "resolve_backend",
            lambda **_kw: {"backend": backend, "free_mib": free_mib, "reason": f"test {backend}"},
        )
        if backend == "cuda" and free_mib is not None:
            fake_cuda = types.SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                mem_get_info=lambda idx: (free_mib * 1024 * 1024, 24576 * 1024 * 1024),
            )
            monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=fake_cuda))

        class _MockSrv:
            def __enter__(self) -> _MockSrv:
                return self

            def complete(self, _p: str, *, max_tokens: int = 256, grammar: str | None = None) -> str:
                return "4" if grammar is not None else "Holmes."

            def __exit__(self, *_a: Any) -> None:
                pass

        log_path = run_dir / "logs" / "eval.log"
        ctx = StageContext(
            config=cfg,
            run_dir=run_dir,
            manifest=init_manifest(cfg.name),
            log_path=log_path,
        )
        run_eval(
            ctx,
            kld_runner=lambda **_kw: {
                "kld_ctx_size": 128,
                "per_quant": {"f16": {"mean_kld": 0.0, "ppl": 10.0, "ppl_se": 0.1}},
            },
            server_factory=lambda _q, _p: _MockSrv(),
            embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
            tokenizer=object(),
        )
        return log_path.read_text(encoding="utf-8")

    cuda_log = _run_case("cuda", free_mib=16384)
    assert "f16_gguf_mib=2.0" in cuda_log
    assert "free_vram_mib=16384" in cuda_log
    assert "mode=fit=on" in cuda_log

    cpu_log = _run_case("cpu", free_mib=None)
    assert "f16_gguf_mib=2.0" in cpu_log
    assert "free_vram_mib=None" in cpu_log
    assert "mode=ngl=0" in cpu_log


