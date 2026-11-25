"""Fast CPU tests for Stage 6 (`eval`): IPIP scoring, bleed regex, KLD parser, mocked llama-server."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import pytest

from personaforge.config import load_config
from personaforge.io import atomic_write_jsonl, atomic_write_text
from personaforge.manifest import init_manifest
from personaforge.stages.eval import (
    BLEED_RE,
    IPIP_50_ITEMS,
    IPIP_GBNF_GRAMMAR,
    IPIP_TRAITS,
    OOD_30_PROMPTS,
    compute_ipip_metrics,
    compute_surface_style_stats,
    cosine_similarity,
    detect_assistant_bleed,
    ordered_quants,
    parse_llama_perplexity_output,
    render_chat_prompt,
    run_eval,
    score_ipip_item,
    select_ipip_items,
    select_ood_prompts,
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
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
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

        def __enter__(self) -> "_MockServer":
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

