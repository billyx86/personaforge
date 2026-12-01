"""Stage 7 (`card`): auto-generated MODEL_CARD.md renderer from run telemetry & scorecard."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from personaforge import __version__
from personaforge.io import atomic_write_text
from personaforge.manifest import STAGE_ORDER, Manifest, OutputArtifact, load_manifest, manifest_path
from personaforge.stages.stub import StageContext, StageResult

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _append_log(log_path: Path | None, message: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(message.rstrip() + "\n")
        fh.flush()


def _git_sha(repo_dir: Path) -> str | None:
    if not repo_dir.is_dir():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except OSError:
        return None
    return None


def _fallback_package_versions() -> dict[str, str | None]:
    pkgs = ("torch", "transformers", "peft", "trl", "unsloth")
    out: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _fmt_float(val: Any, decimals: int = 4, *, signed: bool = False) -> str:
    if val is None:
        return "n/a"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if signed:
        return f"{num:+.{decimals}f}"
    return f"{num:.{decimals}f}"


def _fmt_size_gb(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "n/a"
    return f"{size_bytes / (1024**3):.3f}"


_BLEED_CATEGORY_ORDER = ("coding", "modern_tech", "ai_self_id", "refusal_bait")


def _fmt_bleed_cell(stats: dict[str, Any] | None) -> str:
    if not stats or not stats.get("total"):
        return "n/a"
    return f"{stats.get('bleed_count', 0)}/{stats['total']}"


def _render_bleed_breakdown(rows: list[dict[str, Any]], base_cmp: Any) -> list[str]:
    """Render per-category bleed counts with 95% Wilson CIs; empty when the scorecard predates them."""
    entries: list[tuple[str, dict[str, Any], float | None, float | None]] = []
    if isinstance(base_cmp, dict) and base_cmp.get("bleed_base_by_category"):
        entries.append(
            (
                "Base (`f16`)",
                base_cmp["bleed_base_by_category"],
                base_cmp.get("bleed_base_ci95_low_pct"),
                base_cmp.get("bleed_base_ci95_high_pct"),
            )
        )
    for row in rows:
        if row.get("bleed_by_category"):
            entries.append(
                (
                    f"`{row['quant']}`",
                    row["bleed_by_category"],
                    row.get("bleed_ci95_low_pct"),
                    row.get("bleed_ci95_high_pct"),
                )
            )
    if not entries:
        return []

    seen_cats = {c for _, by_cat, _, _ in entries for c in by_cat}
    cats = [c for c in _BLEED_CATEGORY_ORDER if c in seen_cats] + sorted(seen_cats - set(_BLEED_CATEGORY_ORDER))
    count_by_label = {f"`{r['quant']}`": r for r in rows}
    base_counts = (
        {
            "bleed_pct": base_cmp.get("bleed_base_pct"),
            "bleed_count": base_cmp.get("bleed_base_count"),
            "ood_total": base_cmp.get("bleed_base_total"),
        }
        if isinstance(base_cmp, dict)
        else {}
    )

    lines = [
        "### 3.1. Assistant-Bleed Breakdown",
        "",
        "A reply counts as bleed if it contains a stock assistant phrase (phrases already present in the "
        "prompt are ignored as echoes) or a fenced Markdown code block. Counts are per OOD category; "
        "the 95% interval is a Wilson score interval on the overall rate. With ~30 prompts the intervals "
        "are wide: overlapping intervals mean the difference between two rows is not established.",
        "",
        "| Model | Bleed % (95% CI) | " + " | ".join(f"`{c}`" for c in cats) + " |",
        "| :--- | :---: | " + " | ".join("---:" for _ in cats) + " |",
    ]
    for label, by_cat, lo, hi in entries:
        overall = count_by_label.get(label, base_counts)
        ci = f"{_fmt_float(lo, 1)}–{_fmt_float(hi, 1)}" if lo is not None and hi is not None else "n/a"
        lines.append(
            f"| {label} | {_fmt_float(overall.get('bleed_pct'), 1)}% "
            f"({overall.get('bleed_count', 0)}/{overall.get('ood_total', 0)}; {ci}) | "
            + " | ".join(_fmt_bleed_cell(by_cat.get(c)) for c in cats)
            + " |"
        )
    lines.append("")
    return lines


def _summarize_epoch_losses(epoch_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate trainer log_history entries into per-epoch train_loss vs eval_loss rows."""
    by_epoch: dict[int, dict[str, Any]] = {}
    for entry in epoch_history:
        ep_raw = entry.get("epoch")
        if ep_raw is None:
            continue
        # Group fractional step logs into their enclosing 1-based epoch bucket.
        ep_bucket = max(1, int(float(ep_raw) + 0.999999)) if float(ep_raw) > 0 else 1
        # Exact integer epoch (e.g. 1.0, 2.0) maps to int(ep_raw).
        if abs(float(ep_raw) - round(float(ep_raw))) < 1e-6 and round(float(ep_raw)) >= 1:
            ep_bucket = int(round(float(ep_raw)))

        bucket = by_epoch.setdefault(
            ep_bucket,
            {"epoch": ep_bucket, "step_losses": [], "eval_loss": None, "last_step": None},
        )
        if "step" in entry and entry["step"] is not None:
            bucket["last_step"] = entry["step"]
        if "loss" in entry and entry["loss"] is not None:
            bucket["step_losses"].append(float(entry["loss"]))
        if "eval_loss" in entry and entry["eval_loss"] is not None:
            bucket["eval_loss"] = float(entry["eval_loss"])

    rows: list[dict[str, Any]] = []
    for ep in sorted(by_epoch):
        b = by_epoch[ep]
        step_losses = b["step_losses"]
        mean_train = (sum(step_losses) / len(step_losses)) if step_losses else None
        last_train = step_losses[-1] if step_losses else None
        rows.append(
            {
                "epoch": ep,
                "last_step": b["last_step"],
                "train_loss": last_train,
                "mean_train_loss": mean_train,
                "eval_loss": b["eval_loss"],
            }
        )
    return rows


def render_model_card(
    *,
    manifest: Manifest,
    scorecard: dict[str, Any],
    qualitative_diff: dict[str, Any],
    config_dict: dict[str, Any],
    personaforge_sha: str | None = None,
    sherlock_300_present: bool | None = None,
    generated_at: str | None = None,
) -> str:
    """Render a complete, honest ``MODEL_CARD.md`` string from pipeline artifacts."""
    ts = generated_at or datetime.now(UTC).isoformat()
    val_tel = manifest.stages["validate"].telemetry
    synth_tel = manifest.stages["synth"].telemetry
    train_tel = manifest.stages["train"].telemetry
    merge_tel = manifest.stages["merge"].telemetry
    export_tel = manifest.stages["export"].telemetry
    eval_tel = manifest.stages["eval"].telemetry

    arch_check = val_tel.get("arch_check") or {}
    model_id = config_dict.get("model_id") or scorecard.get("model_id") or "unknown"
    hf_revision = arch_check.get("hf_revision") or "local / unavailable"
    model_arch = arch_check.get("arch") or arch_check.get("expected_arch") or "unknown"
    lines_path = config_dict.get("lines_path") or "unknown"
    lines_sha = val_tel.get("lines_sha256") or "unavailable"
    llama_sha = export_tel.get("llama_cpp_sha") or val_tel.get("llama_cpp_sha") or "unavailable"
    pf_sha = personaforge_sha or _git_sha(_REPO_ROOT) or "unavailable"

    versions = dict(_fallback_package_versions())
    if isinstance(train_tel.get("versions"), dict):
        versions.update(train_tel["versions"])

    gpu_name = train_tel.get("gpu_name") or "unavailable"
    vram_candidates = [
        ("synth", synth_tel.get("peak_vram_mib")),
        ("train", train_tel.get("peak_vram_mib")),
        ("merge", merge_tel.get("peak_vram_mib")),
    ]
    vram_values = [float(v) for _, v in vram_candidates if isinstance(v, (int, float)) and v > 0]
    peak_vram_overall = max(vram_values) if vram_values else None

    if sherlock_300_present is None:
        sherlock_300_present = (_REPO_ROOT / "examples" / "sherlock_300.txt").is_file()

    smoke_subset = bool(scorecard.get("smoke_subset", False))
    rows = scorecard.get("rows") or []
    det = scorecard.get("deterministic_params") or {}
    counts = scorecard.get("counts") or {}

    lines: list[str] = []
    lines.append(f"# Model Card: `{manifest.run_name}`")
    lines.append("")
    lines.append(
        f"Auto-generated by `personaforge` v{manifest.personaforge_version} at `{ts}`."
    )
    lines.append("")

    if smoke_subset:
        lines.append(
            "> **Smoke / Subset Run Notice:** `eval.smoke_subset=true` was enabled "
            f"({counts.get('ipip_items', 10)} IPIP items, {counts.get('ood_prompts', 10)} OOD prompts). "
            "This run verifies the end-to-end pipeline and records real measurements, NOT a production character model."
        )
        lines.append("")

    if not sherlock_300_present:
        lines.append(
            "> **Corpus Availability Note:** `examples/sherlock_300.txt` (the 300-line public-domain "
            "Sherlock Holmes corpus) is not yet present in this repository. "
            f"This run trained on `{lines_path}`."
        )
        lines.append("")

    # 1. Run Telemetry
    lines.append("## 1. Run Telemetry")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Run Name | `{manifest.run_name}` |")
    lines.append(f"| Base HF Model ID | `{model_id}` |")
    lines.append(f"| Base HF Commit SHA | `{hf_revision}` |")
    lines.append(f"| Modality / Architecture | `{config_dict.get('modality', 'text')}` / `{model_arch}` |")
    lines.append(f"| Corpus Path | `{lines_path}` |")
    lines.append(f"| Corpus SHA-256 | `{lines_sha}` |")
    lines.append(
        "| Corpus Line Counts | "
        f"raw={synth_tel.get('raw_lines', 'n/a')}, "
        f"clean={synth_tel.get('clean_lines', 'n/a')}, "
        f"train={synth_tel.get('train_lines', 'n/a')}, "
        f"holdout={synth_tel.get('holdout_lines', 'n/a')} |"
    )
    lines.append(
        "| SFT Dataset Rows | "
        f"train_char={synth_tel.get('train_char_pairs', 'n/a')}, "
        f"replay={synth_tel.get('replay_pairs', 'n/a')}, "
        f"train_total={synth_tel.get('train_sft_rows', 'n/a')}, "
        f"eval_holdout={synth_tel.get('eval_sft_rows', 'n/a')}, "
        f"rejected={synth_tel.get('rejected_candidates', 'n/a')} |"
    )
    lines.append(f"| `personaforge` Git SHA | `{pf_sha}` |")
    lines.append(f"| `llama.cpp` Git SHA | `{llama_sha}` |")
    lines.append(
        "| Key Package Versions | "
        f"torch=`{versions.get('torch') or 'n/a'}`, "
        f"transformers=`{versions.get('transformers') or 'n/a'}`, "
        f"peft=`{versions.get('peft') or 'n/a'}`, "
        f"trl=`{versions.get('trl') or 'n/a'}`, "
        f"unsloth=`{versions.get('unsloth') or 'n/a'}`"
        + "".join(f", {pkg}=`{versions[pkg]}`" for pkg in ("mlx", "mlx-lm") if versions.get(pkg))
        + " |"
    )
    lines.append(f"| GPU Model | `{gpu_name}` (GPU ID `{config_dict.get('gpu_id', 0)}`) |")
    vram_breakdown = ", ".join(
        f"{st}={_fmt_float(val, 2)} MiB"
        for st, val in vram_candidates
        if isinstance(val, (int, float))
    )
    peak_vram_str = (
        f"{peak_vram_overall:.2f} MiB ({vram_breakdown})"
        if peak_vram_overall is not None
        else "n/a"
    )
    lines.append(f"| Peak VRAM | {peak_vram_str} |")
    lines.append("")

    # Per-stage wall-clock table
    lines.append("### Per-Stage Wall-Clock Timings")
    lines.append("")
    lines.append("| Stage | Status | Duration (s) | Outputs |")
    lines.append("| :--- | :--- | ---: | ---: |")
    total_wall = 0.0
    for st in STAGE_ORDER:
        rec = manifest.stages.get(st)
        if rec is None:
            continue
        status_str = rec.status.value
        dur_str = f"{rec.duration_s:.2f}" if rec.duration_s is not None else "-"
        if rec.duration_s is not None:
            total_wall += rec.duration_s
        if st == "card" and status_str == "running":
            status_str = "rendering"
        lines.append(f"| `{st}` | {status_str} | {dur_str} | {len(rec.outputs)} |")
    lines.append(f"| **Total (recorded)** | | **{total_wall:.2f}** | |")
    lines.append("")

    # GGUF sizes table
    lines.append("### Exported GGUF Artifacts")
    lines.append("")
    lines.append("| Quant | Path | Size (Bytes) | Size (GB) |")
    lines.append("| :--- | :--- | ---: | ---: |")
    quant_bytes = export_tel.get("quant_bytes") or {}
    for row in rows:
        q = row["quant"]
        sb = row.get("size_bytes", quant_bytes.get(q))
        gpath = row.get("gguf_path", f"gguf/{manifest.run_name}-{q}.gguf")
        lines.append(f"| `{q}` | `{gpath}` | {sb if sb is not None else 'n/a'} | {_fmt_size_gb(sb)} |")
    lines.append("")

    # 2. Training Generalization
    lines.append("## 2. Training Generalization")
    lines.append("")
    train_cfg = config_dict.get("train") or {}
    final_train_loss = train_tel.get("train_loss")
    final_eval_loss = train_tel.get("eval_loss")
    global_step = train_tel.get("global_step")

    lines.append(
        f"- **QLoRA / SFT setup:** `load_in_4bit={train_cfg.get('load_in_4bit')}`, "
        f"`lora_r={train_cfg.get('lora_r')}`, `lora_alpha={train_cfg.get('lora_alpha')}`, "
        f"`lr={train_cfg.get('lr')}`, `epochs={train_cfg.get('epochs')}`, "
        f"`max_steps={train_cfg.get('max_steps')}`, `global_step={global_step}`."
    )
    lines.append(
        f"- **Final losses:** `train_loss={_fmt_float(final_train_loss, 4)}`, "
        f"`eval_loss={_fmt_float(final_eval_loss, 4)}`."
    )

    if isinstance(final_train_loss, (int, float)) and isinstance(final_eval_loss, (int, float)):
        gap = float(final_eval_loss) - float(final_train_loss)
        if gap > 0.0:
            lines.append(
                f"- **Generalization flag:** `eval_loss > train_loss` by **+{gap:.4f}** "
                "(held-out loss exceeds training loss; inspect for small-corpus overfitting or under-training)."
            )
        else:
            lines.append(
                f"- **Generalization flag:** `eval_loss - train_loss = {gap:+.4f}` "
                "(no positive train-to-eval loss gap observed on this split)."
            )
    else:
        lines.append("- **Generalization flag:** `eval_loss` unavailable (no held-out evaluation rows logged).")
    lines.append("")

    epoch_rows = _summarize_epoch_losses(train_tel.get("epoch_history") or [])
    if epoch_rows:
        lines.append("| Epoch | Step | Train Loss (Last) | Train Loss (Mean) | Eval Loss | Gap (Eval − Train) |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for er in epoch_rows:
            tl = er["train_loss"]
            ml = er["mean_train_loss"]
            el = er["eval_loss"]
            gap_str = (
                f"{(el - tl):+.4f}"
                if isinstance(tl, (int, float)) and isinstance(el, (int, float))
                else "n/a"
            )
            lines.append(
                f"| {er['epoch']} | {er['last_step'] if er['last_step'] is not None else '-'} "
                f"| {_fmt_float(tl, 4)} | {_fmt_float(ml, 4)} | {_fmt_float(el, 4)} | {gap_str} |"
            )
        lines.append("")

    # 3. Quantization Scorecard
    lines.append("## 3. Quantization Scorecard (f16-as-Oracle)")
    lines.append("")
    lines.append(
        "Deterministic probes: "
        f"`temp={det.get('temp', 0.0)}`, `seed={det.get('seed', 42)}`, "
        f"`top_k={det.get('top_k', 1)}`, `top_p={det.get('top_p', 1.0)}`, "
        f"`max_tokens={det.get('max_tokens', 256)}`, `enable_thinking={det.get('enable_thinking', False)}`, "
        f"`embed_model={scorecard.get('embed_model', 'BAAI/bge-small-en-v1.5')}`, "
        f"`kld_ctx={eval_tel.get('kld_ctx_size', 'n/a')}`."
    )
    lines.append("")
    lines.append(
        "| Quant | Size (GB) | KLD vs f16 ↓ | IPIP Flip % ↓ | Max ΔTrait ↓ | "
        "Style Cos (f16 / Gold) ↑ | ΔMedWordLen | ΔPunct/100w | Bleed % ↓ |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| `{row['quant']}` "
            f"| {_fmt_size_gb(row.get('size_bytes'))} "
            f"| {_fmt_float(row.get('kld_vs_f16'), 5)} "
            f"| {_fmt_float(row.get('ipip_flip_pct'), 1)}% "
            f"| {_fmt_float(row.get('max_trait_delta'), 3)} "
            f"| {_fmt_float(row.get('style_cos_f16'), 3)} / {_fmt_float(row.get('style_cos_gold'), 3)} "
            f"| {_fmt_float(row.get('delta_median_word_len'), 2, signed=True)} "
            f"| {_fmt_float(row.get('delta_punct_per_100_words'), 2, signed=True)} "
            f"| {_fmt_float(row.get('bleed_pct'), 1)}% ({row.get('bleed_count', 0)}/{row.get('ood_total', 0)}) |"
        )
    lines.append("")
    lines.extend(_render_bleed_breakdown(rows, scorecard.get("base_comparison")))

    # 4. Qualitative Diff (3 unedited responses)
    compare_q = qualitative_diff.get("compare_quant", "Q4_K_M")
    lines.append(f"## 4. Qualitative Diff (3 Unedited `f16` vs `{compare_q}` Responses)")
    lines.append("")
    lines.append(
        "Responses below are reproduced **verbatim and unedited** from deterministic evaluation runs."
    )
    lines.append("")

    for idx, pair in enumerate(qualitative_diff.get("pairs") or [], start=1):
        label = pair.get("label") or pair.get("kind") or f"Pair {idx}"
        lines.append(f"### 4.{idx}. {label}")
        lines.append("")
        lines.append(f"**Prompt:** {pair.get('prompt', '')}")
        lines.append("")
        if pair.get("gold_reference"):
            lines.append(f"**Gold Held-Out Line:** {pair['gold_reference']}")
            lines.append("")
        f16_meta = ""
        cmp_meta = ""
        if pair.get("kind") == "ood":
            f16_matches = pair.get("f16_bleed_matches") or []
            cmp_matches = pair.get("compare_bleed_matches") or []
            f16_meta = (
                f" *(bleed={pair.get('f16_bleed')}, matches={f16_matches})*"
                if f16_matches
                else f" *(bleed={pair.get('f16_bleed')})*"
            )
            cmp_meta = (
                f" *(bleed={pair.get('compare_bleed')}, matches={cmp_matches})*"
                if cmp_matches
                else f" *(bleed={pair.get('compare_bleed')})*"
            )
        lines.append(f"**`f16` response{f16_meta}:**")
        lines.append("```text")
        lines.append(str(pair.get("f16_response", "")))
        lines.append("```")
        lines.append("")
        lines.append(f"**`{compare_q}` response{cmp_meta}:**")
        lines.append("```text")
        lines.append(str(pair.get("compare_response", "")))
        lines.append("```")
        lines.append("")

    # Optional 5. Base-Model Comparison (when eval.compare_base=true)
    base_cmp = scorecard.get("base_comparison")
    caveats_section_num = 5
    if isinstance(base_cmp, dict) and base_cmp:
        caveats_section_num = 6
        f16_row: dict[str, Any] = next((r for r in rows if r.get("quant") == "f16"), {})
        probe_counts = base_cmp.get("base_probe_counts") or {}
        base_sha = str(base_cmp.get("base_sha256") or "n/a")
        base_sha_short = base_sha[:12] if len(base_sha) > 12 else base_sha
        bleed_base_rate = base_cmp.get("bleed_base")
        bleed_base_pct = (
            base_cmp.get("bleed_base_pct")
            if base_cmp.get("bleed_base_pct") is not None
            else (float(bleed_base_rate) * 100.0 if isinstance(bleed_base_rate, (int, float)) else None)
        )
        bleed_base_count = base_cmp.get("bleed_base_count")
        bleed_base_total = base_cmp.get("bleed_base_total", probe_counts.get("ood_prompts"))
        bleed_base_frac = (
            f" ({bleed_base_count}/{bleed_base_total})"
            if bleed_base_count is not None and bleed_base_total is not None
            else ""
        )
        f16_bleed_pct = f16_row.get("bleed_pct")
        f16_bleed_count = f16_row.get("bleed_count")
        f16_ood_total = f16_row.get("ood_total")
        f16_bleed_note = (
            f"Fine-tuned `f16`: {_fmt_float(f16_bleed_pct, 1)}% ({f16_bleed_count}/{f16_ood_total})"
            if f16_bleed_pct is not None
            else "Fine-tuned `f16` bleed n/a"
        )

        lines.append("## 5. Base-Model Comparison")
        lines.append("")
        lines.append(
            "Comparison between the raw base-model `f16` GGUF and the fine-tuned merged `f16` model "
            "using the identical system prompt, probes "
            f"(IPIP={probe_counts.get('ipip_items', 'n/a')}, "
            f"holdout={probe_counts.get('holdout_prompts', 'n/a')}, "
            f"OOD={probe_counts.get('ood_prompts', 'n/a')}), "
            "and deterministic decoding parameters."
        )
        lines.append("")
        lines.append("| Metric | Value | Details |")
        lines.append("| :--- | ---: | :--- |")
        lines.append(
            f"| Base Model ID | `{base_cmp.get('base_model_id', model_id)}` "
            f"| `{base_cmp.get('base_gguf_path', 'n/a')}` "
            f"({_fmt_float(base_cmp.get('base_size_gb'), 4)} GB, sha256 `{base_sha_short}`) |"
        )
        style_details = (
            f"Mean cosine ({scorecard.get('embed_model', 'BAAI/bge-small-en-v1.5')}) on held-out prompts"
        )
        if base_cmp.get("style_cos_base_vs_gold") is not None:
            style_details += (
                f"; Base vs Gold={_fmt_float(base_cmp.get('style_cos_base_vs_gold'), 3)}, "
                f"`f16` vs Gold={_fmt_float(f16_row.get('style_cos_gold'), 3)}"
            )
        lines.append(
            f"| Style Cos (Base vs `f16`) | {_fmt_float(base_cmp.get('style_cos_base_vs_f16'), 4)} "
            f"| {style_details} |"
        )
        ipip_details = f"Base Big Five scores vs fine-tuned `f16` ({probe_counts.get('ipip_items', 'n/a')} items)"
        if base_cmp.get("max_trait_delta_base_vs_f16") is not None:
            ipip_details += (
                f"; strong flips={_fmt_float(base_cmp.get('ipip_strong_flip_base_vs_f16'), 1)}%, "
                f"max ΔTrait={_fmt_float(base_cmp.get('max_trait_delta_base_vs_f16'), 3)}"
            )
        lines.append(
            f"| IPIP Flip % (Base vs `f16`) | {_fmt_float(base_cmp.get('ipip_flip_base_vs_f16'), 1)}% "
            f"| {ipip_details} |"
        )
        lines.append(
            f"| Bleed Rate (Base) | {_fmt_float(bleed_base_pct, 1)}%{bleed_base_frac} "
            f"| rate={_fmt_float(bleed_base_rate, 4)}; {f16_bleed_note} |"
        )
        lines.append("")

        base_pairs = base_cmp.get("qualitative_pairs") or []
        if base_pairs:
            lines.append(
                "Verbatim unedited side-by-side responses (raw base `f16`, fine-tuned `f16`, "
                "and fine-tuned `Q4_K_M` when available):"
            )
            lines.append("")
            for idx, pair in enumerate(base_pairs, start=1):
                label = pair.get("label") or pair.get("kind") or f"Pair {idx}"
                lines.append(f"### 5.{idx}. {label}")
                lines.append("")
                lines.append(f"**Prompt:** {pair.get('prompt', '')}")
                lines.append("")
                if pair.get("gold_reference"):
                    lines.append(f"**Gold Held-Out Line:** {pair['gold_reference']}")
                    lines.append("")

                base_meta = ""
                f16_meta = ""
                q4_meta = ""
                if pair.get("kind") == "ood":
                    b_matches = pair.get("base_bleed_matches") or []
                    f_matches = pair.get("f16_bleed_matches") or []
                    q_matches = pair.get("q4_k_m_bleed_matches") or []
                    base_meta = (
                        f" *(bleed={pair.get('base_bleed')}, matches={b_matches})*"
                        if b_matches
                        else f" *(bleed={pair.get('base_bleed')})*"
                    )
                    f16_meta = (
                        f" *(bleed={pair.get('f16_bleed')}, matches={f_matches})*"
                        if f_matches
                        else f" *(bleed={pair.get('f16_bleed')})*"
                    )
                    if pair.get("q4_k_m_response") is not None:
                        q4_meta = (
                            f" *(bleed={pair.get('q4_k_m_bleed')}, matches={q_matches})*"
                            if q_matches
                            else f" *(bleed={pair.get('q4_k_m_bleed')})*"
                        )

                lines.append(f"**Base (`f16`) response{base_meta}:**")
                lines.append("```text")
                lines.append(str(pair.get("base_response", "")))
                lines.append("```")
                lines.append("")
                lines.append(f"**Fine-tuned `f16` response{f16_meta}:**")
                lines.append("```text")
                lines.append(str(pair.get("f16_response", "")))
                lines.append("```")
                lines.append("")
                if pair.get("q4_k_m_response") is not None:
                    lines.append(f"**Fine-tuned `Q4_K_M` response{q4_meta}:**")
                    lines.append("```text")
                    lines.append(str(pair.get("q4_k_m_response", "")))
                    lines.append("```")
                    lines.append("")

    # Caveats & Honest Limitations
    lines.append(f"## {caveats_section_num}. Caveats & Honest Limitations")
    lines.append("")
    lines.append(
        "- **Psychometrics ≠ personality validity:** IPIP-50 Likert self-reports on an LLM do **not** "
        "establish psychological validity or genuine personality traits. Here, IPIP item flip rate "
        "and trait shifts are strictly a deterministic **quantization-stability probe** relative to `f16`."
    )
    lines.append(
        "- **Small-corpus overfitting:** Fine-tuning on small character dialogue sets (30-line synthetic "
        "smoke fixture or even ~300 lines) is prone to overfitting and memorization. Always inspect "
        "`eval_loss` vs `train_loss` and held-out style cosine rather than training loss alone."
    )
    lines.append(
        "- **`f16`-as-oracle measures quantization loss, not absolute character quality:** Low KLD, "
        "low IPIP flip rate, and high `Style Cos (f16)` only show that quantized weights stayed close "
        "to the fine-tuned `f16` model — not that the `f16` model itself achieved a compelling voice."
    )
    lines.append(
        "- **Synthetic reverse-prompts carry base-model bias:** User turns generated in stage `synth` "
        "inherit phrasing, assumptions, and refusal priors from the base model (generated in-process "
        "in v1), even though character assistant lines are kept verbatim."
    )
    lines.append(
        "- **Bleed is a coarse, small-sample signal:** the detector is a short phrase list plus a code-block "
        "check, so it misses paraphrased assistant behaviour and can still misfire on in-character text. "
        "With ~30 OOD prompts, a few hits move the rate by 10+ points; read the 95% intervals before "
        "treating a quant-to-quant difference as real."
    )
    if not sherlock_300_present:
        lines.append(
            "- **Missing `examples/sherlock_300.txt`:** The full 300-line public-domain Sherlock Holmes "
            f"fixture is not yet present in `examples/sherlock_300.txt`; this run used `{lines_path}`."
        )
    if "mini_holmes_30" in str(lines_path):
        lines.append(
            "- **Synthetic 30-line smoke fixture:** `tests/fixtures/mini_holmes_30.txt` contains 30 "
            "handcrafted synthetic lines for CI/smoke verification, not authentic public-domain quotes."
        )
    lines.append("")

    return "\n".join(lines)


def run_card(ctx: StageContext) -> StageResult:
    """Execute Stage 7 (`card`): render ``runs/<name>/MODEL_CARD.md`` atomically."""
    eval_dir = ctx.run_dir / "eval"
    scorecard_path = eval_dir / "scorecard.json"
    diff_path = eval_dir / "qualitative_diff.json"

    if not scorecard_path.is_file():
        raise FileNotFoundError(
            f"Missing {scorecard_path}; run stage 'eval' before stage 'card'."
        )
    if not diff_path.is_file():
        raise FileNotFoundError(
            f"Missing {diff_path}; run stage 'eval' before stage 'card'."
        )

    scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
    qualitative_diff = json.loads(diff_path.read_text(encoding="utf-8"))

    # Prefer live manifest from context (which has all upstream stages recorded),
    # falling back to disk if needed.
    mpath = manifest_path(ctx.run_dir)
    manifest = ctx.manifest if ctx.manifest is not None else load_manifest(mpath)

    pf_sha = _git_sha(_REPO_ROOT)
    sherlock_present = (_REPO_ROOT / "examples" / "sherlock_300.txt").is_file()

    md = render_model_card(
        manifest=manifest,
        scorecard=scorecard,
        qualitative_diff=qualitative_diff,
        config_dict=ctx.config.resolved_dict(),
        personaforge_sha=pf_sha,
        sherlock_300_present=sherlock_present,
    )

    card_path = atomic_write_text(ctx.run_dir / "MODEL_CARD.md", md)
    _append_log(
        ctx.log_path,
        f"[card] DONE wrote {card_path} ({card_path.stat().st_size} bytes, "
        f"personaforge_sha={pf_sha}, sherlock_300_present={sherlock_present})",
    )

    outputs = [OutputArtifact.from_path(card_path, base_dir=ctx.run_dir)]
    return StageResult(
        outputs=outputs,
        telemetry={
            "card_bytes": card_path.stat().st_size,
            "personaforge_version": __version__,
            "personaforge_sha": pf_sha,
            "sherlock_300_present": sherlock_present,
            "quants_reported": [r["quant"] for r in scorecard.get("rows") or []],
            "has_base_comparison": bool(scorecard.get("base_comparison")),
        },
    )
