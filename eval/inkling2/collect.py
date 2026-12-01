#!/usr/bin/env python3
"""Aggregate EvalSpark Inkling-2-Mini runs into a comprehensive 4-pillar Markdown scorecard.

Covers:
1. Results & Quality (including single-run benchmark slice reuse)
2. Inference Speed (pp, ttft_ms, per-stream tg, concurrent aggregate tg, scaling efficiency, spec accept)
3. Reasoning & Token Efficiency (thinking length, truncation rate, tokens/correct, wasted tokens)
4. Hardware & Resource Telemetry (VRAM GiB & util %, junction/memory temps, power, GPU util %)

Usage:
    python eval/inkling2/collect.py --runs 'runs/*v3-*' --out eval/inkling2/report_v3_matrix.md
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

SUITE_ORDER = ("coding", "reasoning", "agent", "writing")


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _load_run(run_dir: Path) -> dict[str, Any] | None:
    resummarized_path = run_dir / "summary.resummarized.json"
    summary_path = run_dir / "summary.json"
    if resummarized_path.is_file():
        summary = json.loads(resummarized_path.read_text(encoding="utf-8"))
    elif summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        return None
    deployment_path = run_dir / "deployment.json"
    deployment = (
        json.loads(deployment_path.read_text(encoding="utf-8"))
        if deployment_path.is_file()
        else None
    )
    return {
        "dir": run_dir,
        "summary": summary,
        "deployment": deployment,
        "tag": summary.get("tag", run_dir.name),
        "role": summary.get("model_role", "target"),
        "model": summary.get("target_model", "unknown"),
    }


def _speed(run: dict[str, Any]) -> dict[str, Any]:
    return ((run["summary"].get("inference_metrics") or {}).get("proxy") or {}).get("overall") or {}


def _speed_suites(run: dict[str, Any]) -> dict[str, Any]:
    return ((run["summary"].get("inference_metrics") or {}).get("proxy") or {}).get("suites") or {}


def _hardware(run: dict[str, Any]) -> list[dict[str, Any]]:
    return (run["summary"].get("hardware_telemetry") or {}).get("gpus") or []


def _suite(run: dict[str, Any], name: str) -> dict[str, Any]:
    return (run["summary"].get("suites") or {}).get(name) or {}


def _all_samples(run: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        sample
        for suite in SUITE_ORDER
        for sample in (_suite(run, suite).get("samples") or [])
    ]


def _budget_label(run: dict[str, Any]) -> str:
    """Render effective suite budgets as e.g. ``C16/R16/A12/W16``."""
    effective = run["summary"].get("effective_suites") or {}
    letters = (("coding", "C"), ("reasoning", "R"), ("agent", "A"), ("writing", "W"))
    parts: list[str] = []
    for suite, letter in letters:
        budget = (effective.get(suite) or {}).get("max_tokens")
        if isinstance(budget, int):
            parts.append(f"{letter}{budget // 1024}")
    if parts:
        return "/".join(parts)
    return str(run["summary"].get("budget_profile") or "—")


def slice_benchmark_for_samples(
    benchmark: dict[str, Any],
    sample_ids: set[str],
) -> dict[str, Any]:
    """Slice a single full benchmark run onto a target run's exact sample IDs."""
    suite_means: dict[str, float] = {}
    matched_count = 0
    for suite in SUITE_ORDER:
        samples = [
            s for s in (_suite(benchmark, suite).get("samples") or [])
            if str(s.get("id")) in sample_ids
        ]
        if samples:
            matched_count += len(samples)
            suite_means[suite] = sum(float(s.get("score", 0.0) or 0.0) for s in samples) / len(samples)
    overall = sum(suite_means.values()) / len(suite_means) if suite_means else None
    return {
        "matched_count": matched_count,
        "suite_means": suite_means,
        "overall_score": overall,
    }


def inventory_table(runs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 0. 运行清单",
        "",
        "| Tag | 角色 | 模型 | 总上下文 / 每槽 | np | 框架 | 拓扑 | 结果目录 |",
        "| :--- | :--- | :--- | :---: | :-: | :--- | :--- | :--- |",
    ]
    for run in runs:
        dep_wrap = run.get("deployment") or {}
        dep = dep_wrap.get("deployment") or {}
        ctx = dep.get("ctx")
        np = dep.get("np", "—")
        slot_ctx = dep_wrap.get("n_ctx_slot") or (ctx // np if isinstance(ctx, int) and isinstance(np, int) and np > 0 else None)
        ctx_str = (
            f"{ctx // 1024}k / {slot_ctx // 1024}k"
            if isinstance(ctx, int) and isinstance(slot_ctx, int)
            else "—"
        )
        phase = (
            "P66" if dep_wrap.get("p65_p66_enabled") is True
            else "P64" if dep_wrap.get("p65_p66_enabled") is False
            else ("Cloud" if not dep else "P66")
        )
        topo = (
            f"single {dep.get('hip_devices')}" if dep.get("single_gpu")
            else f"dual fast={dep.get('fast_layers')}" if dep
            else "cloud API"
        )
        lines.append(
            f"| `{run['tag']}` | {run['role']} | `{run['model']}` | "
            f"{ctx_str} | {np} | {phase} | {topo} | `{run['dir'].name}` |"
        )
    return lines


def quality_table(runs: list[dict[str, Any]], benchmark: dict[str, Any] | None) -> list[str]:
    lines = [
        "## 1. 结果与效果（全量 76 题 / 13 题探针）",
        "",
        "| 配置 | 题数 | Coding | Reasoning | Agent | Writing (Judge) | Overall | Pass | Budget |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for run in runs:
        s = run["summary"]
        cells = []
        total_n = 0
        total_pass = 0
        for suite in SUITE_ORDER:
            data = _suite(run, suite)
            if data and int(data.get("sample_count", 0) or 0) > 0:
                cells.append(
                    f"{_fmt(data.get('mean_score', 0) * 100, 1, '%')} / "
                    f"{_fmt(data.get('pass_rate', 0) * 100, 1, '%')}"
                )
            else:
                cells.append("—")
            total_n += int(data.get("sample_count", 0) or 0)
            total_pass += int(round(data.get("pass_rate", 0) * data.get("sample_count", 0)))
        pass_rate = (total_pass / total_n * 100) if total_n else 0.0
        budget = _budget_label(run)
        lines.append(
            f"| **{run['tag']}** | {total_n} | {' | '.join(cells)} | "
            f"**{_fmt(s.get('overall_score', 0) * 100, 2, '%')}** | "
            f"{_fmt(pass_rate, 1, '%')} | `{budget}` |"
        )
        if benchmark is not None and run["role"] != "benchmark":
            sample_ids = {str(item.get("id")) for item in _all_samples(run)}
            sliced = slice_benchmark_for_samples(benchmark, sample_ids)
            deltas = []
            for suite in SUITE_ORDER:
                t_score = _suite(run, suite).get("mean_score")
                b_score = sliced["suite_means"].get(suite)
                if t_score is not None and b_score is not None:
                    deltas.append(f"{(t_score - b_score) * 100:+.1f}")
                else:
                    deltas.append("—")
            b_overall = sliced["overall_score"]
            d_overall = (
                f"**{(s.get('overall_score', 0) - b_overall) * 100:+.2f}**"
                if b_overall is not None
                else "—"
            )
            lines.append(
                f"| 　↳ vs Benchmark ({sliced['matched_count']}题同题切片) | {sliced['matched_count']} | "
                f"{' | '.join(deltas)} | {d_overall} | — | — |"
            )
    return lines


def writing_judge_table(runs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "### 1.1 写作 Judge 覆盖（Judge 仅在 Writing 套件调用）",
        "",
        "| 配置 | Writing 题数 | Judge 覆盖 | Judge 均分 | 仅确定性 | 平均约束分 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        samples = (_suite(run, "writing") or {}).get("samples") or []
        if not samples:
            continue
        judged = [s for s in samples if s.get("metadata", {}).get("judge_mode") == "llm_judge_plus_deterministic"]
        judge_scores = [
            s["metadata"]["judge_score"]
            for s in judged
            if isinstance(s.get("metadata", {}).get("judge_score"), (int, float))
        ]
        constraints = [
            s["metadata"].get("constraint_score")
            for s in samples
            if isinstance(s.get("metadata", {}).get("constraint_score"), (int, float))
        ]
        coverage = len(judged) / len(samples) * 100 if samples else 0
        avg_judge = sum(judge_scores) / len(judge_scores) if judge_scores else None
        avg_constraint = sum(constraints) / len(constraints) if constraints else None
        lines.append(
            f"| {run['tag']} | {len(samples)} | {_fmt(coverage, 0, '%')} | "
            f"{_fmt(avg_judge, 2)} | {len(samples) - len(judged)} | {_fmt(avg_constraint, 2)} |"
        )
    return lines


def speed_table(runs: list[dict[str, Any]]) -> list[str]:
    # Build single-stream reference tg per context tier for scaling efficiency calculation.
    single_ref_tg: dict[int, float] = {}
    for run in runs:
        dep = (run.get("deployment") or {}).get("deployment") or {}
        sp = _speed(run)
        if dep.get("np") == 1 and dep.get("ctx") and sp.get("weighted_tg_tok_s"):
            ctx = int(dep["ctx"])
            if ctx not in single_ref_tg:
                single_ref_tg[ctx] = float(sp["weighted_tg_tok_s"])

    lines = [
        "## 2. 推理速度（PP / TTFT / 单流 TG / 并发聚合 TG / Spec Accept）",
        "",
        "| 配置 | np | Reqs | PP 加权 (t/s) | TTFT 均值 / P50 / P95 (ms) | TG 单流加权 (t/s) | TG 并发聚合 (t/s) | TG P50/P95 | 扩展效率 | Spec Accept |",
        "| :--- | :-: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for run in runs:
        dep = (run.get("deployment") or {}).get("deployment") or {}
        sp = _speed(run)
        np = dep.get("np", "—")
        ctx = dep.get("ctx")
        tg_stats = sp.get("tg_tok_s") or {}
        ttft_stats = sp.get("ttft_ms") or {}
        ttft_str = (
            f"{_fmt(ttft_stats.get('mean'), 1)} / {_fmt(ttft_stats.get('p50'), 1)} / {_fmt(ttft_stats.get('p95'), 1)}"
            if ttft_stats.get("count")
            else "—"
        )
        single_tg = sp.get("weighted_tg_tok_s")
        agg_tg = sp.get("aggregate_tg_tok_s") or single_tg
        scaling: float | None = None
        if isinstance(np, int) and np > 1 and isinstance(ctx, int) and ctx in single_ref_tg and agg_tg:
            scaling = (float(agg_tg) / (np * single_ref_tg[ctx])) * 100.0
        elif np == 1:
            scaling = 100.0

        lines.append(
            f"| **{run['tag']}** | {np} | {sp.get('request_count', 0)} | "
            f"{_fmt(sp.get('weighted_pp_tok_s'), 1)} | "
            f"{ttft_str} | "
            f"{_fmt(single_tg, 1)} | "
            f"{_fmt(agg_tg, 1)} | "
            f"{_fmt(tg_stats.get('p50'), 1)} / {_fmt(tg_stats.get('p95'), 1)} | "
            f"{_fmt(scaling, 1, '%')} | "
            f"{_fmt(sp.get('spec_accept_rate_pct'), 1, '%')} |"
        )
    lines.extend([
        "",
        "### 2.1 分维度速度分解",
        "",
        "| 配置 | Suite | PP 加权 (t/s) | TTFT P50/P95 (ms) | TG 单流 (t/s) | TG 并发聚合 (t/s) | Spec Accept |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | ---: |",
    ])
    for run in runs:
        for suite in SUITE_ORDER:
            sp = _speed_suites(run).get(suite)
            if not sp:
                continue
            ttft = sp.get("ttft_ms") or {}
            ttft_str = f"{_fmt(ttft.get('p50'), 1)} / {_fmt(ttft.get('p95'), 1)}" if ttft.get("count") else "—"
            lines.append(
                f"| {run['tag']} | {suite} | {_fmt(sp.get('weighted_pp_tok_s'), 1)} | "
                f"{ttft_str} | "
                f"{_fmt(sp.get('weighted_tg_tok_s'), 1)} | "
                f"{_fmt(sp.get('aggregate_tg_tok_s') or sp.get('weighted_tg_tok_s'), 1)} | "
                f"{_fmt(sp.get('spec_accept_rate_pct'), 1, '%')} |"
            )
    return lines


def efficiency_table(runs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 3. 推理有效率（推理长度 / 截断率 / Token 效率）",
        "",
        "| 配置 | 截断率 (旧/严格) | 空 Final | 平均/P95/Max Thinking Tok | 平均 Final Tok | Thinking Ratio | Tokens/Correct | Thinking/Correct | Wasted Tok (比例) | Correct/1k Tok | Exact 占比 |",
        "| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for run in runs:
        s = run["summary"]
        samples = _all_samples(run)
        n = len(samples)
        eff = s.get("token_efficiency") or {}

        trunc_old = sum(1 for item in samples if item.get("truncated_thinking"))
        trunc_strict = sum(1 for item in samples if item.get("truncated"))
        empty_final = sum(1 for item in samples if int(item.get("final_chars", 0) or 0) == 0)
        think_vals = sorted(float(item.get("thinking_tokens", 0) or 0) for item in samples)
        final_vals = [float(item.get("final_tokens", 0) or 0) for item in samples]
        avg_final = (sum(final_vals) / len(final_vals)) if final_vals else None
        p95_think = _percentile(think_vals, 95.0) if think_vals else None
        max_think = max(think_vals) if think_vals else None

        src_counts = eff.get("token_count_source") or {}
        exact_n = int(src_counts.get("exact", 0) or 0) + int(src_counts.get("provider", 0) or 0)
        exact_pct = (exact_n / n * 100.0) if n else None

        wasted = eff.get("truncated_wasted_tokens", 0)
        wasted_ratio = eff.get("wasted_token_ratio")
        wasted_str = (
            f"{wasted} ({_fmt(wasted_ratio * 100 if wasted_ratio is not None else None, 1, '%')})"
            if n
            else "—"
        )

        lines.append(
            f"| **{run['tag']}** | "
            f"{_fmt((trunc_old / n * 100) if n else None, 1, '%')} / {_fmt((trunc_strict / n * 100) if n else None, 1, '%')} | "
            f"{empty_final} | "
            f"{_fmt(eff.get('avg_thinking_tokens'), 1)} / {_fmt(p95_think, 0)} / {_fmt(max_think, 0)} | "
            f"{_fmt(avg_final, 1)} | "
            f"{_fmt((eff['thinking_ratio'] * 100) if eff.get('thinking_ratio') is not None else None, 1, '%')} | "
            f"{_fmt(eff.get('tokens_per_correct'), 1)} | "
            f"{_fmt(eff.get('thinking_tokens_per_correct'), 1)} | "
            f"{wasted_str} | "
            f"{_fmt(eff.get('correct_per_1k_tokens'), 3)} | "
            f"{_fmt(exact_pct, 1, '%')} |"
        )
    return lines


def hardware_table(runs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 4. 其它推理指标：硬件与资源遥测（AMD sysfs，0.5 s 采样）",
        "",
        "| 配置 | GPU | VRAM 峰值/总量 (GiB) | 显存利用率 均值/最大 (%) | 结温 均值/最大 (°C) | 显存温度 均值/最大 (°C) | 功率 均值/P95/最大 (W) | GPU 利用率 均值/P95 (%) |",
        "| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for run in runs:
        gpus = _hardware(run)
        if not gpus:
            continue
        for gpu in gpus:
            vram = gpu.get("vram_used_gib") or {}
            vram_util = gpu.get("vram_util_pct") or {}
            junc = gpu.get("temp_junc_c") or {}
            mem = gpu.get("temp_mem_c") or {}
            power = gpu.get("power_w") or {}
            util = gpu.get("gpu_util_pct") or {}
            lines.append(
                f"| **{run['tag']}** | {gpu.get('gpu_label', 'GPU')} | "
                f"{_fmt(vram.get('max'), 2)} / {_fmt(gpu.get('vram_total_gib'), 1)} | "
                f"{_fmt(vram_util.get('avg'), 1)} / {_fmt(vram_util.get('max'), 1)} | "
                f"{_fmt(junc.get('avg'), 1)} / {_fmt(junc.get('max'), 1)} | "
                f"{_fmt(mem.get('avg'), 1)} / {_fmt(mem.get('max'), 1)} | "
                f"{_fmt(power.get('avg'), 1)} / {_fmt(power.get('p95'), 1)} / {_fmt(power.get('max'), 1)} | "
                f"{_fmt(util.get('avg'), 1)} / {_fmt(util.get('p95'), 1)} |"
            )
    return lines


def needle_table(needle_runs: list[dict[str, Any]]) -> list[str]:
    if not needle_runs:
        return []
    lines = [
        "## 4.1 长上下文 Needle 验证（单轮汇总）",
        "",
        "| 配置 | 每槽上下文 | 填充目标 | 命中率 | 溢出 | 平均 PP (t/s) | 平均 TTFT (ms) | 单流 TG (t/s) | 并发聚合 TG (t/s) |",
        "| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in needle_runs:
        depths = item.get("depths") or []
        avg_pp = sum(d.get("avg_pp_tok_s", 0.0) for d in depths) / len(depths) if depths else None
        avg_ttft = sum(d.get("avg_ttft_ms", 0.0) for d in depths) / len(depths) if depths else None
        avg_tg = sum(d.get("avg_slot_tg_tok_s", 0.0) for d in depths) / len(depths) if depths else None
        avg_agg = sum(d.get("aggregate_tg_tok_s", 0.0) for d in depths) / len(depths) if depths else None
        slot_k = f"{int(item.get('n_ctx_slot', 0)) // 1024}k" if item.get("n_ctx_slot") else "—"
        lines.append(
            f"| **{item.get('config', item.get('tag'))}** | {slot_k} | "
            f"{item.get('target_fill_tokens', 0):,} | "
            f"{item.get('hit_count', 0)}/{item.get('probe_count', 0)} ({_fmt((item.get('hit_rate', 0.0)) * 100, 1, '%')}) | "
            f"{item.get('overflow_count', 0)} | "
            f"{_fmt(avg_pp, 1)} | {_fmt(avg_ttft, 1)} | {_fmt(avg_tg, 1)} | {_fmt(avg_agg, 1)} |"
        )
    return lines


def config_matrix() -> list[str]:
    return [
        "## 5. V3.2 锁定部署矩阵（6 格）",
        "",
        "| 上下文 | np | 每槽上下文 | 拓扑 (fast layers) | ub | ckpt | 本轮范围 | 实测参考 tg (t/s) |",
        "| :-: | :-: | :-: | :--- | :-: | :-: | :--- | ---: |",
        "| 64k | 1 | 64k | **单卡 7900XT**（零跳） | 1024 | 2 | **全量 76 题** + 13 题 P64 对照 + Needle | **132.47** |",
        "| 64k | 2 | 32k | 双卡 `0-21,23` | 512 | 1 | **13 题探针** + Needle | 94.15 聚合 / 49.77 单流 |",
        "| 128k | 1 | 128k | 双卡 `0-21,23` | 1024 | 2 | **全量 76 题** + 13 题 P64 对照 + Needle | **121.59** |",
        "| 128k | 2 | 64k | 双卡 `0-19,23` | 512 | 1 | **13 题探针** + Needle | 81.11 聚合 / 41.13 单流 |",
        "| 128k | 4 | 32k | 双卡 `0-19,23` | 512 | 1 | **13 题探针** + Needle | **104.51 聚合 / 27.58 单流** |",
        "| 256k | 1 | 256k | 双卡 `0-19,23` | 1024 | 2 | **全量 76 题** + Needle | **101.01** |",
        "",
        "> 模型：`Inkling-2-Mini-lbf16-NativeFP4-Q8`；草稿：`dflash2-Inkling-2-Mini-Q8_0`；"
        "KV：Global `K8V4` + 40 SWA `Q8_0`；投机：`ngram-mod(12) + dflash2`，`n_max=7`，`ub=64`；"
        "已锁定移除 `64k np4`、`256k np2`、`256k np4`；云端 Benchmark 仅跑 1 次并复用。",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories or globs")
    parser.add_argument("--out", default="eval/inkling2/report_v3_matrix.md")
    args = parser.parse_args()

    paths: list[Path] = []
    for pattern in args.runs:
        for hit in glob.glob(pattern):
            p = Path(hit)
            if p.is_dir():
                paths.append(p)
    runs = [r for r in (_load_run(p) for p in sorted(set(paths))) if r]
    needle_runs = [
        json.loads((p / "needle_summary.json").read_text(encoding="utf-8"))
        for p in sorted(set(paths))
        if (p / "needle_summary.json").is_file()
    ]
    if not runs and not needle_runs:
        raise SystemExit("No runs found.")

    benchmark = next((r for r in runs if r["role"] == "benchmark"), None)
    targets = [r for r in runs if r["role"] != "benchmark"]

    lines: list[str] = [
        "# Inkling-2-Mini × EvalSpark V3.2 评测报告",
        "",
        f"> 生成时间：{__import__('datetime').datetime.now().isoformat(timespec='seconds')}",
        f"> 目标模型运行：{len(targets)}；Needle 运行：{len(needle_runs)}；基准模型：{benchmark['tag'] if benchmark else '未运行'}",
        "",
    ]
    if runs:
        lines += inventory_table(runs)
        lines.append("")
        lines += quality_table(targets + ([benchmark] if benchmark else []), benchmark)
        lines.append("")
        lines += writing_judge_table(targets + ([benchmark] if benchmark else []))
        lines.append("")
        lines += speed_table(runs)
        lines.append("")
        lines += efficiency_table(runs)
        lines.append("")
        lines += hardware_table(runs)
        lines.append("")
    if needle_runs:
        lines += needle_table(needle_runs)
        lines.append("")
    lines += config_matrix()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
