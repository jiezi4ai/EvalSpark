"""Single-run reporting and cross-run regression Diff analyzer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_run_summary(run_dir: Path) -> dict[str, Any]:
    """Load a run summary, preferring a V2 offline ``summary.resummarized.json``."""
    resummarized_path = run_dir / "summary.resummarized.json"
    summary_path = run_dir / "summary.json"
    if resummarized_path.is_file():
        return json.loads(resummarized_path.read_text(encoding="utf-8"))
    if not summary_path.is_file():
        raise FileNotFoundError(f"Run summary not found: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _fmt_num(value: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{float(value):{fmt}}{suffix}"


def _fmt_stat_pair(stat: dict[str, Any] | None, a: str = "avg", b: str = "max", fmt: str = ".1f") -> str:
    if not isinstance(stat, dict) or stat.get(a) is None or stat.get(b) is None:
        return "-"
    return f"{float(stat[a]):{fmt}} / {float(stat[b]):{fmt}}"


def _render_inference_speed_section(
    inference_metrics: dict[str, Any],
    *,
    benchmark_only: bool = False,
) -> list[str]:
    lines: list[str] = []
    proxy = inference_metrics.get("proxy")
    if isinstance(proxy, dict):
        overall = proxy.get("overall")
        suites = proxy.get("suites") or {}
        if isinstance(overall, dict) and overall.get("request_count", 0) > 0:
            if benchmark_only:
                lines.extend(
                    [
                        "",
                        "## Generation Speed",
                        "",
                        "| Scope | Reqs | Input Tok | Output Tok | TG Mean/P50/P95/Wtd (t/s) | E2E (t/s) |",
                        "| :--- | :---: | :---: | :---: | :---: | :---: |",
                    ]
                )
                rows: list[tuple[str, dict[str, Any]]] = [
                    (name, item) for name, item in suites.items() if isinstance(item, dict)
                ]
                rows.append(("**overall**", overall))
                for label, item in rows:
                    tg = item.get("tg_tok_s") or {}
                    tg_str = (
                        f"{_fmt_num(tg.get('mean'), '.1f')} / {_fmt_num(tg.get('p50'), '.1f')} / "
                        f"{_fmt_num(tg.get('p95'), '.1f')} / {_fmt_num(item.get('weighted_tg_tok_s'), '.1f')}"
                    )
                    e2e = item.get("weighted_e2e_tg_tok_s") or item.get("weighted_tg_tok_s")
                    lines.append(
                        f"| {label} | {item.get('request_count', 0)} | {item.get('prompt_tokens', 0)} | "
                        f"{item.get('generated_tokens', 0)} | {tg_str} | {_fmt_num(e2e, '.1f')} |"
                    )
                return lines

            lines.extend(
                [
                    "",
                    "## Inference Speed & Speculative Decoding",
                    "",
                    "| Scope | Reqs | Prompt Tok | Gen Tok | Cache Tok | PP Mean/P50/Wtd (t/s) | TG Mean/P50/P95/Wtd (t/s) | Spec Accept |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            rows = [
                (name, item) for name, item in suites.items() if isinstance(item, dict)
            ]
            rows.append(("**overall**", overall))
            for label, item in rows:
                pp = item.get("pp_tok_s") or {}
                tg = item.get("tg_tok_s") or {}
                pp_str = (
                    f"{_fmt_num(pp.get('mean'), '.1f')} / {_fmt_num(pp.get('p50'), '.1f')} / "
                    f"{_fmt_num(item.get('weighted_pp_tok_s'), '.1f')}"
                )
                tg_str = (
                    f"{_fmt_num(tg.get('mean'), '.1f')} / {_fmt_num(tg.get('p50'), '.1f')} / "
                    f"{_fmt_num(tg.get('p95'), '.1f')} / {_fmt_num(item.get('weighted_tg_tok_s'), '.1f')}"
                )
                spec_str = _fmt_num(item.get("spec_accept_rate_pct"), ".1f", "%")
                lines.append(
                    f"| {label} | {item.get('request_count', 0)} | {item.get('prompt_tokens', 0)} | "
                    f"{item.get('generated_tokens', 0)} | {item.get('cache_hit_tokens', 0)} | "
                    f"{pp_str} | {tg_str} | {spec_str} |"
                )

    if not benchmark_only:
        prom = inference_metrics.get("prometheus")
        if isinstance(prom, dict):
            prom_overall = prom.get("overall")
            if isinstance(prom_overall, dict):
                lines.append("")
                lines.append(
                    "- **Prometheus `/metrics` Cross-Check**: "
                    f"`pp={_fmt_num(prom_overall.get('pp_tok_s'), '.2f')} t/s` "
                    f"({prom_overall.get('prompt_tokens', 0)} tok / {_fmt_num(prom_overall.get('prompt_seconds'), '.2f')}s), "
                    f"`tg={_fmt_num(prom_overall.get('tg_tok_s'), '.2f')} t/s` "
                    f"({prom_overall.get('predicted_tokens', 0)} tok / {_fmt_num(prom_overall.get('predicted_seconds'), '.2f')}s), "
                    f"spec accept=`{_fmt_num(prom_overall.get('spec_accept_rate_pct'), '.2f', '%')}` "
                    f"({prom_overall.get('accepted_tokens', 0)}/{prom_overall.get('draft_tokens', 0)}, "
                    f"avg `{_fmt_num(prom_overall.get('avg_accepted_per_draft'), '.2f')}` tok/step)"
                )
    return lines


def _render_hardware_telemetry_section(hw: dict[str, Any]) -> list[str]:
    gpus = hw.get("gpus") or []
    if not gpus:
        return []

    lines: list[str] = [
        "",
        "## Hardware Telemetry (GPU & Thermal)",
        "",
        "| GPU | VRAM Peak / Total (Util) | Edge Avg/Max (°C) | Junc Avg/Max (°C) | Mem Avg/Max (°C) | Power Avg/Max (W) | GPU Util Avg/P95/Max (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for g in gpus:
        vram_max = (g.get("vram_used_gib") or {}).get("max")
        vram_tot = g.get("vram_total_gib")
        vram_pct_max = (g.get("vram_util_pct") or {}).get("max")
        vram_str = (
            f"{_fmt_num(vram_max, '.2f')} / {_fmt_num(vram_tot, '.2f')} GiB ({_fmt_num(vram_pct_max, '.1f', '%')})"
            if vram_max is not None
            else "-"
        )
        util = g.get("gpu_util_pct") or {}
        util_str = (
            f"{_fmt_num(util.get('avg'), '.1f')} / {_fmt_num(util.get('p95'), '.1f')} / {_fmt_num(util.get('max'), '.1f')}"
            if util
            else "-"
        )
        lines.append(
            f"| {g.get('gpu_label', 'GPU')} | {vram_str} | "
            f"{_fmt_stat_pair(g.get('temp_edge_c'))} | "
            f"{_fmt_stat_pair(g.get('temp_junc_c'))} | "
            f"{_fmt_stat_pair(g.get('temp_mem_c'))} | "
            f"{_fmt_stat_pair(g.get('power_w'))} | {util_str} |"
        )

    suites_hw = hw.get("suites") or {}
    if suites_hw:
        lines.extend(
            [
                "",
                "### Per-Suite Hardware Breakdown",
                "",
                "| Suite | GPU | Peak VRAM (GiB) | Junc Max (°C) | Power Avg/Max (W) | GPU Util Avg/Max (%) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for suite_name, gpu_list in suites_hw.items():
            for g in gpu_list:
                lines.append(
                    f"| {suite_name} | {g.get('gpu_label', 'GPU')} | "
                    f"{_fmt_num((g.get('vram_used_gib') or {}).get('max'), '.2f')} | "
                    f"{_fmt_num((g.get('temp_junc_c') or {}).get('max'), '.1f')} | "
                    f"{_fmt_stat_pair(g.get('power_w'))} | "
                    f"{_fmt_stat_pair(g.get('gpu_util_pct'))} |"
                )
    return lines


def _fmt_source_distribution(distribution: Any) -> str:
    """Render a ``token_count_source`` / ``token_split_scope`` distribution compactly."""
    if not isinstance(distribution, dict) or not distribution:
        return "-"
    parts = [f"{key}:{value}" for key, value in distribution.items() if value]
    return ", ".join(parts) if parts else "-"


def _render_token_efficiency_section(summary: dict[str, Any]) -> list[str]:
    """Render the V2 token / thinking efficiency table for a single run."""
    overall = summary.get("token_efficiency")
    suites = summary.get("suites") or {}
    has_suite_efficiency = any(
        isinstance(item, dict) and isinstance(item.get("token_efficiency"), dict)
        for item in suites.values()
    )
    if not isinstance(overall, dict) and not has_suite_efficiency:
        return []

    lines: list[str] = [
        "",
        "## Token & Thinking Efficiency",
        "",
        "| Suite | Output Tokens | Thinking Tokens | Thinking Ratio | Thinking Share | "
        "Tokens/Correct | Correct/1k | Truncated | Wasted% | Source |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    def _row(label: str, eff: Any) -> None:
        if not isinstance(eff, dict):
            return
        sample_count = int(eff.get("sample_count", 0) or 0)
        truncated = int(eff.get("truncated_count", 0) or 0)
        truncated_str = f"{truncated}/{sample_count}" if sample_count else f"{truncated}"
        lines.append(
            f"| {label} | {int(eff.get('total_output_tokens', 0) or 0):,} | "
            f"{int(eff.get('total_thinking_tokens', 0) or 0):,} | "
            f"{_fmt_num(eff.get('thinking_ratio'), '.2%')} | "
            f"{_fmt_num(eff.get('thinking_share_of_output'), '.2%')} | "
            f"{_fmt_num(eff.get('tokens_per_correct'), '.1f')} | "
            f"{_fmt_num(eff.get('correct_per_1k_tokens'), '.4f')} | "
            f"{truncated_str} | "
            f"{_fmt_num(eff.get('wasted_token_ratio'), '.2%')} | "
            f"{_fmt_source_distribution(eff.get('token_count_source'))} |"
        )

    for suite_name, stats in suites.items():
        if isinstance(stats, dict):
            _row(suite_name, stats.get("token_efficiency"))
    if isinstance(overall, dict):
        _row("**overall**", overall)

    tokenizer = summary.get("tokenizer")
    if isinstance(tokenizer, dict) and tokenizer.get("enabled") is not None:
        lines.extend(
            [
                "",
                "- **Tokenizer**: "
                f"enabled={tokenizer.get('enabled')}, requests={tokenizer.get('requests', 0)}, "
                f"failures={tokenizer.get('failures', 0)}, "
                f"cache_hits={tokenizer.get('cache_hits', 0)}",
            ]
        )
    return lines


def render_single_run_markdown(summary: dict[str, Any]) -> str:
    """Render a concise Markdown scorecard for a single regression or benchmark run."""
    is_benchmark = summary.get("model_role") == "benchmark"
    title_prefix = "Benchmark Scorecard" if is_benchmark else "Regression Scorecard"
    model_label = "Benchmark Model" if is_benchmark else "Model"
    lines = [
        f"# {title_prefix}: `{summary['run_id']}`",
        "",
        f"- **{model_label}**: `{summary.get('target_model', 'unknown')}`",
        f"- **Profile**: `{summary.get('profile', 'unknown')}` | "
        f"**Budget Profile**: `{summary.get('budget_profile', '-')}` | "
        f"**Tag**: `{summary.get('tag', '')}`",
        f"- **Overall Score**: **{summary.get('overall_score', 0.0):.2%}**",
        f"- **Total Wall Time**: `{summary.get('total_elapsed_seconds', 0.0):.1f}s`",
        "",
        "| Suite | Samples | Mean Score | Pass Rate | Elapsed (s) | Avg Latency (s) | "
        "Truncated Thinking (legacy) | Truncated (strict) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for suite_name, stats in summary.get("suites", {}).items():
        lines.append(
            f"| {suite_name} | {stats['sample_count']} | {stats['mean_score']:.2%} | "
            f"{stats['pass_rate']:.2%} | {stats['elapsed_seconds']:.1f} | "
            f"{stats['avg_seconds_per_sample']:.2f} | "
            f"{stats.get('truncated_thinking_count', 0)}/{stats['sample_count']} | "
            f"{stats.get('truncated_count', 0)}/{stats['sample_count']} |"
        )

    lines.extend(_render_token_efficiency_section(summary))

    inference_metrics = summary.get("inference_metrics")
    if isinstance(inference_metrics, dict):
        lines.extend(_render_inference_speed_section(inference_metrics, benchmark_only=is_benchmark))

    if not is_benchmark:
        hw = summary.get("hardware_telemetry")
        if isinstance(hw, dict):
            lines.extend(_render_hardware_telemetry_section(hw))

    return "\n".join(lines) + "\n"


def compare_runs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    regression_threshold: float | None = None,
    benchmark_mode: bool | None = None,
) -> dict[str, Any]:
    """Compute dimension-level deltas and sample-level flips between two runs.

    When either run has `model_role == "benchmark"` (or `benchmark_mode=True`),
    the comparison covers only task results (scores/pass rates/sample flips) and
    generation speed/latency, excluding local-only hardware/environment telemetry.
    """
    baseline_role = str(baseline.get("model_role", "target"))
    candidate_role = str(candidate.get("model_role", "target"))
    is_benchmark = (
        benchmark_mode
        if benchmark_mode is not None
        else (baseline_role == "benchmark" or candidate_role == "benchmark")
    )

    threshold = (
        regression_threshold
        if regression_threshold is not None
        else float(candidate.get("regression_threshold", -0.03))
    )

    all_suites = sorted(set(baseline.get("suites", {}).keys()) | set(candidate.get("suites", {}).keys()))
    suite_diffs: dict[str, dict[str, Any]] = {}
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    has_regression = False

    for suite_name in all_suites:
        b_suite = baseline.get("suites", {}).get(suite_name)
        c_suite = candidate.get("suites", {}).get(suite_name)
        if not b_suite or not c_suite:
            suite_diffs[suite_name] = {
                "status": "SKIPPED_MISSING",
                "baseline_score": b_suite["mean_score"] if b_suite else None,
                "candidate_score": c_suite["mean_score"] if c_suite else None,
                "delta": None,
            }
            continue

        delta = round(c_suite["mean_score"] - b_suite["mean_score"], 4)
        latency_delta = round(
            c_suite.get("avg_seconds_per_sample", 0.0) - b_suite.get("avg_seconds_per_sample", 0.0),
            2,
        )
        trunc_delta = round(
            c_suite.get("truncated_thinking_rate", 0.0) - b_suite.get("truncated_thinking_rate", 0.0),
            4,
        )

        if delta < threshold:
            status = "BELOW" if is_benchmark else "REGRESSION"
            if not is_benchmark:
                has_regression = True
        elif delta > abs(threshold):
            status = "AHEAD" if is_benchmark else "IMPROVED"
        else:
            status = "PARITY" if is_benchmark else "PASS"

        suite_diffs[suite_name] = {
            "status": status,
            "baseline_score": b_suite["mean_score"],
            "candidate_score": c_suite["mean_score"],
            "baseline_pass_rate": b_suite.get("pass_rate"),
            "candidate_pass_rate": c_suite.get("pass_rate"),
            "delta": delta,
            "baseline_latency": b_suite.get("avg_seconds_per_sample", 0.0),
            "candidate_latency": c_suite.get("avg_seconds_per_sample", 0.0),
            "latency_delta": latency_delta,
            "truncated_thinking_delta": trunc_delta,
        }

        b_samples = {s["id"]: s for s in b_suite.get("samples", [])}
        c_samples = {s["id"]: s for s in c_suite.get("samples", [])}
        for sample_id in sorted(set(b_samples.keys()) & set(c_samples.keys())):
            bs = b_samples[sample_id]
            cs = c_samples[sample_id]
            if bs["passed"] and not cs["passed"]:
                regressions.append(
                    {
                        "suite": suite_name,
                        "sample_id": sample_id,
                        "category": cs.get("category", suite_name),
                        "baseline_score": bs["score"],
                        "candidate_score": cs["score"],
                        "candidate_explanation": cs.get("explanation", ""),
                    }
                )
            elif not bs["passed"] and cs["passed"]:
                improvements.append(
                    {
                        "suite": suite_name,
                        "sample_id": sample_id,
                        "category": cs.get("category", suite_name),
                        "baseline_score": bs["score"],
                        "candidate_score": cs["score"],
                    }
                )

    overall_delta = round(
        float(candidate.get("overall_score", 0.0)) - float(baseline.get("overall_score", 0.0)),
        4,
    )
    if not is_benchmark and overall_delta < threshold:
        has_regression = True

    if is_benchmark:
        speed_diff = _compute_benchmark_speed_diff(baseline, candidate)
        hardware_diff = None
        verdict = "BENCHMARK_COMPARISON"
    else:
        speed_diff = _compute_speed_diff(baseline, candidate)
        hardware_diff = _compute_hardware_diff(baseline, candidate)
        verdict = "REGRESSION_DETECTED" if has_regression else "PASS"

    token_efficiency_diff = _compute_token_efficiency_diff(baseline, candidate)

    result: dict[str, Any] = {
        "comparison_mode": "benchmark" if is_benchmark else "regression",
        "baseline_run_id": baseline["run_id"],
        "candidate_run_id": candidate["run_id"],
        "baseline_model": baseline.get("target_model", "unknown"),
        "candidate_model": candidate.get("target_model", "unknown"),
        "baseline_role": baseline_role,
        "candidate_role": candidate_role,
        "regression_threshold": threshold,
        "overall_baseline": baseline.get("overall_score", 0.0),
        "overall_candidate": candidate.get("overall_score", 0.0),
        "overall_delta": overall_delta,
        "verdict": verdict,
        "suite_diffs": suite_diffs,
        "sample_regressions": regressions,
        "sample_improvements": improvements,
    }
    if speed_diff is not None:
        result["speed_diff"] = speed_diff
    if hardware_diff is not None:
        result["hardware_diff"] = hardware_diff
    if token_efficiency_diff is not None:
        result["token_efficiency_diff"] = token_efficiency_diff
    return result


def _pct_delta(base: float | None, cand: float | None) -> float | None:
    if base is None or cand is None or base <= 0:
        return None
    return round(((cand - base) / base) * 100.0, 2)


def _compute_speed_diff(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any] | None:
    b_proxy = ((baseline.get("inference_metrics") or {}).get("proxy") or {})
    c_proxy = ((candidate.get("inference_metrics") or {}).get("proxy") or {})
    b_overall = b_proxy.get("overall")
    c_overall = c_proxy.get("overall")
    if not isinstance(b_overall, dict) or not isinstance(c_overall, dict):
        return None

    def _scope_diff(b_item: dict[str, Any], c_item: dict[str, Any]) -> dict[str, Any]:
        b_pp = b_item.get("weighted_pp_tok_s")
        c_pp = c_item.get("weighted_pp_tok_s")
        b_tg = b_item.get("weighted_tg_tok_s")
        c_tg = c_item.get("weighted_tg_tok_s")
        b_acc = b_item.get("spec_accept_rate_pct")
        c_acc = c_item.get("spec_accept_rate_pct")
        return {
            "baseline_pp_tok_s": b_pp,
            "candidate_pp_tok_s": c_pp,
            "pp_delta_pct": _pct_delta(b_pp, c_pp),
            "baseline_tg_tok_s": b_tg,
            "candidate_tg_tok_s": c_tg,
            "tg_delta_pct": _pct_delta(b_tg, c_tg),
            "baseline_spec_accept_pct": b_acc,
            "candidate_spec_accept_pct": c_acc,
            "spec_accept_delta_pp": (
                round(c_acc - b_acc, 2) if b_acc is not None and c_acc is not None else None
            ),
        }

    b_suites = b_proxy.get("suites") or {}
    c_suites = c_proxy.get("suites") or {}
    suite_speed_diffs = {
        name: _scope_diff(b_suites[name], c_suites[name])
        for name in sorted(set(b_suites.keys()) & set(c_suites.keys()))
    }
    return {
        "overall": _scope_diff(b_overall, c_overall),
        "suites": suite_speed_diffs,
    }


def _extract_generation_speed_scopes(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract generation speed (tok/s) and avg latency per suite and overall for benchmark comparison."""
    scopes: dict[str, dict[str, Any]] = {}
    proxy = (summary.get("inference_metrics") or {}).get("proxy") or {}
    proxy_overall = proxy.get("overall") if isinstance(proxy, dict) else None
    proxy_suites = proxy.get("suites") if isinstance(proxy, dict) else None

    suites = summary.get("suites") or {}
    total_samples = 0
    total_elapsed = 0.0
    total_output_tokens = 0

    for suite_name, s_item in suites.items():
        if not isinstance(s_item, dict):
            continue
        samples = int(s_item.get("sample_count", 0) or 0)
        elapsed = float(s_item.get("elapsed_seconds", 0.0) or 0.0)
        out_toks = int(s_item.get("output_tokens", 0) or 0)
        total_samples += samples
        total_elapsed += elapsed
        total_output_tokens += out_toks

        p_item = proxy_suites.get(suite_name) if isinstance(proxy_suites, dict) else None
        if isinstance(p_item, dict) and p_item.get("weighted_tg_tok_s"):
            tg_val: float | None = float(p_item["weighted_tg_tok_s"])
            source = "proxy"
        elif s_item.get("output_tok_s"):
            tg_val = float(s_item["output_tok_s"])
            source = "suite_wall"
        else:
            tg_val = None
            source = "none"

        scopes[suite_name] = {
            "tg_tok_s": tg_val,
            "avg_latency_s": s_item.get("avg_seconds_per_sample"),
            "source": source,
        }

    overall_tg: float | None = None
    overall_source = "none"
    if isinstance(proxy_overall, dict) and proxy_overall.get("weighted_tg_tok_s"):
        overall_tg = float(proxy_overall["weighted_tg_tok_s"])
        overall_source = "proxy"
    elif total_output_tokens > 0 and total_elapsed > 0:
        overall_tg = round(total_output_tokens / total_elapsed, 2)
        overall_source = "suite_wall"

    overall_lat: float | None = None
    if total_samples > 0:
        wall = float(summary.get("total_elapsed_seconds") or total_elapsed)
        overall_lat = round(wall / total_samples, 2)

    scopes["overall"] = {
        "tg_tok_s": overall_tg,
        "avg_latency_s": overall_lat,
        "source": overall_source,
    }
    return scopes


def _compute_benchmark_speed_diff(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any] | None:
    """Compare generation speed (tok/s) and sample latency without local-only PP/Spec/GPU metrics."""
    b_scopes = _extract_generation_speed_scopes(baseline)
    c_scopes = _extract_generation_speed_scopes(candidate)

    def _pair(b_item: dict[str, Any], c_item: dict[str, Any]) -> dict[str, Any]:
        b_tg = b_item.get("tg_tok_s")
        c_tg = c_item.get("tg_tok_s")
        b_lat = b_item.get("avg_latency_s")
        c_lat = c_item.get("avg_latency_s")
        return {
            "baseline_tg_tok_s": b_tg,
            "candidate_tg_tok_s": c_tg,
            "tg_delta_pct": _pct_delta(b_tg, c_tg),
            "baseline_avg_latency_s": b_lat,
            "candidate_avg_latency_s": c_lat,
            "latency_delta_s": (
                round(float(c_lat) - float(b_lat), 2)
                if b_lat is not None and c_lat is not None
                else None
            ),
            "baseline_speed_source": b_item.get("source", "none"),
            "candidate_speed_source": c_item.get("source", "none"),
        }

    common_suites = sorted(
        (set(b_scopes.keys()) & set(c_scopes.keys())) - {"overall"}
    )
    suite_diffs = {name: _pair(b_scopes[name], c_scopes[name]) for name in common_suites}
    overall_pair = _pair(b_scopes["overall"], c_scopes["overall"])
    has_any_speed = (
        overall_pair["baseline_tg_tok_s"] is not None
        or overall_pair["candidate_tg_tok_s"] is not None
        or overall_pair["baseline_avg_latency_s"] is not None
        or overall_pair["candidate_avg_latency_s"] is not None
    )
    if not has_any_speed and not suite_diffs:
        return None

    return {
        "overall": overall_pair,
        "suites": suite_diffs,
    }


def _overall_token_efficiency(summary: dict[str, Any]) -> dict[str, Any]:
    efficiency = summary.get("token_efficiency")
    return efficiency if isinstance(efficiency, dict) else {}


def _suite_token_efficiency(summary: dict[str, Any], suite_name: str) -> dict[str, Any]:
    suite = (summary.get("suites") or {}).get(suite_name)
    if not isinstance(suite, dict):
        return {}
    efficiency = suite.get("token_efficiency")
    return efficiency if isinstance(efficiency, dict) else {}


def _efficiency_pair(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Pair the comparable efficiency metrics for one suite or the overall scope."""
    b_tokens_per_correct = baseline.get("tokens_per_correct")
    c_tokens_per_correct = candidate.get("tokens_per_correct")
    b_ratio = baseline.get("thinking_ratio")
    c_ratio = candidate.get("thinking_ratio")
    b_share = baseline.get("thinking_share_of_output")
    c_share = candidate.get("thinking_share_of_output")
    b_wasted = baseline.get("wasted_token_ratio")
    c_wasted = candidate.get("wasted_token_ratio")
    b_correct_per_1k = baseline.get("correct_per_1k_tokens")
    c_correct_per_1k = candidate.get("correct_per_1k_tokens")
    b_samples = int(baseline.get("sample_count", 0) or 0)
    c_samples = int(candidate.get("sample_count", 0) or 0)
    b_truncated = int(baseline.get("truncated_count", 0) or 0)
    c_truncated = int(candidate.get("truncated_count", 0) or 0)

    def _pp_delta(b: Any, c: Any) -> float | None:
        if b is None or c is None:
            return None
        return round((float(c) - float(b)) * 100.0, 2)

    return {
        "baseline_tokens_per_correct": b_tokens_per_correct,
        "candidate_tokens_per_correct": c_tokens_per_correct,
        "tokens_per_correct_delta_pct": _pct_delta(
            b_tokens_per_correct, c_tokens_per_correct
        ),
        "baseline_correct_per_1k_tokens": b_correct_per_1k,
        "candidate_correct_per_1k_tokens": c_correct_per_1k,
        "correct_per_1k_tokens_delta_pct": _pct_delta(
            b_correct_per_1k, c_correct_per_1k
        ),
        "baseline_thinking_ratio": b_ratio,
        "candidate_thinking_ratio": c_ratio,
        "thinking_ratio_delta_pp": _pp_delta(b_ratio, c_ratio),
        "baseline_thinking_share_of_output": b_share,
        "candidate_thinking_share_of_output": c_share,
        "thinking_share_delta_pp": _pp_delta(b_share, c_share),
        "baseline_wasted_token_ratio": b_wasted,
        "candidate_wasted_token_ratio": c_wasted,
        "wasted_token_ratio_delta_pp": _pp_delta(b_wasted, c_wasted),
        "baseline_truncated_rate": round(b_truncated / b_samples, 4) if b_samples else None,
        "candidate_truncated_rate": round(c_truncated / c_samples, 4) if c_samples else None,
        "truncated_rate_delta_pp": _pp_delta(
            b_truncated / b_samples if b_samples else None,
            c_truncated / c_samples if c_samples else None,
        ),
    }


def _compute_token_efficiency_diff(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any] | None:
    """Compare token efficiency only when both runs share an explicit budget profile."""
    b_profile = baseline.get("budget_profile")
    c_profile = candidate.get("budget_profile")
    has_efficiency = bool(
        _overall_token_efficiency(baseline) or _overall_token_efficiency(candidate)
    )
    if not has_efficiency and not b_profile and not c_profile:
        return None
    matched = bool(b_profile) and b_profile == c_profile

    result: dict[str, Any] = {
        "status": "matched" if matched else "budget_mismatch",
        "baseline_budget_profile": b_profile,
        "candidate_budget_profile": c_profile,
        "suites": {},
    }
    if not matched:
        return result

    b_overall = _overall_token_efficiency(baseline)
    c_overall = _overall_token_efficiency(candidate)
    if b_overall and c_overall:
        result["overall"] = _efficiency_pair(b_overall, c_overall)

    b_suite_names = set((baseline.get("suites") or {}).keys())
    c_suite_names = set((candidate.get("suites") or {}).keys())
    for suite_name in sorted(b_suite_names & c_suite_names):
        b_eff = _suite_token_efficiency(baseline, suite_name)
        c_eff = _suite_token_efficiency(candidate, suite_name)
        if b_eff and c_eff:
            result["suites"][suite_name] = _efficiency_pair(b_eff, c_eff)
    return result


def _render_token_efficiency_diff(diff: dict[str, Any]) -> list[str]:
    """Render the budget-aware token efficiency comparison section."""
    efficiency_diff = diff.get("token_efficiency_diff")
    if not isinstance(efficiency_diff, dict):
        return []

    lines: list[str] = ["", "## Token & Thinking Efficiency Comparison", ""]
    if efficiency_diff.get("status") != "matched":
        lines.append(
            "Budget profiles differ "
            f"(`{efficiency_diff.get('baseline_budget_profile') or 'unknown'}` vs "
            f"`{efficiency_diff.get('candidate_budget_profile') or 'unknown'}`); "
            "per-correct token comparison skipped (`budget_mismatch`)."
        )
        return lines

    lines.extend(
        [
            "| Scope | Tokens/Correct (B -> C, Δ%) | Correct/1k (B -> C, Δ%) | "
            "Thinking Ratio (B -> C, Δpp) | Thinking Share (B -> C, Δpp) | "
            "Wasted% (B -> C, Δpp) | Truncated (B -> C, Δpp) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    def _delta_pct(value: Any) -> str:
        return f" ({value:+.1f}%)" if value is not None else ""

    def _delta_pp(value: Any) -> str:
        return f" ({value:+.2f} pp)" if value is not None else ""

    def _row(scope: str, item: dict[str, Any]) -> None:
        lines.append(
            f"| {scope} | "
            f"{_fmt_num(item.get('baseline_tokens_per_correct'), '.1f')} -> "
            f"{_fmt_num(item.get('candidate_tokens_per_correct'), '.1f')}"
            f"{_delta_pct(item.get('tokens_per_correct_delta_pct'))} | "
            f"{_fmt_num(item.get('baseline_correct_per_1k_tokens'), '.4f')} -> "
            f"{_fmt_num(item.get('candidate_correct_per_1k_tokens'), '.4f')}"
            f"{_delta_pct(item.get('correct_per_1k_tokens_delta_pct'))} | "
            f"{_fmt_num(item.get('baseline_thinking_ratio'), '.2%')} -> "
            f"{_fmt_num(item.get('candidate_thinking_ratio'), '.2%')}"
            f"{_delta_pp(item.get('thinking_ratio_delta_pp'))} | "
            f"{_fmt_num(item.get('baseline_thinking_share_of_output'), '.2%')} -> "
            f"{_fmt_num(item.get('candidate_thinking_share_of_output'), '.2%')}"
            f"{_delta_pp(item.get('thinking_share_delta_pp'))} | "
            f"{_fmt_num(item.get('baseline_wasted_token_ratio'), '.2%')} -> "
            f"{_fmt_num(item.get('candidate_wasted_token_ratio'), '.2%')}"
            f"{_delta_pp(item.get('wasted_token_ratio_delta_pp'))} | "
            f"{_fmt_num(item.get('baseline_truncated_rate'), '.2%')} -> "
            f"{_fmt_num(item.get('candidate_truncated_rate'), '.2%')}"
            f"{_delta_pp(item.get('truncated_rate_delta_pp'))} |"
        )

    for suite_name, item in (efficiency_diff.get("suites") or {}).items():
        _row(suite_name, item)
    if isinstance(efficiency_diff.get("overall"), dict):
        _row("**overall**", efficiency_diff["overall"])
    return lines


def _compute_hardware_diff(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]] | None:
    b_gpus = (baseline.get("hardware_telemetry") or {}).get("gpus") or []
    c_gpus = (candidate.get("hardware_telemetry") or {}).get("gpus") or []
    if not b_gpus or not c_gpus:
        return None

    b_by_key = {str(g.get("pci_bdf") or g.get("gpu_index")): g for g in b_gpus}
    c_by_key = {str(g.get("pci_bdf") or g.get("gpu_index")): g for g in c_gpus}
    diffs: list[dict[str, Any]] = []
    for key in sorted(set(b_by_key.keys()) & set(c_by_key.keys())):
        bg = b_by_key[key]
        cg = c_by_key[key]

        def _val_delta(stat_key: str, field: str) -> tuple[float | None, float | None, float | None]:
            bv = (bg.get(stat_key) or {}).get(field)
            cv = (cg.get(stat_key) or {}).get(field)
            delta = round(float(cv) - float(bv), 2) if bv is not None and cv is not None else None
            return bv, cv, delta

        b_vram, c_vram, d_vram = _val_delta("vram_used_gib", "max")
        b_junc, c_junc, d_junc = _val_delta("temp_junc_c", "max")
        b_pwr, c_pwr, d_pwr = _val_delta("power_w", "avg")
        b_util, c_util, d_util = _val_delta("gpu_util_pct", "avg")
        diffs.append(
            {
                "gpu_key": key,
                "gpu_label": cg.get("gpu_label", bg.get("gpu_label", key)),
                "baseline_vram_peak_gib": b_vram,
                "candidate_vram_peak_gib": c_vram,
                "vram_peak_delta_gib": d_vram,
                "baseline_junc_max_c": b_junc,
                "candidate_junc_max_c": c_junc,
                "junc_max_delta_c": d_junc,
                "baseline_power_avg_w": b_pwr,
                "candidate_power_avg_w": c_pwr,
                "power_avg_delta_w": d_pwr,
                "baseline_gpu_util_avg_pct": b_util,
                "candidate_gpu_util_avg_pct": c_util,
                "gpu_util_avg_delta_pct": d_util,
            }
        )
    return diffs or None


def _render_benchmark_diff_markdown(diff: dict[str, Any]) -> str:
    """Render a Target vs Benchmark comparison report (results + generation speed only)."""
    b_role = diff.get("baseline_role", "target")
    c_role = diff.get("candidate_role", "target")
    if b_role == "benchmark" and c_role == "target":
        left_label, right_label = "Benchmark", "Target"
    elif b_role == "target" and c_role == "benchmark":
        left_label, right_label = "Target", "Benchmark"
    else:
        left_label, right_label = "Baseline", "Candidate"

    lines = [
        "# Target vs Benchmark Comparison Report",
        "",
        f"- **{left_label}**: `{diff['baseline_run_id']}` (`{diff['baseline_model']}`)",
        f"- **{right_label}**: `{diff['candidate_run_id']}` (`{diff['candidate_model']}`)",
        f"- **Overall Score**: `{diff['overall_baseline']:.2%}` -> `{diff['overall_candidate']:.2%}` "
        f"(**{diff['overall_delta']:+.2%}**)",
        "",
        "## Dimension Results Comparison",
        "",
        f"| Suite | {left_label} | {right_label} | Delta | {left_label} Latency (s) | {right_label} Latency (s) | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for suite_name, item in diff["suite_diffs"].items():
        if item["delta"] is None:
            lines.append(f"| {suite_name} | - | - | - | - | - | {item['status']} |")
        else:
            b_str = f"{item['baseline_score']:.2%}"
            if item.get("baseline_pass_rate") is not None:
                b_str += f" ({item['baseline_pass_rate']:.0%})"
            c_str = f"{item['candidate_score']:.2%}"
            if item.get("candidate_pass_rate") is not None:
                c_str += f" ({item['candidate_pass_rate']:.0%})"
            lines.append(
                f"| {suite_name} | {b_str} | {c_str} | "
                f"{item['delta']:+.2%} | {item['baseline_latency']:.2f} | {item['candidate_latency']:.2f} | "
                f"**{item['status']}** |"
            )

    lines.extend(_render_token_efficiency_diff(diff))

    speed_diff = diff.get("speed_diff")
    if isinstance(speed_diff, dict):
        lines.extend(
            [
                "",
                "## Generation Speed Comparison",
                "",
                f"| Scope | {left_label} TG (tok/s) | {right_label} TG (tok/s) | Speed Delta | {left_label} Avg Latency (s) | {right_label} Avg Latency (s) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        rows = list((speed_diff.get("suites") or {}).items())
        if isinstance(speed_diff.get("overall"), dict):
            rows.append(("**overall**", speed_diff["overall"]))
        for scope, item in rows:
            tg_delta = (
                f"{item['tg_delta_pct']:+.1f}%"
                if item.get("tg_delta_pct") is not None
                else "-"
            )
            lines.append(
                f"| {scope} | {_fmt_num(item.get('baseline_tg_tok_s'), '.1f')} | "
                f"{_fmt_num(item.get('candidate_tg_tok_s'), '.1f')} | {tg_delta} | "
                f"{_fmt_num(item.get('baseline_avg_latency_s'), '.2f')} | "
                f"{_fmt_num(item.get('candidate_avg_latency_s'), '.2f')} |"
            )

    lines.append("")
    lines.append(
        f"## Samples Passed by {left_label}, Failed by {right_label} ({len(diff['sample_regressions'])})"
    )
    lines.append("")
    if diff["sample_regressions"]:
        lines.append(
            f"| Suite | Sample ID | Category | Score ({left_label} -> {right_label}) | {right_label} Failure Detail |"
        )
        lines.append("| :--- | :--- | :--- | :---: | :--- |")
        for reg in diff["sample_regressions"]:
            detail = reg["candidate_explanation"].replace("|", "/").replace("\n", " ")[:160]
            lines.append(
                f"| {reg['suite']} | `{reg['sample_id']}` | {reg['category']} | "
                f"{reg['baseline_score']:.2f} -> {reg['candidate_score']:.2f} | {detail} |"
            )
    else:
        lines.append("None.")

    lines.append("")
    lines.append(
        f"## Samples Failed by {left_label}, Passed by {right_label} ({len(diff['sample_improvements'])})"
    )
    lines.append("")
    if diff["sample_improvements"]:
        for imp in diff["sample_improvements"]:
            lines.append(
                f"- `{imp['suite']}/{imp['sample_id']}` ({imp['category']}): "
                f"{imp['baseline_score']:.2f} -> {imp['candidate_score']:.2f}"
            )
    else:
        lines.append("None.")

    return "\n".join(lines) + "\n"


def render_diff_markdown(diff: dict[str, Any]) -> str:
    """Render a cross-run regression or benchmark diff dictionary into a readable Markdown report."""
    if diff.get("comparison_mode") == "benchmark":
        return _render_benchmark_diff_markdown(diff)

    verdict_badge = "REGRESSION DETECTED" if diff["verdict"] != "PASS" else "PASS"
    lines = [
        f"# Regression Diff Report ({verdict_badge})",
        "",
        f"- **Baseline**: `{diff['baseline_run_id']}` (`{diff['baseline_model']}`)",
        f"- **Candidate**: `{diff['candidate_run_id']}` (`{diff['candidate_model']}`)",
        f"- **Overall**: `{diff['overall_baseline']:.2%}` -> `{diff['overall_candidate']:.2%}` "
        f"(**{diff['overall_delta']:+.2%}**, threshold `{diff['regression_threshold']:+.2%}`)",
        "",
        "## Dimension Summary",
        "",
        "| Suite | Baseline | Candidate | Delta | Avg Latency Delta (s) | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for suite_name, item in diff["suite_diffs"].items():
        if item["delta"] is None:
            lines.append(f"| {suite_name} | - | - | - | - | {item['status']} |")
        else:
            lines.append(
                f"| {suite_name} | {item['baseline_score']:.2%} | {item['candidate_score']:.2%} | "
                f"{item['delta']:+.2%} | {item['latency_delta']:+.2f} | **{item['status']}** |"
            )

    lines.extend(_render_token_efficiency_diff(diff))

    lines.append("")
    lines.append(f"## Regressed Samples (`PASS -> FAIL`: {len(diff['sample_regressions'])})")
    lines.append("")
    if diff["sample_regressions"]:
        lines.append("| Suite | Sample ID | Category | Score Change | Candidate Failure Detail |")
        lines.append("| :--- | :--- | :--- | :---: | :--- |")
        for reg in diff["sample_regressions"]:
            detail = reg["candidate_explanation"].replace("|", "/").replace("\n", " ")[:160]
            lines.append(
                f"| {reg['suite']} | `{reg['sample_id']}` | {reg['category']} | "
                f"{reg['baseline_score']:.2f} -> {reg['candidate_score']:.2f} | {detail} |"
            )
    else:
        lines.append("None.")

    lines.append("")
    lines.append(f"## Improved Samples (`FAIL -> PASS`: {len(diff['sample_improvements'])})")
    lines.append("")
    if diff["sample_improvements"]:
        for imp in diff["sample_improvements"]:
            lines.append(
                f"- `{imp['suite']}/{imp['sample_id']}` ({imp['category']}): "
                f"{imp['baseline_score']:.2f} -> {imp['candidate_score']:.2f}"
            )
    else:
        lines.append("None.")

    speed_diff = diff.get("speed_diff")
    if isinstance(speed_diff, dict):
        lines.extend(
            [
                "",
                "## Inference Speed Diff",
                "",
                "| Scope | PP Baseline -> Candidate (Delta) | TG Baseline -> Candidate (Delta) | Spec Accept Delta |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        rows = list((speed_diff.get("suites") or {}).items())
        if isinstance(speed_diff.get("overall"), dict):
            rows.append(("**overall**", speed_diff["overall"]))
        for scope, item in rows:
            pp_delta = (
                f" ({item['pp_delta_pct']:+.1f}%)" if item.get("pp_delta_pct") is not None else ""
            )
            tg_delta = (
                f" ({item['tg_delta_pct']:+.1f}%)" if item.get("tg_delta_pct") is not None else ""
            )
            spec_delta = (
                f"{item['spec_accept_delta_pp']:+.2f} pp"
                if item.get("spec_accept_delta_pp") is not None
                else "-"
            )
            lines.append(
                f"| {scope} | {_fmt_num(item.get('baseline_pp_tok_s'), '.1f')} -> "
                f"{_fmt_num(item.get('candidate_pp_tok_s'), '.1f')}{pp_delta} | "
                f"{_fmt_num(item.get('baseline_tg_tok_s'), '.1f')} -> "
                f"{_fmt_num(item.get('candidate_tg_tok_s'), '.1f')}{tg_delta} | {spec_delta} |"
            )

    hardware_diff = diff.get("hardware_diff")
    if isinstance(hardware_diff, list) and hardware_diff:
        lines.extend(
            [
                "",
                "## Hardware Telemetry Diff",
                "",
                "| GPU | Peak VRAM (GiB) | Max Junc Temp (°C) | Avg Power (W) | Avg GPU Util (%) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for item in hardware_diff:
            def _delta_cell(b_k: str, c_k: str, d_k: str, fmt: str = ".2f") -> str:
                bv, cv, dv = item.get(b_k), item.get(c_k), item.get(d_k)
                if bv is None or cv is None:
                    return "-"
                d_str = f" ({float(dv):+{fmt}})" if dv is not None else ""
                return f"{float(bv):{fmt}} -> {float(cv):{fmt}}{d_str}"

            lines.append(
                f"| {item.get('gpu_label', item.get('gpu_key'))} | "
                f"{_delta_cell('baseline_vram_peak_gib', 'candidate_vram_peak_gib', 'vram_peak_delta_gib', '.2f')} | "
                f"{_delta_cell('baseline_junc_max_c', 'candidate_junc_max_c', 'junc_max_delta_c', '.1f')} | "
                f"{_delta_cell('baseline_power_avg_w', 'candidate_power_avg_w', 'power_avg_delta_w', '.1f')} | "
                f"{_delta_cell('baseline_gpu_util_avg_pct', 'candidate_gpu_util_avg_pct', 'gpu_util_avg_delta_pct', '.1f')} |"
            )

    return "\n".join(lines) + "\n"
