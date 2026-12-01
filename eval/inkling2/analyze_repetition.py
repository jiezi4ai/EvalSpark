#!/usr/bin/env python3
"""Analyze repetition / over-thinking / truncation from Inkling-2 quick-probe logs.

Usage:
    python eval/inkling2/analyze_repetition.py --run runs/20261201_xxxx_quick-new
    python eval/inkling2/analyze_repetition.py --run runs/a runs/b --compare
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "eval" / "inkling2"))

from repetition_metrics import (  # noqa: E402
    agent_transcript_metrics,
    budget_hit,
    text_metrics,
)

from eval_pack.tasks import extract_state_text_and_reasoning  # noqa: E402
from eval_pack.thinking import parse_thinking_output  # noqa: E402

SUITES = ("coding", "reasoning", "agent", "writing")
BUDGET = 4096


def _numeric(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for key in ("score", "value", "accuracy"):
            if key in value:
                return _numeric(value[key])
    return 0.0


def _sample_score(sample: Any) -> float:
    scores = getattr(sample, "scores", None) or {}
    if not scores:
        return 0.0
    return _numeric(getattr(next(iter(scores.values())), "value", 0.0))


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return round(ordered[index], 2)


def _suite_from_name(name: str) -> str:
    for suite in SUITES:
        if suite in name:
            return suite
    return "unknown"


def analyze_run(run_dir: Path, budget: int = BUDGET) -> dict[str, Any]:
    from inspect_ai.log import read_eval_log

    samples: list[dict[str, Any]] = []
    logs = sorted((run_dir / "inspect_logs").glob("*.eval"))
    if not logs:
        raise SystemExit(f"no .eval logs under {run_dir / 'inspect_logs'}")

    exact_rows: dict[str, dict[str, Any]] = {}
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for suite_data in (summary.get("suites") or {}).values():
            for row in suite_data.get("samples") or []:
                exact_rows[str(row.get("id"))] = row

    for log_path in logs:
        suite = _suite_from_name(log_path.name)
        log = read_eval_log(str(log_path))
        for sample in getattr(log, "samples", None) or []:
            completion, reasoning = extract_state_text_and_reasoning(sample)
            parsed = parse_thinking_output(completion, reasoning_content=reasoning)
            thinking = text_metrics(parsed.thinking_text)
            final = text_metrics(parsed.final_text)
            stop_reason = getattr(getattr(sample, "output", None), "stop_reason", None)
            exact = exact_rows.get(str(getattr(sample, "id", "unknown"))) or {}
            thinking_tokens_exact = exact.get("thinking_tokens")
            final_tokens_exact = exact.get("final_tokens")
            record = {
                "suite": suite,
                "id": str(getattr(sample, "id", "unknown")),
                "score": round(_sample_score(sample), 4),
                "stop_reason": str(stop_reason) if stop_reason else None,
                "truncated_thinking": parsed.truncated_thinking,
                "empty_final": not parsed.final_text.strip(),
                "thinking_chars": parsed.thinking_chars,
                "final_chars": parsed.final_chars,
                "thinking_tokens": int(thinking_tokens_exact)
                if thinking_tokens_exact is not None
                else thinking["tokens"],
                "final_tokens": int(final_tokens_exact)
                if final_tokens_exact is not None
                else final["tokens"],
                "thinking": thinking,
                "final": final,
                "budget_hit": budget_hit(
                    int(thinking_tokens_exact)
                    if thinking_tokens_exact is not None
                    else thinking["tokens"],
                    parsed.thinking_text,
                    budget=budget,
                ),
            }
            record["budget_forced_failure"] = bool(
                record["budget_hit"] and record["score"] < 0.5
            )
            if suite == "agent":
                record["agent"] = agent_transcript_metrics(
                    getattr(sample, "messages", None) or []
                )
            samples.append(record)

    return {"run": str(run_dir), "budget": budget, "samples": samples}


def _aggregate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    thinking_tokens = [s["thinking_tokens"] for s in samples]
    ratios = [
        s["thinking_tokens"] / max(1, s["thinking_tokens"] + s["final_tokens"])
        for s in samples
    ]
    return {
        "sample_count": len(samples),
        "truncated_count": sum(
            1
            for s in samples
            if s["truncated_thinking"]
            or s["stop_reason"] in {"max_tokens", "model_length"}
        ),
        "max_tokens_stops": sum(
            1 for s in samples if s["stop_reason"] in {"max_tokens", "model_length"}
        ),
        "empty_final_count": sum(1 for s in samples if s["empty_final"]),
        "thinking_tokens_p95": _p95([float(v) for v in thinking_tokens]),
        "thinking_tokens_max": max(thinking_tokens, default=0),
        "thinking_tokens_median": round(statistics.median(thinking_tokens), 2)
        if thinking_tokens
        else 0.0,
        "thinking_ratio_median": round(statistics.median(ratios), 4) if ratios else 0.0,
        "min_unique_8gram_thinking": min(
            (s["thinking"]["unique_8gram_ratio"] for s in samples), default=1.0
        ),
        "min_unique_8gram_final": min(
            (s["final"]["unique_8gram_ratio"] for s in samples), default=1.0
        ),
        "max_longest_repeat_tokens": max(
            (
                max(
                    s["thinking"]["longest_repeat_tokens"],
                    s["final"]["longest_repeat_tokens"],
                )
                for s in samples
            ),
            default=0,
        ),
        "max_duplicate_line_ratio": max(
            (
                max(
                    s["thinking"]["duplicate_line_ratio"],
                    s["final"]["duplicate_line_ratio"],
                )
                for s in samples
            ),
            default=0.0,
        ),
        "budget_hits": sum(1 for s in samples if s["budget_hit"]),
        "budget_forced_failure": sum(
            1 for s in samples if s["budget_forced_failure"]
        ),
        "mean_score": round(
            sum(s["score"] for s in samples) / len(samples), 4
        )
        if samples
        else 0.0,
    }


def _check_verdict(
    overall: dict[str, Any], samples: list[dict[str, Any]], budget: int
) -> list[tuple[str, bool, str]]:
    agent_duplicates = sum(
        s.get("agent", {}).get("duplicate_tool_calls", 0) for s in samples
    )
    long_form = [
        s["thinking_tokens"] / max(1, s["thinking_tokens"] + s["final_tokens"])
        for s in samples
        if s["suite"] in {"coding", "writing"}
    ]
    long_form_ratio = round(statistics.median(long_form), 4) if long_form else None
    thinking_limit = int(budget * 1.05) + 64 if budget > 0 else 10**9
    # Thresholds are calibrated against the old b32 run: truncated samples have
    # unique-8 as low as 0.04 and duplicate-line ratios up to 0.96, while normal
    # code answers can legitimately reach unique-8 ~0.66 and duplicate lines ~0.49.
    # Thinking ratio is only meaningful for coding/writing; short reasoning
    # answers naturally make thinking dominate.
    return [
        ("严格截断为 0", overall["truncated_count"] == 0, str(overall["truncated_count"])),
        (
            "无 max_tokens/model_length",
            overall["max_tokens_stops"] == 0,
            str(overall["max_tokens_stops"]),
        ),
        (
            f"thinking 最大值 ≤ 预算+5%（{thinking_limit}）",
            overall["thinking_tokens_max"] <= thinking_limit,
            str(overall["thinking_tokens_max"]),
        ),
        (
            "Coding/Writing thinking_ratio 中位数 ≤ 0.85",
            long_form_ratio is None or long_form_ratio <= 0.85,
            "n/a" if long_form_ratio is None else f"{long_form_ratio:.4f}",
        ),
        (
            "thinking unique 8-gram ≥ 0.75",
            overall["min_unique_8gram_thinking"] >= 0.75,
            f"{overall['min_unique_8gram_thinking']:.4f}",
        ),
        (
            "final unique 8-gram ≥ 0.65",
            overall["min_unique_8gram_final"] >= 0.65,
            f"{overall['min_unique_8gram_final']:.4f}",
        ),
        (
            "最长重复片段 ≤ 128 tokens",
            overall["max_longest_repeat_tokens"] <= 128,
            str(overall["max_longest_repeat_tokens"]),
        ),
        (
            "重复行 ≤ 50%",
            overall["max_duplicate_line_ratio"] <= 0.50,
            f"{overall['max_duplicate_line_ratio']:.4f}",
        ),
        ("Agent 重复工具调用为 0", agent_duplicates == 0, str(agent_duplicates)),
        (
            "预算耗尽后样本未失败（score ≥ 0.5）",
            overall["budget_forced_failure"] == 0,
            str(overall["budget_forced_failure"]),
        ),
        ("final 均非空", overall["empty_final_count"] == 0, str(overall["empty_final_count"])),
    ]

def _markdown(result: dict[str, Any]) -> str:
    samples = result["samples"]
    overall = _aggregate(samples)
    checks = _check_verdict(overall, samples, result["budget"])
    run_name = Path(result["run"]).name

    lines = [
        f"# Inkling-2 Quick Probe：{run_name}",
        "",
        f"- 思考预算：{result['budget']} tokens",
        f"- 样本数：{overall['sample_count']}",
        "",
        "## 判定",
        "",
        "| 检查项 | 结果 | 实际值 |",
        "| :--- | :---: | ---: |",
    ]
    for label, passed, value in checks:
        lines.append(f"| {label} | {'✅' if passed else '❌'} | {value} |")
    passed_all = all(passed for _, passed, _ in checks)
    lines += [
        "",
        f"**总判定：{'通过' if passed_all else '未通过'}**",
        "",
        "## 汇总",
        "",
        "| Suite | n | 严格截断 | 空 final | Thinking P95 | Thinking 中位 | Ratio 中位 | 最低 unique-8 | 最长重复 | 重复行 | 预算命中 | 预算失败 | 均分 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite in SUITES:
        subset = [s for s in samples if s["suite"] == suite]
        if not subset:
            continue
        agg = _aggregate(subset)
        lines.append(
            f"| {suite} | {agg['sample_count']} | {agg['truncated_count']} | "
            f"{agg['empty_final_count']} | {agg['thinking_tokens_p95']:.0f} | "
            f"{agg['thinking_tokens_median']:.0f} | {agg['thinking_ratio_median']:.3f} | "
            f"{min(agg['min_unique_8gram_thinking'], agg['min_unique_8gram_final']):.4f} | "
            f"{agg['max_longest_repeat_tokens']} | {agg['max_duplicate_line_ratio']:.3f} | "
            f"{agg['budget_hits']} | {agg['budget_forced_failure']} | {agg['mean_score']:.3f} |"
        )
    lines += [
        f"| **ALL** | {overall['sample_count']} | {overall['truncated_count']} | "
        f"{overall['empty_final_count']} | {overall['thinking_tokens_p95']:.0f} | "
        f"{overall['thinking_tokens_median']:.0f} | {overall['thinking_ratio_median']:.3f} | "
        f"{min(overall['min_unique_8gram_thinking'], overall['min_unique_8gram_final']):.4f} | "
        f"{overall['max_longest_repeat_tokens']} | {overall['max_duplicate_line_ratio']:.3f} | "
        f"{overall['budget_hits']} | {overall['budget_forced_failure']} | {overall['mean_score']:.3f} |",
        "",
        "## 逐题",
        "",
        "| Suite | ID | 分数 | 结束原因 | Thinking | Final | Ratio | unique-8 T/F | 最长重复 | 重复行 | 预算命中 | 预算失败 | 空 final |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | :--- | :--- | ---: | ---: | :---: | :---: | :---: |",
    ]
    for s in sorted(samples, key=lambda item: (item["suite"], item["id"])):
        ratio = s["thinking_tokens"] / max(1, s["thinking_tokens"] + s["final_tokens"])
        lines.append(
            f"| {s['suite']} | {s['id']} | {s['score']:.3f} | {s['stop_reason'] or '—'} | "
            f"{s['thinking_tokens']} | {s['final_tokens']} | {ratio:.3f} | "
            f"{s['thinking']['unique_8gram_ratio']:.4f}/{s['final']['unique_8gram_ratio']:.4f} | "
            f"{s['thinking']['longest_repeat_tokens']} | "
            f"{s['thinking']['duplicate_line_ratio']:.3f} | "
            f"{'是' if s['budget_hit'] else '否'} | "
            f"{'是' if s['budget_forced_failure'] else '否'} | "
            f"{'是' if s['empty_final'] else '否'} |"
        )

    agent_samples = [s for s in samples if s["suite"] == "agent"]
    if agent_samples:
        lines += [
            "",
            "## Agent 多轮",
            "",
            "| ID | 工具调用 | 重复调用 | 重复率 | 相邻 assistant 最大相似度 |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for s in agent_samples:
            a = s["agent"]
            lines.append(
                f"| {s['id']} | {a['tool_call_count']} | {a['duplicate_tool_calls']} | "
                f"{a['duplicate_tool_call_rate']:.3f} | "
                f"{a['max_consecutive_assistant_similarity']:.3f} |"
            )

    lines += ["", "## 结论", ""]
    if passed_all:
        lines.append(
            f"在 temperature=0.6 与 {result['budget']} 思考预算下，未观察到显著重复、过度思考或截断，"
            "可以进入下一阶段评测。"
        )
    else:
        failed = [label for label, passed, _ in checks if not passed]
        lines.append(
            "未通过检查：" + "、".join(failed) + "。"
            "请先复核对应样本，再决定是调整预算、采样参数还是回退到更长预算。"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", required=True, help="Run directory/directories")
    parser.add_argument("--budget", type=int, default=BUDGET, help="Server thinking budget")
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "eval/inkling2/quick_probe_report.md"),
        help="Markdown output path",
    )
    parser.add_argument(
        "--json-out",
        default=str(PROJECT_ROOT / "eval/inkling2/quick_probe_metrics.json"),
        help="JSON output path",
    )
    args = parser.parse_args()

    results = [analyze_run(Path(run), budget=args.budget) for run in args.run]
    combined = {"runs": results}
    Path(args.json_out).write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = "\n\n---\n\n".join(_markdown(r) for r in results)
    Path(args.out).write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"report: {args.out}")
    print(f"json:   {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
