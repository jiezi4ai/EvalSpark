"""Tests for single-run reporting and cross-run Diff regression detection."""

import json
from pathlib import Path

from eval_pack.report import (
    compare_runs,
    load_run_summary,
    render_diff_markdown,
    render_single_run_markdown,
)


def _make_summary(
    run_id: str,
    model: str,
    coding_scores: list[tuple[str, float, bool]],
    reasoning_scores: list[tuple[str, float, bool]],
) -> dict:
    def _suite(name: str, items: list[tuple[str, float, bool]]) -> dict:
        mean_val = sum(s for _, s, _ in items) / len(items)
        pass_val = sum(1 for _, _, p in items if p) / len(items)
        return {
            "suite": name,
            "status": "success",
            "sample_count": len(items),
            "mean_score": round(mean_val, 4),
            "pass_rate": round(pass_val, 4),
            "elapsed_seconds": 40.0,
            "avg_seconds_per_sample": 20.0,
            "total_tokens": 5000,
            "truncated_thinking_count": 0,
            "truncated_thinking_rate": 0.0,
            "samples": [
                {
                    "id": sid,
                    "score": sc,
                    "passed": ok,
                    "category": name,
                    "explanation": "PASS" if ok else "AssertionError on edge case",
                }
                for sid, sc, ok in items
            ],
        }

    suites = {
        "coding": _suite("coding", coding_scores),
        "reasoning": _suite("reasoning", reasoning_scores),
    }
    overall = round(
        (suites["coding"]["mean_score"] + suites["reasoning"]["mean_score"]) / 2.0,
        4,
    )
    return {
        "run_id": run_id,
        "tag": run_id,
        "profile": "fast30",
        "target_model": model,
        "overall_score": overall,
        "total_elapsed_seconds": 80.0,
        "regression_threshold": -0.03,
        "suites": suites,
    }


def test_compare_runs_flags_regression_and_lists_sample_flips() -> None:
    baseline = _make_summary(
        "20261127_q8",
        "qwen3-32b-q8",
        coding_scores=[("coding_01", 1.0, True), ("coding_02", 1.0, True)],
        reasoning_scores=[("rg_01", 0.0, False), ("rg_02", 1.0, True)],
    )
    candidate = _make_summary(
        "20261127_q4",
        "qwen3-32b-q4",
        coding_scores=[("coding_01", 1.0, True), ("coding_02", 0.0, False)],
        reasoning_scores=[("rg_01", 1.0, True), ("rg_02", 1.0, True)],
    )

    diff = compare_runs(baseline, candidate, regression_threshold=-0.03)
    assert diff["verdict"] == "REGRESSION_DETECTED"
    assert diff["suite_diffs"]["coding"]["status"] == "REGRESSION"
    assert diff["suite_diffs"]["reasoning"]["status"] == "IMPROVED"
    assert len(diff["sample_regressions"]) == 1
    assert diff["sample_regressions"][0]["sample_id"] == "coding_02"
    assert len(diff["sample_improvements"]) == 1
    assert diff["sample_improvements"][0]["sample_id"] == "rg_01"

    md = render_diff_markdown(diff)
    assert "REGRESSION DETECTED" in md
    assert "coding_02" in md
    assert "rg_01" in md


def test_render_single_run_markdown() -> None:
    summary = _make_summary(
        "20261127_base",
        "local-model",
        coding_scores=[("coding_01", 1.0, True)],
        reasoning_scores=[("rg_01", 1.0, True)],
    )
    md = render_single_run_markdown(summary)
    assert "local-model" in md
    assert "100.00%" in md


def _with_efficiency(summary: dict, budget: str) -> dict:
    efficiency = {
        "sample_count": 4,
        "correct_count": 3,
        "total_output_tokens": 4000,
        "total_thinking_tokens": 3000,
        "total_final_tokens": 1000,
        "avg_thinking_tokens": 750.0,
        "thinking_ratio": 0.75,
        "thinking_share_of_output": 0.75,
        "truncated_count": 0,
        "truncated_wasted_tokens": 0,
        "wasted_token_ratio": 0.0,
        "tokens_per_correct": 1333.3333,
        "thinking_tokens_per_correct": 1000.0,
        "final_tokens_per_correct": 333.3333,
        "correct_per_1k_tokens": 0.75,
        "token_count_source": {"exact": 4, "estimated": 0, "provider": 0},
        "token_split_scope": {
            "single_turn": 4,
            "all_turns": 0,
            "last_turn": 0,
            "last_turn_estimated": 0,
        },
    }
    summary["budget_profile"] = budget
    summary["token_efficiency"] = efficiency
    for suite in summary["suites"].values():
        suite["token_efficiency"] = dict(efficiency)
        suite["truncated_count"] = 0
        suite["truncated_rate"] = 0.0
    return summary


def test_render_single_run_includes_token_efficiency() -> None:
    summary = _with_efficiency(
        _make_summary(
            "20261201_v2",
            "local-model",
            coding_scores=[("coding_01", 1.0, True)],
            reasoning_scores=[("rg_01", 1.0, True)],
        ),
        budget="inkling2_eval_v2",
    )

    md = render_single_run_markdown(summary)

    assert "Token & Thinking Efficiency" in md
    assert "inkling2_eval_v2" in md
    assert "1333.3" in md
    assert "75.00%" in md
    assert "exact:4" in md


def test_compare_runs_matched_budget_reports_efficiency_delta() -> None:
    baseline = _with_efficiency(
        _make_summary(
            "20261201_b16",
            "local-model",
            coding_scores=[("coding_01", 1.0, True)],
            reasoning_scores=[("rg_01", 1.0, False)],
        ),
        budget="inkling2_budget_b16",
    )
    candidate = _with_efficiency(
        _make_summary(
            "20261201_b32",
            "local-model",
            coding_scores=[("coding_01", 1.0, True)],
            reasoning_scores=[("rg_01", 1.0, True)],
        ),
        budget="inkling2_budget_b16",
    )
    candidate["token_efficiency"]["tokens_per_correct"] = 1000.0
    candidate["token_efficiency"]["thinking_ratio"] = 0.5
    for suite in candidate["suites"].values():
        suite["token_efficiency"]["tokens_per_correct"] = 1000.0
        suite["token_efficiency"]["thinking_ratio"] = 0.5

    diff = compare_runs(baseline, candidate)

    assert diff["token_efficiency_diff"]["status"] == "matched"
    assert diff["token_efficiency_diff"]["overall"]["tokens_per_correct_delta_pct"] == -25.0
    assert diff["token_efficiency_diff"]["overall"]["thinking_ratio_delta_pp"] == -25.0

    md = render_diff_markdown(diff)
    assert "Token & Thinking Efficiency Comparison" in md
    assert "budget_mismatch" not in md


def test_load_run_summary_prefers_resummarized_output(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(
        json.dumps({"run_id": "original", "overall_score": 0.1}), encoding="utf-8"
    )
    (tmp_path / "summary.resummarized.json").write_text(
        json.dumps({"run_id": "resummarized", "overall_score": 0.9}), encoding="utf-8"
    )

    summary = load_run_summary(tmp_path)

    assert summary["run_id"] == "resummarized"


def test_compare_runs_budget_mismatch_skips_efficiency_delta() -> None:
    baseline = _with_efficiency(
        _make_summary(
            "20261201_b16",
            "local-model",
            coding_scores=[("coding_01", 1.0, True)],
            reasoning_scores=[("rg_01", 1.0, True)],
        ),
        budget="inkling2_budget_b16",
    )
    candidate = _with_efficiency(
        _make_summary(
            "20261201_b32",
            "local-model",
            coding_scores=[("coding_01", 1.0, True)],
            reasoning_scores=[("rg_01", 1.0, True)],
        ),
        budget="inkling2_budget_b32",
    )

    diff = compare_runs(baseline, candidate)
    assert diff["token_efficiency_diff"]["status"] == "budget_mismatch"
    assert "overall" not in diff["token_efficiency_diff"]

    md = render_diff_markdown(diff)
    assert "budget_mismatch" in md
    assert "inkling2_budget_b16" in md
    assert "inkling2_budget_b32" in md
