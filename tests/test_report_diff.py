"""Tests for single-run reporting and cross-run Diff regression detection."""

from eval_pack.report import (
    compare_runs,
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
