#!/usr/bin/env python3
"""Recompute V2 summary fields for existing runs from their Inspect ``.eval`` logs.

This tool never overwrites ``summary.json``. It writes
``summary.resummarized.json`` next to the original summary so old 8k / 128k
baselines can be compared with V2 runs without re-running the model.

Usage
-----
    python eval/inkling2/resummarize.py --runs 'runs/*q-64k*' 'runs/*q-128k*'

Optionally stamp the old runs with an explicit budget profile so that
``compare_runs`` can perform budget-aware token-efficiency comparisons:

    python eval/inkling2/resummarize.py --runs 'runs/*q-64k*' \
        --budget-profile legacy_8k
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from inspect_ai.log import read_eval_log  # noqa: E402

from eval_pack.runner import summarize_eval_log  # noqa: E402
from eval_pack.token_metrics import compute_token_efficiency  # noqa: E402

SUITE_KEYWORDS = ("coding", "reasoning", "agent", "writing")
OUTPUT_NAME = "summary.resummarized.json"


def suite_from_name(name: str) -> str | None:
    """Infer the suite name from an Inspect log filename or task name."""
    lowered = name.lower()
    for suite in SUITE_KEYWORDS:
        if suite in lowered:
            return suite
    return None


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _select_logs(log_dir: Path) -> dict[str, Path]:
    """Pick the most recent ``.eval`` log per suite."""
    selected: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}
    for path in sorted(log_dir.glob("*.eval")):
        suite = suite_from_name(path.name)
        if suite is None:
            continue
        existing = selected.get(suite)
        if existing is None:
            selected[suite] = path
            continue
        duplicates.setdefault(suite, [existing]).append(path)
        if path.stat().st_mtime >= existing.stat().st_mtime:
            selected[suite] = path

    for suite, paths in duplicates.items():
        print(
            f"  warning: {len(paths)} logs found for suite '{suite}'; "
            f"using newest {selected[suite].name}"
        )
    return selected


def resummarize_run(
    run_dir: Path,
    *,
    budget_profile: str | None = None,
    output_name: str = OUTPUT_NAME,
) -> dict[str, Any]:
    """Recompute one run's suite summaries and write ``summary.resummarized.json``."""
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        original = _load_json(summary_path)
    else:
        # Interrupted runs may have complete per-suite logs but no summary yet.
        print(f"  warning: {summary_path} missing; reconstructing metadata from directory name")
        original = {
            "run_id": run_dir.name,
            "tag": run_dir.name,
            "profile": "unknown",
            "target_model": "unknown",
            "overall_score": 0.0,
            "total_elapsed_seconds": 0.0,
            "regression_threshold": -0.03,
            "suites": {},
        }

    log_dir = run_dir / "inspect_logs"
    if not log_dir.is_dir():
        raise FileNotFoundError(f"inspect_logs directory not found: {log_dir}")

    selected = _select_logs(log_dir)
    if not selected:
        raise ValueError(f"No suite .eval logs found in {log_dir}")

    original_suites = original.get("suites") or {}
    new_suites: dict[str, dict[str, Any]] = {}
    used_logs: list[str] = []
    for suite in SUITE_KEYWORDS:
        path = selected.get(suite)
        if path is None:
            continue
        previous = original_suites.get(suite) or {}
        elapsed = float(previous.get("elapsed_seconds", 0.0) or 0.0)
        log = read_eval_log(str(path))
        new_suites[suite] = summarize_eval_log(suite, log, elapsed)
        used_logs.append(path.name)

    suite_scores = [
        item["mean_score"] for item in new_suites.values() if item.get("sample_count", 0) > 0
    ]
    overall_score = round(sum(suite_scores) / len(suite_scores), 4) if suite_scores else 0.0
    all_samples = [
        sample
        for item in new_suites.values()
        for sample in item.get("samples", [])
    ]

    result = dict(original)
    result["suites"] = new_suites
    result["overall_score"] = overall_score
    result["token_efficiency"] = compute_token_efficiency(all_samples)
    if budget_profile is not None:
        result["budget_profile"] = budget_profile
    result["resummarized_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["resummarized_from"] = {
        "run_id": original.get("run_id", run_dir.name),
        "logs": used_logs,
    }
    result["resummarize_source"] = used_logs
    result["baseline_note"] = (
        "Offline recomputation from Inspect .eval logs; old logs without exact "
        "token metadata use estimated thinking/final splits."
    )
    result["resummarize_schema"] = "v2"

    output_path = run_dir / output_name
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def _print_run_summary(tag: str, result: dict[str, Any]) -> None:
    print(f"== {tag} (budget_profile={result.get('budget_profile') or 'unknown'})")
    for suite, item in (result.get("suites") or {}).items():
        efficiency = item.get("token_efficiency") or {}
        tpc = efficiency.get("tokens_per_correct")
        tpc_str = f"{tpc:.1f}" if isinstance(tpc, (int, float)) else "—"
        print(
            f"  {suite:<9} n={item.get('sample_count', 0):>3} "
            f"score={item.get('mean_score', 0.0):.2%} "
            f"legacy={item.get('truncated_thinking_count', 0)} "
            f"strict={item.get('truncated_count', 0)} "
            f"tokens/correct={tpc_str} "
            f"source={efficiency.get('token_count_source', {})}"
        )


def _expand_run_patterns(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        for hit in glob.glob(pattern):
            path = Path(hit)
            if path.is_dir():
                paths.append(path)
    return sorted(set(paths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recompute V2 summary fields from Inspect .eval logs without re-running."
    )
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories or globs")
    parser.add_argument(
        "--budget-profile",
        default=None,
        help="Stamp this budget profile on every resummarized run (e.g. legacy_8k).",
    )
    parser.add_argument(
        "--out-name",
        default=OUTPUT_NAME,
        help=f"Output filename inside each run directory (default: {OUTPUT_NAME}).",
    )
    args = parser.parse_args(argv)

    run_dirs = _expand_run_patterns(args.runs)
    if not run_dirs:
        raise SystemExit("No run directories found.")

    failures = 0
    for run_dir in run_dirs:
        try:
            result = resummarize_run(
                run_dir,
                budget_profile=args.budget_profile,
                output_name=args.out_name,
            )
        except (FileNotFoundError, ValueError) as exc:
            failures += 1
            print(f"!! {run_dir.name}: {exc}")
            continue
        _print_run_summary(run_dir.name, result)
        print(f"  wrote {run_dir / args.out_name}")

    if failures:
        print(f"{failures} run(s) skipped; see messages above.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
