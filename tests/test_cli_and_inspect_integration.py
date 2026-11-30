"""Offline integration tests for Inspect AI task assembly, mock execution, and CLI commands."""

import json
from pathlib import Path

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model
from typer.testing import CliRunner

from eval_pack.cli import app
from eval_pack.config import EnvSettings, get_project_root, load_profile
from eval_pack.runner import build_tasks_for_profile, summarize_eval_log
from eval_pack.tasks.reasoning import reasoning_regression_task
from eval_pack.tasks.writing import writing_regression_task


def test_build_tasks_for_smoke_and_fast30_profiles() -> None:
    root = get_project_root()
    env = EnvSettings(eval_private_seed=20261127)

    smoke_tasks = dict(build_tasks_for_profile(load_profile("smoke", root), env))
    assert set(smoke_tasks.keys()) == {"coding", "reasoning", "agent", "writing"}
    assert len(smoke_tasks["coding"].dataset) == 3
    assert len(smoke_tasks["reasoning"].dataset) == 4
    assert len(smoke_tasks["agent"].dataset) == 4
    assert len(smoke_tasks["writing"].dataset) == 2

    fast_tasks = dict(build_tasks_for_profile(load_profile("fast30", root), env))
    assert len(fast_tasks["coding"].dataset) == 20
    assert len(fast_tasks["reasoning"].dataset) == 28
    assert len(fast_tasks["agent"].dataset) == 16
    assert len(fast_tasks["writing"].dataset) == 12


def test_offline_inspect_eval_pipeline_with_mockllm(tmp_path: Path) -> None:
    # Build a 1-sample reasoning task and feed its exact ground-truth answer wrapped in <think> + <answer>
    r_task = reasoning_regression_task(tasks=["caesar_cipher"], per_task_limit=1, private_seed=12345)
    expected_answer = str(r_task.dataset[0].target)
    mock_model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(
                model="mockllm/model",
                content=f"<think>Decrypting carefully...</think>\n<answer>{expected_answer}</answer>",
            )
        ],
    )
    logs = inspect_eval(r_task, model=mock_model, log_dir=str(tmp_path / "inspect_logs"))
    assert len(logs) == 1
    summary = summarize_eval_log("reasoning", logs[0], elapsed_seconds=1.5)
    assert summary["sample_count"] == 1
    assert summary["mean_score"] == 1.0
    assert summary["truncated_thinking_count"] == 0
    assert summary["avg_thinking_chars"] > 0

    # Also verify writing task works offline in deterministic-only mode
    w_task = writing_regression_task(zh_limit=0, en_limit=1)
    mock_writer = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(
                model="mockllm/model",
                content=" ".join(["Clean concise narrative sentence with concrete objects."] * 40),
            )
        ],
    )
    w_logs = inspect_eval(w_task, model=mock_writer, log_dir=str(tmp_path / "inspect_logs_w"))
    w_summary = summarize_eval_log("writing", w_logs[0], elapsed_seconds=1.2)
    assert w_summary["sample_count"] == 1
    assert w_summary["samples"][0]["metadata"]["judge_mode"] == "deterministic_only"


def test_cli_compare_exit_codes(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    base_dir.mkdir()
    cand_dir.mkdir()

    base_summary = {
        "run_id": "base",
        "tag": "base",
        "profile": "smoke",
        "target_model": "model-a",
        "overall_score": 0.9,
        "total_elapsed_seconds": 10.0,
        "regression_threshold": -0.05,
        "suites": {
            "reasoning": {
                "suite": "reasoning",
                "sample_count": 1,
                "mean_score": 1.0,
                "pass_rate": 1.0,
                "elapsed_seconds": 5.0,
                "avg_seconds_per_sample": 5.0,
                "truncated_thinking_count": 0,
                "truncated_thinking_rate": 0.0,
                "samples": [{"id": "s1", "score": 1.0, "passed": True, "category": "ciphers", "explanation": "ok"}],
            }
        },
    }
    cand_summary = json.loads(json.dumps(base_summary))
    cand_summary["run_id"] = "cand"
    cand_summary["overall_score"] = 0.2
    cand_summary["suites"]["reasoning"]["mean_score"] = 0.0
    cand_summary["suites"]["reasoning"]["samples"][0]["score"] = 0.0
    cand_summary["suites"]["reasoning"]["samples"][0]["passed"] = False

    (base_dir / "summary.json").write_text(json.dumps(base_summary), encoding="utf-8")
    (cand_dir / "summary.json").write_text(json.dumps(cand_summary), encoding="utf-8")

    runner = CliRunner()
    out_md = tmp_path / "diff.md"
    result = runner.invoke(app, ["compare", str(base_dir), str(cand_dir), "-o", str(out_md)])
    assert result.exit_code == 1
    assert out_md.is_file()
    assert "REGRESSION DETECTED" in out_md.read_text(encoding="utf-8")
