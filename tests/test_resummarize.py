"""Tests for the offline Inkling-2 summary recomputation script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from eval_pack.tasks.reasoning import reasoning_regression_task

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "eval" / "inkling2" / "resummarize.py"


def _load_resummarize_module():
    spec = importlib.util.spec_from_file_location("inkling2_resummarize", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resummarize_run_writes_new_file_and_preserves_original(tmp_path: Path) -> None:
    run_dir = tmp_path / "20261201_legacy"
    log_dir = run_dir / "inspect_logs"
    log_dir.mkdir(parents=True)

    task = reasoning_regression_task(
        tasks=["caesar_cipher"], per_task_limit=1, private_seed=12345
    )
    expected_answer = str(task.dataset[0].target)
    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(
                model="mockllm/model",
                content=f"<think>Decrypting.</think>\n<answer>{expected_answer}</answer>",
            )
        ],
    )
    logs = inspect_eval(task, model=model, log_dir=str(log_dir))
    assert len(logs) == 1

    original = {
        "run_id": run_dir.name,
        "tag": "legacy",
        "profile": "inkling2_eval",
        "target_model": "local-model",
        "overall_score": 0.0,
        "total_elapsed_seconds": 10.0,
        "regression_threshold": -0.03,
        "suites": {"reasoning": {"elapsed_seconds": 2.5}},
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(original), encoding="utf-8")
    original_bytes = summary_path.read_bytes()

    module = _load_resummarize_module()
    result = module.resummarize_run(run_dir, budget_profile="legacy_test")

    assert summary_path.read_bytes() == original_bytes
    output_path = run_dir / "summary.resummarized.json"
    assert output_path.is_file()

    written = json.loads(output_path.read_text(encoding="utf-8"))
    assert written["budget_profile"] == "legacy_test"
    assert written["run_id"] == run_dir.name
    assert written["resummarize_schema"] == "v2"
    assert written["resummarized_from"]["run_id"] == run_dir.name
    assert len(written["resummarize_source"]) == 1
    assert "Offline recomputation" in written["baseline_note"]
    assert written["suites"]["reasoning"]["sample_count"] == 1
    assert written["suites"]["reasoning"]["elapsed_seconds"] == 2.5
    assert written["suites"]["reasoning"]["token_efficiency"]["tokens_per_correct"] is not None
    assert written["token_efficiency"]["sample_count"] == 1


def test_resummarize_run_reconstructs_missing_summary(tmp_path: Path) -> None:
    run_dir = tmp_path / "20261201_incomplete"
    log_dir = run_dir / "inspect_logs"
    log_dir.mkdir(parents=True)

    task = reasoning_regression_task(
        tasks=["caesar_cipher"], per_task_limit=1, private_seed=12345
    )
    expected_answer = str(task.dataset[0].target)
    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(
                model="mockllm/model",
                content=f"<think>Decrypting.</think>\n<answer>{expected_answer}</answer>",
            )
        ],
    )
    inspect_eval(task, model=model, log_dir=str(log_dir))

    module = _load_resummarize_module()
    result = module.resummarize_run(run_dir)

    assert result["run_id"] == run_dir.name
    assert result["target_model"] == "unknown"
    assert result["suites"]["reasoning"]["sample_count"] == 1
    assert (run_dir / "summary.resummarized.json").is_file()
