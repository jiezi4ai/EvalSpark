"""Isolated Coding benchmark task with Docker pytest execution."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import generate, system_message

from eval_pack.config import get_project_root, resolve_safe_path
from eval_pack.sandbox.docker_exec import DockerCodeExecutor
from eval_pack.tasks import extract_state_text_and_reasoning, token_usage_metadata
from eval_pack.thinking import extract_python_code
from eval_pack.token_metrics import TokenCounter

CODING_SYSTEM_PROMPT = (
    "You are an expert Python software engineer. "
    "Implement the requested solution cleanly using only the Python standard library unless stated otherwise. "
    "Output the complete, self-contained Python code inside a single ```python ... ``` code block."
)


def load_coding_samples(dataset_path: str | Path, limit: int | None = None) -> list[Sample]:
    """Load coding benchmark items from a JSONL file into Inspect AI Samples."""
    resolved = (
        dataset_path
        if isinstance(dataset_path, Path)
        else resolve_safe_path(get_project_root(), dataset_path)
    )
    if not resolved.is_file():
        raise FileNotFoundError(f"Coding dataset file not found: {resolved}")

    samples: list[Sample] = []
    with resolved.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            prompt = item["prompt"]
            starter = item.get("starter_code", "")
            if starter:
                prompt = f"{prompt}\n\nStarter / Buggy Code:\n```python\n{starter}\n```"
            samples.append(
                Sample(
                    id=str(item.get("id", f"coding_{line_no:02d}")),
                    input=prompt,
                    target=item.get("entry_point", ""),
                    metadata={
                        "category": item.get("category", "general"),
                        "entry_point": item.get("entry_point", ""),
                        "tests": item["tests"],
                    },
                )
            )
            if limit is not None and len(samples) >= limit:
                break
    return samples


@scorer(metrics=[mean(), stderr()])
def docker_pytest_scorer(
    sandbox_image: str = "eval-pack-coding-sandbox:latest",
    timeout_seconds: int = 20,
    allow_unsafe_local_exec: bool = False,
    token_counter: TokenCounter | None = None,
):
    """Score generated Python code by running hidden pytest tests in an isolated Docker sandbox."""
    executor = DockerCodeExecutor(
        image_name=sandbox_image,
        timeout_seconds=timeout_seconds,
        allow_unsafe_local_exec=allow_unsafe_local_exec,
    )

    async def score(state: Any, target: Target) -> Score:
        raw_text, reasoning_content = extract_state_text_and_reasoning(state)
        code, parsed = extract_python_code(raw_text, reasoning_content=reasoning_content)
        token_meta = await token_usage_metadata(token_counter, parsed, scope="single_turn")
        test_code = state.metadata["tests"]

        result = await asyncio.to_thread(executor.run_pytest, code, test_code)
        explanation_parts = [f"mode={result.execution_mode}", f"rc={result.returncode}"]
        if result.timed_out:
            explanation_parts.append("timed_out=True")
        if not result.passed:
            detail = (result.stderr or result.stdout).strip()
            if detail:
                explanation_parts.append(detail[:600])

        return Score(
            value=1.0 if result.passed else 0.0,
            answer=code[:1000],
            explanation=" | ".join(explanation_parts),
            metadata={
                "category": state.metadata.get("category", "general"),
                "execution_mode": result.execution_mode,
                "timed_out": result.timed_out,
                "truncated_thinking": parsed.truncated_thinking,
                "thinking_chars": parsed.thinking_chars,
                "final_chars": parsed.final_chars,
                **token_meta,
            },
        )

    return score


@task
def coding_regression_task(
    dataset_path: str = "datasets/coding_core.jsonl",
    limit: int = 20,
    sandbox_image: str = "eval-pack-coding-sandbox:latest",
    sandbox_timeout_seconds: int = 20,
    allow_unsafe_local_exec: bool = False,
    token_counter: TokenCounter | None = None,
) -> Task:
    """Create the Inspect AI Coding regression task."""
    samples = load_coding_samples(dataset_path=dataset_path, limit=limit)
    return Task(
        name="coding_regression",
        dataset=MemoryDataset(samples=samples, name="coding_core"),
        solver=[
            system_message(CODING_SYSTEM_PROMPT),
            generate(),
        ],
        scorer=docker_pytest_scorer(
            sandbox_image=sandbox_image,
            timeout_seconds=sandbox_timeout_seconds,
            allow_unsafe_local_exec=allow_unsafe_local_exec,
            token_counter=token_counter,
        ),
    )
