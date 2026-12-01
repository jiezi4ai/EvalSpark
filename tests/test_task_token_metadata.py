"""Tests for exact token metadata injection in task scorers."""

from __future__ import annotations

from typing import Any

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from eval_pack.tasks import token_usage_metadata
from eval_pack.tasks.reasoning import reasoning_regression_task
from eval_pack.tasks.writing import writing_regression_task
from eval_pack.thinking import ParsedOutput
from eval_pack.token_metrics import TokenCounter


class FakeTokenCounter:
    """Minimal stand-in for :class:`TokenCounter` with deterministic counts."""

    def __init__(self, *, enabled: bool = True, fail: bool = False) -> None:
        self.enabled = enabled
        self.fail = fail
        self.calls: list[str] = []

    async def count(self, text: str | None) -> int | None:
        if self.fail:
            return None
        self.calls.append(text or "")
        return len((text or "").split())


def _parsed(thinking: str = "think about it", final: str = "final answer") -> ParsedOutput:
    return ParsedOutput(
        thinking_text=thinking,
        final_text=final,
        truncated_thinking=False,
        thinking_chars=len(thinking),
        final_chars=len(final),
    )


@pytest.mark.asyncio
async def test_token_usage_metadata_returns_exact_when_counter_succeeds() -> None:
    counter = FakeTokenCounter()

    metadata = await token_usage_metadata(counter, _parsed(), scope="single_turn")  # type: ignore[arg-type]

    assert metadata == {
        "thinking_tokens": 3,
        "final_tokens": 2,
        "token_count_source": "exact",
        "token_split_scope": "single_turn",
    }
    assert counter.calls == ["think about it", "final answer"]


@pytest.mark.asyncio
async def test_token_usage_metadata_without_counter_returns_empty() -> None:
    metadata = await token_usage_metadata(None, _parsed(), scope="single_turn")
    assert metadata == {}


@pytest.mark.asyncio
async def test_token_usage_metadata_with_disabled_counter_returns_empty() -> None:
    counter = FakeTokenCounter(enabled=False)

    metadata = await token_usage_metadata(counter, _parsed(), scope="single_turn")  # type: ignore[arg-type]

    assert metadata == {}
    assert counter.calls == []


@pytest.mark.asyncio
async def test_token_usage_metadata_with_failed_count_returns_empty() -> None:
    counter = FakeTokenCounter(fail=True)

    metadata = await token_usage_metadata(counter, _parsed(), scope="last_turn")  # type: ignore[arg-type]

    assert metadata == {}


@pytest.mark.asyncio
async def test_real_token_counter_without_url_is_disabled() -> None:
    counter = TokenCounter("")

    metadata = await token_usage_metadata(counter, _parsed(), scope="single_turn")

    assert metadata == {}
    assert counter.stats()["enabled"] is False


def _score_metadata(log: Any) -> dict[str, Any]:
    sample = log.samples[0]
    score = next(iter(sample.scores.values()))
    return dict(score.metadata or {})


def test_reasoning_scorer_injects_exact_single_turn_metadata(tmp_path) -> None:
    counter = FakeTokenCounter()
    task = reasoning_regression_task(
        tasks=["caesar_cipher"],
        per_task_limit=1,
        private_seed=12345,
        token_counter=counter,  # type: ignore[arg-type]
    )
    expected_answer = str(task.dataset[0].target)
    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(
                model="mockllm/model",
                content=f"<think>Decrypting carefully.</think>\n<answer>{expected_answer}</answer>",
            )
        ],
    )

    logs = inspect_eval(task, model=model, log_dir=str(tmp_path / "reasoning_logs"))
    metadata = _score_metadata(logs[0])

    assert metadata["token_count_source"] == "exact"
    assert metadata["token_split_scope"] == "single_turn"
    assert metadata["thinking_tokens"] == 2
    assert metadata["final_tokens"] and metadata["final_tokens"] > 0
    assert counter.calls[0] == "Decrypting carefully."


def test_writing_scorer_injects_exact_single_turn_metadata(tmp_path) -> None:
    counter = FakeTokenCounter()
    task = writing_regression_task(zh_limit=0, en_limit=1, token_counter=counter)  # type: ignore[arg-type]
    model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(
                model="mockllm/model",
                content=(
                    "<think>Plan the narrative arc.</think>\n"
                    + " ".join(["Clean concise narrative sentence with concrete objects."] * 40)
                ),
            )
        ],
    )

    logs = inspect_eval(task, model=model, log_dir=str(tmp_path / "writing_logs"))
    metadata = _score_metadata(logs[0])

    assert metadata["token_count_source"] == "exact"
    assert metadata["token_split_scope"] == "single_turn"
    assert metadata["thinking_tokens"] == 4
    assert metadata["final_tokens"] == 280
