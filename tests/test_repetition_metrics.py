"""Offline tests for the quick-probe repetition heuristics."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "inkling2"))

from repetition_metrics import (  # noqa: E402
    agent_transcript_metrics,
    budget_hit,
    duplicate_line_ratio,
    jaccard_8gram,
    longest_repeated_span,
    ngram_repeat_ratio,
    tail_unique_ngram_ratio,
    text_metrics,
    tokenize,
    unique_ngram_ratio,
)


def test_tokenize_keeps_words_and_punctuation() -> None:
    assert tokenize("Hello, world! foo_bar") == ["hello", ",", "world", "!", "foo_bar"]


def test_ngram_ratios() -> None:
    unique = ["a", "b", "c", "d", "e"]
    repeated = ["a", "b", "a", "b", "a", "b"]
    assert unique_ngram_ratio(unique, 2) == 1.0
    assert unique_ngram_ratio(repeated, 2) < 1.0
    assert ngram_repeat_ratio(repeated, 2) > 0.0
    assert ngram_repeat_ratio([], 2) == 0.0
    assert ngram_repeat_ratio(["a"], 2) == 0.0


def test_longest_repeated_span() -> None:
    tokens = ["a", "b", "c", "a", "b", "c", "d"]
    assert longest_repeated_span(tokens) == 3
    assert longest_repeated_span(["a", "b", "c"]) == 0
    assert longest_repeated_span(["a", "a", "a", "a"]) == 2
    assert longest_repeated_span(["a"] * 100, cap=16) == 16


def test_duplicate_line_ratio() -> None:
    text = "alpha\nbeta\nalpha\ngamma\n\nalpha\n"
    assert duplicate_line_ratio(text) == 0.4
    assert duplicate_line_ratio("") == 0.0


def test_tail_unique_ngram_ratio_prefers_tail() -> None:
    clean = list("abcdefghij")
    assert tail_unique_ngram_ratio(clean, n=3, window=10) == 1.0
    looped = list("abcdefgh") + ["x", "y", "x", "y", "x", "y"]
    assert tail_unique_ngram_ratio(looped, n=2, window=6) < 1.0


def test_budget_hit() -> None:
    assert budget_hit(4096, "ordinary reasoning")
    assert budget_hit(4100, "ordinary reasoning")
    assert budget_hit(100, "Enough thinking. Now output the final answer.")
    assert not budget_hit(100, "ordinary reasoning")


def test_text_metrics_shape() -> None:
    metrics = text_metrics("one two three four five six seven eight nine ten")
    assert metrics["tokens"] == 10
    assert metrics["unique_8gram_ratio"] == 1.0
    assert metrics["longest_repeat_tokens"] == 0
    assert metrics["duplicate_line_ratio"] == 0.0


def test_jaccard_8gram() -> None:
    sentence = "the quick brown fox jumps over the lazy dog again and again"
    assert jaccard_8gram(sentence, sentence) == 1.0
    assert jaccard_8gram("one two three", "four five six") == 0.0
    assert 0.0 < jaccard_8gram(sentence, sentence + " tail") < 1.0


@dataclass
class FakeToolCall:
    function: str
    arguments: dict


@dataclass
class FakeMessage:
    role: str
    content: str = ""
    tool_calls: list[FakeToolCall] = field(default_factory=list)


def test_agent_transcript_metrics_detects_duplicate_tool_calls() -> None:
    messages = [
        FakeMessage("user", "handle the refund"),
        FakeMessage(
            "assistant",
            "checking order",
            [FakeToolCall("get_order", {"order_id": "O501"})],
        ),
        FakeMessage("tool", "order found"),
        FakeMessage(
            "assistant",
            "checking order again",
            [FakeToolCall("get_order", {"order_id": "O501"})],
        ),
    ]
    metrics = agent_transcript_metrics(messages)
    assert metrics["tool_call_count"] == 2
    assert metrics["duplicate_tool_calls"] == 1
    assert metrics["duplicate_tool_call_rate"] == 0.5
    assert metrics["assistant_turn_count"] == 2


def test_agent_transcript_metrics_handles_empty() -> None:
    metrics = agent_transcript_metrics([])
    assert metrics["tool_call_count"] == 0
    assert metrics["duplicate_tool_calls"] == 0
    assert metrics["max_consecutive_assistant_similarity"] == 0.0
