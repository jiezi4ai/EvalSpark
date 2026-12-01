"""Tests for token counting and token / thinking efficiency metrics."""

from __future__ import annotations

import pytest

from eval_pack import token_metrics
from eval_pack.token_metrics import (
    TokenCounter,
    compute_token_efficiency,
    estimate_split,
    is_truncated,
    resolve_token_split,
    truncation_reason,
)


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    def __init__(self, handler) -> None:
        self._handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url: str, json: dict):
        return await self._handler(url, json)


def _install_fake_client(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    def factory(*, timeout):
        return _FakeClient(handler)

    monkeypatch.setattr(token_metrics.httpx, "AsyncClient", factory)


async def test_token_counter_counts_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict]] = []

    async def handler(url: str, payload: dict) -> _FakeResponse:
        calls.append((url, payload))
        return _FakeResponse({"tokens": [1, 2, 3, 4, 5]})

    _install_fake_client(monkeypatch, handler)
    counter = TokenCounter("http://127.0.0.1:8080/tokenize")

    assert await counter.count("hello") == 5
    assert await counter.count("hello") == 5
    assert await counter.count("   ") == 0

    assert len(calls) == 1
    assert calls[0][0] == "http://127.0.0.1:8080/tokenize"
    assert calls[0][1]["content"] == "hello"
    assert calls[0][1]["add_special"] is False
    assert counter.stats() == {
        "enabled": True,
        "requests": 1,
        "failures": 0,
        "cache_hits": 1,
        "cache_entries": 1,
    }


async def test_token_counter_failure_and_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    async def failing_handler(url: str, payload: dict):
        raise RuntimeError("tokenizer down")

    _install_fake_client(monkeypatch, failing_handler)
    counter = TokenCounter("http://127.0.0.1:8080/tokenize")
    assert await counter.count("hello") is None
    assert counter.failure_count == 1
    assert counter.request_count == 0

    disabled = TokenCounter(None)
    assert await disabled.count("hello") is None
    assert disabled.enabled is False


def test_estimate_split_proportional_and_edge_cases() -> None:
    assert estimate_split(100, 100, 1000) == (500, 500)
    assert estimate_split(100, 300, 400) == (100, 300)
    assert estimate_split(100, 0, 1000) == (1000, 0)
    assert estimate_split(0, 100, 1000) == (0, 1000)
    assert estimate_split(0, 0, 1000) == (0, 1000)
    assert estimate_split(0, 0, 0) == (0, 0)
    assert estimate_split(-5, 10, 1000) == (0, 1000)


def test_resolve_token_split_priority() -> None:
    provider = resolve_token_split(
        thinking_chars=100,
        final_chars=100,
        completion_tokens=1000,
        reasoning_tokens=400,
        exact_thinking_tokens=300,
        exact_final_tokens=200,
    )
    assert (provider.thinking_tokens, provider.final_tokens) == (400, 600)
    assert (provider.source, provider.scope) == ("provider", "single_turn")

    provider_multi = resolve_token_split(
        thinking_chars=100,
        final_chars=100,
        completion_tokens=1000,
        reasoning_tokens=400,
        multi_turn=True,
    )
    assert provider_multi.scope == "all_turns"

    exact = resolve_token_split(
        thinking_chars=100,
        final_chars=100,
        completion_tokens=600,
        reasoning_tokens=0,
        exact_thinking_tokens=300,
        exact_final_tokens=200,
        multi_turn=True,
    )
    assert (exact.thinking_tokens, exact.final_tokens) == (300, 200)
    assert (exact.source, exact.scope) == ("exact", "last_turn")

    estimated = resolve_token_split(
        thinking_chars=100,
        final_chars=300,
        completion_tokens=400,
    )
    assert (estimated.thinking_tokens, estimated.final_tokens) == (100, 300)
    assert (estimated.source, estimated.scope) == ("estimated", "single_turn")

    estimated_multi = resolve_token_split(
        thinking_chars=100,
        final_chars=300,
        completion_tokens=400,
        multi_turn=True,
    )
    assert estimated_multi.scope == "last_turn_estimated"


def test_truncation_union_and_reason() -> None:
    assert is_truncated(True, None) is True
    assert is_truncated(False, "max_tokens") is True
    assert is_truncated(False, "model_length") is True
    assert is_truncated(False, "stop") is False

    assert truncation_reason(True, None) == "unclosed_thinking"
    assert truncation_reason(False, "max_tokens") == "max_tokens"
    assert truncation_reason(False, "model_length") == "model_length"
    assert truncation_reason(True, "max_tokens") == "multiple"
    assert truncation_reason(False, "stop") is None


def test_compute_token_efficiency_aggregates() -> None:
    samples = [
        {
            "completion_tokens": 1000,
            "thinking_tokens": 600,
            "final_tokens": 400,
            "truncated": False,
            "token_count_source": "estimated",
            "token_split_scope": "single_turn",
            "passed": True,
        },
        {
            "completion_tokens": 500,
            "thinking_tokens": 500,
            "final_tokens": 0,
            "truncated": True,
            "token_count_source": "estimated",
            "token_split_scope": "single_turn",
            "passed": False,
        },
        {
            "completion_tokens": 500,
            "thinking_tokens": 100,
            "final_tokens": 400,
            "truncated": False,
            "token_count_source": "exact",
            "token_split_scope": "single_turn",
            "passed": True,
        },
    ]
    efficiency = compute_token_efficiency(samples)

    assert efficiency["sample_count"] == 3
    assert efficiency["correct_count"] == 2
    assert efficiency["total_output_tokens"] == 2000
    assert efficiency["total_thinking_tokens"] == 1200
    assert efficiency["total_final_tokens"] == 800
    assert efficiency["avg_thinking_tokens"] == 400.0
    assert efficiency["thinking_ratio"] == 0.6
    assert efficiency["thinking_share_of_output"] == 0.6
    assert efficiency["truncated_count"] == 1
    assert efficiency["truncated_wasted_tokens"] == 500
    assert efficiency["wasted_token_ratio"] == 0.25
    assert efficiency["tokens_per_correct"] == 1000.0
    assert efficiency["thinking_tokens_per_correct"] == 600.0
    assert efficiency["final_tokens_per_correct"] == 400.0
    assert efficiency["correct_per_1k_tokens"] == 1.0
    assert efficiency["token_count_source"] == {
        "exact": 1,
        "estimated": 2,
        "provider": 0,
    }
    assert efficiency["token_split_scope"] == {
        "single_turn": 3,
        "all_turns": 0,
        "last_turn": 0,
        "last_turn_estimated": 0,
    }


def test_compute_token_efficiency_zero_correct_and_empty() -> None:
    zero_correct = compute_token_efficiency(
        [
            {
                "completion_tokens": 100,
                "thinking_tokens": 40,
                "final_tokens": 60,
                "truncated": False,
                "passed": False,
            }
        ]
    )
    assert zero_correct["correct_count"] == 0
    assert zero_correct["tokens_per_correct"] is None
    assert zero_correct["thinking_tokens_per_correct"] is None
    assert zero_correct["final_tokens_per_correct"] is None
    assert zero_correct["correct_per_1k_tokens"] == 0.0

    empty = compute_token_efficiency([])
    assert empty["sample_count"] == 0
    assert empty["total_output_tokens"] == 0
    assert empty["tokens_per_correct"] is None
    assert empty["correct_per_1k_tokens"] is None
    assert empty["thinking_ratio"] == 0.0
    assert empty["token_count_source"] == {
        "exact": 0,
        "estimated": 0,
        "provider": 0,
    }


def test_compute_token_efficiency_uses_score_threshold_when_passed_missing() -> None:
    efficiency = compute_token_efficiency(
        [
            {
                "completion_tokens": 10,
                "thinking_tokens": 5,
                "final_tokens": 5,
                "truncated": False,
                "score": 0.7,
            }
        ],
        pass_threshold=0.7,
    )
    assert efficiency["correct_count"] == 1
    assert efficiency["tokens_per_correct"] == 10.0
