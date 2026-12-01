"""Tests for per-suite budgets and strict truncation / token metrics in the runner."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval_pack.config import (
    AgentSuiteConfig,
    CodingSuiteConfig,
    EnvSettings,
    ProfileConfig,
    ReasoningSuiteConfig,
    SuitesConfig,
    WritingSuiteConfig,
    load_profile,
)
from eval_pack.runner import (
    resolve_suite_budgets,
    run_regression_suite,
    summarize_eval_log,
)


def _usage(output_tokens: int, reasoning_tokens: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def _sample(
    *,
    sample_id: str = "s1",
    score: float = 1.0,
    metadata: dict | None = None,
    output_tokens: int = 1000,
    reasoning_tokens: int | None = None,
    stop_reason: str = "stop",
) -> SimpleNamespace:
    usage = _usage(output_tokens, reasoning_tokens)
    output = SimpleNamespace(stop_reason=stop_reason, usage=usage)
    score_obj = SimpleNamespace(
        value=score,
        explanation="ok",
        metadata=metadata or {},
    )
    return SimpleNamespace(
        id=sample_id,
        scores={"score": score_obj},
        model_usage={"model": usage},
        output=output,
    )


def _log(samples: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(status="success", samples=samples, stats=None)


def test_summarize_eval_log_strict_truncation_and_estimation() -> None:
    sample = _sample(
        metadata={"thinking_chars": 100, "final_chars": 100},
        output_tokens=1000,
        stop_reason="max_tokens",
    )
    summary = summarize_eval_log("coding", _log([sample]), elapsed_seconds=1.0)

    assert summary["truncated_thinking_count"] == 0
    assert summary["truncated_thinking_rate"] == 0.0
    assert summary["truncated_count"] == 1
    assert summary["truncated_rate"] == 1.0

    entry = summary["samples"][0]
    assert entry["truncated"] is True
    assert entry["truncated_thinking"] is False
    assert entry["truncated_reason"] == "max_tokens"
    assert entry["stop_reason"] == "max_tokens"
    assert entry["completion_tokens"] == 1000
    assert entry["thinking_tokens"] == 500
    assert entry["final_tokens"] == 500
    assert entry["token_count_source"] == "estimated"
    assert entry["token_split_scope"] == "single_turn"
    assert entry["usage_source"] == "model_usage"
    assert entry["wasted_tokens"] == 1000

    efficiency = summary["token_efficiency"]
    assert efficiency["truncated_count"] == 1
    assert efficiency["truncated_wasted_tokens"] == 1000
    assert efficiency["tokens_per_correct"] == 1000.0
    assert efficiency["token_count_source"]["estimated"] == 1


def test_summarize_eval_log_prefers_provider_reasoning_tokens() -> None:
    sample = _sample(
        metadata={"thinking_chars": 100, "final_chars": 100},
        output_tokens=1000,
        reasoning_tokens=400,
    )
    summary = summarize_eval_log("reasoning", _log([sample]), elapsed_seconds=1.0)
    entry = summary["samples"][0]

    assert entry["thinking_tokens"] == 400
    assert entry["final_tokens"] == 600
    assert entry["token_count_source"] == "provider"
    assert entry["token_split_scope"] == "single_turn"


def test_summarize_eval_log_prefers_exact_metadata() -> None:
    sample = _sample(
        metadata={
            "thinking_chars": 100,
            "final_chars": 100,
            "thinking_tokens": 300,
            "final_tokens": 200,
            "token_count_source": "exact",
        },
        output_tokens=600,
    )
    summary = summarize_eval_log("coding", _log([sample]), elapsed_seconds=1.0)
    entry = summary["samples"][0]

    assert entry["thinking_tokens"] == 300
    assert entry["final_tokens"] == 200
    assert entry["token_count_source"] == "exact"
    assert entry["token_split_scope"] == "single_turn"


def test_summarize_eval_log_agent_multi_turn_scope() -> None:
    exact = _sample(
        metadata={
            "thinking_chars": 100,
            "final_chars": 100,
            "thinking_tokens": 300,
            "final_tokens": 200,
            "token_count_source": "exact",
        },
        output_tokens=600,
    )
    exact_summary = summarize_eval_log("agent", _log([exact]), elapsed_seconds=1.0)
    assert exact_summary["samples"][0]["token_split_scope"] == "last_turn"

    estimated = _sample(
        metadata={"thinking_chars": 100, "final_chars": 100},
        output_tokens=1000,
    )
    estimated_summary = summarize_eval_log("agent", _log([estimated]), elapsed_seconds=1.0)
    assert estimated_summary["samples"][0]["token_split_scope"] == "last_turn_estimated"


def test_summarize_eval_log_falls_back_to_output_usage() -> None:
    sample = _sample(metadata={"thinking_chars": 10, "final_chars": 10}, output_tokens=700)
    sample.model_usage = {}
    summary = summarize_eval_log("reasoning", _log([sample]), elapsed_seconds=1.0)
    entry = summary["samples"][0]

    assert entry["completion_tokens"] == 700
    assert entry["usage_source"] == "output_only"


def test_resolve_suite_budgets_uses_override_then_global() -> None:
    profile = ProfileConfig(
        profile="budgets",
        max_tokens=8192,
        suites=SuitesConfig(
            coding=CodingSuiteConfig(max_tokens=32768),
            reasoning=ReasoningSuiteConfig(),
            agent=AgentSuiteConfig(max_tokens=12288),
            writing=WritingSuiteConfig(max_tokens=16384),
        ),
    )
    assert resolve_suite_budgets(
        profile,
        ["coding", "reasoning", "agent", "writing"],
    ) == {
        "coding": 32768,
        "reasoning": 8192,
        "agent": 12288,
        "writing": 16384,
    }


def test_run_regression_suite_uses_per_suite_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = ProfileConfig(
        profile="mini",
        max_tokens=1024,
        timeout_seconds=30,
        suites=SuitesConfig(
            coding=CodingSuiteConfig(max_tokens=4096),
            reasoning=ReasoningSuiteConfig(max_tokens=2048),
            agent=AgentSuiteConfig(enabled=False),
            writing=WritingSuiteConfig(enabled=False),
        ),
    )
    env = EnvSettings(
        target_base_url="http://127.0.0.1:9/v1",
        target_model="local-model",
        target_api_key="dummy",
        eval_tokenizer_url="",
    )
    captured: list[tuple[str, int]] = []

    def fake_inspect_eval(task, **kwargs):
        captured.append(("suite", int(kwargs["max_tokens"])))
        return []

    monkeypatch.setattr("eval_pack.runner.inspect_eval", fake_inspect_eval)
    monkeypatch.setattr(
        "eval_pack.runner.build_tasks_for_profile",
        lambda **_: [("coding", object()), ("reasoning", object())],
    )
    monkeypatch.setattr(
        "eval_pack.runner.set_model_info",
        lambda model, info: captured.append(("info", int(info.output_tokens))),
    )

    run_dir = run_regression_suite(
        profile,
        env,
        tag="budgets",
        runs_root=tmp_path,
    )

    assert captured == [("info", 4096), ("suite", 4096), ("suite", 2048)]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    assert summary["budget_profile"] == "mini"
    assert summary["effective_suites"] == {
        "coding": {"max_tokens": 4096, "timeout_seconds": 30},
        "reasoning": {"max_tokens": 2048, "timeout_seconds": 30},
    }
    assert summary["token_efficiency"]["sample_count"] == 0
    assert manifest["effective_output_tokens"] == 4096
    assert manifest["tokenizer_configured"] is False
    assert manifest["effective_suites"]["coding"]["max_tokens"] == 4096


def test_inkling2_v2_budget_profiles_resolve_expected_budgets() -> None:
    expected_coding = {
        "inkling2_eval_v2": 32768,
        "inkling2_budget_b16": 16384,
        "inkling2_budget_b24": 24576,
        "inkling2_budget_b32": 32768,
    }
    for profile_name, coding_budget in expected_coding.items():
        profile = load_profile(profile_name)
        assert profile.profile == profile_name
        assert resolve_suite_budgets(
            profile, ["coding", "reasoning", "agent", "writing"]
        ) == {
            "coding": coding_budget,
            "reasoning": 16384,
            "agent": 12288,
            "writing": 16384,
        }
