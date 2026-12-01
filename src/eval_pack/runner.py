"""Unified runner orchestrating Inspect AI tasks and archiving structured run artifacts."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from inspect_ai import eval as inspect_eval
from inspect_ai.model import GenerateConfig, ModelInfo, set_model_info

from eval_pack.config import (
    EnvSettings,
    ProfileConfig,
    get_git_commit_short,
    get_project_root,
)
from eval_pack.tasks.agent import agent_regression_task
from eval_pack.tasks.coding import coding_regression_task
from eval_pack.tasks.reasoning import reasoning_regression_task
from eval_pack.tasks.writing import writing_regression_task
from eval_pack.telemetry.gpu_monitor import GpuTelemetryMonitor
from eval_pack.telemetry.metrics_scraper import (
    compute_prometheus_delta,
    derive_metrics_url,
    scrape_prometheus_metrics,
)
from eval_pack.telemetry.speed_proxy import LocalSpeedProxy
from eval_pack.token_metrics import (
    TokenCounter,
    compute_token_efficiency,
    is_truncated,
    resolve_token_split,
    truncation_reason,
)

logger = logging.getLogger(__name__)

SUITE_ORDER = ("coding", "reasoning", "agent", "writing")
_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def sanitize_tag(tag: str) -> str:
    """Sanitize a user-provided run tag for safe directory naming."""
    cleaned = _SAFE_TAG_RE.sub("-", tag.strip()).strip("-")
    return cleaned[:64] or "run"


def _extract_numeric_score(value: Any) -> float:
    """Normalize Inspect Score values (numeric, 'C'/'I', or bool) to float in [0.0, 1.0]."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        upper = value.strip().upper()
        if upper in {"C", "CORRECT", "PASS", "TRUE"}:
            return 1.0
        if upper in {"I", "INCORRECT", "FAIL", "FALSE"}:
            return 0.0
        try:
            return float(upper)
        except ValueError:
            return 0.0
    return 0.0


def resolve_suite_budgets(profile: ProfileConfig, suite_names: Iterable[str]) -> dict[str, int]:
    """Return the effective ``max_tokens`` budget for each selected suite.

    A suite-level value overrides the profile-level fallback.  The profile
    ``max_tokens`` is intentionally *not* a cap: Coding is allowed to request a
    larger budget than the global default.
    """
    budgets: dict[str, int] = {}
    for name in suite_names:
        suite_cfg = getattr(profile.suites, name, None)
        configured = getattr(suite_cfg, "max_tokens", None) if suite_cfg is not None else None
        budgets[name] = int(configured or profile.max_tokens)
    return budgets


def _sample_completion_tokens(sample: Any) -> tuple[int, str]:
    """Return (total generated tokens, usage source) for one Inspect sample."""
    model_usage = getattr(sample, "model_usage", None)
    if isinstance(model_usage, dict) and model_usage:
        total = sum(
            int(getattr(usage, "output_tokens", 0) or 0)
            for usage in model_usage.values()
        )
        if total > 0:
            return total, "model_usage"

    output = getattr(sample, "output", None)
    usage = getattr(output, "usage", None) if output is not None else None
    if usage is not None:
        total = int(getattr(usage, "output_tokens", 0) or 0)
        if total > 0:
            return total, "output_only"

    return 0, "none"


def _sample_reasoning_tokens(sample: Any) -> int | None:
    """Return provider-reported reasoning tokens, or None when unavailable."""
    model_usage = getattr(sample, "model_usage", None)
    if not isinstance(model_usage, dict) or not model_usage:
        return None
    values = [
        getattr(usage, "reasoning_tokens", None)
        for usage in model_usage.values()
    ]
    present = [
        int(value)
        for value in values
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    if not present:
        return None
    total = sum(present)
    return total if total > 0 else None


def _sample_stop_reason(sample: Any) -> str | None:
    """Return the final model output's stop reason for one Inspect sample."""
    output = getattr(sample, "output", None)
    reason = getattr(output, "stop_reason", None) if output is not None else None
    return str(reason) if reason else None


def _metadata_int(metadata: dict[str, Any], key: str) -> int | None:
    """Read an optional non-negative integer from score metadata."""
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(0, int(value))


def summarize_eval_log(suite_name: str, eval_log: Any, elapsed_seconds: float) -> dict[str, Any]:
    """Extract normalized per-sample and aggregate statistics from an Inspect EvalLog."""
    samples_summary: list[dict[str, Any]] = []
    truncated_thinking_count = 0
    truncated_count = 0
    total_thinking_chars = 0
    total_final_chars = 0

    for sample in getattr(eval_log, "samples", None) or []:
        sample_id = str(getattr(sample, "id", "unknown"))
        scores_dict = getattr(sample, "scores", None) or {}
        score_obj = next(iter(scores_dict.values()), None)
        raw_val = getattr(score_obj, "value", 0.0) if score_obj is not None else 0.0
        numeric = _extract_numeric_score(raw_val)
        explanation = getattr(score_obj, "explanation", "") if score_obj is not None else ""
        meta = (getattr(score_obj, "metadata", None) or {}) if score_obj is not None else {}

        thinking_chars = int(meta.get("thinking_chars", 0) or 0)
        final_chars = int(meta.get("final_chars", 0) or 0)
        truncated_thinking = bool(meta.get("truncated_thinking", False))
        stop_reason = _sample_stop_reason(sample)
        truncated = is_truncated(truncated_thinking, stop_reason)
        truncated_reason = truncation_reason(truncated_thinking, stop_reason)

        if truncated_thinking:
            truncated_thinking_count += 1
        if truncated:
            truncated_count += 1
        total_thinking_chars += thinking_chars
        total_final_chars += final_chars

        completion_tokens, usage_source = _sample_completion_tokens(sample)
        reasoning_tokens = _sample_reasoning_tokens(sample)
        exact_thinking = _metadata_int(meta, "thinking_tokens")
        exact_final = _metadata_int(meta, "final_tokens")
        if meta.get("token_count_source") != "exact":
            exact_thinking = None
            exact_final = None

        split = resolve_token_split(
            thinking_chars=thinking_chars,
            final_chars=final_chars,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            exact_thinking_tokens=exact_thinking,
            exact_final_tokens=exact_final,
            multi_turn=suite_name == "agent",
        )
        thinking_tokens = split.thinking_tokens
        final_tokens = split.final_tokens
        thinking_total = thinking_tokens + final_tokens
        thinking_ratio = round(thinking_tokens / max(1, thinking_total), 4)
        thinking_to_final = round(thinking_tokens / max(1, final_tokens), 4)
        thinking_share_of_output = round(
            thinking_tokens / max(1, completion_tokens), 4
        )
        wasted_tokens = completion_tokens if truncated else 0

        samples_summary.append(
            {
                "id": sample_id,
                "score": round(numeric, 4),
                "passed": numeric >= 0.7 if suite_name == "writing" else numeric >= 0.999,
                "category": str(meta.get("category", suite_name)),
                "explanation": str(explanation)[:300],
                "truncated_thinking": truncated_thinking,
                "truncated": truncated,
                "truncated_reason": truncated_reason,
                "stop_reason": stop_reason,
                "thinking_chars": thinking_chars,
                "final_chars": final_chars,
                "completion_tokens": completion_tokens,
                "thinking_tokens": thinking_tokens,
                "final_tokens": final_tokens,
                "thinking_ratio": thinking_ratio,
                "thinking_to_final": thinking_to_final,
                "thinking_share_of_output": thinking_share_of_output,
                "wasted_tokens": wasted_tokens,
                "token_count_source": split.source,
                "token_split_scope": split.scope,
                "usage_source": usage_source,
                "metadata": {
                    k: v
                    for k, v in meta.items()
                    if isinstance(v, (str, int, float, bool, list, type(None)))
                },
            }
        )

    count = len(samples_summary)
    mean_score = sum(s["score"] for s in samples_summary) / count if count else 0.0
    pass_rate = sum(1 for s in samples_summary if s["passed"]) / count if count else 0.0
    token_efficiency = compute_token_efficiency(
        samples_summary,
        pass_threshold=0.7 if suite_name == "writing" else 0.999,
    )

    # Extract aggregate token usage when reported by Inspect
    usage_input_tokens = 0
    usage_output_tokens = 0
    usage_total_tokens = 0
    stats = getattr(eval_log, "stats", None)
    model_usage = getattr(stats, "model_usage", None) if stats is not None else None
    if isinstance(model_usage, dict):
        for usage in model_usage.values():
            usage_input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            usage_output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
            usage_total_tokens += int(getattr(usage, "total_tokens", 0) or 0)

    output_tok_s = (
        round(usage_output_tokens / elapsed_seconds, 2)
        if elapsed_seconds > 0 and usage_output_tokens > 0
        else 0.0
    )

    return {
        "suite": suite_name,
        "status": str(getattr(eval_log, "status", "unknown")),
        "sample_count": count,
        "mean_score": round(mean_score, 4),
        "pass_rate": round(pass_rate, 4),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "avg_seconds_per_sample": round(elapsed_seconds / count, 2) if count else 0.0,
        "input_tokens": usage_input_tokens,
        "output_tokens": usage_output_tokens,
        "total_tokens": usage_total_tokens,
        "output_tok_s": output_tok_s,
        "truncated_thinking_count": truncated_thinking_count,
        "truncated_thinking_rate": round(truncated_thinking_count / count, 4) if count else 0.0,
        "truncated_count": truncated_count,
        "truncated_rate": round(truncated_count / count, 4) if count else 0.0,
        "avg_thinking_chars": round(total_thinking_chars / count, 1) if count else 0.0,
        "avg_final_chars": round(total_final_chars / count, 1) if count else 0.0,
        "token_efficiency": token_efficiency,
        "samples": samples_summary,
    }


def build_tasks_for_profile(
    profile: ProfileConfig,
    env: EnvSettings,
    only_suites: set[str] | None = None,
    allow_unsafe_local_exec: bool = False,
    token_counter: TokenCounter | None = None,
) -> list[tuple[str, Any]]:
    """Instantiate enabled Inspect AI tasks according to profile and optional suite filter."""
    tasks: list[tuple[str, Any]] = []

    def _enabled(name: str, cfg_enabled: bool) -> bool:
        if only_suites is not None:
            return name in only_suites
        return cfg_enabled

    if _enabled("coding", profile.suites.coding.enabled):
        c_cfg = profile.suites.coding
        tasks.append(
            (
                "coding",
                coding_regression_task(
                    dataset_path=c_cfg.dataset_path,
                    limit=c_cfg.limit,
                    sandbox_image=env.coding_sandbox_image,
                    sandbox_timeout_seconds=c_cfg.sandbox_timeout_seconds,
                    allow_unsafe_local_exec=allow_unsafe_local_exec,
                    token_counter=token_counter,
                ),
            )
        )

    if _enabled("reasoning", profile.suites.reasoning.enabled):
        r_cfg = profile.suites.reasoning
        tasks.append(
            (
                "reasoning",
                reasoning_regression_task(
                    tasks=r_cfg.tasks,
                    per_task_limit=r_cfg.per_task_limit,
                    private_seed=env.eval_private_seed,
                    token_counter=token_counter,
                ),
            )
        )

    if _enabled("agent", profile.suites.agent.enabled):
        a_cfg = profile.suites.agent
        tasks.append(
            (
                "agent",
                agent_regression_task(
                    dataset_path=a_cfg.dataset_path,
                    limit=a_cfg.limit,
                    max_turns=a_cfg.max_turns,
                    token_counter=token_counter,
                ),
            )
        )

    if _enabled("writing", profile.suites.writing.enabled):
        w_cfg = profile.suites.writing
        tasks.append(
            (
                "writing",
                writing_regression_task(
                    zh_dataset_path=w_cfg.zh_dataset_path,
                    en_dataset_path=w_cfg.en_dataset_path,
                    slop_lexicon_path=w_cfg.slop_lexicon_path,
                    zh_limit=w_cfg.zh_limit,
                    en_limit=w_cfg.en_limit,
                    judge_base_url=env.judge_base_url,
                    judge_model=env.judge_model,
                    judge_api_key=env.judge_api_key,
                    token_counter=token_counter,
                ),
            )
        )

    return tasks


def _normalize_openai_model_id(model_name: str) -> str:
    """Ensure OpenAI-compatible model IDs route through Inspect AI's OpenAI provider."""
    cleaned = model_name.strip()
    if cleaned.startswith(("openai/", "mockllm/")):
        return cleaned
    return f"openai/{cleaned}"


def run_regression_suite(
    profile: ProfileConfig,
    env: EnvSettings,
    tag: str,
    only_suites: set[str] | None = None,
    runs_root: Path | None = None,
    allow_unsafe_local_exec: bool = False,
    max_connections_override: int | None = None,
    context_length: int = 65536,
    track_speed: bool = False,
    monitor_gpu: bool = False,
    gpu_poll_interval: float = 1.0,
    metrics_url: str | None = None,
    model_role: str = "target",
    streaming: bool | None = None,
) -> Path:
    """Execute the configured benchmark suites against the target or benchmark OpenAI-compatible model."""
    if model_role not in {"target", "benchmark"}:
        raise ValueError(f"Unsupported model_role: {model_role!r}. Expected 'target' or 'benchmark'.")

    if model_role == "benchmark":
        if not env.has_benchmark:
            raise ValueError(
                "Benchmark model endpoint is not configured. "
                "Set BENCHMARK_BASE_URL and BENCHMARK_MODEL in `.env` (see `.env.example`)."
            )
        selected_base_url = env.benchmark_base_url
        selected_api_key = env.benchmark_api_key
        selected_model = env.benchmark_model
    else:
        if not env.has_target:
            raise ValueError(
                "Target model endpoint is not configured. "
                "Set TARGET_BASE_URL and TARGET_MODEL in `.env` (see `.env.example`)."
            )
        selected_base_url = env.target_base_url
        selected_api_key = env.target_api_key
        selected_model = env.target_model

    effective_max_connections = (
        max_connections_override
        if max_connections_override is not None
        else profile.max_connections
    )
    if effective_max_connections < 1:
        raise ValueError(f"max_connections must be >= 1, got {effective_max_connections}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_{sanitize_tag(tag)}"
    base_runs_dir = runs_root or (get_project_root() / "runs")
    run_dir = base_runs_dir / run_id
    suffix_idx = 2
    while run_dir.exists():
        run_id = f"{timestamp}_{sanitize_tag(tag)}_{suffix_idx}"
        run_dir = base_runs_dir / run_id
        suffix_idx += 1
    inspect_log_dir = run_dir / "inspect_logs"
    inspect_log_dir.mkdir(parents=True, exist_ok=True)

    token_counter = TokenCounter(
        env.eval_tokenizer_url
        if model_role != "benchmark" and env.has_tokenizer
        else None
    )
    suite_tasks = build_tasks_for_profile(
        profile=profile,
        env=env,
        only_suites=only_suites,
        allow_unsafe_local_exec=allow_unsafe_local_exec,
        token_counter=token_counter,
    )
    if not suite_tasks:
        raise ValueError("No benchmark suites selected or enabled in profile.")

    suite_names = [name for name, _ in suite_tasks]
    suite_budgets = resolve_suite_budgets(profile, suite_names)
    max_suite_budget = max(suite_budgets.values(), default=profile.max_tokens)
    effective_output_tokens = max(profile.max_tokens, max_suite_budget)

    model_id = _normalize_openai_model_id(selected_model)
    # Local OpenAI-compatible endpoints often use model names that Inspect cannot
    # recognize. Without this registration Inspect treats unknown names as
    # frontier OpenAI models (is_latest), drops `temperature`, and swaps
    # `max_tokens` for `max_completion_tokens`, which changes generation behavior.
    # Register a neutral family while keeping the real wire model name intact.
    set_model_info(
        model_id,
        ModelInfo(
            family="gpt-4o",
            context_length=max(1, context_length),
            output_tokens=effective_output_tokens,
        ),
    )
    effective_streaming = streaming if streaming is not None else profile.streaming
    model_args: dict[str, Any] = {}
    if model_id.startswith("openai/"):
        # OpenAI-compatible endpoints expose reliable multi-turn tool calling (and local timings)
        # on /v1/chat/completions rather than /v1/responses.
        model_args["responses_api"] = False
        if effective_streaming is not None:
            model_args["streaming"] = effective_streaming

    gen_config = GenerateConfig(
        temperature=profile.temperature,
        seed=profile.seed,
        max_tokens=profile.max_tokens,
        timeout=profile.timeout_seconds,
        max_connections=effective_max_connections,
    )

    is_benchmark_role = model_role == "benchmark"
    effective_monitor_gpu = monitor_gpu and not is_benchmark_role
    if is_benchmark_role and monitor_gpu:
        logger.info("Skipping GPU hardware telemetry for benchmark model role.")

    proxy: LocalSpeedProxy | None = None
    gpu_mon: GpuTelemetryMonitor | None = None
    resolved_metrics_url: str | None = None
    run_prom_start: dict[str, float] | None = None
    suite_prom_deltas: dict[str, dict[str, Any] | None] = {}
    effective_base_url = selected_base_url

    if track_speed:
        proxy = LocalSpeedProxy(
            upstream_base_url=selected_base_url,
            timings_path=run_dir / "timings.jsonl",
            timeout_seconds=max(float(profile.timeout_seconds) * 2.0, 600.0),
        )
        effective_base_url = proxy.start()
        if not is_benchmark_role:
            resolved_metrics_url = derive_metrics_url(selected_base_url, metrics_url)
            run_prom_start = scrape_prometheus_metrics(
                resolved_metrics_url, api_key=selected_api_key
            )

    if effective_monitor_gpu:
        gpu_mon = GpuTelemetryMonitor(
            csv_path=run_dir / "hardware_telemetry.csv",
            poll_interval_seconds=gpu_poll_interval,
        )
        gpu_mon.start()

    # Pass API key via environment variable without printing or persisting it
    prev_openai_key = os.environ.get("OPENAI_API_KEY")
    prev_openai_base = os.environ.get("OPENAI_BASE_URL")
    os.environ["OPENAI_API_KEY"] = selected_api_key or "local-dummy"
    os.environ["OPENAI_BASE_URL"] = effective_base_url

    suite_summaries: dict[str, dict[str, Any]] = {}
    proxy_summary: dict[str, Any] | None = None
    gpu_summary: dict[str, Any] | None = None
    run_prom_end: dict[str, float] | None = None
    total_start = time.monotonic()

    try:
        for suite_name, task_obj in suite_tasks:
            logger.info(
                "Starting suite '%s' against %s model '%s'...",
                suite_name,
                model_role,
                model_id,
            )
            if proxy is not None:
                proxy.set_active_suite(suite_name)
            if gpu_mon is not None:
                gpu_mon.set_active_suite(suite_name)

            suite_prom_before = (
                scrape_prometheus_metrics(resolved_metrics_url, api_key=selected_api_key)
                if resolved_metrics_url is not None
                else None
            )

            t0 = time.monotonic()
            suite_gen_config = gen_config.model_copy(
                update={"max_tokens": suite_budgets[suite_name]}
            )
            logs = inspect_eval(
                task_obj,
                model=model_id,
                model_base_url=effective_base_url,
                model_args=model_args,
                log_dir=str(inspect_log_dir),
                **suite_gen_config.model_dump(exclude_none=True),
            )
            elapsed = time.monotonic() - t0

            if resolved_metrics_url is not None:
                suite_prom_after = scrape_prometheus_metrics(
                    resolved_metrics_url, api_key=selected_api_key
                )
                suite_prom_deltas[suite_name] = compute_prometheus_delta(
                    suite_prom_before, suite_prom_after
                )

            if logs:
                suite_summaries[suite_name] = summarize_eval_log(suite_name, logs[0], elapsed)
    finally:
        if resolved_metrics_url is not None:
            run_prom_end = scrape_prometheus_metrics(
                resolved_metrics_url, api_key=selected_api_key
            )
        if proxy is not None:
            proxy_summary = proxy.stop()
        if gpu_mon is not None:
            gpu_summary = gpu_mon.stop()

        if prev_openai_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = prev_openai_key
        if prev_openai_base is None:
            os.environ.pop("OPENAI_BASE_URL", None)
        else:
            os.environ["OPENAI_BASE_URL"] = prev_openai_base

    total_elapsed = round(time.monotonic() - total_start, 2)
    suite_scores = [s["mean_score"] for s in suite_summaries.values() if s["sample_count"] > 0]
    overall_score = round(sum(suite_scores) / len(suite_scores), 4) if suite_scores else 0.0
    all_samples = [
        sample
        for suite_summary in suite_summaries.values()
        for sample in suite_summary.get("samples", [])
    ]
    overall_token_efficiency = compute_token_efficiency(all_samples)
    effective_suites = {
        name: {
            "max_tokens": suite_budgets[name],
            "timeout_seconds": profile.timeout_seconds,
        }
        for name in suite_names
    }

    manifest = {
        "run_id": run_id,
        "tag": tag,
        "model_role": model_role,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit_short(),
        "profile": profile.model_dump(),
        "budget_profile": profile.profile,
        "effective_max_connections": effective_max_connections,
        "effective_context_length": context_length,
        "effective_output_tokens": effective_output_tokens,
        "effective_suites": effective_suites,
        "tokenizer_configured": env.has_tokenizer and not is_benchmark_role,
        "telemetry": {
            "track_speed": track_speed,
            "streaming": effective_streaming,
            "monitor_gpu": effective_monitor_gpu,
            "gpu_poll_interval": gpu_poll_interval if effective_monitor_gpu else None,
            "prometheus_enabled": run_prom_start is not None,
        },
        "environment": env.safe_fingerprint(),
    }
    summary: dict[str, Any] = {
        "run_id": run_id,
        "tag": tag,
        "model_role": model_role,
        "profile": profile.profile,
        "budget_profile": profile.profile,
        "target_model": selected_model,
        "overall_score": overall_score,
        "total_elapsed_seconds": total_elapsed,
        "regression_threshold": profile.regression_threshold,
        "effective_suites": effective_suites,
        "token_efficiency": overall_token_efficiency,
        "tokenizer": token_counter.stats(),
        "suites": suite_summaries,
    }

    if track_speed and proxy_summary is not None:
        inference_metrics: dict[str, Any] = {"proxy": proxy_summary}
        if not is_benchmark_role:
            prom_overall = compute_prometheus_delta(run_prom_start, run_prom_end)
            prom_suites = {k: v for k, v in suite_prom_deltas.items() if v is not None}
            if prom_overall is not None or prom_suites:
                inference_metrics["prometheus"] = {
                    "overall": prom_overall,
                    "suites": prom_suites,
                }
        summary["inference_metrics"] = inference_metrics

    if effective_monitor_gpu and gpu_summary is not None and gpu_summary.get("sample_count", 0) > 0:
        summary["hardware_telemetry"] = gpu_summary

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return run_dir
