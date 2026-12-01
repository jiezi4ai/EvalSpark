"""Offline unit tests for V3.2 Inkling-2-Mini matrix profiles, tooling, and telemetry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "inkling2"))

import collect as collect_mod  # noqa: E402
import needle_probe as needle_mod  # noqa: E402
import repetition_metrics as rep_mod  # noqa: E402
import run_eval as run_eval_mod  # noqa: E402

from eval_pack.config import EnvSettings, load_profile  # noqa: E402
from eval_pack.runner import build_tasks_for_profile, resolve_suite_budgets  # noqa: E402
from eval_pack.telemetry.speed_proxy import (  # noqa: E402
    RequestTimingRecord,
    summarize_timing_records,
)


def test_v3_profiles_load_and_have_safe_budgets() -> None:
    env = EnvSettings(eval_private_seed=20261127)

    matrix = load_profile("inkling2_matrix_v3", ROOT)
    assert matrix.temperature == 0.6
    assert matrix.streaming is True
    assert resolve_suite_budgets(matrix, ["coding", "reasoning", "agent", "writing"]) == {
        "coding": 16384,
        "reasoning": 16384,
        "agent": 12288,
        "writing": 16384,
    }
    matrix_tasks = dict(build_tasks_for_profile(matrix, env))
    assert sum(len(t.dataset) for t in matrix_tasks.values()) == 76

    probe = load_profile("inkling2_probe_v3", ROOT)
    assert probe.temperature == 0.6
    assert probe.streaming is True
    probe_tasks = dict(build_tasks_for_profile(probe, env))
    assert sum(len(t.dataset) for t in probe_tasks.values()) == 13

    calib = load_profile("inkling2_calib_v3", ROOT)
    assert calib.temperature == 0.6
    assert calib.streaming is True
    calib_tasks = dict(build_tasks_for_profile(calib, env))
    assert sum(len(t.dataset) for t in calib_tasks.values()) == 25

    speed = load_profile("inkling2_speed_v3", ROOT)
    assert speed.temperature == 0.6
    assert speed.streaming is True


def test_per_slot_context_and_p64_vs_p66_env_switching() -> None:
    expected_slots = {
        "64k_np1": 65536,
        "64k_np2": 32768,
        "128k_np1": 131072,
        "128k_np2": 65536,
        "128k_np4": 32768,
        "256k_np1": 262144,
    }
    for name, slot_ctx in expected_slots.items():
        dep = run_eval_mod.DEPLOYMENTS[name]
        assert run_eval_mod.per_slot_context_length(dep) == slot_ctx

    dep_single = run_eval_mod.DEPLOYMENTS["64k_np1"]
    p64_single = run_eval_mod.build_env(dep_single, {"INKLING2_ENABLE_P65_P66": "0"})
    assert p64_single["GGML_CUDA_INK2_FWHT_DPP"] == "0"
    assert p64_single["GGML_CUDA_INK2_FUSE_V2"] == "0"
    assert p64_single["INKLING2_SWA_KV_Q8"] == "0"

    dep_np2 = run_eval_mod.DEPLOYMENTS["64k_np2"]
    p64_np2 = run_eval_mod.build_env(dep_np2, {"INKLING2_ENABLE_P65_P66": "0"})
    assert p64_np2["GGML_CUDA_INK2_FWHT_DPP"] == "0"
    assert p64_np2["INKLING2_SWA_KV_Q8"] == "1"

    p66_np2 = run_eval_mod.build_env(
        dep_np2, {"INKLING2_ENABLE_P65_P66": "1", "INKLING2_FAST_DEV_LAYERS": "0-19,23"}
    )
    assert p66_np2["GGML_CUDA_INK2_FWHT_DPP"] == "1"
    assert p66_np2["INKLING2_FAST_DEV_LAYERS"] == "0-19,23"

    cmd = run_eval_mod.build_server_cmd(
        dep_single,
        {"INKLING2_REASONING_BUDGET": "8192", "INKLING2_NO_REASONING_PRESERVE": "1"},
    )
    assert "--no-reasoning-preserve" in cmd
    assert "8192" in cmd


def test_speed_proxy_aggregates_ttft_and_concurrent_throughput() -> None:
    # Two fully overlapping concurrent 4-second decode requests
    records = [
        RequestTimingRecord(
            timestamp_utc="2026-12-01T00:00:10+00:00",
            suite="reasoning",
            path="/v1/chat/completions",
            status_code=200,
            wall_seconds=5.0,
            streamed=True,
            prompt_n=100,
            prompt_ms=1000.0,
            prompt_per_second=100.0,
            predicted_n=200,
            predicted_ms=4000.0,
            predicted_per_second=50.0,
            cache_n=0,
            draft_n=100,
            draft_n_accepted=50,
            usage_prompt_tokens=100,
            usage_completion_tokens=200,
            ttft_ms=1050.0,
        ),
        RequestTimingRecord(
            timestamp_utc="2026-12-01T00:00:10+00:00",
            suite="reasoning",
            path="/v1/chat/completions",
            status_code=200,
            wall_seconds=5.0,
            streamed=True,
            prompt_n=100,
            prompt_ms=1000.0,
            prompt_per_second=100.0,
            predicted_n=200,
            predicted_ms=4000.0,
            predicted_per_second=50.0,
            cache_n=0,
            draft_n=100,
            draft_n_accepted=50,
            usage_prompt_tokens=100,
            usage_completion_tokens=200,
            ttft_ms=1150.0,
        ),
    ]
    summary = summarize_timing_records(records)["overall"]
    assert summary["weighted_tg_tok_s"] == 50.0
    assert summary["concurrent_wall_seconds"] == 5.0
    assert summary["aggregate_tg_tok_s"] == 100.0
    assert summary["aggregate_e2e_tg_tok_s"] == 80.0
    assert summary["ttft_ms"]["mean"] == 1100.0
    assert summary["ttft_ms"]["p50"] == 1100.0


def test_repetition_budget_hit_supports_multiple_markers() -> None:
    assert rep_mod.budget_hit(100, "Enough thinking. Output final.") is True
    assert rep_mod.budget_hit(100, "Stop thinking now. Do not repeat prior reasoning.") is True
    assert rep_mod.budget_hit(8192, "ordinary text", budget=8192) is True
    assert rep_mod.budget_hit(100, "ordinary text", budget=8192) is False


def test_needle_prompt_and_benchmark_slice_collection(tmp_path: Path) -> None:
    haystack = needle_mod.load_code_haystack(tmp_path, min_chars=20_000)
    prompt, code = needle_mod.build_needle_prompt(
        haystack,
        target_tokens=2000,
        depth_fraction=0.5,
        marker_idx=1,
    )
    assert code == "QUARTZ-5528-MERIDIAN"
    assert code in prompt

    bench = {
        "summary": {
            "suites": {
                "coding": {
                    "samples": [
                        {"id": "c1", "score": 1.0},
                        {"id": "c2", "score": 0.0},
                    ]
                },
                "writing": {
                    "samples": [
                        {"id": "w1", "score": 0.8},
                    ]
                },
            }
        }
    }
    sliced = collect_mod.slice_benchmark_for_samples(bench, {"c1", "w1"})
    assert sliced["matched_count"] == 2
    assert sliced["suite_means"]["coding"] == 1.0
    assert sliced["suite_means"]["writing"] == 0.8
    assert sliced["overall_score"] == pytest.approx(0.9)

    needle_table_md = collect_mod.needle_table([
        {
            "config": "64k_np2",
            "n_ctx_slot": 32768,
            "target_fill_tokens": 30720,
            "hit_count": 8,
            "probe_count": 8,
            "hit_rate": 1.0,
            "overflow_count": 0,
            "depths": [
                {
                    "avg_pp_tok_s": 1400.0,
                    "avg_ttft_ms": 950.0,
                    "avg_slot_tg_tok_s": 45.0,
                    "aggregate_tg_tok_s": 88.0,
                }
            ],
        }
    ])
    rendered = "\n".join(needle_table_md)
    assert "64k_np2" in rendered
    assert "32k" in rendered
    assert "8/8 (100.0%)" in rendered
