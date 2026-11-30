"""Offline unit and integration tests for benchmark model configuration, speed tracking, and comparison."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from eval_pack.cli import app
from eval_pack.config import EnvSettings, load_profile
from eval_pack.report import (
    compare_runs,
    load_run_summary,
    render_diff_markdown,
    render_single_run_markdown,
)
from eval_pack.runner import _normalize_openai_model_id, run_regression_suite
from eval_pack.tasks.reasoning import reasoning_regression_task
from eval_pack.telemetry.speed_proxy import LocalSpeedProxy


def test_env_settings_benchmark_and_safe_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "TARGET_BASE_URL",
        "TARGET_API_KEY",
        "TARGET_MODEL",
        "BENCHMARK_BASE_URL",
        "BENCHMARK_API_KEY",
        "BENCHMARK_MODEL",
        "JUDGE_BASE_URL",
        "JUDGE_API_KEY",
        "JUDGE_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "TARGET_BASE_URL=http://127.0.0.1:8000/v1/\n"
        "TARGET_API_KEY=target-secret-xyz\n"
        "TARGET_MODEL=local-qwen\n"
        "BENCHMARK_BASE_URL=https://api.example.com/v1/\n"
        "BENCHMARK_API_KEY=benchmark-secret-abc\n"
        "BENCHMARK_MODEL=deepseek-ai/DeepSeek-V3\n",
        encoding="utf-8",
    )
    settings = EnvSettings(_env_file=env_file)
    assert settings.has_target is True
    assert settings.has_benchmark is True
    assert settings.benchmark_base_url == "https://api.example.com/v1"
    assert settings.benchmark_model == "deepseek-ai/DeepSeek-V3"

    fp = settings.safe_fingerprint()
    assert fp["benchmark_configured"] is True
    assert fp["benchmark_model"] == "deepseek-ai/DeepSeek-V3"
    assert "benchmark-secret-abc" not in str(fp)
    assert "target-secret-xyz" not in str(fp)

    assert _normalize_openai_model_id("deepseek-ai/DeepSeek-V3") == "openai/deepseek-ai/DeepSeek-V3"
    assert _normalize_openai_model_id("openai/gpt-4o") == "openai/gpt-4o"


def test_speed_proxy_measures_standard_openai_usage_without_llamacpp_timings(
    tmp_path: Path,
) -> None:
    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads((self.rfile.read(length) if length else b"{}").decode("utf-8"))

            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(0.02)
                c1 = {"choices": [{"delta": {"content": "Hello "}}]}
                self.wfile.write(f"data: {json.dumps(c1)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.04)
                c2 = {
                    "choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
                }
                self.wfile.write(f"data: {json.dumps(c2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            time.sleep(0.03)
            resp_body = json.dumps(
                {
                    "id": "chatcmpl-bench-1",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    try:
        upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
        with LocalSpeedProxy(upstream_url, timings_path=tmp_path / "timings.jsonl") as proxy:
            proxy.set_active_suite("reasoning")
            with httpx.Client(timeout=5.0) as client:
                r1 = client.post(
                    f"{proxy.base_url}/chat/completions",
                    headers={"Authorization": "Bearer bench-secret"},
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r1.status_code == 200
                r2 = client.post(
                    f"{proxy.base_url}/chat/completions",
                    headers={"Authorization": "Bearer bench-secret"},
                    json={"model": "gpt-4o", "stream": True, "messages": []},
                )
                assert r2.status_code == 200
            summary = proxy.stop()
    finally:
        upstream.shutdown()
        upstream.server_close()
        up_thread.join(timeout=3.0)

    overall = summary["overall"]
    assert overall["request_count"] == 2
    assert overall["prompt_tokens"] == 220
    assert overall["generated_tokens"] == 70
    assert overall["weighted_pp_tok_s"] == 0.0
    assert overall["weighted_tg_tok_s"] > 0.0
    assert overall["weighted_e2e_tg_tok_s"] > 0.0
    assert overall["spec_accept_rate_pct"] is None
    assert "bench-secret" not in (tmp_path / "timings.jsonl").read_text(encoding="utf-8")


def test_benchmark_comparison_excludes_local_hardware_and_local_metrics() -> None:
    benchmark_summary = {
        "run_id": "20261130_100000_bench",
        "tag": "bench",
        "model_role": "benchmark",
        "profile": "smoke",
        "target_model": "gpt-4o-ref",
        "overall_score": 0.9,
        "total_elapsed_seconds": 20.0,
        "regression_threshold": -0.05,
        "suites": {
            "coding": {
                "suite": "coding",
                "sample_count": 2,
                "mean_score": 1.0,
                "pass_rate": 1.0,
                "elapsed_seconds": 10.0,
                "avg_seconds_per_sample": 5.0,
                "output_tokens": 500,
                "output_tok_s": 50.0,
                "truncated_thinking_count": 0,
                "truncated_thinking_rate": 0.0,
                "samples": [
                    {"id": "c1", "score": 1.0, "passed": True, "category": "coding", "explanation": "ok"},
                    {"id": "c2", "score": 1.0, "passed": True, "category": "coding", "explanation": "ok"},
                ],
            },
            "reasoning": {
                "suite": "reasoning",
                "sample_count": 2,
                "mean_score": 0.8,
                "pass_rate": 0.5,
                "elapsed_seconds": 10.0,
                "avg_seconds_per_sample": 5.0,
                "output_tokens": 400,
                "output_tok_s": 40.0,
                "truncated_thinking_count": 0,
                "truncated_thinking_rate": 0.0,
                "samples": [
                    {"id": "r1", "score": 1.0, "passed": True, "category": "logic", "explanation": "ok"},
                    {"id": "r2", "score": 0.6, "passed": False, "category": "logic", "explanation": "wrong"},
                ],
            },
        },
        "inference_metrics": {
            "proxy": {
                "overall": {
                    "request_count": 4,
                    "prompt_tokens": 1000,
                    "generated_tokens": 900,
                    "weighted_pp_tok_s": 0.0,
                    "weighted_tg_tok_s": 50.0,
                    "weighted_e2e_tg_tok_s": 50.0,
                    "tg_tok_s": {"mean": 50.0, "p50": 50.0, "p95": 52.0},
                    "spec_accept_rate_pct": None,
                },
                "suites": {
                    "coding": {"weighted_tg_tok_s": 55.0, "tg_tok_s": {"mean": 55.0, "p50": 55.0, "p95": 55.0}},
                    "reasoning": {"weighted_tg_tok_s": 45.0, "tg_tok_s": {"mean": 45.0, "p50": 45.0, "p95": 45.0}},
                },
            }
        },
        "hardware_telemetry": {
            "sample_count": 5,
            "gpus": [{"gpu_index": 0, "pci_bdf": "0c:00.0", "gpu_label": "SHOULD_BE_IGNORED"}],
        },
    }

    target_summary = {
        "run_id": "20261130_100500_local",
        "tag": "local",
        "model_role": "target",
        "profile": "smoke",
        "target_model": "qwen3-32b-q4",
        "overall_score": 0.75,
        "total_elapsed_seconds": 30.0,
        "regression_threshold": -0.05,
        "suites": {
            "coding": {
                "suite": "coding",
                "sample_count": 2,
                "mean_score": 0.5,
                "pass_rate": 0.5,
                "elapsed_seconds": 15.0,
                "avg_seconds_per_sample": 7.5,
                "output_tokens": 1200,
                "output_tok_s": 80.0,
                "truncated_thinking_count": 0,
                "truncated_thinking_rate": 0.0,
                "samples": [
                    {"id": "c1", "score": 1.0, "passed": True, "category": "coding", "explanation": "ok"},
                    {"id": "c2", "score": 0.0, "passed": False, "category": "coding", "explanation": "AssertionError"},
                ],
            },
            "reasoning": {
                "suite": "reasoning",
                "sample_count": 2,
                "mean_score": 1.0,
                "pass_rate": 1.0,
                "elapsed_seconds": 15.0,
                "avg_seconds_per_sample": 7.5,
                "output_tokens": 1500,
                "output_tok_s": 100.0,
                "truncated_thinking_count": 0,
                "truncated_thinking_rate": 0.0,
                "samples": [
                    {"id": "r1", "score": 1.0, "passed": True, "category": "logic", "explanation": "ok"},
                    {"id": "r2", "score": 1.0, "passed": True, "category": "logic", "explanation": "ok"},
                ],
            },
        },
        "inference_metrics": {
            "proxy": {
                "overall": {
                    "request_count": 4,
                    "prompt_tokens": 1000,
                    "generated_tokens": 2700,
                    "weighted_pp_tok_s": 800.0,
                    "weighted_tg_tok_s": 100.0,
                    "weighted_e2e_tg_tok_s": 90.0,
                    "tg_tok_s": {"mean": 100.0, "p50": 100.0, "p95": 110.0},
                    "spec_accept_rate_pct": 62.5,
                },
                "suites": {
                    "coding": {"weighted_tg_tok_s": 90.0},
                    "reasoning": {"weighted_tg_tok_s": 110.0},
                },
            }
        },
        "hardware_telemetry": {
            "sample_count": 10,
            "gpus": [
                {
                    "gpu_index": 0,
                    "pci_bdf": "0c:00.0",
                    "gpu_label": "AMD-MI50-LOCAL",
                    "vram_used_gib": {"max": 18.5},
                    "temp_junc_c": {"max": 78.0},
                    "power_w": {"avg": 220.0},
                    "gpu_util_pct": {"avg": 85.0},
                }
            ],
        },
    }

    bench_single_md = render_single_run_markdown(benchmark_summary)
    assert "Benchmark Scorecard" in bench_single_md
    assert "Generation Speed" in bench_single_md
    assert "Spec Accept" not in bench_single_md
    assert "Hardware Telemetry" not in bench_single_md
    assert "SHOULD_BE_IGNORED" not in bench_single_md

    diff = compare_runs(benchmark_summary, target_summary)
    assert diff["comparison_mode"] == "benchmark"
    assert diff["verdict"] == "BENCHMARK_COMPARISON"
    assert "hardware_diff" not in diff
    assert diff["speed_diff"]["overall"]["tg_delta_pct"] == 100.0
    assert "baseline_pp_tok_s" not in diff["speed_diff"]["overall"]
    assert "baseline_spec_accept_pct" not in diff["speed_diff"]["overall"]

    comp_md = render_diff_markdown(diff)
    assert "Target vs Benchmark Comparison Report" in comp_md
    assert "Generation Speed Comparison" in comp_md
    assert "+100.0%" in comp_md
    assert "Hardware Telemetry" not in comp_md
    assert "AMD-MI50-LOCAL" not in comp_md
    assert "Spec Accept" not in comp_md
    assert "PP Baseline" not in comp_md


def test_benchmark_speed_diff_falls_back_to_suite_output_tok_s_without_proxy() -> None:
    bench = {
        "run_id": "b1",
        "model_role": "benchmark",
        "target_model": "gpt-4o",
        "overall_score": 1.0,
        "total_elapsed_seconds": 10.0,
        "suites": {
            "reasoning": {
                "suite": "reasoning",
                "sample_count": 2,
                "mean_score": 1.0,
                "pass_rate": 1.0,
                "elapsed_seconds": 10.0,
                "avg_seconds_per_sample": 5.0,
                "output_tokens": 500,
                "output_tok_s": 50.0,
                "samples": [],
            }
        },
    }
    target = {
        "run_id": "t1",
        "model_role": "target",
        "target_model": "local-q4",
        "overall_score": 0.5,
        "total_elapsed_seconds": 20.0,
        "suites": {
            "reasoning": {
                "suite": "reasoning",
                "sample_count": 2,
                "mean_score": 0.5,
                "pass_rate": 0.5,
                "elapsed_seconds": 20.0,
                "avg_seconds_per_sample": 10.0,
                "output_tokens": 1500,
                "output_tok_s": 75.0,
                "samples": [],
            }
        },
    }
    diff = compare_runs(bench, target)
    assert diff["speed_diff"]["overall"]["baseline_tg_tok_s"] == 50.0
    assert diff["speed_diff"]["overall"]["candidate_tg_tok_s"] == 75.0
    assert diff["speed_diff"]["overall"]["tg_delta_pct"] == 50.0


def _start_mock_answer_server(answer_text: str, model_name: str) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps({"object": "list", "data": [{"id": model_name}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length) if length else b""
            time.sleep(0.02)
            body = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": answer_text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def test_run_regression_suite_benchmark_role_offline(tmp_path: Path) -> None:
    r_task = reasoning_regression_task(tasks=["caesar_cipher"], per_task_limit=1, private_seed=12345)
    expected_answer = str(r_task.dataset[0].target)

    bench_server, bench_url = _start_mock_answer_server(
        f"<answer>{expected_answer}</answer>",
        "bench-ref-model",
    )
    try:
        profile = load_profile("smoke")
        profile.suites.coding.enabled = False
        profile.suites.agent.enabled = False
        profile.suites.writing.enabled = False
        profile.suites.reasoning.tasks = ["caesar_cipher"]
        profile.suites.reasoning.per_task_limit = 1

        env = EnvSettings(
            benchmark_base_url=bench_url,
            benchmark_api_key="secret-bench-key",
            benchmark_model="bench-ref-model",
            eval_private_seed=12345,
        )
        run_dir = run_regression_suite(
            profile=profile,
            env=env,
            tag="bench-smoke",
            runs_root=tmp_path,
            track_speed=True,
            monitor_gpu=True,  # Must be ignored for benchmark role
            model_role="benchmark",
        )
    finally:
        bench_server.shutdown()
        bench_server.server_close()

    summary = load_run_summary(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert summary["model_role"] == "benchmark"
    assert summary["target_model"] == "bench-ref-model"
    assert summary["overall_score"] == 1.0
    assert "hardware_telemetry" not in summary
    assert manifest["telemetry"]["monitor_gpu"] is False
    assert manifest["telemetry"]["prometheus_enabled"] is False
    assert "prometheus" not in summary["inference_metrics"]
    assert summary["inference_metrics"]["proxy"]["overall"]["weighted_tg_tok_s"] > 0.0
    assert "secret-bench-key" not in json.dumps(manifest)
    assert "secret-bench-key" not in json.dumps(summary)


def test_run_regression_suite_benchmark_requires_configuration(tmp_path: Path) -> None:
    profile = load_profile("smoke")
    env = EnvSettings(_env_file=None, target_base_url="http://127.0.0.1:8000/v1", target_model="local")
    with pytest.raises(ValueError, match="BENCHMARK_BASE_URL"):
        run_regression_suite(profile=profile, env=env, tag="missing", runs_root=tmp_path, model_role="benchmark")


def test_cli_compare_benchmark_mode_exits_zero_and_omits_hardware(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bench"
    target_dir = tmp_path / "target"
    bench_dir.mkdir()
    target_dir.mkdir()

    bench_summary = {
        "run_id": "bench_run",
        "tag": "bench",
        "model_role": "benchmark",
        "profile": "smoke",
        "target_model": "gpt-4o",
        "overall_score": 1.0,
        "total_elapsed_seconds": 10.0,
        "regression_threshold": -0.05,
        "suites": {
            "reasoning": {
                "suite": "reasoning",
                "sample_count": 1,
                "mean_score": 1.0,
                "pass_rate": 1.0,
                "elapsed_seconds": 10.0,
                "avg_seconds_per_sample": 10.0,
                "output_tokens": 400,
                "output_tok_s": 40.0,
                "samples": [{"id": "s1", "score": 1.0, "passed": True, "category": "logic", "explanation": "ok"}],
            }
        },
    }
    target_summary = json.loads(json.dumps(bench_summary))
    target_summary["run_id"] = "target_run"
    target_summary["model_role"] = "target"
    target_summary["target_model"] = "local-q4"
    target_summary["overall_score"] = 0.0
    target_summary["suites"]["reasoning"]["mean_score"] = 0.0
    target_summary["suites"]["reasoning"]["pass_rate"] = 0.0
    target_summary["suites"]["reasoning"]["output_tok_s"] = 80.0
    target_summary["suites"]["reasoning"]["samples"][0]["score"] = 0.0
    target_summary["suites"]["reasoning"]["samples"][0]["passed"] = False
    target_summary["hardware_telemetry"] = {
        "sample_count": 3,
        "gpus": [{"gpu_index": 0, "pci_bdf": "0c:00.0", "gpu_label": "LOCAL_GPU_ONLY"}],
    }

    (bench_dir / "summary.json").write_text(json.dumps(bench_summary), encoding="utf-8")
    (target_dir / "summary.json").write_text(json.dumps(target_summary), encoding="utf-8")

    runner = CliRunner()
    out_md = tmp_path / "bench_diff.md"
    result = runner.invoke(app, ["compare", str(bench_dir), str(target_dir), "-o", str(out_md)])
    assert result.exit_code == 0
    text = out_md.read_text(encoding="utf-8")
    assert "Target vs Benchmark Comparison Report" in text
    assert "Generation Speed Comparison" in text
    assert "LOCAL_GPU_ONLY" not in text
    assert "Hardware Telemetry" not in text


def test_cli_run_with_benchmark_end_to_end_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r_task = reasoning_regression_task(tasks=["caesar_cipher"], per_task_limit=1, private_seed=12345)
    expected_answer = str(r_task.dataset[0].target)

    target_srv, target_url = _start_mock_answer_server("<answer>WRONG</answer>", "local-q4")
    bench_srv, bench_url = _start_mock_answer_server(f"<answer>{expected_answer}</answer>", "cloud-bench")
    try:
        profile_path = tmp_path / "mini.yaml"
        profile_path.write_text(
            "profile: mini\n"
            "max_connections: 1\n"
            "temperature: 0.0\n"
            "max_tokens: 256\n"
            "timeout_seconds: 30\n"
            "regression_threshold: -0.05\n"
            "suites:\n"
            "  coding:\n"
            "    enabled: false\n"
            "  agent:\n"
            "    enabled: false\n"
            "  writing:\n"
            "    enabled: false\n"
            "  reasoning:\n"
            "    enabled: true\n"
            "    per_task_limit: 1\n"
            "    tasks:\n"
            "      - caesar_cipher\n",
            encoding="utf-8",
        )
        env = EnvSettings(
            target_base_url=target_url,
            target_api_key="local-dummy",
            target_model="local-q4",
            benchmark_base_url=bench_url,
            benchmark_api_key="bench-dummy",
            benchmark_model="cloud-bench",
            eval_private_seed=12345,
        )
        monkeypatch.setattr("eval_pack.cli.load_env_settings", lambda: env)
        monkeypatch.setattr("eval_pack.cli.load_profile", lambda _p: load_profile(str(profile_path), tmp_path))
        monkeypatch.setattr("eval_pack.runner.get_project_root", lambda: tmp_path)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["run", "--profile", str(profile_path), "--tag", "e2e-mini", "--with-benchmark"],
        )
        assert result.exit_code == 0, result.output

        run_dirs = sorted((tmp_path / "runs").iterdir())
        assert len(run_dirs) == 2
        target_runs = [d for d in run_dirs if not d.name.endswith("-benchmark")]
        bench_runs = [d for d in run_dirs if d.name.endswith("-benchmark")]
        assert len(target_runs) == 1
        assert len(bench_runs) == 1
        comp_file = target_runs[0] / "benchmark_comparison.md"
        assert comp_file.is_file()
        comp_text = comp_file.read_text(encoding="utf-8")
        assert "Target vs Benchmark Comparison Report" in comp_text
        assert "0.00%" in comp_text
        assert "100.00%" in comp_text
        assert "Generation Speed Comparison" in comp_text
    finally:
        target_srv.shutdown()
        target_srv.server_close()
        bench_srv.shutdown()
        bench_srv.server_close()
