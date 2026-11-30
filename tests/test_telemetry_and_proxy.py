"""Offline unit tests for speed proxy, Prometheus scraper, GPU telemetry, and reporting."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from eval_pack.report import (
    compare_runs,
    render_diff_markdown,
    render_single_run_markdown,
)
from eval_pack.telemetry.gpu_monitor import (
    GpuTelemetryMonitor,
    discover_amd_gpus,
)
from eval_pack.telemetry.metrics_scraper import (
    compute_prometheus_delta,
    derive_metrics_url,
    parse_prometheus_metrics,
)
from eval_pack.telemetry.speed_proxy import LocalSpeedProxy
from eval_pack.thinking import parse_thinking_output


def test_speed_proxy_captures_json_and_sse_timings_without_leaking_secrets(tmp_path: Path) -> None:
    seen_auth_headers: list[str] = []

    class _MockUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            seen_auth_headers.append(self.headers.get("Authorization", ""))

            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"content": "Hello "}}]},
                    {
                        "choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                        "timings": {
                            "prompt_n": 100,
                            "prompt_ms": 50.0,
                            "prompt_per_second": 2000.0,
                            "predicted_n": 50,
                            "predicted_ms": 500.0,
                            "predicted_per_second": 100.0,
                            "cache_n": 20,
                            "draft_n": 40,
                            "draft_n_accepted": 30,
                        },
                    },
                ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            resp_body = json.dumps(
                {
                    "id": "chatcmpl-1",
                    "choices": [{"message": {"role": "assistant", "content": "42"}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 40},
                    "timings": {
                        "prompt_n": 200,
                        "prompt_ms": 100.0,
                        "prompt_per_second": 2000.0,
                        "predicted_n": 40,
                        "predicted_ms": 500.0,
                        "predicted_per_second": 80.0,
                        "cache_n": 0,
                        "draft_n": 30,
                        "draft_n_accepted": 15,
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    timings_file = tmp_path / "timings.jsonl"
    try:
        upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}/v1"
        with LocalSpeedProxy(upstream_url, timings_path=timings_file) as proxy:
            proxy.set_active_suite("coding")
            with httpx.Client(timeout=5.0) as client:
                r1 = client.post(
                    f"{proxy.base_url}/chat/completions",
                    headers={"Authorization": "Bearer secret-token-xyz"},
                    json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r1.status_code == 200
                assert r1.json()["choices"][0]["message"]["content"] == "42"

                proxy.set_active_suite("reasoning")
                r2 = client.post(
                    f"{proxy.base_url}/chat/completions",
                    headers={"Authorization": "Bearer secret-token-xyz"},
                    json={"model": "test-model", "stream": True, "messages": []},
                )
                assert r2.status_code == 200
                assert "Hello " in r2.text

            summary = proxy.stop()
    finally:
        upstream.shutdown()
        upstream.server_close()
        up_thread.join(timeout=3.0)

    assert seen_auth_headers == ["Bearer secret-token-xyz", "Bearer secret-token-xyz"]
    timings_raw = timings_file.read_text(encoding="utf-8")
    assert "secret-token-xyz" not in timings_raw
    lines = [json.loads(ln) for ln in timings_raw.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0]["suite"] == "coding"
    assert lines[1]["suite"] == "reasoning"
    assert lines[1]["streamed"] is True

    overall = summary["overall"]
    assert overall["request_count"] == 2
    assert overall["prompt_tokens"] == 300
    assert overall["generated_tokens"] == 90
    assert overall["weighted_pp_tok_s"] == 2000.0
    assert overall["weighted_tg_tok_s"] == 90.0
    # (15 + 30) / (30 + 40) = 45/70 -> 64.29%
    assert overall["spec_accept_rate_pct"] == 64.29


def test_prometheus_metrics_parser_and_delta() -> None:
    assert derive_metrics_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/metrics"
    assert derive_metrics_url("http://127.0.0.1:8080/v1", "http://127.0.0.1:9000/m/") == "http://127.0.0.1:9000/m"

    sample_before = """
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 100
llamacpp:prompt_seconds_total 0.10
llamacpp:tokens_predicted_total 50
llamacpp:tokens_predicted_seconds_total 1.00
llamacpp:spec_decode_num_draft_tokens_total 40
llamacpp:spec_decode_num_accepted_tokens_total 20
llamacpp:spec_decode_num_drafts_total 10
"""
    sample_after = """
llamacpp:prompt_tokens_total 1100
llamacpp:prompt_seconds_total 0.60
llamacpp:tokens_predicted_total 250
llamacpp:tokens_predicted_seconds_total 3.00
llamacpp:spec_decode_num_draft_tokens_total 240
llamacpp:spec_decode_num_accepted_tokens_total 170
llamacpp:spec_decode_num_drafts_total 50
"""
    b = parse_prometheus_metrics(sample_before)
    a = parse_prometheus_metrics(sample_after)
    delta = compute_prometheus_delta(b, a)
    assert delta is not None
    assert delta["prompt_tokens"] == 1000
    assert delta["pp_tok_s"] == 2000.0
    assert delta["predicted_tokens"] == 200
    assert delta["tg_tok_s"] == 100.0
    assert delta["spec_accept_rate_pct"] == 75.0
    assert delta["avg_accepted_per_draft"] == 3.75


def test_gpu_monitor_discovers_simulated_amd_sysfs_and_summarizes(tmp_path: Path) -> None:
    drm_root = tmp_path / "drm"
    # Create simulated PCI device targets for deterministic sorting
    pci0 = tmp_path / "pci" / "0000:0c:00.0"
    pci1 = tmp_path / "pci" / "0000:0f:00.0"
    (pci0 / "hwmon" / "hwmon2").mkdir(parents=True)
    (pci1 / "hwmon" / "hwmon3").mkdir(parents=True)

    # Card 1 -> MI50 (32 GiB, power1_input)
    (pci0 / "vendor").write_text("0x1002\n", encoding="utf-8")
    (pci0 / "mem_info_vram_total").write_text(str(32 * 1024**3), encoding="utf-8")
    (pci0 / "mem_info_vram_used").write_text(str(2 * 1024**3), encoding="utf-8")
    (pci0 / "gpu_busy_percent").write_text("25\n", encoding="utf-8")
    (pci0 / "hwmon" / "hwmon2" / "temp1_input").write_text("45000\n", encoding="utf-8")
    (pci0 / "hwmon" / "hwmon2" / "temp2_input").write_text("58000\n", encoding="utf-8")
    (pci0 / "hwmon" / "hwmon2" / "temp3_input").write_text("52000\n", encoding="utf-8")
    (pci0 / "hwmon" / "hwmon2" / "power1_input").write_text("85000000\n", encoding="utf-8")

    # Card 2 -> 7900 XT (20 GiB, power1_average)
    (pci1 / "vendor").write_text("0x1002\n", encoding="utf-8")
    (pci1 / "mem_info_vram_total").write_text(str(20 * 1024**3), encoding="utf-8")
    (pci1 / "mem_info_vram_used").write_text(str(18 * 1024**3), encoding="utf-8")
    (pci1 / "gpu_busy_percent").write_text("92\n", encoding="utf-8")
    (pci1 / "hwmon" / "hwmon3" / "temp1_input").write_text("51000\n", encoding="utf-8")
    (pci1 / "hwmon" / "hwmon3" / "temp2_input").write_text("72000\n", encoding="utf-8")
    (pci1 / "hwmon" / "hwmon3" / "temp3_input").write_text("78000\n", encoding="utf-8")
    (pci1 / "hwmon" / "hwmon3" / "power1_average").write_text("245000000\n", encoding="utf-8")

    drm_root.mkdir()
    (drm_root / "card1").mkdir()
    (drm_root / "card1" / "device").symlink_to(pci0)
    (drm_root / "card2").mkdir()
    (drm_root / "card2" / "device").symlink_to(pci1)

    devices = discover_amd_gpus(drm_root)
    assert len(devices) == 2
    assert devices[0].pci_bdf == "0c:00.0"
    assert devices[1].pci_bdf == "0f:00.0"

    csv_path = tmp_path / "hardware_telemetry.csv"
    with GpuTelemetryMonitor(csv_path=csv_path, poll_interval_seconds=0.2, drm_root=drm_root) as mon:
        mon.set_active_suite("coding")
        time.sleep(0.3)
        summary = mon.stop()

    assert csv_path.is_file()
    assert summary["sample_count"] >= 2
    g0, g1 = summary["gpus"]
    assert g0["power_w"]["max"] == 85.0
    assert g0["temp_junc_c"]["max"] == 58.0
    assert g1["vram_used_gib"]["max"] == 18.0
    assert g1["vram_util_pct"]["max"] == 90.0
    assert g1["gpu_util_pct"]["avg"] == 92.0
    assert "coding" in summary["suites"]


def test_thinking_truncation_detected_for_reasoning_content_only() -> None:
    parsed = parse_thinking_output("", reasoning_content="Still computing step 9...")
    assert parsed.truncated_thinking is True
    assert parsed.thinking_chars > 0
    assert parsed.final_chars == 0


def test_report_renders_and_compares_speed_and_hardware_telemetry() -> None:
    def _build_run(run_id: str, pp: float, tg: float, vram: float, junc: float) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "tag": run_id,
            "profile": "smoke",
            "target_model": "test-model",
            "overall_score": 0.9,
            "total_elapsed_seconds": 30.0,
            "regression_threshold": -0.05,
            "suites": {
                "coding": {
                    "suite": "coding",
                    "sample_count": 1,
                    "mean_score": 0.9,
                    "pass_rate": 1.0,
                    "elapsed_seconds": 30.0,
                    "avg_seconds_per_sample": 30.0,
                    "truncated_thinking_count": 0,
                    "truncated_thinking_rate": 0.0,
                    "samples": [
                        {"id": "c1", "score": 0.9, "passed": True, "category": "coding", "explanation": "ok"}
                    ],
                }
            },
            "inference_metrics": {
                "proxy": {
                    "overall": {
                        "request_count": 2,
                        "prompt_tokens": 500,
                        "generated_tokens": 200,
                        "cache_hit_tokens": 50,
                        "weighted_pp_tok_s": pp,
                        "weighted_tg_tok_s": tg,
                        "pp_tok_s": {"mean": pp, "p50": pp, "p95": pp},
                        "tg_tok_s": {"mean": tg, "p50": tg, "p95": tg},
                        "spec_accept_rate_pct": 62.5,
                    },
                    "suites": {
                        "coding": {
                            "request_count": 2,
                            "prompt_tokens": 500,
                            "generated_tokens": 200,
                            "cache_hit_tokens": 50,
                            "weighted_pp_tok_s": pp,
                            "weighted_tg_tok_s": tg,
                            "pp_tok_s": {"mean": pp, "p50": pp, "p95": pp},
                            "tg_tok_s": {"mean": tg, "p50": tg, "p95": tg},
                            "spec_accept_rate_pct": 62.5,
                        }
                    },
                },
                "prometheus": {
                    "overall": {
                        "prompt_tokens": 500,
                        "prompt_seconds": 0.25,
                        "pp_tok_s": pp,
                        "predicted_tokens": 200,
                        "predicted_seconds": 2.0,
                        "tg_tok_s": tg,
                        "draft_tokens": 160,
                        "accepted_tokens": 100,
                        "spec_accept_rate_pct": 62.5,
                        "avg_accepted_per_draft": 2.5,
                    }
                },
            },
            "hardware_telemetry": {
                "sample_count": 10,
                "gpus": [
                    {
                        "gpu_index": 1,
                        "pci_bdf": "0f:00.0",
                        "gpu_label": "AMD-20G (0f:00.0)",
                        "vram_total_gib": 20.0,
                        "vram_used_gib": {"max": vram, "avg": vram},
                        "vram_util_pct": {"max": 90.0, "avg": 85.0},
                        "temp_edge_c": {"avg": 50.0, "max": 55.0},
                        "temp_junc_c": {"avg": 65.0, "max": junc},
                        "temp_mem_c": {"avg": 70.0, "max": 76.0},
                        "power_w": {"avg": 210.0, "max": 280.0},
                        "gpu_util_pct": {"avg": 82.0, "p95": 98.0, "max": 100.0},
                    }
                ],
                "suites": {},
            },
        }

    base = _build_run("run_base", pp=1500.0, tg=80.0, vram=18.5, junc=74.0)
    cand = _build_run("run_cand", pp=1800.0, tg=100.0, vram=18.0, junc=70.0)

    single_md = render_single_run_markdown(cand)
    assert "Inference Speed & Speculative Decoding" in single_md
    assert "Hardware Telemetry (GPU & Thermal)" in single_md
    assert "AMD-20G (0f:00.0)" in single_md

    diff = compare_runs(base, cand)
    assert diff["speed_diff"]["overall"]["tg_delta_pct"] == 25.0
    assert diff["hardware_diff"][0]["vram_peak_delta_gib"] == -0.5

    diff_md = render_diff_markdown(diff)
    assert "Inference Speed Diff" in diff_md
    assert "Hardware Telemetry Diff" in diff_md
    assert "+25.0%" in diff_md
