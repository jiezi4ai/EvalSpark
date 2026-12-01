#!/usr/bin/env python3
"""Single-round long-context Needle probe for the locked V3.2 6-cell matrix.

Reuses deployment definitions from ``eval/inkling2/run_eval.py`` and hardware/Prometheus
telemetry from ``eval_pack.telemetry``. Measures:
- Exact per-slot depth sizing via llama-server ``/tokenize`` (25%, 50%, 75%, 90% of n_ctx_slot)
- Concurrent ``np``-slot loading when ``np >= 2``
- SSE streaming TTFT (``ttft_ms``), ``pp``, per-stream ``tg``, aggregate ``tg``, spec accept rate
- Slot context overflow checks (``prompt_n + pred_n >= n_ctx_slot - 16``)
- AMD sysfs GPU telemetry (temp_junc, temp_mem, power, GPU util, VRAM GiB & util %)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "eval" / "inkling2"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import run_eval as re_mod  # noqa: E402
from eval_pack.telemetry.gpu_monitor import GpuTelemetryMonitor  # noqa: E402
from eval_pack.telemetry.metrics_scraper import (  # noqa: E402
    compute_prometheus_delta,
    derive_metrics_url,
    scrape_prometheus_metrics,
)
from eval_pack.telemetry.speed_proxy import _merge_interval_seconds  # noqa: E402

V3_LOCKED_CONFIGS = ("64k_np1", "64k_np2", "128k_np1", "128k_np2", "128k_np4", "256k_np1")
DEPTH_FRACTIONS = (0.25, 0.50, 0.75, 0.90)
NEEDLE_MARKERS = (
    ("ALPHA", "COBALT-1094-VORTEX", "early_init"),
    ("BETA", "QUARTZ-5528-MERIDIAN", "mid_scheduler"),
    ("GAMMA", "AMBER-9317-SOLSTICE", "late_sampler"),
    ("DELTA", "ONYX-7741-HORIZON", "tail_verifier"),
)


def load_code_haystack(source_root: Path, min_chars: int = 1_200_000) -> str:
    """Build a realistic code/docs haystack from the sandbox repository or synthetic fallback."""
    candidates = sorted(
        glob.glob(str(source_root / "src" / "llama.cpp-inkling2-amd" / "src" / "*.cpp"))
        + glob.glob(str(source_root / "src" / "llama.cpp-inkling2-amd" / "src" / "models" / "*.cpp"))
        + glob.glob(str(source_root / "src" / "llama.cpp-inkling2-amd" / "common" / "*.cpp"))
        + glob.glob(str(source_root / "docs" / "**" / "*.md"), recursive=True)
    )
    parts: list[str] = []
    total = 0
    for path_str in candidates:
        p = Path(path_str)
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        chunk = f"\n// ===== FILE: {p.name} =====\n{txt}\n"
        parts.append(chunk)
        total += len(chunk)
        if total >= min_chars:
            break

    if total < min_chars:
        seed_block = "".join(parts) if parts else (
            "// Synthetic systems module for long-context KV cache verification.\n"
            "struct kv_ring_slot { int slot_id; int n_ctx; int n_past; bool active; };\n"
        )
        while total < min_chars:
            parts.append(f"\n// ===== REPEAT_SEGMENT_{len(parts)} =====\n{seed_block}")
            total += len(parts[-1])
    return "".join(parts)


def count_tokens_via_server(text: str, port: int = re_mod.PORT) -> int:
    """Count tokens using llama-server `/tokenize`, falling back to ~3.4 chars/token."""
    payload = json.dumps({"content": text, "add_special": False}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
    except Exception:  # noqa: BLE001
        pass
    return max(1, int(len(text) / 3.4))


def build_needle_prompt(
    haystack: str,
    target_tokens: int,
    depth_fraction: float,
    marker_idx: int,
    token_counter_fn: Any = None,
) -> tuple[str, str]:
    """Construct a needle-in-haystack prompt calibrated to ``target_tokens``."""
    label, code, module = NEEDLE_MARKERS[marker_idx % len(NEEDLE_MARKERS)]
    needle = f"\n// [AUDIT_MARKER_{label}: code={code}, module={module}]\n"

    # Initial character estimate (~3.5 chars/token), refined once via token counter if available.
    char_budget = max(1024, int(target_tokens * 3.5))
    if len(haystack) < char_budget:
        repeats = (char_budget // max(1, len(haystack))) + 1
        haystack = haystack * repeats

    if token_counter_fn is not None:
        sample = haystack[:char_budget]
        tok_est = max(1, int(token_counter_fn(sample)))
        ratio = char_budget / tok_est
        char_budget = max(1024, int(target_tokens * ratio))
        if len(haystack) < char_budget:
            repeats = (char_budget // max(1, len(haystack))) + 1
            haystack = haystack * repeats

    body = haystack[:char_budget]
    insert_at = max(0, min(len(body), int(len(body) * depth_fraction)))
    doc = body[:insert_at] + needle + body[insert_at:]
    question = (
        f"\n\nFind `[AUDIT_MARKER_{label}: ...]` in the source code above. "
        f"Reply with ONLY the exact `code=...` value (e.g. `{code}` format)."
    )
    prompt = doc + question

    # Verify and trim if the actual tokenized prompt exceeds target_tokens.
    if token_counter_fn is not None:
        for _ in range(4):
            actual_tok = int(token_counter_fn(prompt))
            if actual_tok <= target_tokens:
                break
            excess_ratio = target_tokens / max(1, actual_tok)
            char_budget = max(1024, int(len(body) * excess_ratio * 0.98))
            body = haystack[:char_budget]
            insert_at = max(0, min(len(body), int(len(body) * depth_fraction)))
            doc = body[:insert_at] + needle + body[insert_at:]
            prompt = doc + question

    return prompt, code


def stream_chat_probe(
    *,
    port: int,
    prompt: str,
    expected_code: str,
    slot_idx: int,
    depth_fraction: float,
    n_ctx_slot: int,
    max_tokens: int = 512,
    timeout_s: int = 1200,
) -> dict[str, Any]:
    """Execute one SSE streaming request and measure TTFT, pp, tg, accept, hit, and overflow."""
    payload = json.dumps({
        "model": "inkling2",
        "messages": [
            {"role": "system", "content": "You are a precise systems auditor. Answer concisely."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "seed": 42 + slot_idx,
        "cache_prompt": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first_tok_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    finish_reason: str | None = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            try:
                chunk = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and first_tok_t is None:
                    first_tok_t = time.monotonic()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)

    end_t = time.monotonic()
    wall_s = end_t - t0
    ttft_ms = round(((first_tok_t - t0) * 1000.0), 2) if first_tok_t is not None else 0.0
    final_text = "".join(content_parts).strip()
    reasoning_text = "".join(reasoning_parts).strip()

    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    pp = float(timings.get("prompt_per_second") or (prompt_n / (prompt_ms / 1000.0) if prompt_ms > 0 else 0.0))
    tg = float(timings.get("predicted_per_second") or (pred_n / (pred_ms / 1000.0) if pred_ms > 0 else 0.0))
    draft_n = int(timings.get("draft_n") or 0)
    draft_acc = int(timings.get("draft_n_accepted") or 0)
    overflow = (prompt_n + pred_n) >= (n_ctx_slot - 16)
    hit = expected_code in final_text

    return {
        "slot_idx": slot_idx,
        "depth_fraction": depth_fraction,
        "expected_code": expected_code,
        "hit": hit,
        "finish_reason": finish_reason,
        "context_overflow": overflow,
        "prompt_n": prompt_n,
        "pred_n": pred_n,
        "prompt_ms": round(prompt_ms, 2),
        "pred_ms": round(pred_ms, 2),
        "ttft_ms": ttft_ms,
        "wall_seconds": round(wall_s, 3),
        "pp_tok_s": round(pp, 2),
        "tg_tok_s": round(tg, 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "spec_accept_rate_pct": round(100.0 * draft_acc / draft_n, 2) if draft_n > 0 else None,
        "final_chars": len(final_text),
        "reasoning_chars": len(reasoning_text),
        "_start_t": t0,
        "_end_t": end_t,
    }


def run_needle_for_config(
    config_name: str,
    *,
    tag_prefix: str = "v3-needle",
    max_tokens: int = 512,
    dry_run: bool = False,
) -> int:
    dep = re_mod.DEPLOYMENTS[config_name]
    n_ctx_slot = re_mod.per_slot_context_length(dep)
    tag = f"{tag_prefix}-{config_name}"

    # Reserve margin for system prompt, question, reasoning + 512 response tokens.
    max_fill_tokens = max(2048, n_ctx_slot - 2048)
    target_fill_tokens = min(230_000, max_fill_tokens) if n_ctx_slot >= 262_144 else max_fill_tokens

    if dry_run:
        print(
            f"[dry-run] needle config={config_name} ctx={dep.ctx} np={dep.np} "
            f"n_ctx_slot={n_ctx_slot} target_fill={target_fill_tokens} depths={DEPTH_FRACTIONS}"
        )
        return 0

    if re_mod.port_in_use(re_mod.PORT):
        print(f"ERROR: port {re_mod.PORT} already in use.", file=sys.stderr)
        return 2

    re_mod.LOG_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = re_mod.PROJECT_ROOT / "runs" / f"{stamp}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    server_log = re_mod.LOG_ROOT / f"server_{stamp}_{tag}.log"

    haystack = load_code_haystack(re_mod.INKLING_ROOT, min_chars=max(1_200_000, target_fill_tokens * 4))
    proc: subprocess.Popen | None = None
    gpu_mon = GpuTelemetryMonitor(
        csv_path=run_dir / "hardware_telemetry.csv",
        poll_interval_seconds=0.5,
    )
    gpu_mon.start()
    metrics_url = derive_metrics_url(f"http://127.0.0.1:{re_mod.PORT}/v1")
    prom_start: dict[str, float] | None = None
    prom_end: dict[str, float] | None = None
    warmup_ok = False

    try:
        cmdline = re_mod.build_server_cmd(dep)
        with server_log.open("w", encoding="utf-8") as handle:
            proc = subprocess.Popen(
                cmdline,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=re_mod.build_env(dep),
                start_new_session=True,
            )
        if not re_mod.wait_health(proc, server_log, timeout_s=300):
            shutil.copy2(server_log, run_dir / "server.log")
            print(f"ERROR: server failed health check for {config_name}.", file=sys.stderr)
            return 3
        warmup_ok = re_mod.warmup_server(re_mod.PORT)
        prom_start = scrape_prometheus_metrics(metrics_url)

        depth_results: list[dict[str, Any]] = []
        for idx, depth in enumerate(DEPTH_FRACTIONS):
            gpu_mon.set_active_suite(f"needle_{int(depth * 100)}")
            prompts_and_codes = [
                build_needle_prompt(
                    haystack,
                    target_fill_tokens,
                    depth,
                    idx + slot_i,
                    token_counter_fn=lambda txt: count_tokens_via_server(txt, re_mod.PORT),
                )
                for slot_i in range(dep.np)
            ]

            with concurrent.futures.ThreadPoolExecutor(max_workers=dep.np) as pool:
                futures = [
                    pool.submit(
                        stream_chat_probe,
                        port=re_mod.PORT,
                        prompt=p,
                        expected_code=code,
                        slot_idx=slot_i,
                        depth_fraction=depth,
                        n_ctx_slot=n_ctx_slot,
                        max_tokens=max_tokens,
                    )
                    for slot_i, (p, code) in enumerate(prompts_and_codes)
                ]
                slot_runs = [f.result() for f in futures]

            decode_intervals = [
                (
                    max(r["_start_t"], r["_end_t"] - (r["pred_ms"] / 1000.0 if r["pred_ms"] > 0 else r["wall_seconds"])),
                    r["_end_t"],
                )
                for r in slot_runs
            ]
            union_decode_s = _merge_interval_seconds(decode_intervals)
            total_pred = sum(r["pred_n"] for r in slot_runs)
            agg_tg = round(total_pred / union_decode_s, 2) if union_decode_s > 0 else 0.0
            for r in slot_runs:
                r.pop("_start_t", None)
                r.pop("_end_t", None)

            depth_results.append({
                "depth_fraction": depth,
                "concurrency": dep.np,
                "hits": sum(1 for r in slot_runs if r["hit"]),
                "total": len(slot_runs),
                "overflows": sum(1 for r in slot_runs if r["context_overflow"]),
                "aggregate_tg_tok_s": agg_tg,
                "avg_slot_tg_tok_s": round(sum(r["tg_tok_s"] for r in slot_runs) / len(slot_runs), 2),
                "avg_pp_tok_s": round(sum(r["pp_tok_s"] for r in slot_runs) / len(slot_runs), 2),
                "avg_ttft_ms": round(sum(r["ttft_ms"] for r in slot_runs) / len(slot_runs), 2),
                "slots": slot_runs,
            })

        prom_end = scrape_prometheus_metrics(metrics_url)
    finally:
        gpu_summary = gpu_mon.stop()
        if proc is not None:
            re_mod.stop_server(proc)
        if server_log.is_file():
            shutil.copy2(server_log, run_dir / "server.log")

    total_hits = sum(d["hits"] for d in depth_results)
    total_probes = sum(d["total"] for d in depth_results)
    total_overflows = sum(d["overflows"] for d in depth_results)
    payload = {
        "tag": tag,
        "config": config_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "deployment": re_mod._deployment_record(dep, warmup_ok=warmup_ok),
        "n_ctx_slot": n_ctx_slot,
        "target_fill_tokens": target_fill_tokens,
        "hit_count": total_hits,
        "probe_count": total_probes,
        "hit_rate": round(total_hits / max(1, total_probes), 4),
        "overflow_count": total_overflows,
        "depths": depth_results,
        "prometheus_delta": compute_prometheus_delta(prom_start, prom_end),
        "hardware_telemetry": gpu_summary,
    }
    (run_dir / "needle_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"needle {config_name}: hits={total_hits}/{total_probes} overflows={total_overflows} "
        f"saved={run_dir}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=list(V3_LOCKED_CONFIGS), default=None)
    parser.add_argument("--all-v3", action="store_true", help="Run all 6 locked V3.2 configs once")
    parser.add_argument("--tag-prefix", default="v3-needle")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.config and not args.all_v3:
        parser.error("Specify --config <name> or --all-v3")

    targets = list(V3_LOCKED_CONFIGS) if args.all_v3 else [args.config]
    for cfg in targets:
        rc = run_needle_for_config(
            cfg,
            tag_prefix=args.tag_prefix,
            max_tokens=args.max_tokens,
            dry_run=args.dry_run,
        )
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
