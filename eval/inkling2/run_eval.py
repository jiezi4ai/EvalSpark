#!/usr/bin/env python3
"""Launch an Inkling-2-Mini deployment, warm it up, and run EvalSpark against it.

The deployment profiles reproduce the measured Phase 6.5/6.6 matrix in
``sandbox/inkling-2-mini-deployment`` (NativeFP4-Q8 + dflash2_ngram + K8V4 +
SWA Q8_0, Phase 6.5/6.6 switches configurable via INKLING2_ENABLE_P65_P66).

Examples
--------
# Full 76-task quality run on the best 64k single-user topology
python eval/inkling2/run_eval.py run --config 64k_np1 --profile inkling2_matrix_v3 --tag v3-64k-np1

# 13-task concurrent probe on 128k 4-slot topology
python eval/inkling2/run_eval.py run --config 128k_np4 --profile inkling2_probe_v3 --tag v3-128k-np4-p13

# Cloud reference model (run once and reuse)
python eval/inkling2/run_eval.py benchmark --profile inkling2_matrix_v3 --tag v3-benchmark-76
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INKLING_ROOT = Path(
    os.environ.get("INKLING2_ROOT", "/home/jiezi/Works/sandbox/inkling-2-mini-deployment")
).expanduser()
MODEL_DIR = Path(os.environ.get("INKLING2_MODEL_DIR", str(Path.home() / "Models"))).expanduser()
SERVER_BIN = Path(
    os.environ.get(
        "INKLING2_SERVER_BIN",
        str(INKLING_ROOT / "src/llama.cpp-inkling2-amd/build-hip-dual/bin/llama-server"),
    )
).expanduser()
MODEL = Path(
    os.environ.get(
        "INKLING2_MODEL",
        str(MODEL_DIR / "Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf"),
    )
).expanduser()
DRAFT_MODEL = Path(
    os.environ.get(
        "INKLING2_DRAFT_MODEL",
        str(MODEL_DIR / "Inkling-2-Mini/dflash2-Inkling-2-Mini-Q8_0.gguf"),
    )
).expanduser()
PORT = int(os.environ.get("INKLING2_PORT", "8080"))
LOG_ROOT = Path("/tmp/opencode/ink2eval")

DEFAULT_BUDGET_MSG = (
    "Enough thinking. Stop thinking now. Do not repeat prior reasoning. "
    "Output the complete final answer or call the next tool immediately."
)


@dataclass(frozen=True)
class Deployment:
    """One measured deployment topology from the Phase 7 concurrency matrix."""

    name: str
    ctx: int
    np: int
    hip_devices: str
    fast_layers: str | None
    ubatch: int
    ctx_checkpoints: int
    draft_device: str
    single_gpu: bool = False
    expected: str = "feasible"
    measured_decode_tps: float | None = None
    note: str = ""


DEPLOYMENTS: dict[str, Deployment] = {
    # 64k: single 7900 XT is the measured best single-user topology (132.47 t/s).
    "64k_np1": Deployment("64k_np1", 65536, 1, "1", None, 1024, 2, "ROCm0", True,
                          measured_decode_tps=132.47,
                          note="single 7900XT, no PCIe hop; MI50 idle"),
    "64k_np1_dual": Deployment("64k_np1_dual", 65536, 1, "0,1", "0-21,23", 1024, 2, "ROCm1",
                               measured_decode_tps=128.55,
                               note="dual-GPU reference for 64k np1"),
    "64k_np2": Deployment("64k_np2", 65536, 2, "0,1", "0-21,23", 512, 1, "ROCm1",
                          measured_decode_tps=94.15,
                          note="aggregate pure decode; 49.77 t/s per stream"),
    "64k_np4": Deployment("64k_np4", 65536, 4, "0,1", "0-20,23", 512, 1, "ROCm1",
                          measured_decode_tps=111.97,
                          note="aggregate pure decode; 30.18 t/s per stream"),
    # 128k
    "128k_np1": Deployment("128k_np1", 131072, 1, "0,1", "0-21,23", 1024, 2, "ROCm1",
                           measured_decode_tps=121.59),
    "128k_np2": Deployment("128k_np2", 131072, 2, "0,1", "0-19,23", 512, 1, "ROCm1",
                           measured_decode_tps=81.11),
    "128k_np4": Deployment("128k_np4", 131072, 4, "0,1", "0-19,23", 512, 1, "ROCm1",
                           measured_decode_tps=104.51),
    # 256k
    "256k_np1": Deployment("256k_np1", 262144, 1, "0,1", "0-19,23", 1024, 2, "ROCm1",
                           measured_decode_tps=101.01),
    "256k_np2": Deployment("256k_np2", 262144, 2, "0,1", "0-19,23", 512, 1, "ROCm1",
                           expected="oom", note="latest matrix: graph_reserve OOM on ROCm1"),
    "256k_np4": Deployment("256k_np4", 262144, 4, "0,1", "0-19,23", 512, 1, "ROCm1",
                           expected="oom", note="expected to fail like np2"),
}

P64_BASE_ENV = {
    "INKLING2_GLOBAL_KV_Q8": "k8v4",
    "INKLING2_IMPLICIT_CAUSAL_MASK": "1",
    "INKLING2_FAR_DECODE_MAX_Q": "8",
    "INKLING2_DFLASH_SWA_TAIL_ONLY": "1",
    "INKLING2_DFLASH2_ADAPTIVE": "1",
    "INKLING2_DFLASH2_CTX_AWARE": "1",
    "INKLING2_NGRAM_ISOLATE": "1",
    "INKLING2_NP_SYNC_DRAFT": "1",
    "INKLING2_NP_MAX_VERIFY_TOKENS": "32",
    "GGML_CUDA_INK2_MMA_FAR_MIN_Q": "4",
    "GGML_CUDA_INK2_MOE_F16": "16",
    "GGML_CUDA_INK2_MOE_F16_Q": "64",
    "GGML_CUDA_INK2_MOE_RPB": "4",
    "GGML_CUDA_INK2_MOE_LDS1_Q8": "1",
    "GGML_CUDA_INK2_MOE_MMVQ_SITU": "1",
    "GGML_CUDA_INK2_MOE_SITU_RPB": "2",
    "GGML_CUDA_INK2_MOE_SITU_MAX_B": "15",
    "GGML_CUDA_INK2_FA_GQA3_REG_MAX_Q": "16",
}

P65_P66_SWITCHES = (
    "INKLING2_DFLASH2_RLS",
    "INKLING2_NGRAM_COMPETE",
    "INKLING2_SERVER_CKPT_EQUAL",
    "INKLING2_SERVER_CKPT_PINNED",
    "GGML_CUDA_INK2_FWHT_DPP",
    "GGML_CUDA_INK2_FUSE_V2",
)

TOPOLOGY_VARS = (
    "INKLING2_OUTPUT_DEV",
    "INKLING2_GLOBAL_ATTN_FAST_DEV",
    "INKLING2_DRAFT_DEV",
    "INKLING2_64K_SINGLE_GPU",
)


def per_slot_context_length(dep: Deployment) -> int:
    """Compute per-slot context capacity matching llama-server (`n_ctx_slot = -c / np`)."""
    return max(1024, dep.ctx // max(1, dep.np))


def effective_ubatch(dep: Deployment, env_map: dict[str, str] | None = None) -> int:
    source = env_map if env_map is not None else os.environ
    raw = source.get("INKLING2_UBATCH", "").strip()
    return int(raw) if raw else dep.ubatch


def effective_ctx_checkpoints(dep: Deployment, env_map: dict[str, str] | None = None) -> int:
    source = env_map if env_map is not None else os.environ
    raw = source.get("INKLING2_CTX_CHECKPOINTS", "").strip()
    return int(raw) if raw else dep.ctx_checkpoints


def is_p66_enabled(env_map: dict[str, str] | None = None) -> bool:
    source = env_map if env_map is not None else os.environ
    val = source.get("INKLING2_ENABLE_P65_P66", "1").strip()
    return val != "0"


def build_env(dep: Deployment, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct server environment respecting P64/P66 toggle and explicit overrides."""
    env = dict(os.environ if base_env is None else base_env)
    for key in TOPOLOGY_VARS:
        env.pop(key, None)

    p66 = is_p66_enabled(env)
    p66_val = "1" if p66 else "0"
    env.update(P64_BASE_ENV)
    for key in P65_P66_SWITCHES:
        env[key] = p66_val

    # Multi-slot deployments keep SWA Q8_0 as VRAM guardrail even in P64 baseline mode
    # unless explicitly overridden by INKLING2_SWA_KV_Q8.
    swa_default = "1" if (p66 or dep.np >= 2) else "0"
    if not env.get("INKLING2_SWA_KV_Q8"):
        env["INKLING2_SWA_KV_Q8"] = swa_default

    env["HIP_VISIBLE_DEVICES"] = dep.hip_devices
    if dep.single_gpu:
        env.pop("INKLING2_FAST_DEV_LAYERS", None)
    else:
        fast_override = env.get("INKLING2_FAST_DEV_LAYERS", "").strip()
        env["INKLING2_FAST_DEV_LAYERS"] = fast_override or (dep.fast_layers or "")
        env["INKLING2_OUTPUT_DEV"] = "1"
        env["INKLING2_GLOBAL_ATTN_FAST_DEV"] = "1"
    return env


def build_server_cmd(dep: Deployment, env_map: dict[str, str] | None = None) -> list[str]:
    source = env_map if env_map is not None else os.environ
    temp = source.get("INKLING2_TEMP", "0.6")
    top_p = source.get("INKLING2_TOP_P", "1.0")
    top_k = source.get("INKLING2_TOP_K", "0")
    min_p = source.get("INKLING2_MIN_P", "0.0")
    effort = source.get("INKLING2_REASONING_EFFORT", "low")
    budget = source.get("INKLING2_REASONING_BUDGET", "8192")
    budget_msg = source.get("INKLING2_REASONING_BUDGET_MSG", DEFAULT_BUDGET_MSG)
    no_preserve = source.get("INKLING2_NO_REASONING_PRESERVE", "0").strip() == "1"

    cmd = [
        str(SERVER_BIN),
        "-m", str(MODEL),
        "-md", str(DRAFT_MODEL),
        "-ngld", "99",
        "-devd", dep.draft_device,
        "--spec-type", "ngram-mod,draft-dflash2",
        "--spec-ngram-mod-n-match", "12",
        "--spec-ngram-mod-n-min", "3",
        "--spec-ngram-mod-n-max", "7",
        "--spec-draft-sampling", "probabilistic",
        "--spec-draft-n-max", "7",
        "--spec-draft-n-ubatch", "64",
        "-ngl", "99",
        "-fa", "1",
        "-c", str(dep.ctx),
        "-b", "2048",
        "-ub", str(effective_ubatch(dep, source)),
        "-np", str(dep.np),
        "--ctx-checkpoints", str(effective_ctx_checkpoints(dep, source)),
        "--jinja",
        "--temp", temp,
        "--top-p", top_p,
        "--top-k", top_k,
        "--min-p", min_p,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--metrics",
    ]
    if no_preserve:
        cmd.append("--no-reasoning-preserve")
    if effort and effort != "default":
        cmd += ["--reasoning-effort", effort]
    if budget != "-1":
        cmd += [
            "--reasoning-budget",
            budget,
            "--reasoning-budget-message",
            budget_msg,
        ]
    return cmd


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_health(proc: subprocess.Popen, log_path: Path, timeout_s: int = 300) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as resp:
                if resp.status == 200 and b"ok" in resp.read():
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1.0)
    return False


def warmup_server(port: int = PORT) -> bool:
    """Run short + ~1k token warmup requests to eliminate per-process first-inference drift."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    prompts = [
        "Reply with OK.",
        ("Warmup context line for cache and kernel initialization.\n" * 90) + "Reply with OK.",
    ]
    for prompt in prompts:
        payload = json.dumps({
            "model": "inkling2",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 32,
            "temperature": 0.6,
            "seed": 42,
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status != 200:
                    return False
                _ = resp.read()
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: warmup request failed: {exc}", file=sys.stderr)
            return False
    return True


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def tail(path: Path, lines: int = 40) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def find_run_dir(tag: str, started_at: float) -> Path | None:
    runs = PROJECT_ROOT / "runs"
    candidates = sorted(runs.glob(f"*_{tag}*"), key=lambda p: p.stat().st_mtime)
    for candidate in reversed(candidates):
        if candidate.is_dir() and candidate.stat().st_mtime >= started_at - 5:
            return candidate
    return candidates[-1] if candidates else None


def eval_binary() -> str:
    local = PROJECT_ROOT / ".venv" / "bin" / "eval-pack"
    return str(local) if local.is_file() else "eval-pack"


def _deployment_record(dep: Deployment, *, warmup_ok: bool) -> dict[str, object]:
    p66 = is_p66_enabled()
    phase_label = "6.5/6.6 full stack (P66=1)" if p66 else "6.4 verified baseline (P66=0)"
    return {
        "deployment": asdict(dep),
        "n_ctx_slot": per_slot_context_length(dep),
        "effective_ubatch": effective_ubatch(dep),
        "effective_ctx_checkpoints": effective_ctx_checkpoints(dep),
        "p65_p66_enabled": p66,
        "warmup_ok": warmup_ok,
        "server_cmd": build_server_cmd(dep),
        "hip_visible_devices": dep.hip_devices,
        "phase": phase_label,
        "config_source": "sandbox/inkling-2-mini-deployment Phase 7 matrix",
    }


def _archive_startup_failure(dep: Deployment, tag: str, stamp: str, server_log: Path) -> Path:
    fail_dir = PROJECT_ROOT / "runs" / f"{stamp}_{tag}_startup_failed"
    fail_dir.mkdir(parents=True, exist_ok=True)
    if server_log.is_file():
        shutil.copy2(server_log, fail_dir / "server.log")
    (fail_dir / "deployment.json").write_text(
        json.dumps(_deployment_record(dep, warmup_ok=False), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (fail_dir / "oom_probe.json").write_text(
        json.dumps(
            {
                "tag": tag,
                "status": "startup_failed",
                "n_ctx_slot": per_slot_context_length(dep),
                "log_tail": tail(server_log, lines=40),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return fail_dir


def run_eval(
    *,
    dep: Deployment | None,
    profile: str,
    tag: str,
    only: str | None,
    max_connections: int,
    role: str,
    dry_run: bool,
) -> int:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if dep is not None and not dry_run and port_in_use(PORT):
        print(f"ERROR: port {PORT} is already in use; refusing to start a second server.", file=sys.stderr)
        return 2

    ctx_len = per_slot_context_length(dep) if dep is not None else 65536
    cmd = [
        eval_binary(), "run",
        "--profile", profile,
        "--tag", tag,
        "--max-connections", str(max_connections),
        "--context-length", str(ctx_len),
        "--track-speed",
        "--role", role,
    ]
    if role != "benchmark":
        cmd += ["--monitor-gpu", "--gpu-poll-interval", "0.5"]
    if only:
        cmd += ["--only", only]

    if dry_run:
        if dep is not None:
            p66 = is_p66_enabled()
            print(
                f"=== deployment {dep.name}: ctx={dep.ctx} np={dep.np} n_ctx_slot={ctx_len} "
                f"hip={dep.hip_devices} fast={dep.fast_layers} ub={effective_ubatch(dep)} "
                f"p66={int(p66)} ===",
                flush=True,
            )
            print("server:", " ".join(build_server_cmd(dep)), flush=True)
        print("eval:", " ".join(cmd), flush=True)
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    server_log = LOG_ROOT / f"server_{stamp}_{tag}.log"
    proc: subprocess.Popen | None = None
    started_at = time.time()
    warmup_ok = False

    try:
        if dep is not None:
            p66 = is_p66_enabled()
            print(
                f"=== deployment {dep.name}: ctx={dep.ctx} np={dep.np} n_ctx_slot={ctx_len} "
                f"hip={dep.hip_devices} fast={dep.fast_layers} ub={effective_ubatch(dep)} "
                f"p66={int(p66)} ===",
                flush=True,
            )
            cmdline = build_server_cmd(dep)
            print("server:", " ".join(cmdline), flush=True)
            with server_log.open("w", encoding="utf-8") as handle:
                proc = subprocess.Popen(
                    cmdline,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    env=build_env(dep),
                    start_new_session=True,
                )
            t0 = time.monotonic()
            if not wait_health(proc, server_log, timeout_s=300):
                fail_dir = _archive_startup_failure(dep, tag, stamp, server_log)
                print(
                    f"ERROR: server failed to become healthy (archived to {fail_dir}).\n{tail(server_log)}",
                    file=sys.stderr,
                )
                return 3
            print(f"server healthy after {time.monotonic() - t0:.1f}s", flush=True)
            warmup_ok = warmup_server(PORT)
            print(f"server warmup ok={warmup_ok}", flush=True)

        print("eval:", " ".join(cmd), flush=True)
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
        run_dir = find_run_dir(tag, started_at)
        if run_dir is not None and dep is not None:
            shutil.copy2(server_log, run_dir / "server.log")
            (run_dir / "deployment.json").write_text(
                json.dumps(_deployment_record(dep, warmup_ok=warmup_ok), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return result.returncode
    finally:
        if proc is not None:
            stop_server(proc)
            print("server stopped", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    run_p = sub.add_parser("run", help="start a local deployment and evaluate it")
    run_p.add_argument("--config", required=True, choices=sorted(DEPLOYMENTS))
    run_p.add_argument("--profile", default="inkling2_matrix_v3")
    run_p.add_argument("--tag", required=True)
    run_p.add_argument("--only", default=None)
    run_p.add_argument("--max-connections", type=int, default=None)
    run_p.add_argument("--dry-run", action="store_true")

    bench_p = sub.add_parser("benchmark", help="evaluate the configured cloud benchmark model")
    bench_p.add_argument("--profile", default="inkling2_matrix_v3")
    bench_p.add_argument("--tag", required=True)
    bench_p.add_argument("--only", default=None)
    bench_p.add_argument("--max-connections", type=int, default=4)
    bench_p.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.mode == "run":
        dep = DEPLOYMENTS[args.config]
        mc = args.max_connections if args.max_connections is not None else dep.np
        return run_eval(
            dep=dep, profile=args.profile, tag=args.tag, only=args.only,
            max_connections=mc, role="target", dry_run=args.dry_run,
        )
    return run_eval(
        dep=None, profile=args.profile, tag=args.tag, only=args.only,
        max_connections=args.max_connections, role="benchmark", dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
