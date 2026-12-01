#!/usr/bin/env bash
# Run the complete Inkling-2-Mini × EvalSpark evaluation sequentially.
# Safe to re-run: completed tags (summary.json present) are skipped.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
LOG_DIR="${LOG_DIR:-/tmp/opencode/ink2eval}"
mkdir -p "$LOG_DIR"

# Ensure no stale llama-server from an interrupted run holds port 8080.
pkill -f "llama-server.*--port 8080" 2>/dev/null || true
sleep 2

run_if_missing() {
  local tag="$1"; shift
  if ls runs/*_"${tag}"/summary.json >/dev/null 2>&1; then
    echo "[skip] $tag already completed"
    return 0
  fi
  echo "[run ] $tag : $*"
  "$@" >"${LOG_DIR}/${tag}.log" 2>&1
  local rc=$?
  echo "[done] $tag rc=$rc"
  return 0
}

# Phase A: full 76-task quality (per-context best single-user topology) + cloud reference.
run_if_missing q-64k-np1  .venv/bin/python eval/inkling2/run_eval.py run --config 64k_np1  --profile inkling2_eval --tag q-64k-np1
run_if_missing q-128k-np1 .venv/bin/python eval/inkling2/run_eval.py run --config 128k_np1 --profile inkling2_eval --tag q-128k-np1
run_if_missing q-256k-np1 .venv/bin/python eval/inkling2/run_eval.py run --config 256k_np1 --profile inkling2_eval --tag q-256k-np1
run_if_missing q-benchmark .venv/bin/python eval/inkling2/run_eval.py benchmark --profile inkling2_eval --tag q-benchmark

# Phase B: concurrency / hardware matrix (short profile).
run_if_missing s-64k-np1-dual .venv/bin/python eval/inkling2/run_eval.py run --config 64k_np1_dual --profile inkling2_speed --tag s-64k-np1-dual
run_if_missing s-64k-np2  .venv/bin/python eval/inkling2/run_eval.py run --config 64k_np2  --profile inkling2_speed --tag s-64k-np2
run_if_missing s-64k-np4  .venv/bin/python eval/inkling2/run_eval.py run --config 64k_np4  --profile inkling2_speed --tag s-64k-np4
run_if_missing s-128k-np2 .venv/bin/python eval/inkling2/run_eval.py run --config 128k_np2 --profile inkling2_speed --tag s-128k-np2
run_if_missing s-128k-np4 .venv/bin/python eval/inkling2/run_eval.py run --config 128k_np4 --profile inkling2_speed --tag s-128k-np4
run_if_missing s-256k-np2 .venv/bin/python eval/inkling2/run_eval.py run --config 256k_np2 --profile inkling2_speed --tag s-256k-np2
run_if_missing s-256k-np4 .venv/bin/python eval/inkling2/run_eval.py run --config 256k_np4 --profile inkling2_speed --tag s-256k-np4

# Phase C: optional full quality check of the recommended multi-user topologies.
if [[ "${WITH_NP4_QUALITY:-0}" == "1" ]]; then
  run_if_missing q-64k-np4  .venv/bin/python eval/inkling2/run_eval.py run --config 64k_np4  --profile inkling2_eval --tag q-64k-np4
  run_if_missing q-128k-np4 .venv/bin/python eval/inkling2/run_eval.py run --config 128k_np4 --profile inkling2_eval --tag q-128k-np4
fi

# Optional: completion-budget sensitivity on Coding + Writing (8k vs 16k).
if [[ "${WITH_16K_BUDGET:-0}" == "1" ]]; then
  run_if_missing q-64k-np1-16k-cw .venv/bin/python eval/inkling2/run_eval.py run --config 64k_np1 --profile inkling2_eval_16k --tag q-64k-np1-16k-cw --only coding,writing
fi

.venv/bin/python eval/inkling2/collect.py --runs 'runs/*q-*' 'runs/*s-*' --out eval/inkling2/report.md
echo "report: eval/inkling2/report.md"
