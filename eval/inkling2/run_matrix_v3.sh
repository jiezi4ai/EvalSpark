#!/usr/bin/env bash
# Staged, gate-confirmed orchestrator for Inkling-2-Mini V3.2 evaluation.
# IMPORTANT: Runs ONLY the requested stage/round and stops for user confirmation
# before proceeding to the next stage. Safe to re-run (skips completed tags).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

LOG_DIR="${LOG_DIR:-/tmp/opencode/ink2eval}"
mkdir -p "$LOG_DIR"
PY_BIN="${PY_BIN:-.venv/bin/python}"
PORT="${INKLING2_PORT:-8080}"
BUDGET_MSG="${INKLING2_REASONING_BUDGET_MSG:-Enough thinking. Stop thinking now. Do not repeat prior reasoning. Output the complete final answer or call the next tool immediately.}"

export INKLING2_TEMP="${INKLING2_TEMP:-0.6}"
export INKLING2_TOP_P="${INKLING2_TOP_P:-1.0}"
export INKLING2_TOP_K="${INKLING2_TOP_K:-0}"
export INKLING2_MIN_P="${INKLING2_MIN_P:-0.0}"
export INKLING2_REASONING_EFFORT="${INKLING2_REASONING_EFFORT:-low}"
export INKLING2_REASONING_BUDGET="${INKLING2_REASONING_BUDGET:-8192}"
export INKLING2_REASONING_BUDGET_MSG="$BUDGET_MSG"

usage() {
  cat <<'EOF'
Usage: bash eval/inkling2/run_matrix_v3.sh <stage> [--dry-run]

Stages (run one stage/round per user confirmation):
  P0              Offline pytest + doctor + 64k_np1 health/props/tokenize/dual-smoke check
  P1              Arm B calibration (25 tasks x 2 rounds) + repetition analysis
  P2-R1           64k_np1 full 76-task quality gate (v3-64k-np1)
  P2-R2           Cloud benchmark single full 76-task run (v3-benchmark-76)
  P3-R1           128k_np1 full 76-task run (v3-128k-np1)
  P3-R2           256k_np1 full 76-task run (v3-256k-np1)
  P3-R3-64k-np2   64k_np2 13-task concurrent probe (v3-64k-np2-p13)
  P3-R3-128k-np2  128k_np2 13-task concurrent probe (v3-128k-np2-p13)
  P3-R3-128k-np4  128k_np4 13-task concurrent probe (v3-128k-np4-p13)
  P3-R4-64k       64k_np1 P64 stable baseline 13-task control (v3-64k-np1-p64-p13)
  P3-R4-128k      128k_np1 P64 stable baseline 13-task control (v3-128k-np1-p64-p13)
  P4              Optional speed matrix on the 6 locked cells (np=1 vs np=np)
  P5              Single-round Needle verification across the 6 locked cells
  P6              Collect and render final report_v3_matrix.md
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

STAGE="$1"
shift
DRY_RUN_FLAG=()
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN_FLAG=(--dry-run)
fi

check_gpu_thermal_guard() {
  # Dual-GPU thermal guard:
  # - MI50 (0c:00.0): temp_junc (temp2_input) >= 88C pause 120s, >= 92C abort
  # - 7900XT (0f:00.0): temp_mem (temp3_input) >= 95C pause 120s, >= 100C abort
  [[ "${#DRY_RUN_FLAG[@]}" -gt 0 ]] && return 0
  local card dev bdf hwm t_junc t_mem
  for card in /sys/class/drm/card[0-9]*/; do
    [[ -e "${card}device" ]] || continue
    dev="$(readlink -f "${card}device")"
    bdf="$(basename "$dev")"
    hwm="$(ls -d "${dev}"/hwmon/hwmon* 2>/dev/null | head -n 1 || true)"
    [[ -n "$hwm" ]] || continue
    if [[ "$bdf" == *"0c:00.0"* && -r "${hwm}/temp2_input" ]]; then
      t_junc=$(( $(cat "${hwm}/temp2_input") / 1000 ))
      echo "[thermal] MI50 junction=${t_junc}C (limit 88C)"
      if (( t_junc >= 92 )); then
        echo "ERROR: MI50 junction temp ${t_junc}C >= 92C; aborting." >&2
        return 1
      elif (( t_junc >= 88 )); then
        echo "[thermal] MI50 >= 88C, cooling 120s..."
        sleep 120
      fi
    fi
    if [[ "$bdf" == *"0f:00.0"* && -r "${hwm}/temp3_input" ]]; then
      t_mem=$(( $(cat "${hwm}/temp3_input") / 1000 ))
      echo "[thermal] 7900XT mem=${t_mem}C (limit 95C)"
      if (( t_mem >= 100 )); then
        echo "ERROR: 7900XT mem temp ${t_mem}C >= 100C; aborting." >&2
        return 1
      elif (( t_mem >= 95 )); then
        echo "[thermal] 7900XT mem >= 95C, cooling 120s..."
        sleep 120
      fi
    fi
  done
  return 0
}

run_if_missing() {
  local tag="$1"; shift
  if [[ "${#DRY_RUN_FLAG[@]}" -eq 0 ]] && ls runs/*_"${tag}"/summary.json >/dev/null 2>&1; then
    echo "[skip] $tag already completed (summary.json exists)"
    return 0
  fi
  check_gpu_thermal_guard
  echo "[run ] $tag : $* ${DRY_RUN_FLAG[*]:-}"
  if [[ "${#DRY_RUN_FLAG[@]}" -gt 0 ]]; then
    "$@" "${DRY_RUN_FLAG[@]}"
  else
    "$@" 2>&1 | tee "${LOG_DIR}/${tag}.log"
    echo "[cool] sleeping 60s between runs..."
    sleep 60
  fi
}

run_needle_if_missing() {
  local cfg="$1"
  local tag="v3-needle-${cfg}"
  if [[ "${#DRY_RUN_FLAG[@]}" -eq 0 ]] && ls runs/*_"${tag}"/needle_summary.json >/dev/null 2>&1; then
    echo "[skip] $tag already completed (needle_summary.json exists)"
    return 0
  fi
  check_gpu_thermal_guard
  echo "[run ] $tag : $PY_BIN eval/inkling2/needle_probe.py --config $cfg ${DRY_RUN_FLAG[*]:-}"
  if [[ "${#DRY_RUN_FLAG[@]}" -gt 0 ]]; then
    "$PY_BIN" eval/inkling2/needle_probe.py --config "$cfg" "${DRY_RUN_FLAG[@]}"
  else
    "$PY_BIN" eval/inkling2/needle_probe.py --config "$cfg" 2>&1 | tee "${LOG_DIR}/${tag}.log"
    echo "[cool] sleeping 60s between needle runs..."
    sleep 60
  fi
}

case "$STAGE" in
  P0)
    uv run pytest -q
    uv run eval-pack doctor --build-sandbox
    echo "[P0] Dry-run verification for 64k_np1:"
    "$PY_BIN" eval/inkling2/run_eval.py run --config 64k_np1 --profile inkling2_matrix_v3 --tag v3-p0-check --dry-run
    echo "[P0] Complete. Report results and wait for confirmation before starting P1."
    ;;
  P1)
    run_if_missing v3-calib-r1 "$PY_BIN" eval/inkling2/run_eval.py run --config 64k_np1 --profile inkling2_calib_v3 --tag v3-calib-r1
    run_if_missing v3-calib-r2 "$PY_BIN" eval/inkling2/run_eval.py run --config 64k_np1 --profile inkling2_calib_v3 --tag v3-calib-r2
    if [[ "${#DRY_RUN_FLAG[@]}" -eq 0 ]]; then
      latest_r1="$(ls -dt runs/*_v3-calib-r1 | head -n 1)"
      "$PY_BIN" eval/inkling2/analyze_repetition.py --run "$latest_r1" --budget "$INKLING2_REASONING_BUDGET" \
        --out eval/inkling2/calib_r1_report.md --json-out eval/inkling2/calib_r1_metrics.json
    fi
    echo "[P1] Complete. Report metrics and wait for confirmation before starting P2-R1."
    ;;
  P2-R1)
    run_if_missing v3-64k-np1 "$PY_BIN" eval/inkling2/run_eval.py run --config 64k_np1 --profile inkling2_matrix_v3 --tag v3-64k-np1
    echo "[P2-R1] Complete. Report 64k_np1 metrics and wait for confirmation before starting P2-R2."
    ;;
  P2-R2)
    run_if_missing v3-benchmark-76 "$PY_BIN" eval/inkling2/run_eval.py benchmark --profile inkling2_matrix_v3 --tag v3-benchmark-76
    echo "[P2-R2] Complete. Cloud benchmark run once; wait for confirmation before starting P3-R1."
    ;;
  P3-R1)
    run_if_missing v3-128k-np1 "$PY_BIN" eval/inkling2/run_eval.py run --config 128k_np1 --profile inkling2_matrix_v3 --tag v3-128k-np1
    echo "[P3-R1] Complete. Report 128k_np1 metrics and wait for confirmation before starting P3-R2."
    ;;
  P3-R2)
    run_if_missing v3-256k-np1 "$PY_BIN" eval/inkling2/run_eval.py run --config 256k_np1 --profile inkling2_matrix_v3 --tag v3-256k-np1
    echo "[P3-R2] Complete. Report 256k_np1 metrics and wait for confirmation before starting P3-R3."
    ;;
  P3-R3-64k-np2)
    run_if_missing v3-64k-np2-p13 "$PY_BIN" eval/inkling2/run_eval.py run --config 64k_np2 --profile inkling2_probe_v3 --tag v3-64k-np2-p13
    echo "[P3-R3-64k-np2] Complete. Wait for confirmation before next probe."
    ;;
  P3-R3-128k-np2)
    run_if_missing v3-128k-np2-p13 "$PY_BIN" eval/inkling2/run_eval.py run --config 128k_np2 --profile inkling2_probe_v3 --tag v3-128k-np2-p13
    echo "[P3-R3-128k-np2] Complete. Wait for confirmation before next probe."
    ;;
  P3-R3-128k-np4)
    run_if_missing v3-128k-np4-p13 "$PY_BIN" eval/inkling2/run_eval.py run --config 128k_np4 --profile inkling2_probe_v3 --tag v3-128k-np4-p13
    echo "[P3-R3-128k-np4] Complete. Wait for confirmation before P3-R4."
    ;;
  P3-R4-64k)
    INKLING2_ENABLE_P65_P66=0 run_if_missing v3-64k-np1-p64-p13 \
      "$PY_BIN" eval/inkling2/run_eval.py run --config 64k_np1 --profile inkling2_probe_v3 --tag v3-64k-np1-p64-p13
    echo "[P3-R4-64k] Complete. Wait for confirmation before P3-R4-128k."
    ;;
  P3-R4-128k)
    INKLING2_ENABLE_P65_P66=0 run_if_missing v3-128k-np1-p64-p13 \
      "$PY_BIN" eval/inkling2/run_eval.py run --config 128k_np1 --profile inkling2_probe_v3 --tag v3-128k-np1-p64-p13
    echo "[P3-R4-128k] Complete. Report P64 vs P66 comparison and wait for confirmation."
    ;;
  P4)
    for cfg in 64k_np1 64k_np2 128k_np1 128k_np2 128k_np4 256k_np1; do
      run_if_missing "v3-speed-${cfg}-c1" "$PY_BIN" eval/inkling2/run_eval.py run \
        --config "$cfg" --profile inkling2_speed_v3 --max-connections 1 --tag "v3-speed-${cfg}-c1"
      if [[ "$cfg" != *_np1 ]]; then
        run_if_missing "v3-speed-${cfg}-cnp" "$PY_BIN" eval/inkling2/run_eval.py run \
          --config "$cfg" --profile inkling2_speed_v3 --tag "v3-speed-${cfg}-cnp"
      fi
    done
    echo "[P4] Complete. Report speed & scaling metrics and wait for confirmation before P5."
    ;;
  P5)
    for cfg in 64k_np1 64k_np2 128k_np1 128k_np2 128k_np4 256k_np1; do
      run_needle_if_missing "$cfg"
    done
    echo "[P5] Complete. Single-round Needle finished; wait for confirmation before P6."
    ;;
  P6)
    "$PY_BIN" eval/inkling2/collect.py --runs 'runs/*v3-*' --out eval/inkling2/report_v3_matrix.md
    echo "[P6] Final report written to eval/inkling2/report_v3_matrix.md"
    ;;
  *)
    usage
    exit 1
    ;;
esac
