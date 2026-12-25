#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"
mkdir -p logs
export SFT_RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${ROOT_DIR}/logs/sft_stop_${SFT_RUN_ID}.log"
nohup bash "${ROOT_DIR}/run_sft_stop_pipeline.sh" > "${LOG_FILE}" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "${PID}" > "${ROOT_DIR}/logs/sft_stop_${SFT_RUN_ID}.pid"
echo "PID: ${PID}"
echo "Log: ${LOG_FILE}"
echo "Result: ${ROOT_DIR}/outputs/sft_stop/${SFT_RUN_ID}/result_summary.json"
