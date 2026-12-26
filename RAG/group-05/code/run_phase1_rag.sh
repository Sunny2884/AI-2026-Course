#!/usr/bin/env bash
set -euo pipefail

# Phase-1 RAG/rationale generation entrypoint.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PHASE=1
export TYPE=cot

exec bash "${ROOT_DIR}/run_local_eval.sh"
