#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "setup" ]]; then
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then python3 -m venv --system-site-packages "$ROOT/.venv"; fi
  "$ROOT/.venv/bin/python" -m pip install -e "$ROOT" pytest
  exit 0
fi
PYTHON="${LIT_AGENT_PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON="${PYTHON:-python3}"; fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" "$ROOT/scripts/launch.py" "$@"
