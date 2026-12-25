#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for name in demo_app demo_generator demo_critic; do
  pid_file="${ROOT_DIR}/logs/${name}.pid"
  if [[ -s "${pid_file}" ]]; then
    pid="$(cat "${pid_file}")"
    kill "${pid}" 2>/dev/null || true
    rm -f "${pid_file}"
  fi
done
echo "Demo processes stopped."
