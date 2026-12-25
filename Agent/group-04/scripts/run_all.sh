#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=src python -m literature_agent.cli doctor || true
PYTHONPATH=src python -m literature_agent.cli prepare
PYTHONPATH=src python -m literature_agent.cli candidates
PYTHONPATH=src python -m literature_agent.cli baseline --method all
