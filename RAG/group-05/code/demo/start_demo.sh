#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
mkdir -p logs

CONDA_BASE="${CONDA_BASE:-/home/mmc_stu/anaconda3}"
CONDA_ENV="${CONDA_ENV:-l-reasonallign}"
if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

GENERATOR_MODEL="${GENERATOR_MODEL:-/home/mmc_stu/hdd_data/lyj/llm_weights/Qwen/Qwen2.5-7B-Instruct}"
CRITIC_MODEL="${CRITIC_MODEL:-/home/mmc_stu/hdd_data/lyj/project/ReasonAlignment/outputs/clm8b_llama_auto_author_2gpu/merged}"
GENERATOR_GPUS="${GENERATOR_GPUS:-0,1}"
CRITIC_GPUS="${CRITIC_GPUS:-2,3}"
GENERATOR_TP="${GENERATOR_TP:-2}"
CRITIC_TP="${CRITIC_TP:-2}"
PORT="${PORT:-8000}"
MAX_ITERS="${MAX_ITERS:-5}"

if [[ "${DEMO_MOCK:-0}" != "1" ]]; then
  [[ -d "${GENERATOR_MODEL}" ]] || { echo "Generator not found: ${GENERATOR_MODEL}" >&2; exit 1; }
  [[ -d "${CRITIC_MODEL}" ]] || { echo "Critic not found: ${CRITIC_MODEL}" >&2; exit 1; }

  CUDA_VISIBLE_DEVICES="${GENERATOR_GPUS}" nohup python -u demo/worker.py \
    --role generator --model "${GENERATOR_MODEL}" --port 8101 \
    --tensor-parallel-size "${GENERATOR_TP}" > logs/demo_generator.log 2>&1 < /dev/null &
  echo $! > logs/demo_generator.pid

  CUDA_VISIBLE_DEVICES="${CRITIC_GPUS}" nohup python -u demo/worker.py \
    --role critic --model "${CRITIC_MODEL}" --port 8102 \
    --tensor-parallel-size "${CRITIC_TP}" > logs/demo_critic.log 2>&1 < /dev/null &
  echo $! > logs/demo_critic.pid
else
  echo "DEMO_MOCK=1: starting UI without loading GPU models"
fi

DEMO_GENERATOR_URL="http://127.0.0.1:8101" \
DEMO_CRITIC_URL="http://127.0.0.1:8102" \
DEMO_MAX_ITERS="${MAX_ITERS}" \
DEMO_DATASET_PATH="${DEMO_DATASET_PATH:-${ROOT_DIR}/evaluation/CriticRAG/dataset/2WikiMultiHopQA/test.json}" \
DEMO_MOCK="${DEMO_MOCK:-0}" \
nohup python -m uvicorn demo.app:app --host 0.0.0.0 --port "${PORT}" \
  > logs/demo_app.log 2>&1 < /dev/null &
echo $! > logs/demo_app.pid

echo "Demo started on port ${PORT}"
echo "App log:       ${ROOT_DIR}/logs/demo_app.log"
echo "Generator log: ${ROOT_DIR}/logs/demo_generator.log"
echo "Critic log:    ${ROOT_DIR}/logs/demo_critic.log"
