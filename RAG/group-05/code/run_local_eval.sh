#!/usr/bin/env bash
set -euo pipefail

# Direct local-vLLM evaluation launcher for ReasonAlignment.
# Generator: Qwen2.5-7B-Instruct or its LoRA-merged checkpoint.
# Critic: Llama-3.1-8B-Instruct.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

CONDA_BASE="${CONDA_BASE:-/home/mmc_stu/anaconda3}"
CONDA_ENV="${CONDA_ENV:-l-reasonallign}"

if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
fi

GENERATOR_MODEL="${GENERATOR_MODEL:-/home/mmc_stu/hdd_data/lyj/llm_weights/Qwen/Qwen2.5-7B-Instruct}"
CRITIQUE_MODEL="${CRITIQUE_MODEL:-/home/mmc_stu/hdd_data/lyj/project/ReasonAlignment/outputs/clm8b_llama/merged}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
DATASET_NAME="${DATASET_NAME:-2WikiMultiHopQA}"
N_DOCS="${N_DOCS:-5}"
PHASE="${PHASE:-1}"
ITERS="${ITERS:-1}"
MAX_INSTANCES="${MAX_INSTANCES:-999999999}"
TYPE="${TYPE:-cot}"
CONFIG_FILE="${CONFIG_FILE:-${ROOT_DIR}/configs/eval.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/phase1}"
CRITIQUE_OUTPUT_DIR="${CRITIQUE_OUTPUT_DIR:-${ROOT_DIR}/outputs/critic}"
AUTO_STOP="${AUTO_STOP:-0}"
EXTRA_ARGS=()
if [[ "${AUTO_STOP}" == "1" ]]; then
    EXTRA_ARGS+=(--auto_stop)
fi
STOP_POLICY="${STOP_POLICY:-0}"
if [[ "${STOP_POLICY}" == "1" ]]; then
    EXTRA_ARGS+=(--stop_policy --max_iters "${MAX_ITERS:-3}")
fi

if [[ ! -d "${GENERATOR_MODEL}" ]]; then
    echo "Generator model directory does not exist: ${GENERATOR_MODEL}" >&2
    exit 1
fi

if [[ "${PHASE}" == "2" || "${PHASE}" == "3" ]] && [[ ! -d "${CRITIQUE_MODEL}" ]]; then
    echo "Critic model directory does not exist: ${CRITIQUE_MODEL}" >&2
    exit 1
fi

if [[ "${PHASE}" == "3" && "${GENERATOR_MODEL}" == "${CRITIQUE_MODEL}" ]]; then
    echo "Invalid Phase 3 configuration: generator and critic must be different models." >&2
    echo "  generator: ${GENERATOR_MODEL}" >&2
    echo "  critic:    ${CRITIQUE_MODEL}" >&2
    exit 1
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Config file does not exist: ${CONFIG_FILE}" >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${CRITIQUE_OUTPUT_DIR}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

echo "ReasonAlignment local-vLLM evaluation"
echo "  generator: ${GENERATOR_MODEL}"
echo "  critic:    ${CRITIQUE_MODEL}"
echo "  GPUs:      ${GPU_IDS}"
echo "  dataset:   ${DATASET_NAME}"
echo "  phase:     ${PHASE}"

python -u "${ROOT_DIR}/eval/inference_vllm.py" \
    --dataset_name "${DATASET_NAME}" \
    --n_docs "${N_DOCS}" \
    --output_dir "${OUTPUT_DIR}" \
    --critique_model_path "${CRITIQUE_OUTPUT_DIR}" \
    --model_name_or_path "${GENERATOR_MODEL}" \
    --critique_model "${CRITIQUE_MODEL}" \
    --type "${TYPE}" \
    --config_file "${CONFIG_FILE}" \
    --phase "${PHASE}" \
    --iters "${ITERS}" \
    --max_instances "${MAX_INSTANCES}" \
    "${EXTRA_ARGS[@]}"
