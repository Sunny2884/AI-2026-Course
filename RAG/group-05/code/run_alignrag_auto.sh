#!/usr/bin/env bash
set -euo pipefail

# AlignRAG-auto evaluation: critique, selectively refine, and stop each sample
# after the critic emits a leading [Good] token. Phase 2 and Phase 3 remain in
# separate processes so the critic and generator do not occupy GPU memory at
# the same time.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

DATASET_NAME="${DATASET_NAME:-2WikiMultiHopQA}"
TYPE="${TYPE:-cot}"
MAX_ITERS="${MAX_ITERS:-3}"
STOP_POLICY="${STOP_POLICY:-0}"
CRITIQUE_OUTPUT_DIR="${CRITIQUE_OUTPUT_DIR:-${ROOT_DIR}/outputs/alignrag_auto}"

if [[ ! "${MAX_ITERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_ITERS must be a positive integer, got: ${MAX_ITERS}" >&2
    exit 1
fi

mkdir -p "${CRITIQUE_OUTPUT_DIR}"

last_iteration=0
all_good=false

for ((iteration = 1; iteration <= MAX_ITERS; iteration++)); do
    echo "[AlignRAG-auto] iteration ${iteration}/${MAX_ITERS}: critique"
    PHASE="2" ITERS="${iteration}" AUTO_STOP=1 STOP_POLICY="${STOP_POLICY}" MAX_ITERS="${MAX_ITERS}" \
        CRITIQUE_OUTPUT_DIR="${CRITIQUE_OUTPUT_DIR}" \
        bash "${ROOT_DIR}/run_local_eval.sh"

    echo "[AlignRAG-auto] iteration ${iteration}/${MAX_ITERS}: refinement"
    PHASE="3" ITERS="${iteration}" AUTO_STOP=1 STOP_POLICY="${STOP_POLICY}" MAX_ITERS="${MAX_ITERS}" \
        CRITIQUE_OUTPUT_DIR="${CRITIQUE_OUTPUT_DIR}" \
        bash "${ROOT_DIR}/run_local_eval.sh"

    last_iteration="${iteration}"
    status_path="${CRITIQUE_OUTPUT_DIR}/auto_stop_status_iter${iteration}.json"
    if [[ ! -s "${status_path}" ]]; then
        echo "Missing auto-stop status: ${status_path}" >&2
        exit 1
    fi

    if grep -Eq '"all_good"[[:space:]]*:[[:space:]]*true' "${status_path}"; then
        all_good=true
        echo "[AlignRAG-auto] all samples are [Good]; stopping after iteration ${iteration}."
        break
    fi
done

IFS=',' read -ra datasets <<< "${DATASET_NAME}"
for dataset in "${datasets[@]}"; do
    dataset_dir="${CRITIQUE_OUTPUT_DIR}/${dataset}"
    if [[ "${last_iteration}" == "1" ]]; then
        final_result="${dataset_dir}/result_refine_${TYPE}.json"
    else
        final_result="${dataset_dir}/result_refine_${TYPE}_iter${last_iteration}.json"
    fi
    if [[ ! -s "${final_result}" ]]; then
        echo "Missing final refinement result: ${final_result}" >&2
        exit 1
    fi
    cp "${final_result}" "${dataset_dir}/result_refine_auto_${TYPE}.json"
done

python "${ROOT_DIR}/eval/auto_stop.py" summarize-run \
    --status-dir "${CRITIQUE_OUTPUT_DIR}" \
    --max-iterations "${MAX_ITERS}" \
    --last-iteration "${last_iteration}" \
    --output "${CRITIQUE_OUTPUT_DIR}/alignrag_auto_summary.json"

echo "[AlignRAG-auto] completed ${last_iteration} iteration(s); all_good=${all_good}"
echo "[AlignRAG-auto] summary: ${CRITIQUE_OUTPUT_DIR}/alignrag_auto_summary.json"
