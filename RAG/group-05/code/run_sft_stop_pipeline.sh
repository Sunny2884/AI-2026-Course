#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"
source /home/mmc_stu/anaconda3/etc/profile.d/conda.sh
conda activate l-reasonallign

export CUDA_VISIBLE_DEVICES=0,1,2,3
export GPU_IDS=0,1,2,3
export TOKENIZERS_PARALLELISM=false
RUN_ID="${SFT_RUN_ID:?start with bash start_sft_stop.sh}"
RUN_DIR="${ROOT_DIR}/outputs/sft_stop/${RUN_ID}"
mkdir -p "${RUN_DIR}"

on_error() {
    status=$?
    echo "[$(date)] SFT pipeline failed with exit code ${status}; run directory: ${RUN_DIR}" >&2
    exit "${status}"
}
trap on_error ERR

echo "[$(date)] SFT run ${RUN_ID}; GPUs ${CUDA_VISIBLE_DEVICES}"
echo "[$(date)] Generating 7B initial rationales on training questions"
python -u -m train.prepare_stop_sft_counterfactual \
    --config configs/sft_counterfactual.json --work-dir "${RUN_DIR}/data" --stage initial

echo "[$(date)] Verifying training references against available evidence and gold answers"
python -u -m train.prepare_stop_sft_counterfactual \
    --config configs/sft_counterfactual.json --work-dir "${RUN_DIR}/data" --stage reference

echo "[$(date)] Generating training-only critique candidates"
python -u -m train.prepare_stop_sft_counterfactual \
    --config configs/sft_counterfactual.json --work-dir "${RUN_DIR}/data" --stage critique

echo "[$(date)] Building answer-verified SFT labels"
python -u -m train.prepare_stop_sft_counterfactual \
    --config configs/sft_counterfactual.json --work-dir "${RUN_DIR}/data" --stage finalize

echo "[$(date)] Four-GPU QLoRA SFT"
python -u -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m train.sft_stop --config configs/sft_stop.json \
    --data-dir "${RUN_DIR}/data" --output-dir "${RUN_DIR}"

echo "[$(date)] Merging SFT adapter"
python -u -m train.merge_stop_adapter \
    --base /data/mmc_stu/lyj/project/ReasonAlignment/outputs/clm8b_llama_auto_author_2gpu/merged \
    --adapter "${RUN_DIR}/adapter_final" --output "${RUN_DIR}/merged"

echo "[$(date)] Evaluating automatic stopping on 2WikiMultiHopQA"
STOP_POLICY=1 MAX_ITERS=3 DATASET_NAME=2WikiMultiHopQA \
    CRITIQUE_MODEL="${RUN_DIR}/merged" CRITIQUE_OUTPUT_DIR="${RUN_DIR}/eval" \
    bash run_alignrag_auto.sh

BASELINE_RESULT="${ROOT_DIR}/outputs/alignrag_auto/2WikiMultiHopQA/result_refine_auto_cot.json"
if [[ ! -f "${BASELINE_RESULT}" ]]; then
    BASELINE_RESULT="${ROOT_DIR}/outputs/grpo_stop_eval/2WikiMultiHopQA/result_refine_auto_cot.json"
fi
if [[ ! -f "${BASELINE_RESULT}" ]]; then
    BASELINE_RESULT="${ROOT_DIR}/outputs/phase1/2WikiMultiHopQA/result_rationale_cot.json"
fi
echo "[$(date)] Summarizing results; comparison: ${BASELINE_RESULT}"
python -u -m eval.summarize_stop_sft --run-dir "${RUN_DIR}" --baseline-result "${BASELINE_RESULT}"
echo "[$(date)] COMPLETE; result: ${RUN_DIR}/result_summary.json"
