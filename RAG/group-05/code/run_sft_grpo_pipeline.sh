#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"
source /home/mmc_stu/anaconda3/etc/profile.d/conda.sh
conda activate l-reasonallign

RUN_ID="${SFT_GRPO_RUN_ID:?start with bash start_sft_grpo.sh}"
RUN_DIR="${ROOT_DIR}/outputs/sft_grpo_stop/${RUN_ID}"
SFT_DIR="${RUN_DIR}/sft"
GRPO_DIR="${RUN_DIR}/grpo"
BASE_MODEL="${ROOT_DIR}/outputs/clm8b_llama_auto_author_2gpu/merged"
SFT_BASELINE="${ROOT_DIR}/outputs/sft_stop/20261029_232222/eval/2WikiMultiHopQA/result_refine_auto_cot.json"
GRPO_BASELINE="${ROOT_DIR}/outputs/grpo_stop_eval/2WikiMultiHopQA/result_refine_auto_cot.json"
mkdir -p "${RUN_DIR}"

on_error() {
    status=$?
    echo "[$(date)] SFT -> GRPO pipeline failed with exit code ${status}; run directory: ${RUN_DIR}" >&2
    exit "${status}"
}
trap on_error ERR

for required in "${BASE_MODEL}" "${SFT_BASELINE}" "${GRPO_BASELINE}"; do
    if [[ ! -e "${required}" ]]; then
        echo "Required input is missing: ${required}" >&2
        exit 1
    fi
done

export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2,3
export GPU_IDS=0,1,2,3

echo "[$(date)] Run ${RUN_ID}: preparing SFT states"
python -u -m train.prepare_stop_sft_counterfactual \
    --config configs/sft_counterfactual.json --work-dir "${SFT_DIR}/data" --stage initial
python -u -m train.prepare_stop_sft_counterfactual \
    --config configs/sft_counterfactual.json --work-dir "${SFT_DIR}/data" --stage reference
python -u -m train.prepare_stop_sft_counterfactual \
    --config configs/sft_counterfactual.json --work-dir "${SFT_DIR}/data" --stage critique
python -u -m train.prepare_stop_sft_counterfactual \
    --config configs/sft_counterfactual.json --work-dir "${SFT_DIR}/data" --stage finalize

echo "[$(date)] Four-GPU QLoRA SFT"
python -u -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m train.sft_stop --config configs/sft_stop.json \
    --data-dir "${SFT_DIR}/data" --output-dir "${SFT_DIR}"

echo "[$(date)] Merging SFT adapter"
python -u -m train.merge_stop_adapter \
    --base "${BASE_MODEL}" --adapter "${SFT_DIR}/adapter_final" \
    --output "${SFT_DIR}/merged"

echo "[$(date)] GRPO initialized from the merged SFT model"
CUDA_VISIBLE_DEVICES=0,1 python -u -m train.grpo_stop \
    --config configs/grpo_stop.json \
    --critic-model "${SFT_DIR}/merged" --output-dir "${GRPO_DIR}"

echo "[$(date)] Merging GRPO adapter into the SFT model"
CUDA_VISIBLE_DEVICES=0,1,2,3 python -u -m train.merge_stop_adapter \
    --base "${SFT_DIR}/merged" --adapter "${GRPO_DIR}/adapter_final" \
    --output "${RUN_DIR}/merged"

echo "[$(date)] Evaluating SFT -> GRPO automatic stopping"
eval_started=$(date +%s)
CUDA_VISIBLE_DEVICES=0,1,2,3 GPU_IDS=0,1,2,3 \
STOP_POLICY=1 MAX_ITERS=3 DATASET_NAME=2WikiMultiHopQA \
CRITIQUE_MODEL="${RUN_DIR}/merged" CRITIQUE_OUTPUT_DIR="${RUN_DIR}/eval" \
    bash run_alignrag_auto.sh
eval_finished=$(date +%s)
eval_seconds=$((eval_finished - eval_started))

echo "[$(date)] Summarizing SFT -> GRPO results"
python -u -m eval.summarize_sft_grpo \
    --run-dir "${RUN_DIR}" --sft-baseline "${SFT_BASELINE}" \
    --grpo-baseline "${GRPO_BASELINE}" --eval-seconds "${eval_seconds}"
echo "[$(date)] COMPLETE; result: ${RUN_DIR}/result_summary.json"
