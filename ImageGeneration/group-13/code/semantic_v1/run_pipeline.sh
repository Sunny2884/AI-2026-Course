#!/usr/bin/env bash
# Full semantic-mask v1 pipeline: 8-shard X' build -> 1-epoch LoRA training.
# All new code/output paths are under /home/chy/face_anon/semantic_v1.
set -u
cd /home/chy/face_anon
source activate_faceanon.sh >/dev/null 2>&1
mkdir -p semantic_v1/logs semantic_v1/data semantic_v1/models

echo "start semantic_v1 build $(date -Is)" | tee semantic_v1/logs/pipeline_status.txt
pids=()
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i nohup python semantic_v1/build_semantic_dataset.py \
    --in_dir data/full16_shards/shard$i \
    --out_dir semantic_v1/data/shard$i \
    --candidates 8 --steps 30 --init_from 0.45 --init_jitter 0.08 \
    --anon_refine 1 --refine_iters 40 \
    --id_max 0.12 --q_min 0.40 --diff_min 6.0 \
    --val_n 4 --preview 0 --limit 2000 \
    > semantic_v1/logs/build_shard$i.log 2>&1 &
  pids+=($!)
  echo "build shard $i gpu $i pid ${pids[-1]}" | tee -a semantic_v1/logs/pipeline_status.txt
done
for p in "${pids[@]}"; do wait "$p" || true; done
echo "build done $(date -Is)" | tee -a semantic_v1/logs/pipeline_status.txt

echo "start training $(date -Is)" | tee -a semantic_v1/logs/pipeline_status.txt
CUDA_VISIBLE_DEVICES=0 bash semantic_v1/train_semantic_v1.sh \
  > semantic_v1/logs/train_semantic_v1_console.log 2>&1
echo "training done $(date -Is)" | tee -a semantic_v1/logs/pipeline_status.txt
