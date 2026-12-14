#!/usr/bin/env bash
set -u
cd /home/chy/face_anon
source activate_faceanon.sh >/dev/null 2>&1
mkdir -p outputs/semantic_v1_eval_4000_s06 logs
pids=()
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i nohup python scripts/eval_semantic_mask.py \
    --ckpt semantic_v1/models/lora_g_full16k_semantic_v1.pt \
    --out_dir outputs/semantic_v1_eval_4000_s06 \
    --shard $i --num_shards 8 --scale 0.6 \
    > logs/semantic_v1_eval_4000_s06_${i}.log 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || true; done
echo done $(date -Is)
