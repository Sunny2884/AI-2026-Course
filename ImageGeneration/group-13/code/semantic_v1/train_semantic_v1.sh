#!/usr/bin/env bash
# Semantic-mask v1: 8-GPU DDP training (speed-oriented experiment).
set -e
cd /home/chy/face_anon
source activate_faceanon.sh >/dev/null 2>&1
unset CUDA_VISIBLE_DEVICES

mkdir -p semantic_v1/models semantic_v1/logs
torchrun --standalone --nproc_per_node=8 --master_port=29517 \
  semantic_v1/train_g_ddp.py \
  --pair_dirs $(ls -d semantic_v1/data/shard*/train | tr '\n' ' ') \
  --val_dirs $(ls -d semantic_v1/data/shard*/val | tr '\n' ' ') \
  --steps 4000 --size 512 --gen_steps 30 --rollout 20 --init_from 0.3 \
  --lr 3e-5 --rank 16 --alpha 16 --accum 1 --ema 0 \
  --id_kind arcface --resume models/lora_g_arc1000_v7.pt \
  --e_kind resnet --e_crop 0.8 --e_center 1 \
  --w_preserve 0.7 --w_anon 2 --w_id_target 4 --id_margin 0.2 \
  --w_pix_target 2 --w_qual 1.5 --w_lpips_pres 1.0 --w_eye_pres 3.0 \
  --w_attr 0.5 --w_edge 0.1 --w_color 0.1 --tau 0 --flip 1 \
  --val_every 1000 --val_n 20 --arc_val 20 --save_every 1000 \
  --out semantic_v1/models/lora_g_full16k_semantic_v1.pt \
  --e_mean_out semantic_v1/models/e_mean_semantic_v1.pt \
  --train_log semantic_v1/logs/train_semantic_v1.txt

