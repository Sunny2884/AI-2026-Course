#!/usr/bin/env bash
# v7 full 16k: one epoch (15,840 train pairs), single GPU, 512.
set -e
cd /home/chy/face_anon
source activate_faceanon.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python scripts/train_g.py \
  --pair_dirs $(ls -d data/dataset_16k/shard*/train | tr '\n' ' ') \
  --val_dirs $(ls -d data/dataset_16k/shard*/val | tr '\n' ' ') \
  --steps 15840 --size 512 --gen_steps 30 --rollout 20 --init_from 0.3 \
  --lr 3e-5 --rank 16 --alpha 16 --accum 1 --ema 0 \
  --id_kind arcface --resume models/lora_g_arc1000_v7.pt \
  --e_kind resnet --e_crop 0.8 --e_center 1 \
  --w_preserve 0.7 --w_anon 2 --w_id_target 4 --id_margin 0.2 \
  --w_pix_target 2 --w_qual 1.5 --w_lpips_pres 1.0 --w_eye_pres 3.0 \
  --w_attr 0.5 --w_edge 0.1 --w_color 0.1 --tau 0 --flip 1 \
  --val_every 2000 --val_n 20 --arc_val 20 --save_every 2000 \
  --out models/lora_g_full16k_v7.pt \
  --e_mean_out models/e_mean_full16k_v7.pt \
  --log logs/train_full16k_v7.txt
