#!/usr/bin/env bash
# 用法: source /home/chy/face_anon/activate_faceanon.sh
source /home/chy/anaconda3/etc/profile.d/conda.sh
conda activate faceanon
export HF_HOME=/home/chy/face_anon/hf_cache
export HF_HUB_OFFLINE=0
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
echo "[faceanon] env=$(which python) torch=$(python -c 'import torch;print(torch.__version__, torch.cuda.is_available())') cuda_dev=${CUDA_VISIBLE_DEVICES}"
