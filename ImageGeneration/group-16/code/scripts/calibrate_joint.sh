#!/usr/bin/env bash
set -euo pipefail
cd /root/rivermind-data/face_anonymization_jointloss_20261024/repo
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=../venv/bin/python
for config in joint_v1 joint_s10 joint_s100; do
  "$PY" main.py --source_dir assets/datasets/smoke_10 \
    --target_path results/supervision_xprime/images \
    --anonymized_image_dir "results/calibration_$config" \
    --diffusion_steps 45 --optim_weight 0 \
    --joint_loss_config "configs/joint_loss/$config.json" \
    --simple_mask --skip_reid --seed 0 --resume
done
"$PY" ../tools/evaluate_joint_results.py --source-dir assets/datasets/smoke_10 \
  --method baseline=results/reference_baseline_100/images \
  --method legacy_attr=results/reference_attronly_100/images \
  --method joint_v1=results/calibration_joint_v1/images \
  --method joint_s10=results/calibration_joint_s10/images \
  --method joint_s100=results/calibration_joint_s100/images \
  --output-dir results/metrics_calibration
