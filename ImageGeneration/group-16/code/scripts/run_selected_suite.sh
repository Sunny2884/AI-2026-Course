#!/usr/bin/env bash
set -euo pipefail
cd /root/rivermind-data/face_anonymization_jointloss_20261024/repo
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=../venv/bin/python
for method in attr_only attr_identity attr_quality; do
  "$PY" main.py --source_dir assets/datasets/smoke_10 \
    --target_path results/supervision_xprime/images \
    --anonymized_image_dir "results/ablation_$method" --diffusion_steps 45 \
    --optim_weight 0 --joint_loss_config "configs/joint_loss/ablation_$method.json" \
    --simple_mask --skip_reid --seed 0 --resume
done
"$PY" ../tools/evaluate_joint_results.py --source-dir assets/datasets/smoke_10 \
  --method baseline=results/reference_baseline_100/images \
  --method legacy_attr=results/reference_attronly_100/images \
  --method attr_only=results/ablation_attr_only/images \
  --method attr_identity=results/ablation_attr_identity/images \
  --method attr_quality=results/ablation_attr_quality/images \
  --method joint=results/ablation_joint/images --output-dir results/metrics_ablation

"$PY" main.py --source_dir assets/datasets/baseline_100 \
  --target_path results/supervision_xprime/images \
  --anonymized_image_dir results/joint_full100 --diffusion_steps 45 \
  --optim_weight 0 --joint_loss_config configs/joint_loss/selected_joint.json \
  --simple_mask --skip_reid --seed 0 --resume

"$PY" ../tools/evaluate_joint_results.py --source-dir assets/datasets/baseline_100 \
  --method baseline=results/reference_baseline_100/images \
  --method legacy_attr=results/reference_attronly_100/images \
  --method joint=results/joint_full100/images --output-dir results/metrics_full
"$PY" ../tools/summarize_joint_experiment.py --run-dir results/joint_full100 --output-dir results/loss_audit
for offset in 0 4; do
  index=$((offset / 4 + 1))
  "$PY" ../tools/create_demo_grid.py --source-dir assets/datasets/baseline_100 \
    --baseline-dir results/reference_baseline_100/images --supervision-dir results/supervision_xprime/images \
    --improved-dir results/joint_full100/images --output "results/demo/comparison_$index.png" --rows 4 --offset "$offset"
done
"$PY" ../tools/create_demo_grid.py --source-dir assets/datasets/baseline_100 \
  --baseline-dir results/reference_baseline_100/images --supervision-dir results/supervision_xprime/images \
  --improved-dir results/joint_full100/images --output results/demo/comparison_all8.png --rows 8
"$PY" ../tools/finish_joint_metadata.py
