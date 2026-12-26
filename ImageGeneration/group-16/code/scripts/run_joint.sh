#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
PY="$REPO/../venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

action=${1:-help}
mode=${2:-smoke1}
config=${3:-joint_v1}
case "$mode" in
  smoke1) source=assets/datasets/joint_smoke_1 ;;
  smoke10|ablation10) source=assets/datasets/smoke_10 ;;
  full100) source=assets/datasets/baseline_100 ;;
  *) echo 'Mode must be smoke1, smoke10, ablation10 or full100' >&2; exit 2 ;;
esac
case "$config" in
  joint_v1|attr_only|attr_identity|attr_quality) ;;
  *) echo 'Unknown config name' >&2; exit 2 ;;
esac
session="joint_${mode}_${config}"
output="results/${session}"
mkdir -p logs

case "$action" in
  cpu)
    "$PY" -m unittest discover -s tests -p 'test_joint*.py' -v
    "$PY" scripts/preflight_joint.py --real-models
    ;;
  start)
    "$PY" -c "import torch; assert torch.cuda.is_available(), 'No CUDA GPU: use cpu action for preflight'"
    if tmux has-session -t "$session" 2>/dev/null; then
      echo "Already running: $session"; exit 0
    fi
    tmux new-session -d -s "$session" -c "$REPO" \
      "bash scripts/run_joint.sh run $mode $config > logs/$session.log 2>&1; code=\$?; printf '%s\\n' \"\$code\" > logs/$session.exit"
    echo "Started $session; use bash scripts/run_joint.sh status $mode $config"
    ;;
  run)
    "$PY" -c "import torch; assert torch.cuda.is_available(), 'No CUDA GPU'"
    if [ "$mode" = smoke1 ] && [ ! -d "$source" ]; then
      mkdir -p "$source"
      first=$(find assets/datasets/baseline_100/ -maxdepth 1 -name '*.png' | sort | head -n 1)
      test -n "$first"
      ln -s "$(realpath "$first")" "$source/$(basename "$first")"
    fi
    "$PY" main.py --source_dir "$source" \
      --target_path results/supervision_xprime/images \
      --anonymized_image_dir "$output" --diffusion_steps 45 \
      --optim_weight 0 --joint_loss_config "configs/joint_loss/$config.json" \
      --simple_mask --skip_reid --seed 0 --resume
    ;;
  status)
    tmux has-session -t "$session" 2>/dev/null && echo "Running: $session" || true
    printf 'Completed images: '
    if [ -d "$output/completed" ]; then find "$output/completed" -name '*.json' | wc -l; else echo 0; fi
    test ! -f "logs/$session.exit" || { printf 'Exit code: '; cat "logs/$session.exit"; }
    test ! -f "logs/$session.log" || tail -n 8 "logs/$session.log"
    ;;
  evaluate)
    "$PY" ../tools/evaluate_results.py --source-dir "$source" \
      --method baseline=results/reference_baseline_100/images \
      --method legacy_attr=results/reference_attronly_100/images \
      --method "$config=$output/images" \
      --farl-checkpoint assets/farl/FaRL-Base-Patch16-LAIONFace20M-ep64.pth \
      --output-dir "results/metrics_${mode}_${config}"
    ;;
  *)
    echo 'bash scripts/run_joint.sh cpu'
    echo 'bash scripts/run_joint.sh start smoke1'
    echo 'bash scripts/run_joint.sh start smoke10'
    echo 'bash scripts/run_joint.sh start full100'
    echo 'bash scripts/run_joint.sh status full100'
    echo 'bash scripts/run_joint.sh evaluate full100'
    echo 'Optional ablation: start ablation10 attr_only|attr_identity|attr_quality|joint_v1 (run sequentially)'
    ;;
esac
