#!/usr/bin/env bash
# Evaluate full16k v7 on 2,000 test images, 8 GPU shards.
set -e
cd /home/chy/face_anon
source activate_faceanon.sh >/dev/null 2>&1
mkdir -p data/test2k_shards outputs/eval_full16k_v7_lora06

python - <<'PY'
from pathlib import Path
src = Path("face_data/test")
files = sorted([p for p in src.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
assert len(files) == 2000, len(files)
for i in range(8):
    d = Path(f"data/test2k_shards/shard{i}")
    d.mkdir(parents=True, exist_ok=True)
    for p in files[i::8]:
        q = d / p.name
        if q.exists() or q.is_symlink():
            q.unlink()
        q.symlink_to(p.resolve())
print("test shards ready")
PY

for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i python scripts/eval_lora.py \
    --img_dir data/test2k_shards/shard$i \
    --lora models/lora_g_full16k_v7.pt --lora_scale 0.6 \
    --e_mean models/e_mean_full16k_v7.pt \
    --out_dir outputs/eval_full16k_v7_lora06/shard$i \
    --size 512 --steps 30 --init_from 0.3 \
    > logs/eval_full16k_shard$i.log 2>&1 &
  echo $! > logs/eval_full16k_shard$i.pid
done
wait
python scripts/merge_eval_shards.py outputs/eval_full16k_v7_lora06 outputs/eval_full16k_v7_lora06/summary.csv
echo "eval done"

