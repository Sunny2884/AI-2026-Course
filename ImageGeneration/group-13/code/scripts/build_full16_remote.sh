#!/usr/bin/env bash
# Full 16k X' generation: 8 shards, 2000 each, base pretrained G.
set -e
cd /home/chy/face_anon
source activate_faceanon.sh >/dev/null 2>&1
mkdir -p data/full16_shards logs data/dataset_16k

python - <<'PY'
from pathlib import Path
exts = {".png", ".jpg", ".jpeg"}
files = sorted([p for p in Path("face_data/train").iterdir()
                if p.suffix.lower() in exts])
assert len(files) == 16000, len(files)
for i in range(8):
    d = Path(f"data/full16_shards/shard{i}")
    d.mkdir(parents=True, exist_ok=True)
    for p in files[i::8]:
        q = d / p.name
        if q.exists() or q.is_symlink():
            q.unlink()
        q.symlink_to(p.resolve())
    print(i, len(list(d.iterdir())))
PY

for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i nohup python scripts/build_dataset.py \
    --in_dir data/full16_shards/shard$i \
    --out_dir data/dataset_16k/shard$i \
    --cfg configs/default.yaml --lora "" \
    --candidates 8 --steps 30 --init_from 0.3 --init_jitter 0.08 --dilate 40 \
    --id_max 0.12 --q_min 0.40 --diff_min 6.0 \
    --anon_refine 1 --refine_iters 40 --val_n 20 --preview 0 \
    > logs/build16_shard$i.log 2>&1 &
  echo $! > logs/build16_shard$i.pid
  echo "started shard $i pid $(cat logs/build16_shard$i.pid)"
done
echo "all 8 shards started"
