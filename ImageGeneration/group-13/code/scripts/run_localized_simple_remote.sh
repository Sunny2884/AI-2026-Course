#!/usr/bin/env bash
# Localized-style no-LoRA baseline: 8 shards, target-guided inpainting, NO X'/no candidates.
set -e
cd /home/chy/face_anon
source activate_faceanon.sh >/dev/null 2>&1
mkdir -p data/localized_simple_shards logs outputs/localized_simple

python - <<'PY'
from pathlib import Path
src = Path("face_data/test")
files = sorted([p for p in src.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
assert len(files) == 2000, len(files)
for i in range(8):
    d = Path(f"data/localized_simple_shards/shard{i}")
    d.mkdir(parents=True, exist_ok=True)
    for p in files[i::8]:
        q = d / p.name
        if q.exists() or q.is_symlink():
            q.unlink()
        q.symlink_to(p.resolve())
print("shards ready")
PY

for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i nohup python scripts/localized_simple_baseline.py \
    --src_dir data/localized_simple_shards/shard$i \
    --target face_data/val/55846.png \
    --out_dir outputs/localized_simple/shard$i \
    --steps 45 --init_from 0.3 \
    > logs/localized_simple_shard$i.log 2>&1 &
  echo $! > logs/localized_simple_shard$i.pid
  echo "started shard $i pid $(cat logs/localized_simple_shard$i.pid)"
  sleep 1
done
wait
echo "all localized shards done"
