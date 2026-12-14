from pathlib import Path
import csv
import os
import shutil
import sys

ROOT = Path("/home/chy/face_anon")
TEST = ROOT / "face_dataset_test.csv"
PRED = ROOT / "outputs/semantic_v1_eval_4000_s06"
OUT = ROOT / "outputs/semantic_v1_submission_images_s06"

rows = list(csv.DictReader(TEST.open(newline="", encoding="utf-8-sig")))
assert len(rows) == 2000, len(rows)
pred = {}
for p in PRED.glob("shard*/images/*_semantic.png"):
    stem = p.name.replace("_semantic.png", "")
    if stem in pred:
        raise SystemExit(f"duplicate generated stem {stem}")
    pred[stem] = p
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
missing = []
for r in rows:
    stem = Path(r["image_path"]).stem
    src = pred.get(stem)
    if src is None:
        missing.append((r["id"], stem))
        continue
    os.symlink(src.resolve(), OUT / f"{r['id']}.png")
print("rows", len(rows), "generated", len(pred), "missing", len(missing))
if missing:
    print(missing[:10]); sys.exit(1)
print("staged", len(list(OUT.iterdir())))
