# -*- coding: utf-8 -*-
"""Merge per-shard eval_lora outputs into one 2000-image summary."""
import glob
import os
import sys
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/eval_full16k_v7"
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "summary.csv")
files = sorted(glob.glob(os.path.join(root, "shard*", "per_image.csv")))
if not files:
    raise SystemExit("no per_image.csv")
d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
d = d.drop_duplicates(subset=["stem"], keep="first")
os.makedirs(root, exist_ok=True)
d.to_csv(os.path.join(root, "per_image.csv"), index=False, encoding="utf-8-sig")

nums = [c for c in d.columns if c not in ("stem", "split", "id")]
rows = []
for meth in ("pretrained", "lora"):
    r = {"method": meth, "n": len(d)}
    for col in d.columns:
        if col.startswith(meth + "_"):
            r[col[len(meth) + 1:]] = float(d[col].mean())
    rows.append(r)
if len(rows) == 2:
    r = {"method": "delta(lora-pretrained)", "n": len(d)}
    for k in rows[0]:
        if k not in ("method", "n") and k in rows[1]:
            r[k] = rows[1][k] - rows[0][k]
    rows.append(r)
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
print(f"wrote {out} from {len(files)} shards, {len(d)} images")
