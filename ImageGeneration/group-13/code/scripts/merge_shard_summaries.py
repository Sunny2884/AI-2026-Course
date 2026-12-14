#!/usr/bin/env python3
"""Merge per-shard summary.csv files produced by eval scripts.

Usage:
  python scripts/merge_shard_summaries.py \
      --root outputs/semantic_v1_eval_4000_s06 \
      --method semantic_lora06

The eval scripts write one summary.csv per shard.  Rows are weighted by n;
the merged result is written to <root>/summary.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory containing shard*/summary.csv")
    ap.add_argument("--method", required=True, help="method name for the merged row")
    ap.add_argument("--out", default=None, help="default: <root>/summary.csv")
    a = ap.parse_args()

    root = Path(a.root)
    files = sorted(root.glob("shard*/summary.csv"))
    if not files:
        raise SystemExit(f"No shard*/summary.csv under {root}")

    frames = []
    for f in files:
        df = pd.read_csv(f)
        if len(df):
            frames.append(df.iloc[0].to_dict())
    if not frames:
        raise SystemExit("All shard summaries are empty")

    total = sum(float(r.get("n", 0)) for r in frames)
    if total <= 0:
        raise SystemExit("Total n is zero")

    row: dict[str, object] = {"method": a.method, "n": int(total)}
    for key in frames[0]:
        if key in ("method", "n"):
            continue
        vals = [(float(r[key]), float(r.get("n", 0))) for r in frames
                if key in r and r.get(key) is not None and pd.notna(r[key])]
        if vals:
            row[key] = sum(v * n for v, n in vals) / total

    out = Path(a.out) if a.out else root / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"wrote {out} from {len(files)} shards, total n={int(total)}")


if __name__ == "__main__":
    main()
