"""Localized-style baseline, no LoRA, no candidates/X', no guided stage.

For each source: base SD inpainting + target-image gradient guidance (Localized Sec 2.2 style).
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Cfg
from src.pipeline import Anonymizer
from src.utils import to_bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_dir", required=True)
    ap.add_argument("--target", default="face_data/val/00001.png")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cfg", default="configs/localized_simple.yaml")
    ap.add_argument("--steps", type=int, default=45)
    ap.add_argument("--init_from", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    cfg = Cfg.load(a.cfg, out_dir=a.out_dir)
    cfg.steps = a.steps
    cfg.init_from = a.init_from
    A = Anonymizer(cfg)
    tgt = A.prepare(a.target)["t"]

    files = sorted(f for f in os.listdir(a.src_dir)
                   if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg"))
    if a.limit:
        files = files[:a.limit]
    print(f"[localized-simple] {len(files)} images; no LoRA; target={a.target}", flush=True)

    ok = fail = 0
    t0 = time.time()
    for i, f in enumerate(files, 1):
        src = os.path.join(a.src_dir, f)
        dst = os.path.join(a.out_dir, f)
        try:
            pack = A.prepare(src)
            img, info, hist = A.guided(pack, tgt, init_from=a.init_from, init_source="orig")
            cv2.imwrite(dst, to_bgr(img))
            ok += 1
        except Exception as e:
            fail += 1
            print(f"[localized-simple] fail {f}: {repr(e)[:160]}", flush=True)
        if i % 10 == 0 or i == len(files):
            el = time.time() - t0
            print(f"[localized-simple] {i}/{len(files)} ok={ok} fail={fail} "
                  f"elapsed={el/60:.1f}m eta={el/i*(len(files)-i)/60:.1f}m", flush=True)
    print(f"[localized-simple] done ok={ok} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
