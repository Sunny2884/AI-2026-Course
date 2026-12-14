# NEW — scripts/eval_lora.py
"""LoRA 前后对比评估：同一个 G、同一 seed/init，只切换 LoRA 开关。

输出:
  <out_dir>/images/<stem>_00_orig512.png / _02_pretrained.png / _03_lora.png / _04_compare.png
  <out_dir>/per_image.csv
  <out_dir>/summary.csv
  <out_dir>/report.json
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Cfg                              # noqa: E402
from src.pipeline import Anonymizer                     # noqa: E402
from src.models.nonid import TorchFeatureE, VAEFeatureE   # noqa: E402
from src.models.attributes import GenderAgeONNX        # noqa: E402
from src.models.lora import lora_scale, set_lora_scale  # noqa: E402
from src.evaluate import ssim_np, landmark_metrics      # noqa: E402
from src.nonid_metrics import (face_crop, face_ssim, bg_ssim,  # noqa: E402
                               crease_ratio)
from src.utils import cos_np, ensure_dir, save_json, strip, to_bgr, to_tensor  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def find_images(d):
    out = []
    for e in EXTS:
        out += glob.glob(os.path.join(d, "**", f"*{e}"), recursive=True)
        out += glob.glob(os.path.join(d, "**", f"*{e.upper()}"), recursive=True)
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--lora", default="models/lora_g.pt")
    ap.add_argument("--e_mean", default="models/e_mean.pt")
    ap.add_argument("--out_dir", default="outputs/eval_lora")
    ap.add_argument("--cfg", default="configs/default.yaml")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--init_from", type=float, default=0.35)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--e_crop", type=float, default=0.8)
    ap.add_argument("--e_center", type=int, default=1)
    ap.add_argument("--e_kind", default="resnet", choices=["resnet", "vae"])
    ap.add_argument("--lora_scale", type=float, default=1.0,
                    help="LoRA 强度倍数（1=训练时的 alpha/rank；0.5=半强度）")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if not os.path.isfile(a.lora):
        raise SystemExit(f"[eval] 找不到 LoRA 权重: {a.lora}")
    cfg = Cfg.load(a.cfg, out_dir=a.out_dir, lora_path=a.lora, res=a.size)
    cfg.seed = a.seed
    A = Anonymizer(cfg)
    dev = cfg.device

    E = TorchFeatureE(cfg.e_backbone, cfg.e_layer, dev,
                      crop=a.e_crop, center=bool(a.e_center)).eval()
    if a.e_kind == "vae":
        E = VAEFeatureE(A.G.vae, A.G.scaling, crop=a.e_crop,
                        center=bool(a.e_center), in_size=a.size).eval()
        print("[eval] E = VAE latent")
    if os.path.isfile(a.e_mean):
        E.set_mean(torch.load(a.e_mean, map_location="cpu"))
    elif a.e_center:
        raise SystemExit(f"[eval] e_center=1 但找不到均值: {a.e_mean}")

    try:
        attr = GenderAgeONNX("models/genderage.onnx", norm="auto")
    except Exception as e:
        attr = None
        print("[eval] genderage 不可用:", repr(e)[:100])

    full_scale = lora_scale(A.G.unet) * a.lora_scale
    print(f"[eval] LoRA scale={full_scale:.4f}  init_from={a.init_from} steps={a.steps}")

    imgs = find_images(a.img_dir)
    if a.limit > 0:
        imgs = imgs[:a.limit]
    if not imgs:
        raise SystemExit(f"[eval] {a.img_dir} 里没有图片")

    out = ensure_dir(a.out_dir)
    img_dir = ensure_dir(os.path.join(out, "images"))
    rows = []
    for i, p in enumerate(imgs, 1):
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            pack = A.prepare(p)
        except Exception as e:
            print(f"[eval] {i}/{len(imgs)} skip {stem}: {repr(e)[:100]}")
            continue
        if a.size != 512:
            import torch.nn.functional as F
            pack["img512"] = cv2.resize(pack["img512"], (a.size, a.size),
                                        interpolation=cv2.INTER_AREA)
            pack["mask"] = cv2.resize(pack["mask"], (a.size, a.size),
                                      interpolation=cv2.INTER_NEAREST)
            pack["t"] = F.interpolate(pack["t"], size=(a.size, a.size),
                                      mode="bilinear", align_corners=False)
            pack["mask_t"] = F.interpolate(pack["mask_t"], size=(a.size, a.size),
                                           mode="nearest")
        gen = torch.Generator(device=dev).manual_seed(a.seed + i)
        with torch.no_grad():
            init_lat = A.G._encode(pack["t"], pack["mask_t"], gen)[0]

        def gen_once(scale):
            set_lora_scale(A.G.unet, scale)
            with torch.no_grad():
                im, _ = A.G.generate(pack["t"], pack["mask_t"], seed=a.seed + i,
                                     steps=a.steps, init_latent=init_lat,
                                     init_from=a.init_from, verbose=False)
            return im * pack["mask_t"] + pack["t"] * (1 - pack["mask_t"])

        base_t = gen_once(0.0)
        lora_t = gen_once(full_scale)
        set_lora_scale(A.G.unet, full_scale)

        base, lora = to_bgr(base_t), to_bgr(lora_t)
        orig = pack["img512"]
        cv2.imwrite(os.path.join(img_dir, f"{stem}_00_orig512.png"), orig)
        cv2.imwrite(os.path.join(img_dir, f"{stem}_01_mask.png"), pack["mask"])
        cv2.imwrite(os.path.join(img_dir, f"{stem}_02_pretrained.png"), base)
        cv2.imwrite(os.path.join(img_dir, f"{stem}_03_lora.png"), lora)
        cv2.imwrite(os.path.join(img_dir, f"{stem}_04_compare.png"),
                    strip([orig, base, lora], ["orig", "G_pretrained", "G_LoRA"], h=320))

        def metrics(bgr):
            x = to_tensor(bgr, dev)
            with torch.no_grad():
                eo, ex = E(pack["t"]), E(x)
                nonid = float((eo * ex).sum())
                E.center = False
                nonid_raw = float((E(pack["t"]) * E(x)).sum())
                E.center = bool(a.e_center)
                id_arc = None
                e0, e1 = A.id_eval.embed(orig), A.id_eval.embed_generated(bgr)
                if e0 is not None and e1 is not None:
                    id_arc = float(cos_np(e0, e1))
                id_fn = float((A.id_cross(pack["t"]) * A.id_cross(x)).sum())
                lp = float(A.lpips(x, pack["t"]).mean())
                fo = face_crop(orig, pack["mask"])
                fb = face_crop(bgr, pack["mask"])
                face_lp = float(A.lpips(to_tensor(fb, dev),
                                        to_tensor(fo, dev)).mean())
            fss = face_ssim(orig, bgr, pack["mask"])
            bss = bg_ssim(orig, bgr, pack["mask"])
            crease = crease_ratio(orig, bgr)
            m = dict(id_arcface=id_arc, id_facenet=id_fn, nonid=nonid,
                     nonid_raw=nonid_raw, lpips=lp, ssim=ssim_np(orig, bgr),
                     face_lpips=face_lp, face_ssim=fss, bg_ssim=bss,
                     crease_ratio=crease)
            m.update(landmark_metrics(A.aligner, orig, bgr))
            if attr is not None:
                pa, pb = attr.predict(orig), attr.predict(bgr)
                if pa is not None and pb is not None:
                    m["gender"] = int(pb["g"])
                    m["gender_match"] = float(pb["g"] == pa["g"])
                    m["age"] = float(pb["age"])
                    m["age_err"] = float(abs(pb["age"] - pa["age"]))
            return m

        mb, ml = metrics(base), metrics(lora)
        row = dict(stem=stem, path=p)
        for k, v in mb.items():
            row[f"pretrained_{k}"] = v
        for k, v in ml.items():
            row[f"lora_{k}"] = v
        rows.append(row)
        print(f"[eval] {i}/{len(imgs)} {stem}  id {mb.get('id_arcface')} -> {ml.get('id_arcface')}  "
              f"nonid {mb.get('nonid'):.3f} -> {ml.get('nonid'):.3f}", flush=True)

    if not rows:
        raise SystemExit("[eval] 没有成功样本")

    keys = ["stem"]
    for r in rows:
        for k in r:
            if k.startswith(("pretrained_", "lora_")) and k not in keys:
                keys.append(k)
    with open(os.path.join(out, "per_image.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})

    metrics_keys = ["id_arcface", "id_facenet", "nonid", "nonid_raw", "lpips", "ssim",
                    "face_lpips", "face_ssim", "bg_ssim", "crease_ratio",
                    "nme", "gender_match", "age_err", "d_pose"]
    summ = {}
    for meth in ("pretrained", "lora"):
        s = {}
        for k in metrics_keys:
            v = [r.get(f"{meth}_{k}") for r in rows]
            v = [float(x) for x in v if isinstance(x, (int, float))]
            if v:
                s[k] = float(np.mean(v))
        s["n"] = len(rows)
        summ[meth] = s

    csv_keys = ["method", "n"] + metrics_keys
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=csv_keys)
        w.writeheader()
        for meth in ("pretrained", "lora"):
            w.writerow({"method": meth, "n": summ[meth].get("n", len(rows)),
                        **{k: summ[meth].get(k, "") for k in metrics_keys}})
        d = {"method": "delta(lora-pretrained)", "n": len(rows)}
        for k in metrics_keys:
            if k in summ["lora"] and k in summ["pretrained"]:
                d[k] = round(summ["lora"][k] - summ["pretrained"][k], 6)
        w.writerow(d)

    id_win = 0
    non_win = 0
    for r in rows:
        a0, a1 = r.get("pretrained_id_arcface"), r.get("lora_id_arcface")
        if isinstance(a0, (int, float)) and isinstance(a1, (int, float)) and a1 < a0:
            id_win += 1
        b0, b1 = r.get("pretrained_nonid"), r.get("lora_nonid")
        if isinstance(b0, (int, float)) and isinstance(b1, (int, float)) and b1 > b0:
            non_win += 1
    rep = dict(n=len(rows), summary=summ,
               id_improved=id_win, nonid_improved=non_win,
               id_improved_pct=100.0 * id_win / len(rows),
               nonid_improved_pct=100.0 * non_win / len(rows),
               config=dict(lora=a.lora, steps=a.steps, init_from=a.init_from,
                           e_crop=a.e_crop, e_center=a.e_center, seed=a.seed,
                           lora_scale=a.lora_scale))
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2, default=str)

    print("-" * 78)
    print(f"{'method':12s}{'n':>4s}{'id↓':>9s}{'nonid↑':>9s}{'raw↑':>9s}"
          f"{'LPIPS↓':>9s}{'SSIM↑':>9s}{'NME↓':>8s}{'gender↑':>9s}{'ageErr↓':>9s}")
    for meth in ("pretrained", "lora"):
        s = summ[meth]
        print(f"{meth:12s}{s['n']:4d}{s.get('id_arcface', float('nan')):9.3f}"
              f"{s.get('nonid', float('nan')):9.3f}{s.get('nonid_raw', float('nan')):9.3f}"
              f"{s.get('lpips', float('nan')):9.3f}{s.get('ssim', float('nan')):9.3f}"
              f"{s.get('nme', float('nan')):8.3f}{s.get('gender_match', float('nan')):9.3f}"
              f"{s.get('age_err', float('nan')):9.2f}")
    print("-" * 78)
    print(f"[eval] id improved {id_win}/{len(rows)}; nonid improved {non_win}/{len(rows)}")
    print(f"[eval] 写入 {out}")


if __name__ == "__main__":
    main()
