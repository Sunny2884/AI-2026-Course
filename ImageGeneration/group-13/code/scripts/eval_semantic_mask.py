"""Semantic-mask inference on 2k test with existing LoRA (no retraining)."""
from __future__ import annotations
import argparse, csv, glob, os, sys, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/home/chy/face_anon"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party/Face-Anonymization"))
from src.config import Cfg
from src.pipeline import Anonymizer
from src.models.nonid import TorchFeatureE
from src.models.attributes import GenderAgeONNX
from src.models.lora import lora_scale, set_lora_scale
from src.evaluate import ssim_np, landmark_metrics
from src.nonid_metrics import face_crop, face_ssim, bg_ssim, crease_ratio
from src.utils import cos_np, ensure_dir, to_bgr, to_tensor
from FaceParsing.interface import FaceParsing

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
LABELS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
EXCLUDED = [3]


def find_images(d):
    out = []
    for e in EXTS:
        out += glob.glob(os.path.join(d, "**", f"*{e}"), recursive=True)
        out += glob.glob(os.path.join(d, "**", f"*{e.upper()}"), recursive=True)
    return sorted(set(out))


def semantic_mask(parser, x):
    # x: [3,512,512] normalized [-1,1]
    x_in = x.unsqueeze(0) if x.dim() == 3 else x
    pred = parser(x_in)[0]
    mask = torch.zeros_like(pred, dtype=torch.float32)
    for lab in LABELS:
        mask = torch.maximum(mask, (pred == lab).float())
    if EXCLUDED:
        preserve = torch.zeros_like(mask)
        for lab in EXCLUDED:
            b = (pred == lab).float().cpu().numpy().astype(np.uint8)
            b = cv2.dilate(b, np.ones((7, 7), np.uint8))
            preserve = torch.maximum(preserve, torch.from_numpy(b).to(mask.device).float())
        mask = mask * (1.0 - preserve)
    return mask.unsqueeze(0).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", default="face_data/test")
    ap.add_argument("--ckpt", default="models/lora_g_full16k_v7.pt")
    ap.add_argument("--out_dir", default="outputs/semantic_mask_lora06")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--init_from", type=float, default=0.3)
    ap.add_argument("--scale", type=float, default=0.6)
    a = ap.parse_args()

    cfg = Cfg.load("configs/full16k_v7.yaml", out_dir=a.out_dir, lora_path=a.ckpt, res=512)
    cfg.seed = 0
    A = Anonymizer(cfg)
    parser = FaceParsing(cfg.device)
    E = TorchFeatureE(cfg.e_backbone, cfg.e_layer, cfg.device, crop=cfg.e_crop, center=True).eval()
    if os.path.isfile("models/e_mean_full16k_v7.pt"):
        E.set_mean(torch.load("models/e_mean_full16k_v7.pt", map_location="cpu"))
    try:
        attr = GenderAgeONNX("models/genderage.onnx", norm="auto")
    except Exception:
        attr = None
    full = lora_scale(A.G.unet)
    set_lora_scale(A.G.unet, full * a.scale)

    imgs = find_images(a.test_dir)
    if a.limit:
        imgs = imgs[:a.limit]
    imgs = imgs[a.shard::a.num_shards]
    out = ensure_dir(os.path.join(a.out_dir, f"shard{a.shard}"))
    img_dir = ensure_dir(os.path.join(out, "images"))
    rows = []
    t0 = time.time()
    for i, p in enumerate(imgs, 1):
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            pack = A.prepare(p)
            with torch.no_grad():
                mask = semantic_mask(parser, pack["t"])
                if float(mask.sum()) < 100:
                    raise RuntimeError("empty semantic mask")
                gen = torch.Generator(device=cfg.device).manual_seed(cfg.seed + i)
                init_lat = A.G._encode(pack["t"], mask, gen)[0]
                im, _ = A.G.generate(pack["t"], mask, seed=cfg.seed + i,
                                     steps=a.steps, init_latent=init_lat,
                                     init_from=a.init_from, verbose=False)
            out_t = im * mask + pack["t"] * (1 - mask)
            bgr = to_bgr(out_t)
            x = to_tensor(bgr, cfg.device)
        except Exception as e:
            print(f"[sem] {i}/{len(imgs)} skip {stem}: {repr(e)[:100]}", flush=True)
            continue

        with torch.no_grad():
            eo, ex = E(pack["t"]), E(x)
            nonid = float((eo * ex).sum())
            E.center = False
            nonid_raw = float((E(pack["t"]) * E(x)).sum())
            E.center = True
            id_arc = None
            e0, e1 = A.id_eval.embed(pack["img512"]), A.id_eval.embed_generated(bgr)
            if e0 is not None and e1 is not None:
                id_arc = float(cos_np(e0, e1))
            id_fn = float((A.id_cross(pack["t"]) * A.id_cross(x)).sum())
            lp = float(A.lpips(x, pack["t"]).mean())
            fo = face_crop(pack["img512"], pack["mask"])
            fb = face_crop(bgr, pack["mask"])
            face_lp = float(A.lpips(to_tensor(fb, cfg.device), to_tensor(fo, cfg.device)).mean())
        m = dict(stem=stem, id_arcface=id_arc, id_facenet=id_fn, nonid=nonid,
                 nonid_raw=nonid_raw, lpips=lp, ssim=ssim_np(pack["img512"], bgr),
                 face_lpips=face_lp,
                 face_ssim=face_ssim(pack["img512"], bgr, mask.cpu().numpy()[0, 0] * 255),
                 bg_ssim=bg_ssim(pack["img512"], bgr, mask.cpu().numpy()[0, 0] * 255),
                 crease_ratio=crease_ratio(pack["img512"], bgr))
        m.update(landmark_metrics(A.aligner, pack["img512"], bgr))
        if attr is not None:
            pa, pb = attr.predict(pack["img512"]), attr.predict(bgr)
            if pa is not None and pb is not None:
                m["gender_match"] = float(pb["g"] == pa["g"])
                m["age_err"] = float(abs(pb["age"] - pa["age"]))
        rows.append(m)
        cv2.imwrite(os.path.join(img_dir, f"{stem}_semantic.png"), bgr)
        if i % 10 == 0 or i == len(imgs):
            el = time.time() - t0
            print(f"[sem] {i}/{len(imgs)} ok={len(rows)} elapsed={el/60:.1f}m "
                  f"eta={el/i*(len(imgs)-i)/60:.1f}m", flush=True)

    if not rows:
        raise SystemExit("no successful rows")
    keys = ["stem", "id_arcface", "id_facenet", "nonid", "nonid_raw", "lpips",
            "ssim", "face_lpips", "face_ssim", "bg_ssim", "crease_ratio",
            "nme", "gender_match", "age_err", "d_pose"]
    with open(os.path.join(out, "per_image.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    mk = ["id_arcface", "id_facenet", "nonid", "nonid_raw", "lpips", "ssim",
          "face_lpips", "face_ssim", "bg_ssim", "crease_ratio", "nme",
          "gender_match", "age_err", "d_pose"]
    s = {}
    for k in mk:
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        if vals:
            s[k] = float(np.mean(vals))
    s["n"] = len(rows)
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["method", "n"] + mk)
        w.writeheader()
        w.writerow(dict(method="semantic_lora06", **s))
    print("[sem] done", out, s, flush=True)


if __name__ == "__main__":
    main()

