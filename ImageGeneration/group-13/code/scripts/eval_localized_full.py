"""Full metrics for Localized-simple output, no G load, CPU."""
from __future__ import annotations
import argparse, csv, glob, os, sys, time
import cv2
import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

ROOT = "/home/chy/face_anon"
sys.path.insert(0, ROOT)
from src.config import Cfg
from src.data.align import Aligner, transform_bbox
from src.data.mask import build_mask
from src.models.nonid import TorchFeatureE
from src.models.identity import build_id_evaluator, FacenetID
from src.models.quality import LPIPSMetric
from src.models.attributes import GenderAgeONNX
from src.evaluate import ssim_np, landmark_metrics
from src.nonid_metrics import face_crop, face_ssim, bg_ssim, crease_ratio
from src.utils import cos_np, ensure_dir, to_tensor

EXTS = (".jpg", ".jpeg", ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_dir", default="face_data/test")
    ap.add_argument("--pred_dir", default="outputs/localized_simple")
    ap.add_argument("--out_dir", default="outputs/localized_simple_metrics_full")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=8)
    a = ap.parse_args()

    cfg = Cfg.load("configs/full16k_v7.yaml", out_dir=a.out_dir, lora_path="", res=512)
    cfg.device = "cpu"
    aligner = Aligner(cfg)
    id_eval = build_id_evaluator(cfg, aligner)
    id_cross = FacenetID(cfg.device)
    E = TorchFeatureE(cfg.e_backbone, cfg.e_layer, cfg.device, crop=cfg.e_crop, center=True).eval()
    if os.path.isfile("models/e_mean_full16k_v7.pt"):
        E.set_mean(torch.load("models/e_mean_full16k_v7.pt", map_location="cpu"))
    lpips = LPIPSMetric(cfg.lpips_net, cfg.device)
    attr = GenderAgeONNX("models/genderage.onnx", norm="auto")

    pmap = {}
    for p in glob.glob(os.path.join(a.pred_dir, "**", "*.png"), recursive=True):
        pmap[os.path.splitext(os.path.basename(p))[0]] = p
    src = []
    for e in EXTS:
        src += glob.glob(os.path.join(a.src_dir, f"*{e}"))
    src = sorted(set(src))[a.shard::a.num_shards]
    out = ensure_dir(os.path.join(a.out_dir, f"shard{a.shard}"))
    rows = []
    t0 = time.time()
    for i, path in enumerate(src, 1):
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem not in pmap:
            continue
        try:
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            f = aligner.primary_face(bgr)
            if f is None:
                continue
            img512, M = aligner.warp_from_kps(bgr, f["kps5"], 512)
            lms = f["lms106"] if f.get("lms106") is not None else f["kps5"]
            lms512 = cv2.transform(np.asarray(lms, np.float32).reshape(1, -1, 2), M)[0]
            bbox512 = transform_bbox(f["bbox"], M)
            mask = build_mask(lms512, (512, 512), mode=cfg.mask_mode,
                              keep=cfg.keep_regions, dilate=cfg.dilate, bbox=bbox512)
            pred = cv2.resize(cv2.imread(pmap[stem]), (512, 512), interpolation=cv2.INTER_AREA)
            x = to_tensor(img512, cfg.device)
            y = to_tensor(pred, cfg.device)
        except Exception as e:
            print(f"[loc] skip {stem}: {repr(e)[:100]}", flush=True)
            continue

        with torch.no_grad():
            eo, ex = E(x), E(y)
            nonid = float((eo * ex).sum())
            E.center = False
            nonid_raw = float((E(x) * E(y)).sum())
            E.center = True
            e0, e1 = id_eval.embed(img512), id_eval.embed_generated(pred)
            id_arc = float(cos_np(e0, e1)) if (e0 is not None and e1 is not None) else None
            id_fn = float((id_cross(x) * id_cross(y)).sum())
            lp = float(lpips(y, x).mean())
            fo = face_crop(img512, mask)
            fb = face_crop(pred, mask)
            face_lp = float(lpips(to_tensor(fb, cfg.device), to_tensor(fo, cfg.device)).mean())
        m = dict(stem=stem, id_arcface=id_arc, id_facenet=id_fn, nonid=nonid,
                 nonid_raw=nonid_raw, lpips=lp, ssim=ssim_np(img512, pred),
                 face_lpips=face_lp,
                 face_ssim=face_ssim(img512, pred, mask),
                 bg_ssim=bg_ssim(img512, pred, mask),
                 crease_ratio=crease_ratio(img512, pred))
        m.update(landmark_metrics(aligner, img512, pred))
        pa, pb = attr.predict(img512), attr.predict(pred)
        if pa is not None and pb is not None:
            m["gender_match"] = float(pb["g"] == pa["g"])
            m["age_err"] = float(abs(pb["age"] - pa["age"]))
        rows.append(m)
        if i % 10 == 0 or i == len(src):
            el = time.time() - t0
            print(f"[loc] {i}/{len(src)} ok={len(rows)} elapsed={el/60:.1f}m eta={el/i*(len(src)-i)/60:.1f}m", flush=True)

    keys = ["stem", "id_arcface", "id_facenet", "nonid", "nonid_raw", "lpips",
            "ssim", "face_lpips", "face_ssim", "bg_ssim", "crease_ratio",
            "nme", "gender_match", "age_err", "d_pose"]
    with open(os.path.join(out, "per_image.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    mk = keys[1:]
    s = {"n": len(rows)}
    for k in mk:
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        if vals:
            s[k] = float(np.mean(vals))
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["method", "n"] + mk)
        w.writeheader()
        w.writerow(dict(method="localized_simple", **s))
    print("[loc] done", out, s, flush=True)


if __name__ == "__main__":
    main()
