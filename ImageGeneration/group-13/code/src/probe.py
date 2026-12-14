from __future__ import annotations
import os
import glob
import numpy as np
import torch

from .utils import cos_np, to_tensor


def _list_identities(root):
    ids = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            imgs = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
                imgs += glob.glob(os.path.join(p, ext))
            if len(imgs) >= 2:
                ids.append((d, sorted(imgs)))
    return ids


def run_identity_probe(data_root, E, id_enc, aligner, out_csv=None, max_ids=200):
    """E 的"非身份性"验证：用 E 特征做身份验证的 AUC 应接近 0.5。

    数据目录结构: data_root/<id>/*.jpg （每人 ≥2 张；可用 LFW 或自建）
    输出: E-AUC vs ArcFace-AUC，写入 CSV（report/PPT 用）
    """
    import cv2
    from sklearn.metrics import roc_auc_score
    ids = _list_identities(data_root)[:max_ids]
    if len(ids) < 5:
        print("[probe] 数据不足（需 ≥5 个身份，且每人 ≥2 张）")
        return None

    def feat_E(bgr):
        with torch.no_grad():
            return E(to_tensor(bgr, E.mean.device if hasattr(E, "mean") else "cuda"))[0].cpu().numpy()

    pos, neg = [], []
    embs_e, embs_a = {}, {}
    for name, paths in ids:
        for p in paths[:6]:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            embs_e[p] = feat_E(bgr)
            embs_a[p] = id_enc.embed(bgr)
        ps = [p for p in paths[:6] if p in embs_e]
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                pos.append((ps[i], ps[j]))
    ids_ = list(embs_e.keys())
    rng = np.random.RandomState(0)
    for _ in range(min(len(pos) * 2, 2000)):
        i, j = rng.randint(len(ids_)), rng.randint(len(ids_))
        if os.path.dirname(ids_[i]) != os.path.dirname(ids_[j]):
            neg.append((ids_[i], ids_[j]))

    def auc(embs):
        y, s = [], []
        for a, b in pos:
            if embs.get(a) is None or embs.get(b) is None:
                continue
            y.append(1); s.append(cos_np(embs[a], embs[b]))
        for a, b in neg:
            if embs.get(a) is None or embs.get(b) is None:
                continue
            y.append(0); s.append(cos_np(embs[a], embs[b]))
        return float(roc_auc_score(y, s)) if len(set(y)) > 1 else None

    res = dict(n_ids=len(ids), n_pos=len(pos), n_neg=len(neg),
               auc_E=auc(embs_e), auc_arcface=auc(embs_a))
    print(f"[probe] {res}")
    if out_csv:
        import csv
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            for k, v in res.items():
                w.writerow([k, v])
    return res