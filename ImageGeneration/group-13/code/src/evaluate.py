"""指标计算：身份相似度(主/交叉模型)、非身份保持、感知质量、几何保持"""
from __future__ import annotations
import numpy as np
import cv2
import torch

from .utils import cos_np, to_tensor
from .models.quality import nr_quality_score

# 5 点头部姿态用的经典 3D 模型；顺序 [鼻, 眼1, 眼2, 嘴1, 嘴2]
_MODEL_5PT = np.array([[0.0, 0.0, 0.0],
                       [-225.0, 170.0, -135.0], [225.0, 170.0, -135.0],
                       [-150.0, -150.0, -125.0], [150.0, -150.0, -125.0]], np.float64)


def estimate_pose(kps5, size=512):
    """返回 [yaw, pitch, roll]（度），失败返回 None。
    kps5 顺序: [左眼, 右眼, 鼻, 左嘴角, 右嘴角]"""
    try:
        img_pts = np.array([kps5[2], kps5[0], kps5[1], kps5[3], kps5[4]], np.float64)
        focal = float(size)
        cam = np.array([[focal, 0, size / 2.0],
                        [0, focal, size / 2.0],
                        [0, 0, 1]], np.float64)
        ok, rvec, _ = cv2.solvePnP(_MODEL_5PT, img_pts, cam, np.zeros((4, 1)),
                                   flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        return np.array([yaw, pitch, roll])
    except Exception:
        return None


def ssim_np(a, b):
    try:
        from skimage.metrics import structural_similarity as ssim
        return float(ssim(a, b, channel_axis=2, data_range=255))
    except Exception:
        return None


def landmark_metrics(aligner, img_orig, img_anon):
    """NME（关键点归一化误差）与姿态角差，衡量表情/姿态是否保持"""
    fo = aligner.primary_face(img_orig)
    fa = aligner.primary_face(img_anon)
    if fo is None or fa is None:
        return dict(nme=None, d_pose=None)
    a = np.asarray(fo["kps5"], np.float32)
    b = np.asarray(fa["kps5"], np.float32)
    inter = float(np.linalg.norm(a[0] - a[1])) + 1e-6
    nme = float(np.mean(np.linalg.norm(a - b, axis=1)) / inter)
    po = estimate_pose(a, img_orig.shape[0])
    pa = estimate_pose(b, img_anon.shape[0])
    d_pose = None if (po is None or pa is None) else float(np.mean(np.abs(po - pa)))
    return dict(nme=nme, d_pose=d_pose)


def compute_metrics(cfg, aligner, orig_bgr, anon_bgr, E, id_eval, id_cross, lpips_fn):
    """orig_bgr / anon_bgr: BGR uint8, 同一几何（512 对齐图）"""
    m = {}
    # ---- 身份相似度：主模型（ArcFace ONNX 或 insightface）----
    eo = id_eval.embed(orig_bgr)
    ea = id_eval.embed_generated(anon_bgr)
    m["id_sim_arcface"] = cos_np(eo, ea) if (eo is not None and ea is not None) else None
    m["anon_success"] = (None if m["id_sim_arcface"] is None
                         else float(m["id_sim_arcface"] < cfg.tau_anon))

    with torch.no_grad():
        xo = to_tensor(orig_bgr, cfg.device)
        xa = to_tensor(anon_bgr, cfg.device)
        # ---- 身份相似度：交叉模型（FaceNet）----
        m["id_sim_facenet"] = float((id_cross(xo) * id_cross(xa)).sum(-1))
        # ---- 非身份特征保持（E 空间）----
        m["nonid_sim_E"] = float((E(xo) * E(xa)).sum(-1))
        # ---- 感知质量 ----
        m["lpips"] = float(lpips_fn(xa, xo).mean())

    m["ssim"] = ssim_np(orig_bgr, anon_bgr)
    m["nr_quality"] = nr_quality_score(anon_bgr)
    # ---- 几何：姿态保持 / 关键点误差 ----
    m.update(landmark_metrics(aligner, orig_bgr, anon_bgr))
    return m