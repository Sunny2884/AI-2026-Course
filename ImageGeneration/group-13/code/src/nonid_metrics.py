"""可解释的非身份（utility）指标：face crop、背景、眼睑褶皱。

这些指标不是为了替代所有评价，而是替代“全图 E 余弦”作为主 nonid 证据。
- face_ssim / face_lpips：只在对齐后的人脸 bbox 上算；
- bg_ssim：mask 外区域，衡量背景/头发/服饰；
- crease_ratio：上眼睑带 Laplacian 能量比，抓“双眼皮被磨平”。
"""
from __future__ import annotations
import numpy as np
import cv2

try:
    from skimage.metrics import structural_similarity as _ssim
except Exception:
    _ssim = None


def crease_mask(size: int) -> np.ndarray:
    """上眼睑窄带软 mask（ARC 5 点坐标/112 归一化，y 略高于眼中心）。"""
    ys = np.linspace(0, 1, size, dtype=np.float32)[:, None]
    xs = np.linspace(0, 1, size, dtype=np.float32)[None, :]
    m = np.zeros((size, size), np.float32)
    for cx, cy in ((38.2946 / 112, 51.6963 / 112 - 0.030),
                   (73.5318 / 112, 51.5014 / 112 - 0.030)):
        m = np.maximum(m, np.exp(-(((xs - cx) / 0.090) ** 2 +
                                   ((ys - cy) / 0.028) ** 2) / 2))
    return np.clip(m, 0, 1)


def crease_energy(bgr: np.ndarray) -> float:
    """上眼睑带的高频（Laplacian）能量；越高越可能有双眼皮褶皱。"""
    if bgr is None:
        return 0.0
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = crease_mask(min(h, w))
    if m.shape != gray.shape:
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return float(np.mean(lap * lap * m))


def crease_ratio(orig_bgr: np.ndarray, anon_bgr: np.ndarray) -> float:
    """anon/orig 的褶皱能量比；1=保持，<1=被磨平。裁剪到 [0,2]。"""
    e0 = crease_energy(orig_bgr)
    e1 = crease_energy(anon_bgr)
    return float(np.clip(e1 / (e0 + 1e-6), 0.0, 2.0))


def face_bbox(mask: np.ndarray, pad: float = 0.06):
    """由二值 mask 估计人脸 bbox；失败则整图。"""
    if mask is None:
        h, w = 512, 512
        return 0, 0, w, h
    m = mask
    if m.ndim == 3:
        m = m[..., 0]
    ys, xs = np.where(m > 127)
    h, w = m.shape[:2]
    if len(xs) < 10:
        return 0, 0, w, h
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    dx, dy = int((x1 - x0) * pad), int((y1 - y0) * pad)
    return max(0, x0 - dx), max(0, y0 - dy), min(w, x1 + dx), min(h, y1 + dy)


def face_crop(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = face_bbox(mask)
    return bgr[y0:y1, x0:x1]


def face_ssim(orig_bgr: np.ndarray, anon_bgr: np.ndarray,
              mask: np.ndarray) -> float:
    if _ssim is None:
        return 0.0
    x0, y0, x1, y1 = face_bbox(mask)
    a, b = orig_bgr[y0:y1, x0:x1], anon_bgr[y0:y1, x0:x1]
    try:
        return float(_ssim(a, b, channel_axis=2, data_range=255))
    except Exception:
        return 0.0


def bg_ssim(orig_bgr: np.ndarray, anon_bgr: np.ndarray,
            mask: np.ndarray) -> float:
    """mask 外区域的 SSIM（背景/头发/衣服保持）。"""
    if _ssim is None:
        return 0.0
    m = mask
    if m.ndim == 3:
        m = m[..., 0]
    m = (m > 127).astype(np.float32)
    try:
        _, smap = _ssim(orig_bgr, anon_bgr, channel_axis=2,
                        data_range=255, full=True)
        out = smap.mean(-1) if smap.ndim == 3 else smap
        sel = m < 0.5
        return float(out[sel].mean()) if sel.any() else 0.0
    except Exception:
        return 0.0
