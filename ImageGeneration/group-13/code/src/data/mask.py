from __future__ import annotations
import numpy as np
import cv2

# insightface 2d106 关键点分组
GROUPS_106 = {
    "contour":     list(range(0, 33)),
    "brows":       list(range(33, 43)),
    "nose_bridge": list(range(43, 52)),
    "eyes":        list(range(52, 72)),
    "nose":        list(range(72, 87)),
    "lips_outer":  list(range(87, 97)),
    "lips_inner":  list(range(97, 106)),
}
# 保留区域 → 106 点索引组（眼睛/眉毛左右分开，避免凸包把中间也带进来）
KEEP_MAP_106 = {
    "eyes":  [list(range(52, 62)), list(range(62, 72))],
    "eye":   [list(range(52, 62)), list(range(62, 72))],
    "brows": [list(range(33, 38)), list(range(38, 43))],
    "brow":  [list(range(33, 38)), list(range(38, 43))],
    "nose":  [list(range(72, 87))],
    "lips":  [list(range(87, 97))],
    "lip":   [list(range(87, 97))],
    "mouth": [list(range(87, 106))],
}


def _poly_multi(idx_lists, lms, hw):
    m = np.zeros(hw, np.uint8)
    for idx in idx_lists:
        pts = np.asarray(lms[idx], np.float32)
        if len(pts) >= 3:
            cv2.fillConvexPoly(m, cv2.convexHull(pts).astype(np.int32), 255)
    return m


def _ellipse_from_box(bbox, hw):
    x0, y0, x1, y1 = [float(v) for v in bbox]
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx, cy = (x0 + x1) / 2.0, y0 + 0.55 * h
    m = np.zeros(hw, np.uint8)
    cv2.ellipse(m, (int(cx), int(cy)), (int(0.52 * w), int(0.62 * h)), 0, 0, 360, 255, -1)
    return m


def _face_region_5pt(kps5, bbox, hw):
    if bbox is not None:
        return _ellipse_from_box(bbox, hw)
    le, re, nose, ml, mr = [np.asarray(p, np.float32) for p in kps5]
    d = float(np.linalg.norm(le - re)) + 1e-6
    cx = float((le[0] + re[0]) / 2.0)
    cy = float((le[1] + ml[1] + mr[1]) / 3.0)
    m = np.zeros(hw, np.uint8)
    cv2.ellipse(m, (int(cx), int(cy)), (int(0.95 * d), int(1.35 * d)), 0, 0, 360, 255, -1)
    return m


def _keep_from_5pt(kps5, keep, hw):
    le, re, nose, ml, mr = [np.asarray(p, np.float32) for p in kps5]
    d = float(np.linalg.norm(le - re)) + 1e-6
    m = np.zeros(hw, np.uint8)
    for name in (keep or ()):
        n = str(name).lower()
        if n in ("eyes", "eye"):
            r = int(0.22 * d)
            for p in (le, re):
                cv2.circle(m, (int(p[0]), int(p[1])), r, 255, -1)
        elif n in ("brows", "brow"):
            r, up = int(0.20 * d), int(0.28 * d)
            for p in (le, re):
                cv2.circle(m, (int(p[0]), int(p[1] - up)), r, 255, -1)
        elif n == "nose":
            cv2.circle(m, (int(nose[0]), int(nose[1])), int(0.24 * d), 255, -1)
        elif n in ("lips", "lip", "mouth"):
            r = int(0.30 * d)
            cx, cy = (ml[0] + mr[0]) / 2.0, (ml[1] + mr[1]) / 2.0
            cv2.ellipse(m, (int(cx), int(cy)), (r, max(2, int(0.62 * r))), 0, 0, 360, 255, -1)
    return m


def build_mask(lms, hw=(512, 512), mode="hull", keep=(), dilate=21,
               bbox=None, hair_ratio=0.45):
    """lms: (106,2) 或 (5,2)；bbox: 目标坐标系下的 [x0,y0,x1,y1]（5 点时强烈建议给）
       返回 uint8, 255 = 需要重绘（匿名区）, 0 = 保留"""
    lms = np.asarray(lms, np.float32).reshape(-1, 2)

    if len(lms) >= 106:
        m = _poly_multi([GROUPS_106["contour"]], lms, hw)
        keep_m = _poly_multi([g for n in (keep or ())
                              for g in KEEP_MAP_106.get(str(n).lower(), [])], lms, hw)
        top = float(lms[GROUPS_106["brows"]][:, 1].min())
        x_min = float(lms[GROUPS_106["contour"]][:, 0].min())
        x_max = float(lms[GROUPS_106["contour"]][:, 0].max())
        face_h = float(lms[GROUPS_106["contour"]][:, 1].max()) - top
    else:
        m = _face_region_5pt(lms, bbox, hw)
        keep_m = _keep_from_5pt(lms, keep, hw)
        top = float(lms[:, 1].min())
        x_min = float(bbox[0]) if bbox is not None else float(lms[:, 0].min()) - 20
        x_max = float(bbox[2]) if bbox is not None else float(lms[:, 0].max()) + 20
        face_h = float(lms[:, 1].max()) - top

    if mode == "hull_hair":     # 近似把头发区域也纳入匿名区
        y0 = int(max(0, top - hair_ratio * max(face_h, 1.0)))
        cv2.rectangle(m, (int(x_min), y0), (int(x_max), int(top) + 2), 255, -1)

    if dilate and dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1))
        m = cv2.dilate(m, k)

    if keep_m.any():
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (max(3, dilate + 1), max(3, dilate + 1)))
        m[cv2.dilate(keep_m, kk) > 0] = 0
    return m