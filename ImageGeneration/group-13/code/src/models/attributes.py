"""性别/年龄属性模型（genderage.onnx, insightface buffalo_l 组件）v2.1

norm:
  "auto"  -> 读 ONNX 图前 8 节点名: 含 Sub+Mul => "raw"，否则 "pm127"；失败回退 "pm127"
  "pm127" -> (x-127.5)/128   （insightface 默认约定）
  "raw"   -> x 原样 [0,255]  （归一化已烘焙进图时的喂法）
  "raw01" -> x/255           （备用变体，供 attr_probe 对比）
pad: >1 时先 replicate 扩边再缩放（模拟更宽取景；1.0=不扩）
输出: dict(g, conf, margin, age, raw)
"""
from __future__ import annotations

import cv2
import numpy as np


def detect_norm(path):
    """返回 (norm 或 None, 说明)"""
    try:
        import onnx
    except Exception:
        return None, "no-onnx"
    try:
        graph = onnx.load(path).graph
        names = [n.name for n in graph.node[:8]]
        sub = any(s.startswith("Sub") or s.startswith("_minus") for s in names)
        mul = any(s.startswith("Mul") or s.startswith("_mul") for s in names)
        return ("raw" if (sub and mul) else "pm127"), f"sub={sub} mul={mul} nodes={names[:6]}"
    except Exception as e:
        return None, f"load-fail {type(e).__name__}: {str(e)[:60]}"


class GenderAgeONNX:
    NORMS = ("pm127", "raw", "raw01")

    def __init__(self, path="models/genderage.onnx", providers=None, norm="auto", pad=1.0):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(path, providers=providers or ["CPUExecutionProvider"])
        self.iname = self.sess.get_inputs()[0].name
        shape = self.sess.get_inputs()[0].shape
        h = shape[2] if isinstance(shape[2], int) else 96
        w = shape[3] if isinstance(shape[3], int) else 96
        self.size = (w, h)
        self.pad = float(pad or 1.0)

        if norm == "auto":
            det, why = detect_norm(path)
            print(f"[GenderAge] 自动检测: norm={det} ({why})")
            if det is None:
                det = "pm127"
                print("[GenderAge] -> 回退 pm127（装 onnx 可精确检测；或按 attr_probe 实测手动指定）")
        else:
            det = norm
        if det not in self.NORMS:
            raise ValueError(f"unknown norm: {det!r}, expect {self.NORMS} or 'auto'")
        self.norm = det
        print(f"[GenderAge] input={self.iname} shape={shape} norm={self.norm} pad={self.pad}")

    def _prep(self, bgr):
        if self.pad > 1.01:
            h, w = bgr.shape[:2]
            dy, dx = int(h * (self.pad - 1.0) / 2), int(w * (self.pad - 1.0) / 2)
            bgr = cv2.copyMakeBorder(bgr, dy, dy, dx, dx, cv2.BORDER_REPLICATE)
        return cv2.resize(bgr, self.size, interpolation=cv2.INTER_LINEAR)

    def _blob(self, bgr):
        img = self._prep(bgr)
        if self.norm == "raw":
            return cv2.dnn.blobFromImage(img, 1.0, self.size, 0, swapRB=True)
        if self.norm == "raw01":
            return cv2.dnn.blobFromImage(img, 1.0 / 255.0, self.size, 0, swapRB=True)
        return cv2.dnn.blobFromImage(img, 1.0 / 128.0, self.size,
                                     (127.5, 127.5, 127.5), swapRB=True)

    def predict(self, bgr):
        if bgr is None:
            return None
        try:
            outs = self.sess.run(None, {self.iname: self._blob(bgr)})
            v = np.concatenate([np.asarray(o).reshape(-1) for o in outs]).astype(np.float32)
            if v.size < 3:
                return None
            g = int(np.argmax(v[:2]))
            e = np.exp(v[:2] - np.max(v[:2]))
            conf = float(e[g] / e.sum())
            margin = float(abs(v[0] - v[1]) / 2.0)
            return dict(g=g, conf=conf, margin=margin, age=float(v[2]) * 100.0,
                        raw=[float(x) for x in v[:3]])
        except Exception as e:
            print("[GenderAge] predict 失败:", repr(e)[:120])
            return None