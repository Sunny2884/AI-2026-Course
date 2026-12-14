from __future__ import annotations
import numpy as np
import cv2


def ort_providers():
    """按实际可用 provider 生成列表，避免 CUDA provider 缺失时报错"""
    try:
        import onnxruntime as ort
        ps = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
              if p in ort.get_available_providers()]
        return ps or ["CPUExecutionProvider"]
    except Exception:
        return ["CPUExecutionProvider"]


def transform_bbox(bbox, M):
    """把原图坐标系下的 bbox 用仿射矩阵 M 变换到目标坐标系"""
    x0, y0, x1, y1 = [float(v) for v in np.asarray(bbox).reshape(-1)[:4]]
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    out = cv2.transform(pts.reshape(1, -1, 2), M)[0]
    return np.array([out[:, 0].min(), out[:, 1].min(),
                     out[:, 0].max(), out[:, 1].max()], np.float32)


class _MTCNNFaces:
    """MTCNN 封装：5 点顺序 = 左眼, 右眼, 鼻, 左嘴角, 右嘴角（与 ARC_SRC 一致）"""

    def __init__(self, device="cuda"):
        from facenet_pytorch import MTCNN
        self.m = MTCNN(keep_all=True, device=device, post_process=False,
                       select_largest=False, min_face_size=40)

    def faces(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, probs, lms = self.m.detect(rgb, landmarks=True)
        out = []
        if boxes is None:
            return out
        for b, p, l in zip(boxes, probs, lms):
            if p is None or l is None:
                continue
            out.append(dict(kps5=np.asarray(l, np.float32),
                            bbox=np.asarray(b, np.float32),
                            score=float(p), lms106=None))
        return out


class Aligner:
    """检测 + 5 点相似变换对齐。后端优先级：insightface → MTCNN"""

    ARC_SRC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)

    def __init__(self, cfg):
        self.cfg = cfg
        self.app = None
        self.mtcnn = None
        self.backend = None
        try:
            from insightface.app import FaceAnalysis
            self.app = FaceAnalysis(name=cfg.if_pack, providers=ort_providers())
            self.app.prepare(ctx_id=0, det_size=(cfg.det_size, cfg.det_size))
            self.backend = "insightface"
            print("[Aligner] backend = insightface（含 106 点，支持精细局部掩码）")
        except Exception as e:
            print("[Aligner] insightface 不可用 ->", repr(e)[:160])
            self.mtcnn = _MTCNNFaces(cfg.device)
            self.backend = "mtcnn"
            print("[Aligner] backend = MTCNN（回退：5 点，局部保留区域用几何近似）")

    def faces(self, bgr):
        if self.backend == "mtcnn":
            return self.mtcnn.faces(bgr)
        out = []
        for f in self.app.get(bgr):
            lm = getattr(f, "landmark_2d_106", None)
            out.append(dict(kps5=np.asarray(f.kps, np.float32),
                            bbox=np.asarray(f.bbox, np.float32),
                            score=float(getattr(f, "det_score", 1.0)),
                            lms106=None if lm is None else np.asarray(lm, np.float32)))
        return out

    def primary_face(self, bgr):
        fs = self.faces(bgr)
        if not fs:
            return None
        return max(fs, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))

    def warp_from_kps(self, bgr, kps5, size=112):
        kps5 = np.asarray(kps5, np.float32).reshape(-1, 2)
        M, _ = cv2.estimateAffinePartial2D(kps5, self.ARC_SRC, method=cv2.LMEDS)
        if M is None:
            M = cv2.getAffineTransform(kps5[:3], self.ARC_SRC[:3])
        s = float(size) / 112.0
        Ms = M.copy()
        Ms[:, :2] *= s
        Ms[:, 2] *= s
        out = cv2.warpAffine(bgr, Ms, (size, size), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        return out, Ms

    def align112(self, bgr):
        f = self.primary_face(bgr)
        if f is None:
            raise RuntimeError("未检测到人脸")
        img, M = self.warp_from_kps(bgr, f["kps5"], 112)
        return img, M, f

    def align512(self, bgr):
        f = self.primary_face(bgr)
        if f is None:
            raise RuntimeError("未检测到人脸")
        img, M = self.warp_from_kps(bgr, f["kps5"], 512)
        return img, M, f