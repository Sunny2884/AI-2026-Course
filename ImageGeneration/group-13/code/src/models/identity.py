"""身份相关模型集合（整文件覆盖版）

包含：
  InsightFaceID      -- insightface python 包（懒加载，未安装时实例化即抛错，由工厂兜住）
  ArcFaceONNX        -- 纯 ONNX 推理（只需 models/w600k_r50.onnx）
  ArcFaceOnnxID      -- ArcFaceONNX + 外部对齐器（MTCNN 或 insightface）= 完整身份编码器
  FacenetID          -- torch 版 FaceNet，可微（引导阶段的身份约束 + 交叉评价）
  FaceNetIDEval      -- FaceNet 版评价器（最后回退）
  build_id_evaluator -- 自动回退工厂：insightface -> ONNX -> FaceNet

另有兼容别名：FaceNetID / FacenetIDEval，避免历史拼写造成 ImportError。
"""
from __future__ import annotations
import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 0) 工具
# ============================================================
def _l2(v):
    v = np.asarray(v, np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def _prefer_cpu_providers():
    """人脸识别 ONNX 默认走 CPU：毫秒级，且 sm_120 上 ORT-CUDA 可能缺内核"""
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
        if "CPUExecutionProvider" in avail:
            return ["CPUExecutionProvider"]
        return avail or ["CPUExecutionProvider"]
    except Exception:
        return ["CPUExecutionProvider"]


# ============================================================
# 1) insightface python 包（最优：106 点 + ArcFace）
# ============================================================
class InsightFaceID:
    def __init__(self, cfg, aligner=None):
        from insightface.app import FaceAnalysis          # 未安装 -> ImportError，由工厂捕获
        from ..data.align import ort_providers            # 复用 align.py 的 provider 工具
        self.cfg = cfg
        if aligner is not None and getattr(aligner, "backend", None) == "insightface":
            self.app = aligner.app
        else:
            self.app = FaceAnalysis(name=getattr(cfg, "if_pack", "buffalo_l"),
                                    providers=ort_providers())
            self.app.prepare(ctx_id=0, det_size=(cfg.det_size, cfg.det_size))

    def embed(self, bgr):
        fs = self.app.get(bgr)
        if not fs:
            return None
        f = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        emb = getattr(f, "normed_embedding", None)
        return _l2(emb if emb is not None else f.embedding)

    def embed_aligned(self, bgr112):
        return self.embed(bgr112)

    def embed_generated(self, bgr512):
        up = cv2.resize(bgr512, (1024, 1024), interpolation=cv2.INTER_CUBIC)
        e = self.embed(up)
        return e if e is not None else self.embed_aligned(cv2.resize(bgr512, (112, 112)))


# ============================================================
# 2) ArcFace(ONNX)：不需要 insightface 包，只需 w600k_r50.onnx
# ============================================================
class ArcFaceONNX:
    """预处理与 insightface 官方一致：BGR->RGB, (x-127.5)/127.5, 112x112, NCHW"""

    def __init__(self, onnx_path, providers=None, threads=4):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, sess_options=so,
                                         providers=providers or _prefer_cpu_providers())
        self.iname = self.sess.get_inputs()[0].name
        print(f"[ArcFaceONNX] {os.path.basename(onnx_path)}  "
              f"input={self.iname} {self.sess.get_inputs()[0].shape}")

    def get_feat(self, img112_bgr):
        if img112_bgr.shape[0] != 112 or img112_bgr.shape[1] != 112:
            img112_bgr = cv2.resize(img112_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(img112_bgr, 1.0 / 127.5, (112, 112),
                                     (127.5, 127.5, 127.5), swapRB=True)
        emb = self.sess.run(None, {self.iname: blob})[0].reshape(-1).astype(np.float32)
        return _l2(emb)


class ArcFaceTorch(nn.Module):
    """可微 ArcFace（把 w600k_r50.onnx 转成 PyTorch，冻结）。

    输入：RGB、[-1,1]、(B,3,H,W)（训练里的 img 就是这种格式）
    内部 resize 到 112x112（512 对齐图缩回 112 等价于 ArcFace 对齐裁剪）。
    输出：L2 归一化的 512-D embedding。
    用途：训练时替代 FaceNet 做 l_anon，保证“训练优化的身份”和“测试的 ArcFace”一致。
    """

    def __init__(self, onnx_path="models/w600k_r50.onnx", device="cuda"):
        super().__init__()
        import onnx2torch
        m = onnx2torch.convert(onnx_path)
        for p in m.parameters():
            p.requires_grad_(False)
        self.net = m.eval().to(device)
        self._dev = device

    def forward(self, x):
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        e = self.net(x.float())
        return F.normalize(e.flatten(1), dim=-1)


class ArcFaceOnnxID:
    """ArcFace(ONNX) + 外部对齐器组成的完整身份编码器"""

    def __init__(self, onnx_path, aligner, providers=None):
        self.aligner = aligner
        self.net = ArcFaceONNX(onnx_path, providers=providers)

    def embed(self, bgr):
        f = self.aligner.primary_face(bgr)
        if f is None:
            return None
        img112, _ = self.aligner.warp_from_kps(bgr, f["kps5"], 112)
        return self.net.get_feat(img112)

    def embed_aligned(self, bgr112):
        return self.net.get_feat(bgr112)

    def embed_generated(self, bgr512):
        up = cv2.resize(bgr512, (1024, 1024), interpolation=cv2.INTER_CUBIC)
        e = self.embed(up)
        return e if e is not None else self.net.get_feat(cv2.resize(bgr512, (112, 112)))


def find_arcface_onnx(cfg):
    cands = [getattr(cfg, "arcface_onnx", "") or "",
             "models/w600k_r50.onnx",
             "models/buffalo_l/w600k_r50.onnx",
             os.path.expanduser("~/.insightface/models/buffalo_l/w600k_r50.onnx"),
             os.path.expanduser("~/.insightface/models/antelopev2/glintr100.onnx")]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return None


# ============================================================
# 3) FaceNet（torch，可微）
# ============================================================
class FacenetID(nn.Module):
    """① 引导阶段的身份硬约束（可微）② 交叉评价模型"""

    def __init__(self, device="cuda"):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1
        self.m = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.device = device

    def forward(self, x):
        """x: (B,3,H,W) in [-1,1] -> (B,512) L2 normalized"""
        x = F.interpolate(x, size=160, mode="bilinear", align_corners=False)
        z = (x + 1) * 127.5
        z = (z - 127.5) / 128.0
        return F.normalize(self.m(z), dim=-1)


# ============================================================
# 4) FaceNet 版身份评价器（最后的回退，接口与其他两个一致）
# ============================================================
class FaceNetIDEval:
    def __init__(self, device="cuda"):
        from facenet_pytorch import MTCNN, InceptionResnetV1
        self.mtcnn = MTCNN(keep_all=False, device=device, post_process=False, image_size=160)
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        self.device = device

    @torch.no_grad()
    def _one(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        face = self.mtcnn(rgb)
        if face is None:
            face = torch.from_numpy(cv2.resize(rgb, (160, 160))).permute(2, 0, 1).float()
        t = (face.to(self.device).float() - 127.5) / 128.0
        return F.normalize(self.net(t.unsqueeze(0)), dim=-1)[0].cpu().numpy()

    def embed(self, bgr):
        try:
            return self._one(bgr)
        except Exception:
            return None

    def embed_aligned(self, bgr112):
        return self.embed(cv2.resize(bgr112, (160, 160), interpolation=cv2.INTER_LINEAR))

    def embed_generated(self, bgr512):
        return self.embed(bgr512)


# ============================================================
# 5) 自动回退工厂（pipeline 只调这个）
# ============================================================
def build_id_evaluator(cfg, aligner):
    mode = str(getattr(cfg, "id_backend", "auto")).lower()

    if mode in ("auto", "insightface"):
        try:
            m = InsightFaceID(cfg, aligner)
            print("[ID] 身份模型 = InsightFace ArcFace（python 包）")
            return m
        except Exception as e:
            if mode == "insightface":
                raise
            print("[ID] insightface 不可用 ->", repr(e)[:140])

    if mode in ("auto", "onnx"):
        p = find_arcface_onnx(cfg)
        if p:
            try:
                m = ArcFaceOnnxID(p, aligner)
                print(f"[ID] 身份模型 = ArcFace (ONNX)  {p}")
                return m
            except Exception as e:
                print("[ID] ONNX 加载失败 ->", repr(e)[:140])
        else:
            print("[ID] 未找到 w600k_r50.onnx（可运行 python scripts\\download_models.py）")

    print("[ID] 身份模型 = FaceNet（回退模式，指标可比性下降，建议尽快补上 ONNX）")
    return FaceNetIDEval(getattr(cfg, "device", "cuda"))


# ============================================================
# 6) 兼容别名（历史拼写差异，避免 ImportError）
# ============================================================
FaceNetID = FacenetID
FacenetIDEval = FaceNetIDEval
ArcfaceONNX = ArcFaceONNX
ArcfaceOnnxID = ArcFaceOnnxID