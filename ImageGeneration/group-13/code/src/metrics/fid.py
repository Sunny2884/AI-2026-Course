from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import to_tensor

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class FID:
    """自实现 FID(InceptionV3 2048-D 特征 + Fréchet 距离)。需 ≥50 张图才有意义。"""

    def __init__(self, device="cuda", batch=16):
        from torchvision.models import inception_v3, Inception_V3_Weights
        m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        m.fc = nn.Identity()
        m.AuxLogits = None
        m.eval().to(device)
        self.m, self.device, self.batch = m, device, batch
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def feats(self, bgrs):
        xs = []
        for b in bgrs:
            t = to_tensor(b, self.device)
            t = F.interpolate(t, size=(299, 299), mode="bilinear", align_corners=False)
            xs.append((t + 1) / 2)
        x = torch.cat(xs)
        x = (x - self.mean) / self.std
        out = []
        for i in range(0, x.shape[0], self.batch):
            out.append(self.m(x[i:i + self.batch]).cpu().numpy())
        return np.concatenate(out, 0)

    @staticmethod
    def score(fa: np.ndarray, fb: np.ndarray) -> float:
        from scipy.linalg import sqrtm
        mu1, mu2 = fa.mean(0), fb.mean(0)
        c1, c2 = np.cov(fa, rowvar=False), np.cov(fb, rowvar=False)
        cm = sqrtm(c1.dot(c2))
        if np.iscomplexobj(cm):
            cm = cm.real
        return float(((mu1 - mu2) ** 2).sum() + np.trace(c1 + c2 - 2 * cm))