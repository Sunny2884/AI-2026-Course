from __future__ import annotations
import numpy as np
import cv2
import torch
import torch.nn as nn


class LPIPSMetric(nn.Module):
    """可微 + 可评价的感知距离 (LPIPS)。参考: Zhang et al., CVPR 2018"""

    def __init__(self, net="alex", device="cuda"):
        super().__init__()
        import lpips
        self.fn = lpips.LPIPS(net=net, verbose=False).to(device).eval()
        for p in self.fn.parameters():
            p.requires_grad_(False)

    def forward(self, x, y):
        return self.fn(x, y).flatten()          # (B,) 越小越好


def nr_quality_score(bgr: np.ndarray, det_score: float = 1.0) -> float:
    """无参考质量启发式(用于候选排序): 清晰度 + 曝光 + 纯黑比例。
    输出大致在 [0,1]，只做相对比较，不当作绝对质量分。"""
    if bgr is None:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharp_n = float(np.tanh(sharp / 300.0))
    mean = float(gray.mean()) / 255.0
    exp_n = float(1.0 - abs(mean - 0.5) * 2.0)
    dark = float((gray < 8).mean())
    return float(np.clip(0.5 * sharp_n + 0.2 * exp_n + 0.3 * det_score - 0.6 * dark, 0.0, 1.0))