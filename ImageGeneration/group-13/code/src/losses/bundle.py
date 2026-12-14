# FIX-PACK v3.3 — src/losses/bundle.py（整文件覆盖）
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import tv_loss


class LossBundle:
    """联合损失（可微，用于逐步引导 / 像素精修）

    L = w_pres·L_preserve + w_anon·L_anon + w_attr·L_attr
      + w_qual·L_qual   + w_tv·TV       + w_anchor·L_anchor

    - L_preserve: 1-cos(E(x̂), E(x0))           非身份特征保持（向源图）
    - L_anon    : ReLU(cos(Fid(x̂), Fid(x0))-τ)  身份硬约束（远离源图身份）
    - L_attr    : MSE(E(x̂), E(X'))              向监督图像 X' 对齐（特征空间）
    - L_qual    : LPIPS(x̂, X')                  感知质量（向 X'）
    - TV/anchor : 正则 / 像素锚（anchor 会搬运 X' 的身份与瑕疵，慎调大）

    注: terms()/compute() 供 guidance 做"逐项梯度归一化"（v3.3 回调使用），
        __call__ 返回字段保持旧版兼容（refine.py 无需改动）。
    """

    def __init__(self, cfg, E, id_diff, lpips_fn, x0, x_prime, device="cuda"):
        self.cfg = cfg
        self.E, self.id_diff, self.lpips = E, id_diff, lpips_fn
        self.x_prime = x_prime.to(device).detach()
        x0 = x0.to(device).detach()
        with torch.no_grad():
            self.fe0 = E(x0)
            self.fep = E(self.x_prime)
            self.fid0 = id_diff(x0)

    def compute(self, x_hat):
        """一次前向: {名称: (loss, weight)} 与附加日志 extra"""
        c = self.cfg
        fe = self.E(x_hat)
        sim_e = (fe * self.fe0).sum(-1)
        fid = self.id_diff(x_hat)
        cos_id = (fid * self.fid0).sum(-1)
        items = {
            "l_preserve": ((1.0 - sim_e).mean(),                   float(c.w_preserve)),
            "l_anon":     (torch.relu(cos_id - c.tau_anon).mean(), float(c.w_anon)),
            "l_attr":     (F.mse_loss(fe, self.fep),               float(c.w_attr)),
            "l_qual":     (self.lpips(x_hat, self.x_prime).mean(), float(c.w_qual)),
            "l_tv":       (tv_loss(x_hat),                         float(c.w_tv)),
            "l_anchor":   (F.mse_loss(x_hat, self.x_prime),        float(c.w_anchor)),
        }
        extra = dict(cos_id=float(cos_id.detach()), sim_nonid=float(sim_e.detach()))
        return items, extra

    def terms(self, x_hat):
        return self.compute(x_hat)[0]

    def __call__(self, x_hat):
        items, extra = self.compute(x_hat)
        L = None
        for l, w in items.values():
            L = (w * l) if L is None else (L + w * l)
        if L is None:
            L = (x_hat ** 2).sum() * 0.0
        log = dict(loss=float(L.detach()),
                   **{k: float(v.detach()) for k, (v, _) in items.items()},
                   **extra)
        return L, log