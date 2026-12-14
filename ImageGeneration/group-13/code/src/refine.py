"""像素级精修（对标 ArcFace 3.3 节的梯度反演）：

以生成结果为初值，直接优化像素使联合损失下降；
l_keep = MSE(x, base) 起"把解约束在人脸流形附近"的作用（类比论文的 BN 统计先验）。
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

from .losses.bundle import LossBundle


def refine_pixel(cfg, base_img, x_prime, x0, E, id_diff, lpips_fn,
                 iters=None, lr=None):
    """base_img/x_prime/x0: (1,3,512,512) in [-1,1]
    returns (x_refined, logs)
    """
    iters = int(iters or cfg.refine_iters)
    lr = float(lr or cfg.refine_lr)

    base = base_img.detach().clone()
    x = base.clone().requires_grad_(True)
    losses = LossBundle(cfg, E, id_diff, lpips_fn, x0, x_prime, cfg.device)
    opt = torch.optim.Adam([x], lr=lr)

    logs = []
    for it in range(iters):
        L, log = losses(x)
        l_keep = F.mse_loss(x, base)
        total = L + 1.0 * l_keep
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-1.0, 1.0)
        if it % 10 == 0 or it == iters - 1:
            logs.append(dict(it=int(it), l_keep=float(l_keep.detach()), **log))
            print(f"[refine] {it + 1}/{iters}  id={log['cos_id']:.3f}  "
                  f"nonid={log['sim_nonid']:.3f}  lpips={log['l_qual']:.3f}", flush=True)
    return x.detach(), logs