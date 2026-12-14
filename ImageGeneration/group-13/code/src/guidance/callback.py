# FIX-PACK v3.3 — src/guidance/callback.py（整文件覆盖）
"""自适应梯度引导回调 v3.3

为什么之前"引导了但几乎没变化"（修复要点）:
  1) 强度/接线: 历史版本 lam/guide_scale 曾无人生效（字段缺失被静默丢弃、env 暗中覆盖）。
     本版统一解析并在首次引导时打印实际生效值:
        环境变量 FACEANON_GUIDE_SCALE > cfg.guide_scale > guide_unit×lam
  2) 能量位置（最关键）: "看得见"取决于位移放在去噪轨迹哪一段——
     · 早段(高噪声): z0_hat 还是糊的 → 梯度方向不可靠；且注入会被后续
       UNet 重预测 + DDIM 步"消化"掉 → 视觉/指标几乎不动。
     · 晚段(低噪声): z0_hat 已接近干净图 → 梯度可靠；注入几乎 1:1 传到像素。
     ⇒ 默认推荐 schedule=late（w = scale×(1-σ_t)，晚段权重高），窗口覆盖全部步数。
  3) 权重"名实相符": 逐项梯度归一化 Σ w_i·unit(∇L_i)（l_attr 原始量级比
     l_preserve 小 2~3 个数量级，不归一化时近乎空转）。关闭: FACEANON_GUIDE_TERM_NORM=0
  4) 掩码内更新: 位移只作用于重绘区（mask 外会被 inpaint 条件顶回）。关闭: FACEANON_GUIDE_MASK=0
  5) 安全上限: 单步 w 截断到 FACEANON_GUIDE_SCALE_MAX（默认 0.5）。

论文对应（Controllable Localized Face Anonymization, Sec.2.2）:
    M_t = w_t·∇_{z0} L(x̂, X′),   ẑ_{t-1} = z_{t-1} − M_t
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

GUIDE_VERSION = "v3.3"
GUIDE_UNIT = 0.01
DEFAULT_W_CAP = 0.5


class AdaptiveGradientGuidance:
    def __init__(self, cfg, losses, vae, scaling, sigma_fn, mask_lat=None):
        self.cfg, self.losses, self.vae = cfg, losses, vae
        self.scaling, self.sigma_fn = scaling, sigma_fn
        self.mask_lat = mask_lat
        self._mask_cache = None
        self.use_mask = (mask_lat is not None) and (
            os.environ.get("FACEANON_GUIDE_MASK", "1").lower()
            not in ("0", "false", "no", ""))
        self.use_term_norm = (
            os.environ.get("FACEANON_GUIDE_TERM_NORM", "1").lower()
            not in ("0", "false", "no", ""))
        self.history = []
        self.w_total = 0.0
        self.verbose = (os.environ.get("FACEANON_GUIDE_VERBOSE", "1").lower()
                        not in ("0", "false", "no"))
        self._printed = False

    # ---------- 强度 ----------
    def scale(self):
        env = os.environ.get("FACEANON_GUIDE_SCALE", "").strip()
        if env:
            try:
                return float(env), "ENV(FACEANON_GUIDE_SCALE)"
            except ValueError:
                pass
        gs = getattr(self.cfg, "guide_scale", None)
        if gs is not None:
            try:
                return float(gs), "cfg.guide_scale"
            except (TypeError, ValueError):
                pass
        try:
            lam = float(getattr(self.cfg, "lam", None))
        except (TypeError, ValueError):
            lam = 1.0
        try:
            unit = float(getattr(self.cfg, "guide_unit", GUIDE_UNIT))
        except (TypeError, ValueError):
            unit = GUIDE_UNIT
        return unit * lam, f"cfg.lam×{unit:g}"

    def _sig(self, t):
        try:
            return min(1.0, max(0.0, float(self.sigma_fn(t))))
        except Exception:
            return 1.0

    def weight(self, t, step) -> float:
        s, _ = self.scale()
        sched = str(getattr(self.cfg, "guide_schedule", "late") or "late").lower()
        if sched == "const":
            w = s
        elif sched == "linear":
            try:
                gu = max(1, int(getattr(self.cfg, "guide_until", 999) or 999))
            except (TypeError, ValueError):
                gu = 999
            w = s * max(0.0, 1.0 - float(step) / gu)
        elif sched == "noise":
            w = s * self._sig(t)                    # 早段权重高（旧默认，易被消化）
        else:                                       # "late"（推荐）
            w = s * (1.0 - self._sig(t))            # 晚段权重高
        return float(w)

    def _mask(self, like: torch.Tensor):
        if not self.use_mask or self.mask_lat is None:
            return None
        if self._mask_cache is None or tuple(self._mask_cache.shape[-2:]) != tuple(like.shape[-2:]):
            m = F.interpolate(self.mask_lat.float(), size=tuple(like.shape[-2:]), mode="nearest")
            self._mask_cache = (m > 0.5).to(like.dtype)
        return self._mask_cache

    # ---------- 单步引导 ----------
    @torch.enable_grad()
    def __call__(self, z_prev, z0_hat, t, step):
        try:
            guide_until = int(getattr(self.cfg, "guide_until", 10 ** 9))
            guide_from = max(0, int(getattr(self.cfg, "guide_from", 0) or 0))
        except (TypeError, ValueError):
            guide_until, guide_from = 10 ** 9, 0
        if step < guide_from or step >= guide_until:
            return z_prev, dict(step=int(step), w=0.0, skipped=True)

        s, src = self.scale()
        sched = str(getattr(self.cfg, "guide_schedule", "late") or "late")
        if not self._printed:
            print(f"[guide] {GUIDE_VERSION} scale={s:g} (source={src}, schedule={sched}, "
                  f"window=[{guide_from},{guide_until}), "
                  f"term_norm={'on' if self.use_term_norm else 'off'}, "
                  f"mask={'on' if self.use_mask else 'off'})", flush=True)
            if src.startswith("ENV"):
                print("[guide] [!] 环境变量正在覆盖 cfg/CLI；想用配置文件请先执行: "
                      "set FACEANON_GUIDE_SCALE=", flush=True)
            self._printed = True

        w = self.weight(t, step)
        if w <= 0.0:
            return z_prev, dict(step=int(step), w=0.0, skipped=True, reason="w=0")

        try:
            cap = float(os.environ.get("FACEANON_GUIDE_SCALE_MAX") or DEFAULT_W_CAP)
        except (TypeError, ValueError):
            cap = DEFAULT_W_CAP
        if w > cap:
            print(f"[guide] [!] 单步 w={w:g} 超安全上限 {cap:g}，已截断"
                  f"（确需更大: set FACEANON_GUIDE_SCALE_MAX=3）", flush=True)
            w = cap

        # 1) 在 z0_hat 处求损失梯度（可导路径）
        z = z0_hat.detach().to(torch.float32).requires_grad_(True)
        x = self.vae.decode(z / self.scaling).sample.clamp(-1, 1)

        g, vals, gnorms = None, {}, {}
        if self.use_term_norm and hasattr(self.losses, "terms"):
            items = self.losses.terms(x)
            vals = {k: float(v.detach()) for k, (v, _) in items.items()}
            names = [k for k, (_, ww) in items.items() if float(ww) != 0.0]
            for i, k in enumerate(names):
                Li, wi = items[k]
                gi = torch.autograd.grad(
                    Li, z, retain_graph=(i < len(names) - 1),
                    create_graph=False, allow_unused=True)[0]
                if gi is None:
                    continue
                gi = gi.float()
                gnorms[k] = float(gi.norm())
                u = gi / (gi.norm() + 1e-8)
                g = (float(wi) * u) if g is None else (g + float(wi) * u)
        else:
            L, log0 = self.losses(x)
            g = torch.autograd.grad(L, z, create_graph=False)[0]
            vals = {k: float(v) for k, v in log0.items() if isinstance(v, (int, float))}
            gnorms = {"total": float(g.norm())}

        if g is None:
            return z_prev, dict(step=int(step), w=0.0, skipped=True, reason="no-grad")
        g = g.float()
        g_hat = g / (g.norm() + 1e-8)

        # 2) 显式步长 × 归一化方向；掩码内更新并保持步长 = w
        delta = -w * g_hat
        m = self._mask(z)
        if m is not None:
            delta = delta * m
            n = float(delta.norm())
            if n < 1e-6:
                return z_prev, dict(step=int(step), w=0.0, skipped=True, reason="mask-empty")
            delta = delta / n * w
        out = (z_prev.to(torch.float32) + delta).to(z_prev.dtype)

        # 3) 记录
        self.w_total += w
        log = dict(step=int(step), w=float(w), cum=float(self.w_total), skipped=False,
                   sigma=float(self.sigma_fn(t)), scale=float(s), scale_src=src,
                   delta_norm=float(delta.norm()), g_norm=float(g.norm()),
                   **vals, **{f"gn_{k}": v for k, v in gnorms.items()})
        self.history.append(log)
        if self.verbose:
            tail = " ".join(f"{k}={v:.4g}" for k, v in vals.items())
            print(f"    [guide] step={int(step):02d} w={w:.4f} cum={self.w_total:.3f} "
                  f"|dz|={float(delta.norm()):.4f} |g|={float(g.norm()):.3g} {tail}", flush=True)
        return out, log