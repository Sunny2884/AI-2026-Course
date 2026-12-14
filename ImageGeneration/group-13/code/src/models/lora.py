# NEW — src/models/lora.py
"""极简 LoRA：只挂在 UNet 注意力投影层上，用于微调生成器 G。
E / VAE / TextEncoder / UNet 原权重全部冻结，只有 lora_A/lora_B 可训练。
"""
from __future__ import annotations
import math
import os
import torch
import torch.nn as nn

TARGETS = ("to_q", "to_k", "to_v", "to_out.0")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 4.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank, self.alpha = int(rank), float(alpha)
        self.lora_A = nn.Parameter(torch.zeros(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.scale = self.alpha / max(1, self.rank)

    def forward(self, x):
        out = self.base(x)
        lx = x.to(self.lora_A.dtype)
        return out + ((lx @ self.lora_A.t()) @ self.lora_B.t() * self.scale).to(out.dtype)


def inject_lora(unet, rank: int = 4, alpha: float = 4.0, targets=TARGETS):
    n = 0
    for name, module in list(unet.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(name.endswith(t) for t in targets):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = unet.get_submodule(parent_name) if parent_name else unet
        setattr(parent, child, LoRALinear(module, rank, alpha))
        n += 1
    return n


def lora_params(unet):
    return [p for m in unet.modules() if isinstance(m, LoRALinear)
            for p in (m.lora_A, m.lora_B)]


def lora_scale(unet) -> float:
    for m in unet.modules():
        if isinstance(m, LoRALinear):
            return float(m.scale)
    return 0.0


def set_lora_scale(unet, scale: float) -> int:
    """0=完全关闭（等价原始 G）；alpha/rank=正常。用于 before/after 对比。"""
    n = 0
    for m in unet.modules():
        if isinstance(m, LoRALinear):
            m.scale = float(scale)
            n += 1
    return n


def lora_state(unet):
    sd = {}
    for name, m in unet.named_modules():
        if isinstance(m, LoRALinear):
            sd[f"{name}.lora_A"] = m.lora_A.detach().cpu()
            sd[f"{name}.lora_B"] = m.lora_B.detach().cpu()
    return sd


def save_lora(unet, path: str):
    first = next((m for m in unet.modules() if isinstance(m, LoRALinear)), None)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"rank": int(first.rank) if first else 4,
                "alpha": float(first.alpha) if first else 4.0,
                "state": lora_state(unet)}, path)


def apply_lora(unet, path: str | None = None, rank: int = 4,
               alpha: float = 4.0, trainable: bool = False):
    """注入（可选加载权重）。trainable=True 时只放开 lora 参数。"""
    sd, r, a = None, rank, alpha
    if path:
        ck = torch.load(path, map_location="cpu")
        r = int(ck.get("rank", rank))
        a = float(ck.get("alpha", alpha))
        sd = ck.get("state", ck)
    n = inject_lora(unet, r, a)
    for p in unet.parameters():
        p.requires_grad_(False)
    dev = next(unet.parameters()).device
    for m in unet.modules():
        if isinstance(m, LoRALinear):
            m.lora_A.data = m.lora_A.data.to(dev)
            m.lora_B.data = m.lora_B.data.to(dev)
            m.lora_A.requires_grad_(trainable)
            m.lora_B.requires_grad_(trainable)
    if sd is not None:
        miss = unet.load_state_dict(sd, strict=False)
        loaded = len(sd) - len(miss.unexpected_keys)
        print(f"[LoRA] 载入 {loaded}/{len(sd)} 个张量")
    return n