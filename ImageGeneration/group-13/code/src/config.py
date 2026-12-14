# FIX-PACK v3.4 — src/config.py（整文件覆盖）
from __future__ import annotations
import os
from dataclasses import dataclass, field, fields, asdict
from typing import List, Optional
import yaml


@dataclass
class Cfg:
    # ---- I/O ----
    out_dir: str = "outputs/run"
    # ---- 模型 ----
    sd_ckpt: str = "runwayml/stable-diffusion-inpainting"
    if_pack: str = "buffalo_l"
    det_size: int = 640
    e_backbone: str = "resnet18"
    e_layer: str = "layer3"
    e_crop: float = 1.0          # <1 = 中心裁剪人脸区域再提特征
    e_center: bool = False       # True = 减去数据集均值特征（去掉公共常数项）
    e_mean_path: str = ""        # 训练时保存的均值特征；空=不加载
    lpips_net: str = "alex"
    arcface_onnx: str = "models/w600k_r50.onnx"
    id_backend: str = "auto"
    device: str = "cuda"
    # ---- 生成 ----
    res: int = 512
    steps: int = 45
    text_cfg: float = 5.0
    prompt: str = "a photo of a person's face, realistic, high quality, sharp, natural lighting"
    negative_prompt: str = "blurry, low quality, distorted, artifacts, cartoon, painting"
    seed: int = 0
    # ---- 结构保持初始化（SDEdit 式）----
    # init_from=0 关闭（全随机起步，旧行为）；0.3~0.6 = 从 init_source 的 latent 部分加噪起步，
    # 保留原图姿态/表情结构。init_source: orig | xprime
    init_from: float = 0.0
    init_source: str = "orig"
    # ---- 引导 ----
    lam: float = 0.8
    guide_unit: float = 0.01
    guide_scale: Optional[float] = None
    guide_schedule: str = "late"        # noise | linear | const | late
    guide_from: int = 0
    guide_until: int = 999
    guide_take_every: int = 1
    grad_clip: float = 1.0
    # ---- 损失权重 ----
    w_preserve: float = 1.0
    w_anon: float = 1.0
    w_attr: float = 1.0
    w_qual: float = 0.5
    w_tv: float = 0.2
    w_anchor: float = 0.5
    tau_anon: float = 0.30
    # ---- 掩码 ----
    mask_mode: str = "hull"
    keep_regions: List[str] = field(default_factory=list)
    dilate: int = 21
    # ---- 候选 ----
    num_candidates: int = 8
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 0.5
    # ---- 精修 ----
    refine_iters: int = 120
    refine_lr: float = 0.02
    variant: str = "fp16"
    
    # ---- LoRA（微调后的生成器）----
    lora_path: str = ""        # 训练产出: models/lora_g.pt；空=用原始 G
    lora_rank: int = 4
    lora_alpha: float = 4.0

    @classmethod
    def load(cls, path: str | None = None, **overrides) -> "Cfg":
        d = {}
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                d = yaml.safe_load(f) or {}
        d.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = sorted(k for k in d if k not in known)
        if unknown:
            print(f"[Cfg] 警告: 以下配置键不是 Cfg 字段，已忽略（写了也不会生效）: {unknown}")
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, allow_unicode=True, sort_keys=False)