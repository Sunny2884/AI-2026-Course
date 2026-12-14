from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VAEFeatureE(nn.Module):
    """用冻结 VAE 的 latent 作为“非身份特征”编码器（VAE 编码器冻结）。

    LFW 实测：同人 0.26 / 异人 0.19（AUC 0.63），比 ResNet18-GAP 的
    0.94/0.93（AUC 0.64，但几乎无动态范围）更有区分度；对身份也不那么敏感。
    训练时与 G 共享同一个 VAE，但 VAE 永远冻结，只反传到 UNet 的 LoRA。
    """

    def __init__(self, vae, scaling=0.18215, crop=1.0, center=False, in_size=512):
        super().__init__()
        self.vae = vae
        self.scaling = float(scaling)
        self.crop = float(crop)
        self.center = bool(center)
        self.in_size = int(in_size)
        for p in self.vae.parameters():
            p.requires_grad_(False)
        self.vae.eval()
        self.register_buffer("mean_feat", torch.zeros(1, 1))
        self.has_mean = False

    def set_mean(self, mean_feat):
        m = torch.as_tensor(mean_feat).detach().float().view(1, -1)
        self.mean_feat = m.to(next(self.vae.parameters()).device)
        self.has_mean = True

    def forward(self, x):
        if self.crop < 0.999:
            h, w = x.shape[-2:]
            ch, cw = max(8, int(round(h * self.crop))), max(8, int(round(w * self.crop)))
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            x = x[..., y0:y0 + ch, x0:x0 + cw]
        x = F.interpolate(x, size=(self.in_size, self.in_size),
                          mode="bilinear", align_corners=False)
        z = self.vae.encode(x.float()).latent_dist.mode() * self.scaling
        f = F.normalize(z.flatten(1), dim=-1)
        if self.center and self.has_mean and self.mean_feat.numel() == f.shape[1]:
            f = F.normalize(f - self.mean_feat.to(f.dtype), dim=-1)
        return f


class TorchFeatureE(nn.Module):
    """非身份编码器 E（作业里的 Z=E(X0)）。

    - 默认 ResNet18 的 layer3 特征（全局池化 256-D），权重冻结、可微
    - crop<1 时先中心裁剪（人脸在对齐图中央，去掉背景/边角）
    - center=True 时可减去数据集均值再归一化（去掉“都是人脸”的公共常数项）
    - 用 probe.py 验证：E 的身份验证 AUC 应尽量低
    """

    def __init__(self, backbone="resnet18", layer="layer3", device="cuda", in_size=224,
                 crop=1.0, center=False):
        super().__init__()
        self.in_size = in_size
        self.crop = float(crop)
        self.center = bool(center)
        if backbone.startswith("resnet"):
            m = getattr(tv.models, backbone)(weights="IMAGENET1K_V1")
            idx = {"layer1": 5, "layer2": 6, "layer3": 7, "layer4": 8}[layer]
            self.body = nn.Sequential(*list(m.children())[:idx])
        elif backbone == "vgg16":
            m = tv.models.vgg16(weights="IMAGENET1K_V1")
            cut = {"conv3_3": 16, "conv4_3": 23}[layer]
            self.body = m.features[:cut]
        else:
            raise ValueError(f"unsupported backbone: {backbone}")
        self.body.eval()
        for p in self.body.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        # 数据集均值特征（centering 用）；在训练脚本里 fit 一次
        self.register_buffer("mean_feat", torch.zeros(1, 1))
        self.has_mean = False
        self.to(device)

    def set_mean(self, mean_feat):
        m = torch.as_tensor(mean_feat).detach().float().view(1, -1)
        self.mean_feat = m.to(next(self.parameters()).device)
        self.has_mean = True

    def forward(self, x):
        if self.crop < 0.999:
            h, w = x.shape[-2:]
            ch, cw = max(8, int(round(h * self.crop))), max(8, int(round(w * self.crop)))
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            x = x[..., y0:y0 + ch, x0:x0 + cw]
        x = F.interpolate(x, size=(self.in_size, self.in_size),
                          mode="bilinear", align_corners=False)
        x = (x + 1) / 2
        x = (x - self.mean) / self.std
        f = self.body(x)
        if f.dim() == 4:
            f = f.mean(dim=(2, 3))
        f = F.normalize(f.flatten(1), dim=-1)
        if self.center and self.has_mean:
            f = F.normalize(f - self.mean_feat.to(f.dtype), dim=-1)
        return f