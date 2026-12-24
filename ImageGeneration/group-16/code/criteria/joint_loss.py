"""Differentiable supervision for anonymous-face diffusion sampling.

Only the predicted latent receives gradients; all feature networks stay frozen.
Inputs are decoded RGB in [-1, 1]. Mask=1 means the editable anonymous face.
"""
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class JointLossConfig:
    expression_weight: float = 0.0
    expression_checkpoint: str = ''
    attr_weight: float = 1.0
    identity_weight: float = 2.0
    background_weight: float = 10.0
    perceptual_weight: float = 0.5
    texture_weight: float = 0.05
    identity_margin: float = 0.30
    guidance_strength: float = 0.10
    max_grad_rms: float = 0.10
    start_fraction: float = 0.30
    ramp_fraction: float = 0.10
    farl_checkpoint: str = 'assets/farl/FaRL-Base-Patch16-LAIONFace20M-ep64.pth'
    clip_checkpoint: str = '/root/.cache/clip/ViT-B-16.pt'
    facenet_checkpoint: str = '/root/.cache/torch/checkpoints/20180402-114759-vggface2.pt'
    squeezenet_checkpoint: str = '/root/.cache/torch/hub/checkpoints/squeezenet1_1-b8a52dc0.pth'

    def __post_init__(self):
        for name in ('attr_weight', 'identity_weight', 'background_weight',
                     'perceptual_weight', 'texture_weight', 'guidance_strength', 'expression_weight'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not any(getattr(self, name) > 0 for name in (
                'attr_weight', 'identity_weight', 'background_weight',
                'perceptual_weight', 'texture_weight')):
            raise ValueError('At least one loss weight must be positive')
        if not math.isfinite(self.max_grad_rms) or self.max_grad_rms <= 0:
            raise ValueError('max_grad_rms must be finite and positive')
        if not -1 <= self.identity_margin <= 1:
            raise ValueError('identity_margin must be in [-1, 1]')
        if not 0 <= self.start_fraction < 1:
            raise ValueError('start_fraction must be in [0, 1)')
        if not 0 < self.ramp_fraction <= 1 - self.start_fraction:
            raise ValueError('ramp_fraction must be in (0, 1-start_fraction]')


def load_config(path):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    unknown = set(raw) - {field.name for field in fields(JointLossConfig)}
    if unknown:
        raise ValueError(f'Unknown joint loss settings: {sorted(unknown)}')
    return JointLossConfig(**raw)


def guidance_scale(progress, config):
    """Zero during early noisy steps, then linearly ramp to full strength."""
    ramp = min(1.0, max(0.0, (progress - config.start_fraction) / config.ramp_fraction))
    return config.guidance_strength * ramp


def clip_gradient(gradient, max_rms):
    if not torch.isfinite(gradient).all():
        raise FloatingPointError('Nonfinite joint-loss latent gradient')
    rms = gradient.float().square().flatten(1).mean(1).sqrt()
    factor = (max_rms / rms.clamp_min(1e-12)).clamp(max=1)
    return gradient * factor.view(-1, 1, 1, 1), rms


def freeze(module):
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class FaRLTokens(nn.Module):
    """FaRL CLS + patch tokens with CLIP-compatible RGB normalization."""
    def __init__(self, config, device):
        super().__init__()
        import clip
        # Local paths only: constructing the loss never starts a download.
        for path in (config.clip_checkpoint, config.farl_checkpoint):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        model, _ = clip.load(config.clip_checkpoint, device='cpu', jit=False)
        checkpoint = torch.load(config.farl_checkpoint, map_location='cpu')
        state = checkpoint['state_dict']
        visual_state = {k[len('visual.'):]: v for k, v in state.items() if k.startswith('visual.')}
        model.visual.load_state_dict(visual_state, strict=True)
        self.visual = freeze(model.visual.float().to(device))
        self.register_buffer('mean', torch.tensor([.48145466, .4578275, .40821073]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.26862954, .26130258, .27577711]).view(1, 3, 1, 1))

    def forward(self, rgb01):
        v = self.visual
        x = F.interpolate(rgb01, (224, 224), mode='bilinear', align_corners=False)
        x = v.conv1((x - self.mean) / self.std)
        x = x.flatten(2).transpose(1, 2)
        cls = v.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.shape[0], 1, -1)
        x = v.ln_pre(torch.cat([cls, x], 1) + v.positional_embedding.to(x.dtype))
        x = v.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        # Average token cosine, rather than an unscaled sum over 197 MSEs.
        return F.normalize(x.float(), dim=-1)


class FaceIdentity(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1
        if not Path(config.facenet_checkpoint).is_file():
            raise FileNotFoundError(config.facenet_checkpoint)
        self.model = InceptionResnetV1(pretrained=None, classify=True, num_classes=8631)
        self.model.load_state_dict(torch.load(config.facenet_checkpoint, map_location='cpu'))
        self.model.classify = False
        freeze(self.model.float().to(device))

    def forward(self, rgb01):
        x = F.interpolate(rgb01, (160, 160), mode='bilinear', align_corners=False)
        # fixed_image_standardization expects 0..255, not 0..1.
        x = (x * 255.0 - 127.5) / 128.0
        return F.normalize(self.model(x), dim=-1)


def make_perceptual(config, device):
    import lpips
    from torchvision.models import squeezenet1_1
    if not Path(config.squeezenet_checkpoint).is_file():
        raise FileNotFoundError(config.squeezenet_checkpoint)
    # pnet_rand avoids network access; load the local pretrained trunk explicitly.
    metric = lpips.LPIPS(net='squeeze', pnet_rand=True, verbose=False)
    backbone = squeezenet1_1(weights=None)
    backbone.load_state_dict(torch.load(config.squeezenet_checkpoint, map_location='cpu'))
    source_layers = list(backbone.features.children())
    cursor = 0
    for name in ('slice1', 'slice2', 'slice3', 'slice4', 'slice5', 'slice6', 'slice7'):
        for layer in getattr(metric.net, name).children():
            layer.load_state_dict(source_layers[cursor].state_dict())
            cursor += 1
    if cursor != len(source_layers):
        raise RuntimeError('LPIPS SqueezeNet trunk mapping is incomplete')
    return freeze(metric.float().to(device))


def masked_mean(value, mask):
    expanded = mask.expand_as(value)
    return (value * expanded).sum() / expanded.sum().clamp_min(1)


class JointSupervisionLoss(nn.Module):
    def __init__(self, config, device, attribute=None, identity=None, perceptual=None):
        super().__init__()
        self.config = config
        self.attribute = freeze(attribute if attribute is not None else FaRLTokens(config, device))
        self.identity = freeze(identity if identity is not None else FaceIdentity(config, device))
        self.perceptual = freeze(perceptual if perceptual is not None else make_perceptual(config, device))
        self.expression = None
        if config.expression_weight > 0:
            from criteria.expression_loss import ExpressionGeometry
            self.expression = ExpressionGeometry(config.expression_checkpoint, device)
        self.to(device)
        self.references = None

    @torch.no_grad()
    def prepare(self, source, target, mask):
        if source.shape != target.shape or source.ndim != 4 or source.shape[1] != 3:
            raise ValueError('Source and supervision target must be matching BCHW RGB tensors')
        if source.shape[0] != 1:
            raise ValueError('Joint loss currently requires batch_size=1 (3090 memory budget)')
        if mask.shape != (source.shape[0], 1, *source.shape[-2:]):
            raise ValueError('Mask must be Bx1xHxW')
        if not all(torch.isfinite(x).all() for x in (source, target, mask)):
            raise ValueError('Nonfinite input/reference')
        mask = mask.detach().float().clamp(0, 1)
        if not (mask > .5).any() or not (mask < .5).any():
            raise ValueError('Mask must contain both face and background')
        source = ((source.detach().float() + 1) / 2).clamp(0, 1)
        target = ((target.detach().float() + 1) / 2).clamp(0, 1)
        ys, xs = torch.where(mask[0, 0] > .5)
        bounds = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
        y1, y2, x1, x2 = bounds
        self.references = {
            'source': source, 'target': target, 'mask': mask, 'bounds': bounds,
            'target_attr': self.attribute(target).detach(),
            'source_id': self.identity(source[:, :, y1:y2, x1:x2]).detach(),
        }
        if self.expression is not None:
            features, valid = self.expression.describe(source, bounds)
            self.references.update(expression=features, expression_valid=valid)

    def forward(self, generated):
        if self.references is None:
            raise RuntimeError('Call prepare() for each image before computing joint loss')
        r, c = self.references, self.config
        x = ((generated.float() + 1) / 2).clamp(0, 1)
        target, mask, source = r['target'], r['mask'], r['source']
        y1, y2, x1, x2 = r['bounds']
        attr = (1 - (self.attribute(x) * r['target_attr']).sum(-1)).mean()
        similarity = (self.identity(x[:, :, y1:y2, x1:x2]) * r['source_id']).sum(-1).mean()
        identity = F.relu(similarity - c.identity_margin).square()
        background = masked_mean((x - source).abs(), 1 - mask)
        # The face compares against anonymous X', never the original identity.
        composite = x * mask + target * (1 - mask)
        perceptual = self.perceptual(composite * 2 - 1, target * 2 - 1).mean()
        dx, dy = x[:, :, :, 1:] - x[:, :, :, :-1], x[:, :, 1:, :] - x[:, :, :-1, :]
        tx = target[:, :, :, 1:] - target[:, :, :, :-1]
        ty = target[:, :, 1:, :] - target[:, :, :-1, :]
        mx = mask[:, :, :, 1:] * mask[:, :, :, :-1]
        my = mask[:, :, 1:, :] * mask[:, :, :-1, :]
        texture = masked_mean(F.relu(dx.abs() - tx.abs()), mx) + masked_mean(F.relu(dy.abs() - ty.abs()), my)
        terms = dict(attr=attr, identity=identity, background=background,
                     perceptual=perceptual, texture=texture)
        weights = dict(attr=c.attr_weight, identity=c.identity_weight,
                       background=c.background_weight, perceptual=c.perceptual_weight,
                       texture=c.texture_weight)
        if self.expression is not None:
            terms['expression'] = self.expression(x, r['bounds'], r['expression'], r['expression_valid'])
            weights['expression'] = c.expression_weight
        total = sum(weights[name] * value for name, value in terms.items())
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite joint loss')
        metrics = {name: float(value.detach()) for name, value in terms.items()}
        metrics.update({f'weighted_{name}': float((weights[name] * value).detach())
                        for name, value in terms.items()})
        metrics.update(total=float(total.detach()), identity_similarity=float(similarity.detach()))
        return total, metrics
