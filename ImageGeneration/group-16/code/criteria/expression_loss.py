"""Differentiable expression geometry from a frozen 68-point 2D-FAN."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def normalized_expression(points):
    def distance(i, j):
        return torch.linalg.vector_norm(points[:, i] - points[:, j], dim=-1)

    mouth_width = distance(48, 54).clamp_min(2.0)
    mouth_open = (distance(61, 67) + distance(62, 66) + distance(63, 65)) / (3 * mouth_width)
    mouth_axis = (points[:, 54] - points[:, 48]) / mouth_width[:, None]
    down = torch.stack((-mouth_axis[:, 1], mouth_axis[:, 0]), dim=-1)
    lip_center = (points[:, 62] + points[:, 66]) / 2
    corner_center = (points[:, 48] + points[:, 54]) / 2
    smile = ((lip_center - corner_center) * down).sum(dim=-1) / mouth_width
    left_eye = (distance(37, 41) + distance(38, 40)) / (2 * distance(36, 39).clamp_min(2))
    right_eye = (distance(43, 47) + distance(44, 46)) / (2 * distance(42, 45).clamp_min(2))
    return torch.stack((mouth_open, smile, left_eye, right_eye), dim=-1)


class ExpressionGeometry(nn.Module):
    def __init__(self, checkpoint, device):
        super().__init__()
        self.landmarks = torch.jit.load(checkpoint, map_location=device).eval()
        for parameter in self.landmarks.parameters():
            parameter.requires_grad_(False)
        self.register_buffer('feature_weights', torch.tensor([.55, .25, .10, .10], device=device))

    def describe(self, image, bounds):
        y1, y2, x1, x2 = bounds
        height, width = image.shape[-2:]
        side = min(height, width, math.ceil(1.12 * max(y2 - y1, x2 - x1)))
        top = max(0, min(height - side, (y1 + y2 - side) // 2))
        left = max(0, min(width - side, (x1 + x2 - side) // 2))
        crop = F.interpolate(image[:, :, top:top + side, left:left + side], (256, 256),
                             mode='bilinear', align_corners=False)
        heatmap = self.landmarks(crop.contiguous()).float()
        if heatmap.ndim != 4 or heatmap.shape[1] != 68:
            raise ValueError('Expected 68 facial landmark heatmaps')
        height, width = heatmap.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(height, device=crop.device),
                                torch.arange(width, device=crop.device), indexing='ij')
        scores = heatmap.flatten(2)
        peaks, indexes = scores.detach().max(dim=-1, keepdim=True)
        # Limit soft argmax to a window around the peak to suppress distant responses.
        nearby = ((xx.flatten() - indexes % width).abs() <= 3) & ((yy.flatten() - indexes // width).abs() <= 3)
        probabilities = (scores / .12).masked_fill(~nearby, float('-inf')).softmax(dim=-1)
        points = torch.stack(((probabilities * xx.flatten()).sum(-1),
                              (probabilities * yy.flatten()).sum(-1)), dim=-1)
        confidence = peaks.squeeze(-1)
        feature_valid = torch.stack((confidence[:, 48:68].amin(dim=1) >= .10,
                                     confidence[:, 48:68].amin(dim=1) >= .10,
                                     confidence[:, 36:42].amin(dim=1) >= .10,
                                     confidence[:, 42:48].amin(dim=1) >= .10), dim=-1)
        return normalized_expression(points), feature_valid

    def forward(self, image, bounds, reference, reference_valid):
        generated, _ = self.describe(image, bounds)
        weights = self.feature_weights * reference_valid
        differences = F.smooth_l1_loss(generated, reference, beta=.05, reduction='none')
        return (differences * weights).sum() / weights.sum().clamp_min(1e-6)
