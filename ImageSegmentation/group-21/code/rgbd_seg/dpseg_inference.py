"""Offline Swin-Large inference for the five published cumulative settings.

Final checkpoints already contain all trained tensors. Construct the modules
from the bundled architecture and load the exact tensors, without fetching
the original COCO initialization or replaying the training pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch

STAGES = ('S0', 'S1', 'S2', 'S3', 'S4')


def required_weights(stage):
    if stage not in STAGES:
        raise ValueError(f'Unknown ablation stage: {stage}')
    if stage == 'S0':
        return ('rgb',)
    return ('base',) if stage == 'S1' else ('base', 'heads')


def _state(item, name, base_sha256):
    """The caller authenticates each file against the selected SHA-256 first."""
    if item['format'] == 'safetensors':
        from safetensors.torch import load_file
        return load_file(item['path'], device='cpu')
    if item['format'] != 'torch':
        raise ValueError('Unknown checkpoint format')
    saved = torch.load(item['path'], map_location='cpu', weights_only=True, mmap=True)
    if name == 'heads':
        if (saved['epoch'] != 6 or saved['fine_channels'] != 448
                or saved['base_checkpoint_sha256'] != base_sha256):
            raise ValueError('Expected epoch 6 point heads trained on the selected epoch 15 base')
        return saved['heads']
    if saved['epoch'] != 15:
        raise ValueError('Expected an epoch 15 base')
    return saved['model']


def load_models(config, weights, stage, device='cuda:0'):
    """Load only the components required by this stage with strict tensor checks."""
    from transformers import Mask2FormerConfig
    from .course_finetune_mask2former import CourseTrainableMask2Former, LossReportingMask2Former

    if set(weights) != set(required_weights(stage)):
        raise ValueError(f'Incorrect weight selection for {stage}')
    rgb_only = stage == 'S0'
    key = 'rgb' if rgb_only else 'base'
    architecture = Mask2FormerConfig.from_dict(config['model_config'])
    model = LossReportingMask2Former(architecture)
    if rgb_only:
        adapter = CourseTrainableMask2Former(model, **config['preprocess'])
    else:
        from .course_depth_backbone import DepthBackboneAdapter, LargeDualSwin
        pixel = model.model.pixel_level_module
        pixel.encoder = LargeDualSwin(pixel.encoder)
        adapter = DepthBackboneAdapter(model, encoding='depth', **config['preprocess'])
    base_sha = config['weights']['base']['source_sha256']
    adapter.load_state_dict(_state(weights[key], key, base_sha), strict=True)
    adapter.requires_grad_(False).eval().to(device)
    heads = None
    if 'heads' in weights:
        from .course_depth_backbone_points import PairedPointHeads
        heads = PairedPointHeads(fine_channels=448)
        heads.load_state_dict(_state(weights['heads'], 'heads', base_sha), strict=True)
        heads.requires_grad_(False).eval().to(device)
    return adapter, heads


def configure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError('Inference requires CUDA. Select a GPU with CUDA_VISIBLE_DEVICES.')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 22 * 1024**3 / capacity), 0)


class _LocalPNG:
    """Minimal read interface for the same depth decoder used by CourseArchive."""

    @staticmethod
    def read(filename):
        content = Path(filename).read_bytes()
        if not content.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Depth must be an aligned uint16 PNG')
        return content


def load_pair(rgb, depth, scale, invalid, stage):
    """Read only the declared input images. Depth is camera-axis Z in metres."""
    from .course_depth_data import load_depth_record

    with Image.open(rgb) as image:
        if image.size != (1024, 1024):
            raise ValueError('RGB must be 1024 by 1024 pixels')
        image = image.convert('RGB')
    if stage == 'S0':
        return image
    if not depth or scale is None:
        raise ValueError('RGB-D inference requires --depth and --depth-scale-m (metres per unit)')
    record = dict(depth_file_name=depth, depth_invalid_code=invalid, depth_scale_m=scale,
                  width=1024, height=1024, depth_semantics='camera_axis_z')
    depth_m, valid = load_depth_record(_LocalPNG(), record)
    rgb_tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float().div_(255)
    return dict(image=rgb_tensor, depth_m=depth_m, depth_valid=valid)


@torch.inference_mode()
def predict_stage(stage, adapter, heads, sample, overlap):
    """Match the recorded S0–S3 whole-image controls and S4 guarded merge."""
    from .course_dpseg import predict_dpseg
    from .course_depth_backbone_points import predict_paired
    from .course_tiled_probability import refined_public

    if stage == 'S4':
        return predict_dpseg(adapter, heads.depth, sample, overlap=overlap)
    stats = dict(model_views=1, merge_strategy='whole_image')
    if stage == 'S0':
        return adapter.predict(sample, score_threshold=.01, max_detections=100), stats
    if stage == 'S1':
        return adapter.predict_sample(sample, score_threshold=.01, max_detections=100), stats
    if stage not in ('S2', 'S3'):
        raise ValueError(f'Unknown ablation stage: {stage}')
    points = predict_paired(adapter, heads, sample, head_names=('point_depth',))['point_depth']
    if stage == 'S2':
        return [point.public() for point in points], stats
    predictions, changes = refined_public(points, sample, 'probability', adapter.device)
    return predictions, dict(stats, probability_changes=changes)
