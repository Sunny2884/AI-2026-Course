"""Validate joint loss on CPU without loading the 5 GB diffusion generator."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from criteria.joint_loss import JointSupervisionLoss, clip_gradient, load_config


def image_tensor(path, size):
    image = Image.open(path).convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/joint_loss/joint_v1.json')
    parser.add_argument('--real-models', action='store_true')
    parser.add_argument('--output', default='validation/cpu_preflight.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = load_config(args.config)
    source_dir, target_dir = Path('assets/datasets/baseline_100'), Path('results/supervision_xprime/images')
    sources = sorted(source_dir.glob('*.png'))
    missing = [p.name for p in sources if not (target_dir / p.name).is_file()]
    if len(sources) != 100 or missing:
        raise RuntimeError(f'Expected 100 inputs and matching targets: inputs={len(sources)}, missing={missing}')
    checkpoints = [Path(p) for p in (config.farl_checkpoint, config.clip_checkpoint,
        config.facenet_checkpoint, config.squeezenet_checkpoint, 'assets/ldm/512-inpainting-ema.ckpt')]
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
    report = {'cuda_available': torch.cuda.is_available(), 'inputs': len(sources),
              'matching_supervision': len(sources) - len(missing),
              'checkpoints': {str(p): p.stat().st_size for p in checkpoints},
              'gpu_generation_tested': False, 'real_models_tested': args.real_models}
    if args.real_models:
        started = time.time()
        torch.manual_seed(20261024)
        loss = JointSupervisionLoss(config, 'cpu')
        source, target = image_tensor(sources[0], 64), image_tensor(target_dir / sources[0].name, 64)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing='ij')
        mask = (((xx / .60)**2 + ((yy + .08) / .78)**2) <= 1).float()[None, None]
        loss.prepare(source, target, mask)
        generated = (source * .95 + torch.randn_like(source) * .03).requires_grad_(True)
        total, metrics = loss(generated)
        gradient = torch.autograd.grad(total, generated)[0]
        clipped, rms = clip_gradient(gradient, config.max_grad_rms)
        if float(rms.max()) <= 0 or not torch.isfinite(clipped).all():
            raise RuntimeError('Missing or nonfinite gradient')
        if any(p.grad is not None or p.requires_grad for p in loss.parameters()):
            raise RuntimeError('Feature models must remain frozen')
        report.update(loss_terms=metrics, gradient_rms=float(rms.mean()),
            gradient_finite=True, feature_parameters_frozen=True, elapsed_seconds=time.time() - started)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
