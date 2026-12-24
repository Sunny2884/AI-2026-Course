"""Exercise actual modified DDIM update with a tiny frozen decoder on CPU."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

import test_joint_loss as fixtures


def load_sampler():
    # Isolate unavailable Stable Diffusion dependencies in the local code overlay.
    utils = types.ModuleType('ldm.modules.diffusionmodules.util')
    for name in ('make_ddim_sampling_parameters', 'make_ddim_timesteps', 'extract_into_tensor'):
        setattr(utils, name, lambda *a, **k: None)
    utils.noise_like = lambda shape, device, repeat_noise: torch.randn(shape, device=device)
    attr = types.ModuleType('criteria.attr_loss')
    attr.AttrLoss = object
    pyplot = types.ModuleType('matplotlib.pyplot')
    matplotlib = types.ModuleType('matplotlib')
    matplotlib.pyplot = pyplot
    tqdm = types.ModuleType('tqdm')
    tqdm.tqdm = lambda sequence, **kwargs: sequence
    stubs = {'ldm.modules.diffusionmodules.util': utils, 'criteria.attr_loss': attr,
             'matplotlib': matplotlib, 'matplotlib.pyplot': pyplot, 'tqdm': tqdm}
    with patch.dict(sys.modules, stubs):
        path = Path(__file__).resolve().parents[1] / 'ldm/models/diffusion/ddim.py'
        spec = importlib.util.spec_from_file_location('tested_joint_ddim', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module.DDIMSampler


class TinyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_timesteps = 1000
        self.parameterization = 'eps'
        self.decoder = nn.Conv2d(4, 3, 1)
        self.requires_grad_(False)
        self.eval()

    def apply_model(self, x, t, c):
        return torch.zeros_like(x)

    def decode_first_stage(self, x):
        return self.decoder(x).tanh()


class SamplerWiringTests(unittest.TestCase):
    def test_joint_gradient_changes_actual_ddim_update_and_logs(self):
        fixture = fixtures.JointLossTests()
        fixture.setUp()
        sampler = load_sampler()(TinyGenerator(), torch.device('cpu'))
        sampler.joint_loss = fixture.criterion()
        sampler.ddim_alphas = [.6]
        sampler.ddim_alphas_prev = [.7]
        sampler.ddim_sigmas = [.1]
        sampler.ddim_sqrt_one_minus_alphas = [.4 ** .5]
        latent = torch.randn(1, 4, 16, 16)
        kwargs = dict(image=fixture.source, target_image=fixture.target,
                      sim_weight=1, dissim_weight=0, optim_weight=0)
        with tempfile.TemporaryDirectory() as directory:
            sampler.joint_log_path = Path(directory) / 'image.jsonl'
            torch.manual_seed(9)
            inactive, _ = sampler.p_sample_ddim(latent, None, torch.tensor([500]),
                                               index=0, joint_progress=.1, **kwargs)
            torch.manual_seed(9)
            active, _ = sampler.p_sample_ddim(latent, None, torch.tensor([500]),
                                             index=0, joint_progress=1., **kwargs)
            self.assertTrue(torch.isfinite(active).all())
            self.assertGreater(float((active - inactive).norm()), 0)
            records = [json.loads(row) for row in sampler.joint_log_path.read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertFalse(records[0]['active'])
            self.assertTrue(records[1]['active'])
            self.assertGreater(records[1]['applied_grad_rms'], 0)
            self.assertIn('weighted_identity', records[1])
            self.assertTrue(all(p.grad is None for p in sampler.model.parameters()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
