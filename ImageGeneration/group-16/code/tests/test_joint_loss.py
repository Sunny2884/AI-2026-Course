"""CPU math/gradient tests; no model downloads or GPU required."""
import unittest
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from criteria.joint_loss import (
    JointLossConfig, JointSupervisionLoss, clip_gradient, guidance_scale,
)


class ToyAttributes(nn.Module):
    def forward(self, x):
        return F.normalize(F.adaptive_avg_pool2d(x, (4, 4)).flatten(2).transpose(1, 2), dim=-1)


class ToyIdentity(nn.Module):
    def forward(self, x):
        return F.normalize(F.adaptive_avg_pool2d(x, (4, 4)).flatten(1), dim=-1)


class ToyPerceptual(nn.Module):
    def forward(self, x, y):
        return (x - y).square().mean((1, 2, 3), keepdim=True)


class JointLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.source = torch.rand(1, 3, 16, 16) * 1.5 - .75
        self.target = torch.rand_like(self.source) * 1.5 - .75
        self.mask = torch.zeros(1, 1, 16, 16)
        self.mask[:, :, 3:13, 3:13] = 1
        self.config = JointLossConfig()

    def criterion(self, config=None):
        loss = JointSupervisionLoss(config or self.config, 'cpu',
            ToyAttributes(), ToyIdentity(), ToyPerceptual())
        loss.prepare(self.source, self.target, self.mask)
        return loss

    def test_each_term_has_nonzero_finite_image_gradient(self):
        names = ['attr', 'identity', 'background', 'perceptual', 'texture']
        for name in names:
            with self.subTest(term=name):
                weights = {f'{n}_weight': float(n == name) for n in names}
                loss = self.criterion(replace(self.config, **weights))
                x = (self.source * .55 + self.target * .10).clone().requires_grad_(True)
                total, metrics = loss(x)
                grad = torch.autograd.grad(total, x)[0]
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.norm()), 0)
                self.assertGreater(metrics[name], 0)

    def test_weighted_total_is_exact(self):
        total, values = self.criterion()(self.source * .7)
        self.assertAlmostEqual(float(total), sum(values[f'weighted_{n}'] for n in
            ('attr', 'identity', 'background', 'perceptual', 'texture')), places=5)

    def test_negative_gradient_step_reduces_joint_objective(self):
        loss = self.criterion()
        x = (self.source * .7).clone().requires_grad_(True)
        before, _ = loss(x)
        gradient = torch.autograd.grad(before, x)[0]
        after, _ = loss(x.detach() - .001 * gradient)
        self.assertLess(float(after.detach()), float(before.detach()))

    def test_background_only_ignores_face_and_differentiates_background(self):
        config = replace(self.config, attr_weight=0, identity_weight=0,
                         perceptual_weight=0, texture_weight=0, background_weight=1)
        loss = self.criterion(config)
        face_change = self.source + self.mask * .1
        value, _ = loss(face_change)
        self.assertEqual(float(value), 0)
        x = (self.source + .1).requires_grad_(True)
        grad = torch.autograd.grad(loss(x)[0], x)[0]
        self.assertEqual(float((grad * self.mask).abs().max()), 0)
        self.assertGreater(float((grad * (1 - self.mask)).abs().sum()), 0)

    def test_identity_hinge_stops_below_margin(self):
        loss = self.criterion(replace(self.config, identity_margin=1))
        _, metrics = loss(self.target)
        self.assertLess(metrics['identity'], 1e-10)

    def test_target_is_fixed_and_models_are_frozen(self):
        source, target = self.source.requires_grad_(True), self.target.requires_grad_(True)
        loss = self.criterion()
        loss.prepare(source, target, self.mask)
        x = (source.detach() * .8).requires_grad_(True)
        loss(x)[0].backward()
        self.assertIsNone(source.grad)
        self.assertIsNone(target.grad)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in loss.parameters()))

    def test_decoder_to_latent_gradient(self):
        loss = self.criterion()
        decoder = nn.Conv2d(4, 3, 1)
        for p in decoder.parameters():
            p.requires_grad_(False)
        latent = torch.randn(1, 4, 16, 16, requires_grad=True)
        total, _ = loss(decoder(latent).tanh())
        gradient = torch.autograd.grad(total, latent)[0]
        self.assertGreater(float(gradient.norm()), 0)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_schedule(self):
        self.assertEqual(guidance_scale(.1, self.config), 0)
        self.assertAlmostEqual(guidance_scale(.35, self.config), .05)
        self.assertAlmostEqual(guidance_scale(1, self.config), .10)

    def test_gradient_cap_does_not_amplify_small_gradients(self):
        x = torch.ones(2, 4, 4, 4)
        x[1] *= .01
        capped, rms = clip_gradient(x, .1)
        self.assertTrue(torch.allclose(capped[1], x[1]))
        self.assertLessEqual(float(capped[0].square().mean().sqrt()), .100001)
        self.assertTrue(torch.allclose(rms, torch.tensor([1., .01])))

    def test_nonfinite_gradient_fails(self):
        with self.assertRaises(FloatingPointError):
            clip_gradient(torch.full((1, 4, 4, 4), float('nan')), .1)

    def test_invalid_configs_and_masks(self):
        for change in ({'attr_weight': -1}, {'identity_margin': 2},
                       {'max_grad_rms': 0}, {'ramp_fraction': 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.config, **change)
        loss = self.criterion()
        with self.assertRaises(ValueError):
            loss.prepare(self.source, self.target, torch.zeros_like(self.mask))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
