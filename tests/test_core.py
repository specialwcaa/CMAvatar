"""Asset-free tests for the parts that determine which Gaussians survive."""

import tempfile
import unittest
from pathlib import Path

import torch
from cmavatar.binding import SurfaceBinding
from cmavatar.config import TrainingConfig, field_config
from cmavatar.density import ATTRIBUTES, DENSITY_STATS, DensityControl
from cmavatar.mask import (
    GaussianMask,
    never_selected_prune_mask,
    sample_uv_map,
    squared_mask_loss,
)
from cmavatar.splatblend import SharedFlameField, local_offsets
from torch import nn


def make_binding():
    return SurfaceBinding(
        torch.tensor([[0, 1, 2], [2, 1, 3]]),
        torch.tensor([0, 0, 1]),
        torch.tensor([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5], [0.1, 0.5, 0.4]]),
        torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.0, 0.0]]),
        torch.tensor([True, True, False]),
    )


class MaskTests(unittest.TestCase):
    def test_uv_corners_follow_vertex_ids(self):
        binding = make_binding()
        with tempfile.TemporaryDirectory() as folder:
            obj = Path(folder) / "template.obj"
            obj.write_text("vt 0 0\nvt 1 0\nvt 0 1\nf 3/3 1/1 2/2\n")
            binding.attach_uv(obj)
        torch.testing.assert_close(binding.uv_coords[:2], torch.tensor([[0.3, 0.5], [0.3, 0.5]]))
        self.assertEqual(binding.point_has_uv.tolist(), [True, True, False])

    def test_bilinear_sharing(self):
        texture = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2).requires_grad_()
        logits = sample_uv_map(texture, make_binding().uv_coords)
        torch.testing.assert_close(logits[0], torch.tensor([1.5, 5.5]))
        torch.testing.assert_close(logits[1], logits[0])
        logits[:2, 0].sum().backward()
        torch.testing.assert_close(texture.grad[0, 0], torch.full((2, 2), 0.5))

    def test_binary_gradient_and_protection(self):
        torch.manual_seed(3)
        binding = make_binding()
        mask = GaussianMask(2)
        with torch.no_grad():
            mask.mask_uv.zero_()
        gates = mask(binding, training=True)
        self.assertTrue(((gates == 0) | (gates == 1)).all())
        self.assertEqual(gates[-1].item(), 1.0)
        self.assertEqual(squared_mask_loss(gates).item(), gates.mean().square().item())
        gates[-1].backward(retain_graph=True)
        self.assertEqual(mask.mask_uv.grad.abs().sum().item(), 0.0)
        squared_mask_loss(gates).backward()
        self.assertGreater(mask.mask_uv.grad.abs().sum().item(), 0.0)
        with torch.no_grad():
            mask.mask_uv[:, 1].fill_(20)
        self.assertEqual(mask(binding, training=False).flatten().tolist(), [0.0, 0.0, 1.0])
        self.assertEqual(mask.keep_probability(binding)[-1].item(), 1.0)

    def test_prune_only_if_always_absent(self):
        samples = torch.zeros(10, 3, 1)
        samples[7, 1] = 1
        remove = never_selected_prune_mask(samples, make_binding().point_has_uv)
        self.assertEqual(remove.tolist(), [True, False, False])


class DeformationTests(unittest.TestCase):
    def test_neutral_gains(self):
        xyz = torch.rand(3, 3)
        field = SharedFlameField(xyz, field_config())
        bary = make_binding().bary_coords
        weights, shape, gain = field(xyz, xyz, bary, torch.rand(88), torch.rand(3, 9))
        torch.testing.assert_close(weights, bary)
        self.assertEqual(gain.shape, (3, 86))
        self.assertFalse(gain.any() or shape.any())

    def test_shared_bases_match_explicit_interpolation(self):
        binding = make_binding()
        bases = torch.randn(4, 3, 86)
        drive = torch.randn(3, 86)
        interpolated = binding.interpolate(bases)
        expected = (interpolated @ drive[..., None]).squeeze(-1)
        actual = local_offsets(bases, binding.vertex_ids, binding.bary_coords, drive)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


class DensityTests(unittest.TestCase):
    def setUp(self):
        model = DensityControl()
        model.device = torch.device("cpu")
        model.binding = make_binding()
        model.neutral = torch.zeros(4, 3)
        model.gaussian_mask = GaussianMask(2)
        groups = []
        for name, width in zip(ATTRIBUTES, [3, 3, 4, 1, 3, 1, 1]):
            param = nn.Parameter(torch.ones(3, width))
            setattr(model, "_" + name, param)
            groups.append({"name": name, "params": [param]})
        groups.append({"name": "gaussian_mask_uv", "params": [model.gaussian_mask.mask_uv]})
        model.optimizer = torch.optim.Adam(groups, lr=0.01)
        sum(g["params"][0].sum() for g in groups).backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        model.reset_density_stats()
        self.model = model

    def test_children_retain_bindings_and_reset_moments(self):
        model = self.model
        model._duplicate(torch.tensor([True, False, False]))
        self.assertEqual(len(model._xyz), 4)
        torch.testing.assert_close(model.binding.uv_coords[-1], model.binding.uv_coords[0])
        self.assertEqual(model.optimizer.state[model._xyz]["exp_avg"][-1].abs().sum().item(), 0.0)
        model._duplicate(torch.tensor([False, False, True, False]), 2)
        self.assertEqual(model.binding.point_has_uv.tolist(), [True, True, True, False, False])
        model.prune_points(torch.tensor([False, True, False, False, False]))
        model.binding.validate(4)
        for attr in DENSITY_STATS:
            self.assertEqual(len(getattr(model, attr)), 4)
        for attr in ATTRIBUTES:
            param = getattr(model, "_" + attr)
            self.assertEqual(len(param), 4)
            self.assertEqual(model.optimizer.state[param]["exp_avg"].shape, param.shape)

    def test_finalize_removes_mask_and_keeps_unmapped_points(self):
        model = self.model
        with torch.no_grad():
            model.gaussian_mask.mask_uv[:, 1].fill_(30.0)
        stats = model.finalize_mask()
        self.assertEqual(stats, {"before": 3, "after": 1, "pruned": 2})
        self.assertEqual(model.binding.face_id.tolist(), [1])
        self.assertIsNone(model.gaussian_mask)
        self.assertNotIn("gaussian_mask_uv", [g["name"] for g in model.optimizer.param_groups])

    def test_schedule(self):
        cfg = TrainingConfig()
        self.assertEqual(cfg.densify_until(2000), 16000)
        self.assertEqual(cfg.mask_until_epoch, 10)
        self.assertEqual(cfg.epochs, 15)
        self.assertEqual(cfg.lambda_gaussian_mask, 3e-4)
