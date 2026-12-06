"""Focused tests for the optional CCM teacher-validity mask.

The fixtures are small self-authored tensors.  No checkpoint, network access,
downloaded image, or external dataset is required.
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from diffusers.training_utils import compute_loss_weighting_for_sd3
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for _relative in ("Mira-CCM/src", "UniDataset/src"):
    _path = REPO_ROOT / _relative
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from miraccm.systems.shape_synthesis.data_processor.ccm_voxel import (  # noqa: E402
    DataProcessor,
)
from miraccm.systems.shape_synthesis.system_ccm_voxel import (  # noqa: E402
    CCMVoxelDiTSystem,
    resize_ccm_with_validity,
)


def _ccm_map(height=8, width=8):
    ccm = torch.zeros(3, height, width)
    ccm[0] = torch.linspace(-0.4, 0.4, width).view(1, width)
    ccm[1] = torch.linspace(-0.4, 0.4, height).view(height, 1)
    ccm[2] = 0.15
    return ccm


def _valid_2d(batch_size=1, height=8, width=8):
    valid = torch.zeros(batch_size, 1, height, width, dtype=torch.bool)
    valid[:, :, 1:5, 1:6] = True
    return valid


def _valid_source(batch_size=1, num_instances=1, height=8, width=8):
    valid = _valid_2d(batch_size * num_instances, height, width)
    return valid.reshape(batch_size, num_instances, 1, height, width)


def _mask_source(batch_size=1, num_instances=1, height=8, width=8):
    mask = torch.zeros(batch_size, num_instances, 1, height, width)
    mask[..., 2:6, 2:6] = 1.0
    return mask


def _source_batch(
    *,
    batch_size=1,
    num_instances=1,
    height=8,
    width=8,
    cropped_validity=None,
    scene_validity=None,
    ccm_cropped=None,
    ccm_scene=None,
    mask_cropped=None,
    include_cropped_validity=True,
):
    if ccm_cropped is None:
        ccm_cropped = torch.stack(
            [_ccm_map(height, width) for _ in range(batch_size * num_instances)]
        ).reshape(batch_size, num_instances, 3, height, width)
    if ccm_scene is None:
        ccm_scene = ccm_cropped.clone()
    if mask_cropped is None:
        mask_cropped = _mask_source(batch_size, num_instances, height, width)
    if cropped_validity is None and include_cropped_validity:
        cropped_validity = _valid_source(batch_size, num_instances, height, width)

    rgb = torch.full(
        (batch_size, num_instances, 3, height, width), 0.5, dtype=torch.float32
    )
    voxel = torch.zeros(batch_size, num_instances, 4, 4, 4)
    voxel[..., 1:3, 1:3, 1:3] = 1.0
    batch = {
        "rgb_scene": rgb,
        "rgb_cropped": rgb,
        "mask": mask_cropped.clone(),
        "mask_cropped": mask_cropped,
        "voxel": voxel,
        "canonical_coord_map": ccm_scene,
        "canonical_coord_map_cropped": ccm_cropped,
    }
    if include_cropped_validity and cropped_validity is not None:
        batch["ccm_valid_cropped"] = cropped_validity
    if scene_validity is not None:
        batch["ccm_valid"] = scene_validity
    return batch


def _processed_batch(
    *,
    batch_size=1,
    height=8,
    width=8,
    validity=None,
    with_validity=True,
    ccm=None,
    mask_cropped=None,
    nan_invalid=False,
):
    if ccm is None:
        ccm = torch.stack([_ccm_map(height, width) for _ in range(batch_size)])
    if validity is None:
        validity = _valid_2d(batch_size, height, width)
    if mask_cropped is None:
        mask_cropped = _mask_source(batch_size, 1, height, width)[:, 0]
    if nan_invalid:
        ccm = ccm.clone()
        ccm[~validity.expand(-1, 3, -1, -1)] = float("nan")

    image = torch.full((batch_size, 3, height, width), 0.5, dtype=torch.float32)
    voxel = torch.zeros(batch_size, 1, 4, 4, 4)
    voxel[..., 1:3, 1:3, 1:3] = 1.0
    batch = {
        "canonical_coord_map": ccm,
        "mask": mask_cropped.repeat(1, 3, 1, 1),
        "mask_cropped": mask_cropped,
        "image": image,
        "image_cropped": image,
        "voxel": voxel,
    }
    if with_validity:
        batch["ccm_valid"] = validity
    return batch


class _FakeLatentDist:
    def __init__(self, sample):
        self._sample = sample

    def sample(self):
        return self._sample


class _FakeVAE(nn.Module):
    dtype = torch.float32

    def encode(self, voxel):
        return SimpleNamespace(
            latent_dist=_FakeLatentDist(
                torch.zeros(voxel.shape[0], 2, 2, 2, 2, device=voxel.device)
            )
        )


class _FakePipeline:
    def encode_image(self, image, device, num_images_per_prompt=1):
        return image.mean(dim=(2, 3))[:, None, :], None


class _FakeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layout_scale = nn.Parameter(torch.tensor(0.5))
        self.shape_bias = nn.Parameter(torch.tensor(0.2))
        self.captured = {}

    def forward(
        self,
        noisy_latents_dict,
        timesteps,
        encoder_hidden_states=None,
        layout_encoder_hidden_states=None,
        layout_mask_for_concat=None,
        layout_image_for_conv=None,
        return_dict=False,
    ):
        self.captured["layout_mask_for_concat"] = (
            None
            if layout_mask_for_concat is None
            else layout_mask_for_concat.detach().clone()
        )
        self.captured["layout_image_for_conv"] = (
            None
            if layout_image_for_conv is None
            else layout_image_for_conv.detach().clone()
        )
        self.captured["layout_hs"] = {
            key: None if value is None else value.detach().clone()
            for key, value in (layout_encoder_hidden_states or {}).items()
        }
        shape_pred = self.shape_bias + torch.zeros_like(noisy_latents_dict["shape"])
        layout_pred = self.layout_scale * noisy_latents_dict["layout"]
        return {"shape": shape_pred, "layout": layout_pred}


class _FakeScheduler:
    def __init__(self):
        self.sigmas = []
        self.noises = []

    def _time_shift_constant(self, sigmas):
        self.sigmas.append(sigmas.detach().clone())
        return sigmas

    def _sigma_to_t(self, sigmas):
        return torch.zeros_like(sigmas)

    def scale_noise(self, original, timesteps, noise, sigma=None):
        self.noises.append(noise.detach().clone())
        return noise


class _FakeSystem(CCMVoxelDiTSystem):
    def __init__(
        self,
        *,
        layout_loss_type="mse",
        layout_masked_loss=True,
        text_drop_prob=0.0,
        keep_layout_condition_in_uncond=True,
        layout_ccm_resolution=4,
        use_cropped_condition=True,
    ):
        nn.Module.__init__(self)
        self._fabric = None
        self._jit_is_scripting = False
        self._trainer = SimpleNamespace(optimizers=[])
        self.cfg = SimpleNamespace(
            layout_ccm_resolution=layout_ccm_resolution,
            layout_loss_type=layout_loss_type,
            layout_masked_loss=layout_masked_loss,
            weighting_scheme="logit_normal",
            text_drop_prob=text_drop_prob,
            keep_layout_condition_in_uncond=keep_layout_condition_in_uncond,
            use_cropped_condition=use_cropped_condition,
            loss_weight_shape=1.0,
            loss_weight_layout=1.0,
        )
        self.vae = _FakeVAE()
        self.pipeline = _FakePipeline()
        self.transformer = _FakeTransformer()
        self.noise_scheduler = _FakeScheduler()
        self.data_processor = DataProcessor(
            use_cropped_condition=use_cropped_condition
        )
        self.logged = {}

    def log(self, name, value, **kwargs):
        self.logged[name] = value

    def check_train(self, batch, *args, **kwargs):
        pass


def _expected_layout_loss(system, batch, *, use_validity, layout_masked_loss):
    ccm = batch["canonical_coord_map"]
    resolution = system.cfg.layout_ccm_resolution
    if use_validity:
        latent, valid = resize_ccm_with_validity(
            ccm, batch["ccm_valid"], (resolution, resolution)
        )
        mask = valid.float()
    else:
        latent = F.interpolate(
            ccm.float(),
            size=(resolution, resolution),
            mode="bilinear",
            align_corners=False,
        )
        if layout_masked_loss:
            mask = F.interpolate(
                batch["mask_cropped"][:, :1].float(),
                size=(resolution, resolution),
                mode="nearest",
            )
        else:
            mask = torch.ones_like(latent[:, :1])

    noise = system.noise_scheduler.noises[1]
    sigmas = system.noise_scheduler.sigmas[0]
    weighting = compute_loss_weighting_for_sd3("logit_normal", sigmas).view(-1, 1, 1, 1)
    target = noise - latent
    prediction = float(system.transformer.layout_scale.detach()) * noise
    difference = prediction - target
    if system.cfg.layout_loss_type == "l1":
        pixel_loss = weighting * difference.abs()
    else:
        pixel_loss = weighting * difference ** 2
    denominator = (mask.sum(dim=(1, 2, 3)) * ccm.shape[1]).clamp_min(1.0)
    return (pixel_loss * mask).sum(dim=(1, 2, 3)) / denominator


class ResizeCcmWithValidityTest(unittest.TestCase):
    def test_masked_nan_is_finite_and_bounded(self):
        ccm = torch.stack([_ccm_map(8, 8)])
        valid = _valid_2d(1, 8, 8)
        ccm = ccm.clone()
        ccm[~valid.expand(-1, 3, -1, -1)] = float("nan")

        resized, resized_valid = resize_ccm_with_validity(ccm, valid, (4, 4))

        self.assertEqual(tuple(resized.shape), (1, 3, 4, 4))
        self.assertEqual(resized.dtype, torch.float32)
        self.assertEqual(tuple(resized_valid.shape), (1, 1, 4, 4))
        self.assertEqual(resized_valid.dtype, torch.bool)
        self.assertTrue(torch.isfinite(resized).all())
        valid_values = ccm[:, :, 1:5, 1:6]
        self.assertGreater(float(valid_values.max() - valid_values.min()), 0.1)
        self.assertGreaterEqual(float(resized.min()), float(valid_values.min()) - 1e-6)
        self.assertLessEqual(float(resized.max()), float(valid_values.max()) + 1e-6)
        unsupported = ~resized_valid.expand(-1, 3, -1, -1)
        self.assertTrue(torch.equal(resized[unsupported], torch.zeros_like(resized[unsupported])))

    def test_eligibility_rule_and_empty_support(self):
        ccm = torch.zeros(2, 3, 4, 4)
        valid = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
        valid[0, 0, 0, 0] = True
        ccm[0, :, 0, 0] = 0.25
        ccm[1] = float("nan")

        resized, resized_valid = resize_ccm_with_validity(ccm, valid, (2, 2))

        self.assertTrue(torch.isfinite(resized).all())
        self.assertTrue(bool(resized_valid[0, 0, 0, 0]))
        self.assertFalse(bool(resized_valid[0, 0, 1, 1]))
        self.assertFalse(bool(resized_valid[1].any()))
        self.assertTrue(torch.equal(resized[1], torch.zeros_like(resized[1])))
        self.assertTrue(
            torch.allclose(
                resized[0][:, resized_valid[0, 0]],
                0.25 * torch.ones_like(resized[0][:, resized_valid[0, 0]]),
            )
        )

    def test_shape_and_dtype_validation(self):
        ccm = torch.stack([_ccm_map(4, 4)])
        valid = _valid_2d(1, 4, 4)

        with self.assertRaises(TypeError):
            resize_ccm_with_validity(ccm, valid.float(), (2, 2))
        with self.assertRaises(TypeError):
            resize_ccm_with_validity(ccm, valid.tolist(), (2, 2))
        with self.assertRaises(ValueError):
            resize_ccm_with_validity(ccm, valid[:, :, :3], (2, 2))
        with self.assertRaises(ValueError):
            resize_ccm_with_validity(ccm, valid.repeat(1, 2, 1, 1), (2, 2))
        with self.assertRaises(ValueError):
            resize_ccm_with_validity(ccm, torch.zeros(2, 1, 4, 4, dtype=torch.bool), (2, 2))
        with self.assertRaises(ValueError):
            resize_ccm_with_validity(ccm, torch.zeros(1, 3, 4, 4, dtype=torch.bool), (2, 2))

        from_3d, from_3d_valid = resize_ccm_with_validity(ccm, valid[:, 0], (2, 2))
        self.assertEqual(tuple(from_3d.shape), (1, 3, 2, 2))
        self.assertEqual(tuple(from_3d_valid.shape), (1, 1, 2, 2))
        double_resized, _ = resize_ccm_with_validity(ccm.double(), valid, (2, 2))
        self.assertEqual(double_resized.dtype, torch.float32)

    def test_gradient_excludes_invalid_pixels(self):
        ccm = torch.stack([_ccm_map(4, 4)]).requires_grad_(True)
        valid = _valid_2d(1, 4, 4)
        with torch.no_grad():
            ccm[~valid.expand(-1, 3, -1, -1)] = float("nan")

        resized, _ = resize_ccm_with_validity(ccm, valid, (2, 2))
        resized.square().sum().backward()

        self.assertIsNotNone(ccm.grad)
        self.assertTrue(torch.isfinite(ccm.grad).all())
        invalid = ~valid.expand(-1, 3, -1, -1)
        self.assertTrue(torch.equal(ccm.grad[invalid], torch.zeros_like(ccm.grad[invalid])))
        self.assertGreater(float(ccm.grad[valid.expand(-1, 3, -1, -1)].abs().sum()), 0.0)


class DataProcessorValidityTest(unittest.TestCase):
    def test_cropped_validity_masks_nan_and_preserves_valid_values(self):
        processor = DataProcessor(use_cropped_condition=True)
        ccm = torch.stack([_ccm_map(8, 8)]).unsqueeze(0)
        ccm[0, 0, :, 0, 0] = float("nan")
        valid = _valid_source(1, 1, 8, 8)
        valid[0, 0, 0, 0, 0] = False
        empty_mask = torch.zeros(1, 1, 1, 8, 8)
        batch = _source_batch(
            cropped_validity=valid, ccm_cropped=ccm, mask_cropped=empty_mask
        )

        processed = processor.prepare_condition_info(batch, stage="train")

        self.assertEqual(tuple(processed["ccm_valid"].shape), (1, 1, 8, 8))
        self.assertEqual(processed["ccm_valid"].dtype, torch.bool)
        self.assertTrue(torch.isfinite(processed["canonical_coord_map"]).all())
        self.assertFalse(bool(processed["ccm_valid"][0, 0, 0, 0]))
        self.assertTrue(
            torch.equal(
                processed["canonical_coord_map"][0, :, 0, 0],
                torch.zeros(3),
            )
        )
        # The RGB condition mask is empty here, but the teacher-valid pixel is
        # still supervised with its original CCM value.
        self.assertTrue(
            torch.allclose(
                processed["canonical_coord_map"][0, :, 2, 2],
                ccm[0, 0, :, 2, 2],
            )
        )

    def test_legacy_batch_without_validity_keeps_native_condition(self):
        processor = DataProcessor(use_cropped_condition=True)
        mask = _mask_source(1, 1, 8, 8)
        ccm = torch.stack([_ccm_map(8, 8)]).unsqueeze(0)
        batch = _source_batch(
            include_cropped_validity=False, ccm_cropped=ccm, mask_cropped=mask
        )

        processed = processor.prepare_condition_info(batch, stage="train")

        expected = (ccm.reshape(1, 3, 8, 8) * mask.reshape(1, 1, 8, 8)).clamp(-0.5, 0.5)
        self.assertTrue(
            torch.allclose(processed["canonical_coord_map"], expected)
        )
        self.assertIsNone(processed["ccm_valid"])

    def test_scene_validity_is_used_when_scene_ccm_is_selected(self):
        processor = DataProcessor(use_cropped_condition=False)
        scene_valid = _valid_source(1, 1, 8, 8)
        cropped_valid = torch.zeros_like(scene_valid)
        batch = _source_batch(
            scene_validity=scene_valid[:, 0],
            cropped_validity=cropped_valid,
        )

        processed = processor.prepare_condition_info(batch, stage="train")

        self.assertTrue(torch.equal(processed["ccm_valid"], scene_valid.reshape(1, 1, 8, 8)))
        self.assertEqual(tuple(processed["canonical_coord_map"].shape), (1, 3, 8, 8))

    def test_invalid_shape_and_dtype_are_rejected(self):
        processor = DataProcessor(use_cropped_condition=True)
        ccm = torch.stack([_ccm_map(8, 8)]).unsqueeze(0)

        with self.assertRaises(TypeError):
            processor.prepare_condition_info(
                _source_batch(
                    cropped_validity=_valid_source(1, 1, 8, 8).to(torch.uint8),
                    ccm_cropped=ccm,
                )
            )
        with self.assertRaises(ValueError):
            processor.prepare_condition_info(
                _source_batch(
                    cropped_validity=torch.zeros(1, 1, 1, 4, 4, dtype=torch.bool),
                    ccm_cropped=ccm,
                )
            )
        with self.assertRaises(ValueError):
            processor.prepare_condition_info(
                _source_batch(
                    cropped_validity=torch.zeros(1, 2, 1, 8, 8, dtype=torch.bool),
                    ccm_cropped=ccm,
                    num_instances=1,
                )
            )
        with self.assertRaises(ValueError):
            processor.prepare_condition_info(
                _source_batch(
                    cropped_validity=torch.zeros(1, 1, 2, 8, 8, dtype=torch.bool),
                    ccm_cropped=ccm,
                )
            )
        with self.assertRaises(ValueError):
            batch = _source_batch(
                cropped_validity=_valid_source(1, 1, 8, 8),
                ccm_cropped=ccm,
            )
            batch["canonical_coord_map_cropped"] = None
            processor.prepare_condition_info(batch)

    def test_mixed_empty_object_does_not_invalidate_the_batch(self):
        processor = DataProcessor(use_cropped_condition=True)
        valid = _valid_source(2, 1, 8, 8)
        valid[0] = False
        batch = _source_batch(batch_size=2, cropped_validity=valid)

        processed = processor.prepare_condition_info(batch, stage="train")

        self.assertFalse(bool(processed["ccm_valid"][0].any()))
        self.assertTrue(bool(processed["ccm_valid"][1].any()))
        self.assertEqual(float(processed["canonical_coord_map"][0].abs().sum()), 0.0)
        self.assertGreater(float(processed["canonical_coord_map"][1].abs().sum()), 0.0)


class ForwardValidityTest(unittest.TestCase):
    def test_legacy_forward_keeps_native_masked_loss(self):
        system = _FakeSystem(layout_masked_loss=True)
        batch = _processed_batch(with_validity=False)

        torch.manual_seed(7)
        loss = system(batch)

        self.assertNotIn("layout_support", loss)
        expected = _expected_layout_loss(
            system, batch, use_validity=False, layout_masked_loss=True
        )
        self.assertTrue(torch.allclose(loss["layout"], expected, atol=1e-6))

    def test_legacy_unmasked_toggle_keeps_native_loss(self):
        system = _FakeSystem(layout_masked_loss=False)
        batch = _processed_batch(with_validity=False)

        torch.manual_seed(9)
        loss = system(batch)

        self.assertNotIn("layout_support", loss)
        expected = _expected_layout_loss(
            system, batch, use_validity=False, layout_masked_loss=False
        )
        self.assertTrue(torch.allclose(loss["layout"], expected, atol=1e-6))

    def test_validity_masks_nan_and_disjoint_rgb_mask(self):
        system = _FakeSystem(layout_masked_loss=False)
        valid = _valid_2d(1, 8, 8)
        empty_mask = torch.zeros(1, 1, 8, 8)
        batch = _processed_batch(
            validity=valid,
            mask_cropped=empty_mask,
            nan_invalid=True,
        )

        torch.manual_seed(11)
        loss = system(batch)

        self.assertIn("layout_support", loss)
        self.assertTrue(torch.equal(loss["layout_support"].bool(), torch.tensor([True])))
        self.assertTrue(torch.isfinite(loss["layout"]).all())
        expected = _expected_layout_loss(
            system, batch, use_validity=True, layout_masked_loss=False
        )
        self.assertTrue(torch.allclose(loss["layout"], expected, atol=1e-6))
        self.assertGreater(float(loss["layout"][0].detach()), 0.0)

        loss["layout"].sum().backward()
        self.assertIsNotNone(system.transformer.layout_scale.grad)
        self.assertTrue(torch.isfinite(system.transformer.layout_scale.grad).all())
        self.assertGreater(float(system.transformer.layout_scale.grad.abs().sum()), 0.0)

    def test_validity_ignores_legacy_masked_loss_toggle(self):
        valid = _valid_2d(1, 8, 8)
        empty_mask = torch.zeros(1, 1, 8, 8)
        batch = _processed_batch(
            validity=valid,
            mask_cropped=empty_mask,
            nan_invalid=True,
        )

        system_masked = _FakeSystem(layout_masked_loss=True)
        torch.manual_seed(12)
        loss_masked = system_masked(batch)

        system_unmasked = _FakeSystem(layout_masked_loss=False)
        torch.manual_seed(12)
        loss_unmasked = system_unmasked(batch)

        self.assertTrue(
            torch.allclose(loss_masked["layout"], loss_unmasked["layout"], atol=1e-7)
        )
        self.assertGreater(float(loss_masked["layout"][0].detach()), 0.0)

    def test_validity_masks_l1_loss(self):
        system = _FakeSystem(layout_loss_type="l1", layout_masked_loss=False)
        batch = _processed_batch(validity=_valid_2d(1, 8, 8), nan_invalid=True)

        torch.manual_seed(14)
        loss = system(batch)

        expected = _expected_layout_loss(
            system, batch, use_validity=True, layout_masked_loss=False
        )
        self.assertTrue(torch.allclose(loss["layout"], expected, atol=1e-6))

    def test_invalid_region_values_do_not_affect_loss(self):
        valid = _valid_2d(1, 8, 8)
        ccm_a = torch.stack([_ccm_map(8, 8)])
        ccm_b = ccm_a.clone()
        ccm_b[~valid.expand(-1, 3, -1, -1)] = 0.49
        batch_a = _processed_batch(validity=valid, ccm=ccm_a)
        batch_b = _processed_batch(validity=valid, ccm=ccm_b)

        system_a = _FakeSystem(layout_masked_loss=False)
        torch.manual_seed(13)
        loss_a = system_a(batch_a)

        system_b = _FakeSystem(layout_masked_loss=False)
        torch.manual_seed(13)
        loss_b = system_b(batch_b)

        self.assertTrue(torch.allclose(loss_a["layout"], loss_b["layout"], atol=1e-7))
        self.assertTrue(torch.equal(loss_a["layout_support"], loss_b["layout_support"]))

    def test_classifier_free_dropout_keeps_teacher_supervision(self):
        system = _FakeSystem(
            text_drop_prob=1.0,
            keep_layout_condition_in_uncond=False,
        )
        batch = _processed_batch()

        random.seed(0)
        torch.manual_seed(17)
        loss = system(batch)

        captured = system.transformer.captured
        self.assertTrue(
            torch.equal(
                captured["layout_mask_for_concat"],
                torch.zeros_like(captured["layout_mask_for_concat"]),
            )
        )
        self.assertTrue(
            torch.equal(
                captured["layout_image_for_conv"],
                torch.zeros_like(captured["layout_image_for_conv"]),
            )
        )
        for value in captured["layout_hs"].values():
            self.assertTrue(torch.equal(value, torch.zeros_like(value)))
        self.assertGreater(float(loss["layout"][0].detach()), 0.0)

        loss["layout"].sum().backward()
        self.assertTrue(torch.isfinite(system.transformer.layout_scale.grad).all())
        self.assertGreater(float(system.transformer.layout_scale.grad.abs().sum()), 0.0)

    def test_training_step_excludes_empty_objects(self):
        valid = _valid_source(2, 1, 8, 8)
        valid[0] = False
        batch = _source_batch(batch_size=2, cropped_validity=valid)

        system_forward = _FakeSystem(layout_ccm_resolution=4)
        torch.manual_seed(19)
        processed = system_forward.data_processor.prepare_condition_info(batch)
        per_object = system_forward(processed)
        self.assertTrue(
            torch.equal(
                per_object["layout_support"].bool(),
                torch.tensor([False, True]),
            )
        )
        self.assertEqual(float(per_object["layout"][0].detach()), 0.0)

        system_train = _FakeSystem(layout_ccm_resolution=4)
        torch.manual_seed(19)
        output = system_train.training_step(batch, 0)

        logged_layout = system_train.logged["train/loss_layout"]
        self.assertTrue(torch.allclose(logged_layout, per_object["layout"][1], atol=1e-6))
        self.assertFalse(torch.allclose(logged_layout, per_object["layout"].mean()))

        output["loss"].backward()
        self.assertTrue(torch.isfinite(system_train.transformer.shape_bias.grad).all())
        self.assertGreater(
            float(system_train.transformer.shape_bias.grad.abs().sum()), 0.0
        )
        self.assertTrue(
            torch.isfinite(system_train.transformer.layout_scale.grad).all()
        )
        self.assertGreater(
            float(system_train.transformer.layout_scale.grad.abs().sum()), 0.0
        )

    def test_all_empty_validity_is_zero_layout_and_keeps_shape_gradient(self):
        batch = _processed_batch(validity=torch.zeros(1, 1, 8, 8, dtype=torch.bool))
        system = _FakeSystem()
        torch.manual_seed(23)

        output = system(batch)
        self.assertEqual(float(output["layout"][0].detach()), 0.0)
        self.assertEqual(float(output["layout_support"][0].detach()), 0.0)
        self.assertTrue(torch.isfinite(output["layout"]).all())

        output["layout"].sum().backward()
        self.assertTrue(torch.isfinite(system.transformer.layout_scale.grad).all())
        self.assertEqual(float(system.transformer.layout_scale.grad.abs().sum()), 0.0)

        system_shape = _FakeSystem()
        torch.manual_seed(23)
        train_output = system_shape.training_step(
            _source_batch(
                cropped_validity=torch.zeros(1, 1, 1, 8, 8, dtype=torch.bool)
            ),
            0,
        )
        self.assertEqual(float(system_shape.logged["train/loss_layout"].detach()), 0.0)
        self.assertTrue(torch.isfinite(train_output["loss"]).all())
        train_output["loss"].backward()
        self.assertGreater(
            float(system_shape.transformer.shape_bias.grad.abs().sum()), 0.0
        )


if __name__ == "__main__":
    unittest.main()
