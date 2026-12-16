"""Tests for the image-space velocity model (src/dit/velocity.py).

Every test's docstring names the defect risk it mitigates. The wrapper is
the seam between rectified_flow's [B, C, H, W] velocity contract and the
DiT's token space; errors here (patch layout, id tagging, timestep fill,
unpack order) are silent - shapes still match end to end - so the tests
pin exact token contents and pack internals, plus the contract with the
rectified_flow training loss and solvers.
"""

from __future__ import annotations

import pytest
import torch

from models.dit.velocity import ImageVelocityModel
from models.dit.dit import DiTConfig
from training.rectified_flow import RectifiedFlow


def _config(**overrides) -> DiTConfig:
    defaults = dict(
        image_channels=4,
        cond_channels=4,
        hidden=64,
        heads=4,
        depth=1,
        depth_single=2,
        mlp_ratio=2.0,
        axes_dim=(4, 4, 4, 4),
    )
    defaults.update(overrides)
    return DiTConfig(**defaults)


def _unzero(model: ImageVelocityModel, std: float = 0.05) -> None:
    """Give every 2-D weight a nonzero value so sensitivity tests can see
    wiring (the shipped init deliberately starts as v = 0)."""
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 2:
                p.normal_(0.0, std)


class TestPatchify:
    def test_roundtrip_is_exact(self):
        """Defect risk: unpatchify must be the exact inverse of patchify;
        a swapped permute would still produce the right *shape* while
        scrambling channels against pixels - every later test on shape
        would pass."""
        model = ImageVelocityModel(_config(), patch_size=2)
        x = torch.arange(2 * 4 * 8 * 6, dtype=torch.float32).reshape(2, 4, 8, 6)
        tokens = model._patchify(x)
        assert tokens.shape == (2, 12, 16)   # (8/2)*(6/2) tokens of 4*2*2 channels
        back = model._unpatchify(tokens.reshape(24, 16), 2, 4, 8, 6)
        assert torch.equal(back, x)

    def test_token_layout_matches_reference_convention(self):
        """Defect risk: a token must carry its patch as (channel, patch_row,
        patch_col) - the reference patchify layout. A channel-last layout
        would put different pixels into the same RoPE position and silently
        change what attention sees."""
        model = ImageVelocityModel(_config(), patch_size=2)
        x = torch.arange(3 * 4 * 4, dtype=torch.float32).reshape(1, 3, 4, 4)
        tokens = model._patchify(x)[0]
        expected = x[0, :, 0:2, 0:2].reshape(-1)   # (C, p, p) order
        assert torch.equal(tokens[0], expected)
        expected_last = x[0, :, 2:4, 2:4].reshape(-1)
        assert torch.equal(tokens[-1], expected_last)


class TestPackInternals:
    def test_pack_contents(self):
        """Defect risk: the pack must tag cond tokens with the stream id,
        keep image ids at zero, and fill per-sample timesteps only on the
        image mode - the conditioning must look clean (t=0) and
        distinguishable, exactly like the reference sampler's fills."""
        model = ImageVelocityModel(_config(), patch_size=2, cond_axis_id=-1.0)
        g = torch.Generator().manual_seed(0)
        x = torch.randn(3, 4, 8, 8, generator=g)
        cond = torch.randn(3, 4, 8, 8, generator=g)
        t = torch.tensor([0.1, 0.5, 0.9])
        packed, tokens_per_sample = model._build_pack(x, t, cond)
        assert tokens_per_sample == 16
        assert packed.num_samples == 3
        # per-sample timesteps, sample-major over tokens
        assert torch.equal(
            packed.timesteps["image"],
            t.reshape(3, 1).expand(3, 16).reshape(-1),
        )
        assert torch.all(packed.timesteps["image_cond"] == 0)
        # stream tagging on axis 3, positions shared with the image grid
        assert torch.all(packed.ids["image_cond"][:, 3] == -1.0)
        assert torch.all(packed.ids["image"][:, 3] == 0.0)
        assert torch.equal(packed.ids["image"][0], packed.ids["image"][16])
        # tokens themselves are the patchified inputs, in sample order
        assert torch.equal(packed.data["image"], model._patchify(x).reshape(-1, 16))
        assert torch.equal(packed.data["image_cond"], model._patchify(cond).reshape(-1, 16))

    def test_unconditional_pack_has_empty_cond_mode(self):
        model = ImageVelocityModel(_config())
        packed, _ = model._build_pack(torch.randn(2, 4, 4, 4), torch.tensor([0.3, 0.7]), None)
        assert packed.data["image_cond"].shape[0] == 0
        assert packed.mode_indices["image_cond"] == [(0, 0), (0, 0)]


class TestVelocityContract:
    @pytest.mark.parametrize("patch", [1, 2, 4])
    @pytest.mark.parametrize("shape", [(4, 16, 16), (2, 8, 12), (4, 4, 4)])
    def test_shape_contract_across_patches_and_sizes(self, patch, shape):
        """Defect risk: the rectified_flow contract v.shape == x_t.shape
        must hold for every patch size and non-square spatial size - a
        wrong unfold permute passes square-grid tests only."""
        c, h, w = shape
        if h % patch or w % patch:
            pytest.skip("size not divisible by patch")
        model = ImageVelocityModel(_config(image_channels=c, cond_channels=c), patch_size=patch)
        x = torch.randn(3, c, h, w)
        cond = torch.randn(3, c, h, w)
        v = model(x, torch.rand(3), image_cond=cond)
        assert v.shape == x.shape
        assert v.dtype == x.dtype
        assert v.device == x.device

    def test_dtype_follows_module(self):
        """Defect risk: a float64 caller must get float64 velocities (the
        module must be cast like any nn.Module, and the wrapper must not
        force-cast anything back to float32)."""
        model = ImageVelocityModel(_config()).double()
        x = torch.randn(1, 4, 8, 8, dtype=torch.float64)
        cond = torch.randn(1, 4, 8, 8, dtype=torch.float64)
        v = model(x, torch.rand(1, dtype=torch.float64), image_cond=cond)
        assert v.dtype == torch.float64

    def test_scalar_t_broadcasts(self):
        """Boundary: solvers may pass a 0-dim or [1] timestep; both must
        broadcast over the batch (the contract allows scalar time)."""
        model = ImageVelocityModel(_config())
        _unzero(model)
        x = torch.randn(2, 4, 8, 8)
        v0 = model(x, torch.tensor(0.4))
        v1 = model(x, torch.tensor([0.4]))
        assert torch.equal(v0, v1)

    def test_per_sample_timesteps_condition(self):
        """Defect risk: per-sample t must actually reach the tokens of the
        right sample - a token-major (instead of sample-major) fill would
        swap timesteps between samples and still run."""
        model = ImageVelocityModel(_config())
        _unzero(model)
        x = torch.randn(2, 4, 8, 8)
        same = model(x, torch.tensor([0.4, 0.4]))
        diff = model(x, torch.tensor([0.4, 0.8]))
        assert torch.allclose(same[0], diff[0], atol=1e-6)
        assert not torch.allclose(same[1], diff[1], atol=1e-5)

    def test_conditioning_changes_output(self):
        """Defect risk: dropped or mis-patched conditioning yields a model
        that trains but samples unconditionally - only a sensitivity check
        can see it."""
        model = ImageVelocityModel(_config())
        _unzero(model)
        x = torch.randn(2, 4, 8, 8)
        cond = torch.randn(2, 4, 8, 8)
        v_cond = model(x, torch.rand(2), image_cond=cond)
        v_uncond = model(x, torch.rand(2))
        assert not torch.allclose(v_cond, v_uncond, atol=1e-4)
        v_flip = model(x, torch.rand(2), image_cond=-cond)
        assert not torch.allclose(v_cond, v_flip, atol=1e-4)

    def test_fresh_model_outputs_zero_velocity(self):
        """The init contract inherited from the DiT: v = 0 exactly at
        step 0 for the image-space model too (the optimal constant
        predictor under the flow-matching loss)."""
        model = ImageVelocityModel(_config(), patch_size=2)
        v = model(torch.randn(2, 4, 8, 8), torch.rand(2), image_cond=torch.randn(2, 4, 8, 8))
        assert torch.count_nonzero(v) == 0

    def test_samples_do_not_interact(self):
        """Defect risk: any leak across the batch (packing or attention)
        would couple samples; perturbing sample 1's inputs must leave
        sample 0's velocity untouched."""
        model = ImageVelocityModel(_config())
        _unzero(model)
        g = torch.Generator().manual_seed(1)
        x = torch.randn(2, 4, 8, 8, generator=g)
        cond = torch.randn(2, 4, 8, 8, generator=g)
        v = model(x, torch.tensor([0.4, 0.4]), image_cond=cond)
        x2 = x.clone()
        x2[1] += 1.0
        v2 = model(x2, torch.tensor([0.4, 0.4]), image_cond=cond)
        assert torch.equal(v[0], v2[0])


class TestValidation:
    def test_rejects_wrong_image_channels(self):
        model = ImageVelocityModel(_config(image_channels=4, cond_channels=4))
        with pytest.raises(ValueError, match="image_channels=4"):
            model(torch.randn(1, 7, 8, 8), torch.rand(1))

    def test_rejects_wrong_cond_channels(self):
        model = ImageVelocityModel(_config(image_channels=4, cond_channels=4))
        with pytest.raises(ValueError, match="cond_channels=4"):
            model(torch.randn(1, 4, 8, 8), torch.rand(1), image_cond=torch.randn(1, 6, 8, 8))

    @pytest.mark.parametrize("case", [
        dict(cond_shape=(2, 4, 8, 8), x_shape=(1, 4, 8, 8)),     # batch mismatch
        dict(cond_shape=(1, 4, 8, 8), x_shape=(1, 4, 8, 10)),    # spatial mismatch
    ])
    def test_rejects_cond_geometry_mismatches(self, case):
        model = ImageVelocityModel(_config())
        with pytest.raises(ValueError):
            model(torch.randn(*case["x_shape"]), torch.rand(case["x_shape"][0]),
                  image_cond=torch.randn(*case["cond_shape"]))

    def test_rejects_cond_dtype_and_device_mismatch(self):
        model = ImageVelocityModel(_config())
        with pytest.raises(ValueError, match="dtype"):
            model(torch.randn(1, 4, 8, 8), torch.rand(1),
                  image_cond=torch.randn(1, 4, 8, 8, dtype=torch.float64))

    def test_rejects_indivisible_patch(self):
        model = ImageVelocityModel(_config(), patch_size=4)
        with pytest.raises(ValueError, match="divisible"):
            model(torch.randn(1, 4, 6, 8), torch.rand(1))

    def test_rejects_integer_input(self):
        model = ImageVelocityModel(_config())
        with pytest.raises(ValueError, match="floating point"):
            model(torch.ones(1, 4, 8, 8, dtype=torch.int64), torch.rand(1))

    def test_rejects_bad_t(self):
        model = ImageVelocityModel(_config())
        with pytest.raises(ValueError, match="batch size"):
            model(torch.randn(2, 4, 8, 8), torch.rand(3))
        with pytest.raises(ValueError, match="scalar or 1-D"):
            model(torch.randn(2, 4, 8, 8), torch.rand(2, 1))
        with pytest.raises(ValueError, match="floating point"):
            model(torch.randn(2, 4, 8, 8), torch.tensor([0, 1]))

    def test_rejects_bad_patch_size(self):
        with pytest.raises(ValueError, match="positive integer"):
            ImageVelocityModel(_config(), patch_size=0)


class TestRectifiedFlowIntegration:
    def test_training_loss_and_sampling_contract(self):
        """The point of the wrapper: it must be a drop-in velocity model
        for rectified_flow's loss and solvers (shape contract, t [B],
        model_kwargs pass-through). A contract violation here is the
        integration bug no unit test inside dit can catch."""
        model = ImageVelocityModel(_config())
        rf = RectifiedFlow()
        x0 = torch.randn(4, 4, 8, 8)
        cond = torch.randn(4, 4, 8, 8)
        loss = rf.training_loss(model, x0, model_kwargs={"image_cond": cond})
        assert loss.ndim == 0 and torch.isfinite(loss)
        x = rf.sample(model, shape=(4, 4, 8, 8), num_steps=3,
                      model_kwargs={"image_cond": cond})
        assert x.shape == (4, 4, 8, 8)

    def test_gradients_reach_the_dit(self):
        model = ImageVelocityModel(_config())
        with torch.no_grad():  # open the zero-init cascade for this probe
            model.dit.final_layer["image"].linear.weight.normal_(0.0, 0.02)
        rf = RectifiedFlow()
        x0 = torch.randn(2, 4, 8, 8)
        loss = rf.training_loss(model, x0, model_kwargs={"image_cond": torch.randn(2, 4, 8, 8)})
        loss.backward()
        received = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        assert "dit.final_layer.image.linear.weight" in received
        assert "dit.final_layer.image.adaLN_modulation.1.weight" in received


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
class TestVelocityCuda:
    def test_forward_backward_on_cuda(self):
        model = ImageVelocityModel(_config()).cuda()
        x = torch.randn(2, 4, 8, 8, device="cuda")
        cond = torch.randn(2, 4, 8, 8, device="cuda")
        v = model(x, torch.rand(2, device="cuda"), image_cond=cond)
        assert v.is_cuda
        v.square().mean().backward()
        assert model.dit.emb_in["image"].weight.grad.is_cuda
