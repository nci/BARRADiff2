"""Tests for the Qwen-Image-2.1 VAE configuration and preprocessing.

Defect risks covered here:
* A silently-misread config (wrong types, off-by-one list lengths) would
  construct a *different* network that either crashes at weight loading or,
  worse, loads with subtly wrong wiring (e.g. a per-channel stats vector
  misaligned with the latent channels).
* These are the exact numeric conventions of the reference pipeline; getting
  one sign or factor wrong (e.g. ``(x + 1) / 2`` vs ``2x - 1``) shifts the
  encoder input distribution and silently degrades every reconstruction --
  the reconstruction tests would catch it late and expensively, while these
  unit tests pinpoint it immediately.
* Latent (de)normalization must broadcast per-CHANNEL statistics along the
  channel axis for both 4-D and 5-D layouts; a naive fixed 5-D reshape
  misaligns stats with the batch axis for 4-D latents and silently corrupts
  data.
"""

from __future__ import annotations

import pytest
import torch

from optimal_codec_qwen_vae.qwen_vae.config import QwenImage21VAEConfig
from optimal_codec_qwen_vae.qwen_vae.preprocessing import (
    denormalize_latents,
    normalize_latents,
    postprocess_image,
    preprocess_image,
    rgb_to_rgba,
)


def _img(*shape, value=0.5):
    return torch.full(shape, value, dtype=torch.float32)


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

class TestConfigDefaults:
    def test_defaults_match_released_checkpoint(self):
        """The no-arg config must equal the released Qwen-Image-2.1
        vae/config.json.  A future refactor that changes a default silently
        would make ``QwenImage21VAE()`` construct a network incompatible
        with the pretrained weights."""
        cfg = QwenImage21VAEConfig()
        assert cfg.base_dim == 96
        assert cfg.decoder_base_dim == 144
        assert cfg.z_dim == 64
        assert cfg.dim_mult == [1, 2, 4, 8, 8]
        assert cfg.num_res_blocks == 2
        assert cfg.attn_scales == []
        assert cfg.temperal_downsample == [False, True, True, True]
        assert cfg.dropout == 0.0
        assert cfg.is_residual is True
        assert cfg.in_channels == 4
        assert cfg.out_channels == 4
        assert cfg.patch_size is None
        assert cfg.scale_factor_temporal == 8
        assert cfg.scale_factor_spatial == 16

    def test_latents_statistics_shape(self):
        """The per-channel stats must have exactly z_dim entries, all std>0.

        These lists feed ``normalize_latents``; a length mismatch or a
        non-positive std would corrupt transformer-facing latents (division
        by zero/negative) or mis-broadcast along the batch axis."""
        cfg = QwenImage21VAEConfig()
        assert len(cfg.latents_mean) == cfg.z_dim == 64
        assert len(cfg.latents_std) == cfg.z_dim == 64
        assert all(s > 0 for s in cfg.latents_std)
        assert any(m != 0 for m in cfg.latents_mean)  # not trivially zero


class TestConfigValidation:
    def test_temperal_downsample_length_must_match_dim_mult(self):
        """The two lists are indexed level-by-level; mismatched lengths
        would raise IndexError mid-construction (or worse, silently skip
        levels if the code tolerated it).  Fail fast at config time."""
        with pytest.raises(ValueError, match="temperal_downsample"):
            QwenImage21VAEConfig(temperal_downsample=[False, True])

    def test_latents_mean_length_must_match_z_dim(self):
        with pytest.raises(ValueError, match="latents_mean"):
            QwenImage21VAEConfig(latents_mean=[0.0] * 8)

    def test_latents_std_must_be_positive(self):
        """A zero std makes normalize_latents divide by zero (NaNs that
        would propagate silently into the transformer)."""
        with pytest.raises(ValueError, match="latents_std"):
            QwenImage21VAEConfig(latents_std=[1.0] * 63 + [0.0])

    def test_non_residual_raises_not_implemented(self):
        """Only the released architecture is implemented; a silent fallback
        to some other code path would construct a wrong network."""
        with pytest.raises(NotImplementedError, match="residual"):
            QwenImage21VAEConfig(is_residual=False)

    def test_patch_size_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="patch"):
            QwenImage21VAEConfig(patch_size=2)

    def test_bad_types_raise(self):
        with pytest.raises(TypeError, match="base_dim"):
            QwenImage21VAEConfig(base_dim="96")
        with pytest.raises(ValueError, match="positive"):
            QwenImage21VAEConfig(z_dim=0)
        with pytest.raises(TypeError, match="attn_scales"):
            QwenImage21VAEConfig(attn_scales="nope")

    def test_scale_factors_consistency(self):
        """The declared compression ratios must match the architecture's
        actual downsampling schedule — an inconsistent config would make the
        %16 input validation lie about the real geometry."""
        with pytest.raises(ValueError, match="scale_factor_spatial"):
            QwenImage21VAEConfig(scale_factor_spatial=8)
        with pytest.raises(ValueError, match="scale_factor_temporal"):
            QwenImage21VAEConfig(scale_factor_temporal=4)

    def test_from_dict_rejects_foreign_class_name(self):
        """A config.json naming a different model family must be rejected:
        loading e.g. a Wan-video VAE checkpoint through this code would
        silently mis-bind weights."""
        with pytest.raises(ValueError, match="AutoencoderKLQwenImage21"):
            QwenImage21VAEConfig.from_dict({"_class_name": "SomethingElse"})

    def test_from_dict_roundtrip(self):
        cfg = QwenImage21VAEConfig()
        d = cfg.to_dict()
        assert QwenImage21VAEConfig.from_dict(d).arch_signature == cfg.arch_signature


# ----------------------------------------------------------------------
# preprocess_image / postprocess_image
# ----------------------------------------------------------------------

class TestPreprocessImage:
    def test_value_rescale_matches_pipeline(self):
        """[0,1] -> [-1,1] must be exactly ``2 * x - 1`` (the convention of
        the reference pipeline's image processor)."""
        out = preprocess_image(_img(1, 4, 16, 16, value=0.25))
        assert torch.allclose(out, torch.full_like(out, -0.5))
        out = preprocess_image(_img(1, 4, 16, 16, value=0.75))
        assert torch.allclose(out, torch.full_like(out, 0.5))

    @pytest.mark.parametrize(
        "shape,expected",
        [
            ((4, 16, 16), (1, 4, 1, 16, 16)),  # unbatched
            ((2, 4, 16, 16), (2, 4, 1, 16, 16)),  # batched
            ((2, 4, 1, 16, 16), (2, 4, 1, 16, 16)),  # already framed
        ],
    )
    def test_output_is_always_5d(self, shape, expected):
        """Whatever image layout the user passes, the model input must be
        the canonical (B, C, 1, H, W); anything else would break the
        folded-frame convolutions downstream."""
        out = preprocess_image(torch.rand(*shape))
        assert tuple(out.shape) == expected

    def test_non_square_sizes(self):
        """H and W are handled independently (rectangles are valid VAE
        inputs; only the grey runner enforces square)."""
        out = preprocess_image(torch.rand(1, 4, 32, 48))
        assert tuple(out.shape) == (1, 4, 1, 32, 48)

    def test_rejects_wrong_channel_count(self):
        """The VAE has 4 input channels; a 3-channel RGB image must be
        rejected with a pointer to rgb_to_rgba (passing it through would
        crash inside the first conv with a confusing channel error)."""
        with pytest.raises(ValueError, match="rgb_to_rgba"):
            preprocess_image(torch.rand(1, 3, 16, 16))

    @pytest.mark.parametrize("bad_h,bad_w", [(15, 16), (16, 17), (8, 8)])
    def test_rejects_non_divisible_sizes(self, bad_h, bad_w):
        """Sizes not divisible by the 16x compression ratio would make the
        average-pooling shortcut's ``view`` crash (odd sizes) or produce
        latents that cannot round-trip spatially; reject up front."""
        with pytest.raises(ValueError, match="divisible"):
            preprocess_image(torch.rand(1, 4, bad_h, bad_w))

    def test_rejects_non_positive_sizes(self):
        with pytest.raises(ValueError, match="positive"):
            preprocess_image(torch.rand(1, 4, 0, 16))

    def test_rejects_video_frames(self):
        """A multi-frame (video) tensor must be rejected: this VAE is
        image-only by design, and silently encoding only frame 0 would be
        data loss dressed as success."""
        with pytest.raises(ValueError, match="single frame"):
            preprocess_image(torch.rand(1, 4, 2, 16, 16))

    def test_rejects_bad_dimensions(self):
        with pytest.raises(ValueError, match="dimensions"):
            preprocess_image(torch.rand(16, 16))  # ambiguous (H, W)?

    def test_rejects_non_floating(self):
        """Integer images (the classic uint8-valued-in-[0,255] mistake) must
        fail loudly: 2*x-1 on uint8 data would wrap around and produce
        noise-like encoder inputs."""
        with pytest.raises(TypeError, match="floating"):
            preprocess_image(torch.randint(0, 256, (1, 4, 16, 16), dtype=torch.uint8))

    def test_5d_channels_are_read_from_channel_axis(self):
        """Regression: reading channels via shape[-3] would read the *frame*
        axis for 5-D inputs and reject valid (B, 4, 1, H, W) tensors as
        "1 channel" — the exact bug the predecessor implementation had."""
        out = preprocess_image(torch.rand(2, 4, 1, 16, 16))
        assert tuple(out.shape) == (2, 4, 1, 16, 16)

    def test_warns_on_out_of_range_values(self):
        """The most common silent misuse is passing an image already
        normalized to [-1, 1]; a warning (not a hard error, since resampling
        can ring slightly outside [0,1]) mitigates it."""
        bad = torch.rand(1, 4, 16, 16) * 2 - 1  # in [-1, 1]
        with pytest.warns(UserWarning, match="\\[-1, 1\\]"):
            preprocess_image(bad)

    def test_no_warning_inside_tolerance(self):
        """Small overshoot (< 0.05, e.g. resampling ringing) must NOT warn
        -- otherwise normal usage would spam warnings and train users to
        ignore them."""
        import warnings

        ok = torch.rand(1, 4, 16, 16).clamp(0, 1) + 0.01
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            preprocess_image(ok)
        assert not [w for w in record
                    if issubclass(w.category, UserWarning)
                    and "preprocess_image" in str(w.message)]


class TestPostprocessImage:
    def test_value_rescale_matches_pipeline(self):
        """[-1,1] -> [0,1] must be exactly ``(x * 0.5 + 0.5).clamp(0, 1)``."""
        out = postprocess_image(torch.full((1, 4, 16, 16), -1.0))
        assert torch.allclose(out, torch.zeros_like(out))
        out = postprocess_image(torch.full((1, 4, 16, 16), 1.0))
        assert torch.allclose(out, torch.ones_like(out))

    def test_clamps_overshoot(self):
        """decode() already clamps to [-1,1], but postprocess must be safe
        on raw decoder-like values too (defensive parity)."""
        out = postprocess_image(torch.tensor([[[[-3.0, 0.0], [2.0, 1.0]]]]))
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_squeezes_unit_frame_axis(self):
        """decode() returns (B, C, 1, H, W); postprocess must return the
        natural image layout (B, C, H, W)."""
        out = postprocess_image(torch.zeros(2, 4, 1, 16, 16))
        assert tuple(out.shape) == (2, 4, 16, 16)

    def test_passthrough_for_4d(self):
        x = torch.rand(2, 4, 16, 16)
        assert tuple(postprocess_image(x).shape) == (2, 4, 16, 16)

    def test_rejects_video_frames(self):
        with pytest.raises(ValueError, match="single frame"):
            postprocess_image(torch.rand(1, 4, 3, 16, 16))

    def test_rejects_wrong_dims(self):
        with pytest.raises(ValueError, match="dimensions"):
            postprocess_image(torch.rand(16, 16))

    def test_roundtrip_value_conversion(self):
        """preprocess and postprocess must be exact inverses on [0,1]:
        postprocess(preprocess(x)) == x.  A mismatch here would bias every
        reconstruction comparison."""
        x = torch.rand(3, 4, 32, 32)
        y = postprocess_image(preprocess_image(x))
        assert torch.allclose(x, y, atol=1e-7)


# ----------------------------------------------------------------------
# Latent normalization
# ----------------------------------------------------------------------

class TestLatentNormalization:
    MEAN = list(range(1, 65))  # distinct per-channel values
    STD = [1.0] * 64

    def test_normalization_formula_5d(self):
        """(z - mean) / std with per-channel stats on the channel axis --
        the exact transformation the pipeline applies to encode().mode()."""
        z = torch.zeros(1, 64, 1, 2, 2)
        out = normalize_latents(z, self.MEAN, self.STD)
        expected = -torch.arange(1, 65, dtype=torch.float32).view(
            1, 64, 1, 1, 1).expand_as(out)
        assert torch.allclose(out, expected)

    def test_denormalization_is_inverse(self):
        """normalize/denormalize must round-trip for both 4-D and 5-D
        latents.  Tolerance: (z-m)/s*s+m accumulates a few float32 ulps at
        the statistics' magnitude, so 1e-4 absolute is the right band."""
        for shape in [(2, 64, 3, 4), (2, 64, 1, 3, 4)]:
            z = torch.randn(*shape)
            z2 = denormalize_latents(
                normalize_latents(z, self.MEAN, self.STD),
                self.MEAN, self.STD)
            assert torch.allclose(z, z2, atol=1e-4), shape

    def test_4d_latents_align_stats_with_channels_not_batch(self):
        """The regression this guards against: naively reshaping stats to
        (1, 64, 1, 1, 1) against a 4-D latent broadcasts the channel stats
        along the BATCH axis, corrupting every sample after the first."""
        z = torch.zeros(2, 64, 3, 3)
        out = normalize_latents(z, self.MEAN, [1.0] * 64)
        # Both batch items must be normalized identically (channel-wise).
        assert torch.allclose(out[0], out[1])
        assert torch.allclose(out[0, 3], torch.full((3, 3), -4.0))

    def test_accepts_tensors_and_sequences(self):
        """Stats may arrive as config lists or tensors (the model's
        buffers); both must give identical results."""
        z = torch.randn(1, 64, 1, 2, 2)
        a = normalize_latents(z, self.MEAN, self.STD)
        b = normalize_latents(
            z, torch.tensor(self.MEAN, dtype=torch.float32),
            torch.tensor(self.STD, dtype=torch.float32))
        assert torch.equal(a, b)

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="channels"):
            normalize_latents(torch.zeros(1, 64, 2, 2), [0.0] * 8, [1.0] * 8)

    def test_rejects_bad_shapes_and_dtypes(self):
        with pytest.raises(ValueError, match="dimensions"):
            normalize_latents(torch.zeros(64), [0.0] * 64, [1.0] * 64)
        with pytest.raises(TypeError, match="floating"):
            normalize_latents(torch.zeros(1, 64, 2, 2, dtype=torch.int32),
                              [0.0] * 64, [1.0] * 64)


# ----------------------------------------------------------------------
# rgb_to_rgba
# ----------------------------------------------------------------------

class TestRgbToRgba:
    def test_appends_opaque_alpha(self):
        """The reference pipeline converts every input image to RGBA before
        the VAE; the helper must produce exactly that: alpha == 1.0."""
        rgb = torch.rand(2, 3, 16, 16)
        rgba = rgb_to_rgba(rgb)
        assert tuple(rgba.shape) == (2, 4, 16, 16)
        assert torch.equal(rgba[:, :3], rgb)
        assert torch.all(rgba[:, 3:] == 1.0)

    def test_preserves_dtype(self):
        rgb = torch.rand(3, 16, 16, dtype=torch.float64)
        assert rgb_to_rgba(rgb).dtype == torch.float64

    def test_rejects_non_rgb(self):
        with pytest.raises(ValueError, match="3 channels"):
            rgb_to_rgba(torch.rand(1, 4, 16, 16))
        with pytest.raises(TypeError, match="floating"):
            rgb_to_rgba(torch.randint(0, 255, (3, 16, 16), dtype=torch.uint8))
