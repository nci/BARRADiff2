"""Unit tests for :class:`QwenVAERunner` — the grey↔RGBA bridge.

The runner is the *tokenizer replacement* of the pipeline: it must be a
strict, deterministic value-contract object so that any difference measured
downstream is attributable to the VAE, never to harness asymmetries.  Each
test below pins one clause of that contract, on the *real* model class
(tiny random weights — no checkpoint) plus real-checkpoint reconstruction
tests under the ``qwenvae`` marker.

The most load-bearing tests here:

* the **channel-mode** semantics (``rgb_opaque`` vs ``replicate4``) — the
  measured 14.5x decision; a regression would silently send zero-mass
  fields to the VAE's out-of-distribution transparent-black corner;
* the **decode output scale** (VAE output 0.0 in [-1, 1] must map to
  mid-grey 127.5, not 0) — a real defect caught during development by a
  calibrated PSNR floor: every image decoded to black while per-channel
  errors looked fine.
"""

from __future__ import annotations

import numpy as np
import pytest

from optimal_codec_qwen_vae.runner import CHANNEL_MODES, QwenVAERunner


def _grey(size=64, seed=0, dynamic="smooth"):
    """A deterministic float32 grey image in [0, 255]."""
    rng = np.random.default_rng(seed)
    if dynamic == "smooth":
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        img = 127.5 + 100.0 * np.sin(xx / 7.0) * np.cos(yy / 9.0)
    else:
        img = rng.uniform(0.0, 255.0, size=(size, size))
    return img.astype(np.float32)


# ----------------------------------------------------------------------
# Construction / failure paths
# ----------------------------------------------------------------------

class TestConstruction:
    def test_unknown_channel_mode_raises(self, tiny_vae):
        # Defect risk: a typo'd mode name silently falling back to a
        # default would run the wrong adaptation end-to-end.
        with pytest.raises(ValueError, match="channel_mode"):
            QwenVAERunner(vae=tiny_vae, channel_mode="replicate",
                          verbose=False)

    def test_default_channel_mode_is_rgb_opaque(self, tiny_vae):
        # The measured winner (geometric-mean intensity MAE 0.61 vs 8.83 on
        # real fields) must be the default, so a bare QwenVAERunner() never
        # serves the transparent-black OOD corner to zero-mass fields.
        r = QwenVAERunner(vae=tiny_vae, expected_size=None, verbose=False)
        assert r.channel_mode == "rgb_opaque"
        assert "rgb_opaque" in CHANNEL_MODES

    def test_all_modes_constructible(self, tiny_vae):
        for mode in CHANNEL_MODES:
            r = QwenVAERunner(vae=tiny_vae, channel_mode=mode,
                              expected_size=None, verbose=False)
            assert r.channel_mode == mode

    def test_missing_checkpoint_raises_with_env_hint(self, tmp_path):
        # Defect risk: a bare FileNotFoundError without the env-var hint
        # sends the next user hunting for a download procedure.
        with pytest.raises(FileNotFoundError, match="QWEN_VAE_CKPT_PATH"):
            QwenVAERunner(ckpt_path=tmp_path / "nope.safetensors",
                          verbose=False)

    def test_batch_size_clamped_to_one(self, tiny_vae):
        r = QwenVAERunner(vae=tiny_vae, batch_size=0, expected_size=None,
                          verbose=False)
        assert r.batch_size == 1

    def test_device_autodetection(self, tiny_vae):
        # The contract: 'cuda' if available else 'cpu' — never a hard-coded
        # device (the library must run unchanged on both).
        import torch

        r = QwenVAERunner(vae=tiny_vae, expected_size=None, verbose=False)
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        assert r.device == expected


# ----------------------------------------------------------------------
# Input validation (the runner contract, clause by clause)
# ----------------------------------------------------------------------

class TestInputValidation:
    def test_rejects_non_float32(self, tiny_runner):
        # Defect risk: a float64 array would silently flow into torch as
        # float64 (or be cast by the model) — masking unit/scale bugs that
        # only surface as wrong MAE magnitudes far downstream.
        with pytest.raises(TypeError, match="float32"):
            tiny_runner.reconstruct(_grey().astype(np.float64))

    def test_rejects_uint8(self, tiny_runner):
        # The [0,255] contract is *float* intensities; uint8 would quantise
        # before the tokenizer (the pipeline's "arrays, not PNGs" rule).
        with pytest.raises(TypeError, match="float32"):
            tiny_runner.reconstruct(_grey().astype(np.uint8))

    def test_rejects_wrong_rank(self, tiny_runner):
        # (B, 1, H, W) and friends are ambiguous under the (B, H, W)
        # contract; they must fail instead of being misread.
        with pytest.raises(ValueError, match=r"\(B, H, W\)"):
            tiny_runner.reconstruct(np.zeros((2, 1, 64, 64), np.float32))

    def test_rejects_non_square_when_expected(self, tiny_vae):
        # expected_size=None accepts any %16 *square* size; a non-square
        # input must still fail (the VAE accepts rectangles, the pipeline's
        # crops are square by construction — accepting them would let a
        # malformed crop score on one path but crash elsewhere).
        r = QwenVAERunner(vae=tiny_vae, expected_size=None, verbose=False)
        with pytest.raises(ValueError, match="square"):
            r.reconstruct(np.zeros((64, 48), np.float32))

    def test_rejects_non_divisible_size(self, tiny_vae):
        # The VAE's architectural constraint (16x compression): a size not
        # divisible by 16 must fail loudly, not crash inside convs.
        r = QwenVAERunner(vae=tiny_vae, expected_size=None, verbose=False)
        with pytest.raises(ValueError, match="divisible"):
            r.reconstruct(np.zeros((60, 60), np.float32))

    def test_expected_size_enforced(self, tiny_vae):
        # The canonical crop size is 256; the default runner must hard-fail
        # any other size or a malformed crop would silently score.
        r = QwenVAERunner(vae=tiny_vae, expected_size=256, verbose=False)
        with pytest.raises(ValueError, match="256x256"):
            r.reconstruct(_grey(64))

    def test_all_nan_image_rejected(self, tiny_runner):
        # Tokenizing an entirely-NaN crop is a data error; NaN reaching the
        # VAE produces NaN latents and a silently-NaN MAE otherwise.
        with pytest.raises(ValueError, match="entirely NaN"):
            tiny_runner.reconstruct(np.full((64, 64), np.nan, np.float32))


# ----------------------------------------------------------------------
# Channel adaptation (the grey <-> RGBA bridge)
# ----------------------------------------------------------------------

class TestChannelAdaptation:
    def test_rgb_opaque_mapping(self, tiny_runner):
        # The natural-image convention: grey into RGB, *opaque* alpha
        # plane; the grey estimate must NOT include the alpha channel (a
        # reconstructed alpha ~1 would bias the estimate toward white —
        # the exact defect this test pins).
        r = tiny_runner
        assert r.channel_mode == "rgb_opaque"
        g = np.full((1, 2, 2), 0.5, np.float32)          # [0,1] grey
        rgba = r._to_rgba(g)
        assert rgba.shape == (1, 4, 2, 2)
        assert np.allclose(rgba[:, :3], 0.5)
        assert np.allclose(rgba[:, 3:], 1.0)
        # reconstruction with RGB=0.2 and alpha=1.0 -> grey 0.2, not 0.4
        rec = np.zeros((1, 4, 2, 2), np.float32)
        rec[:, :3] = 0.2
        rec[:, 3] = 1.0
        assert np.allclose(r._grey_estimate(rec), 0.2)

    def test_replicate4_mapping(self, tiny_runner):
        # The structural twin: all four input channels carry the grey
        # signal; all four are averaged back.
        r = tiny_runner
        r.channel_mode = "replicate4"
        g = np.full((1, 2, 2), 0.5, np.float32)
        rgba = r._to_rgba(g)
        assert rgba.shape == (1, 4, 2, 2)
        assert np.allclose(rgba, 0.5)
        back = r._grey_estimate(np.full((1, 4, 2, 2), 0.25, np.float32))
        assert np.allclose(back, 0.25)

    def test_channel_mode_is_per_instance(self, tiny_vae):
        # Two runners with different modes must not share state.
        a = QwenVAERunner(vae=tiny_vae, channel_mode="replicate4",
                          expected_size=None, verbose=False)
        b = QwenVAERunner(vae=tiny_vae, channel_mode="rgb_opaque",
                          expected_size=None, verbose=False)
        g = np.full((1, 1, 1), 0.5, np.float32)
        assert np.allclose(b._to_rgba(g)[0, 3], 1.0)
        assert np.allclose(a._to_rgba(g)[0, 3], 0.5)


# ----------------------------------------------------------------------
# Behavioural contract (tiny VAE, end-to-end through the model class)
# ----------------------------------------------------------------------

class TestBehaviour:
    def test_output_shape_dtype_range(self, tiny_runner):
        # The pipeline feeds (H, W) float32 and compares against the source
        # image's shape; the output must be float32 [0,255].
        out = tiny_runner.reconstruct(_grey(64))
        assert out.shape == (1, 64, 64)
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        assert out.min() >= 0.0 and out.max() <= 255.0

    def test_batch_input_shape(self, tiny_runner):
        out = tiny_runner.reconstruct(np.stack([_grey(64), _grey(64, seed=1)]))
        assert out.shape == (2, 64, 64)

    def test_deterministic(self, tiny_runner):
        # Reproducibility rests on the tokenizer being a deterministic
        # function of the input image.
        img = _grey(64)
        a = tiny_runner.reconstruct(img)
        b = tiny_runner.reconstruct(img)
        assert np.array_equal(a, b)

    def test_nan_pixels_filled_not_propagated(self, tiny_runner):
        # Defect risk: NaN leaking into the VAE -> NaN latents -> NaN MAE
        # recorded as a legal number downstream.  The contract: NaN
        # positions are *filled* and the output is finite; filling must
        # equal the explicitly-filled input.
        img = _grey(64)
        holed = img.copy()
        holed[10:20, 10:20] = np.nan
        out_holed = tiny_runner.reconstruct(holed, nan_fill_value=0.0)
        assert np.isfinite(out_holed).all()
        filled = img.copy()
        filled[10:20, 10:20] = 0.0
        out_filled = tiny_runner.reconstruct(filled)
        assert np.allclose(out_holed, out_filled, atol=1e-4)

    def test_fill_value_changes_result(self, tiny_runner):
        # The fill value must actually reach the VAE (0 = black, the
        # missing-data convention).
        img = _grey(64)
        holed = img.copy()
        holed[10:20, 10:20] = np.nan
        a = tiny_runner.reconstruct(holed, nan_fill_value=0.0)
        b = tiny_runner.reconstruct(holed, nan_fill_value=255.0)
        assert not np.allclose(a, b, atol=1e-3)

    def test_batching_consistency(self, tiny_vae):
        # Chunked vs single-image paths must agree (float32 conv blocking
        # allows ~1e-4, per the VAE's measured batch tolerance).
        imgs = np.stack([_grey(64), _grey(64, seed=1)])
        one = QwenVAERunner(vae=tiny_vae, expected_size=None, batch_size=1,
                            verbose=False).reconstruct(imgs)
        two = QwenVAERunner(vae=tiny_vae, expected_size=None, batch_size=2,
                            verbose=False).reconstruct(imgs)
        assert np.allclose(one, two, atol=1e-4)

    def test_decode_output_scale_pinned(self):
        """A VAE decode output of 0.0 lives in [-1, 1] and must map to
        mid-grey 127.5 — not to 0.  Pins the exact off-by-a-shift defect a
        calibrated PSNR floor caught during development (a missing
        ``(x+1)/2`` turned every reconstruction black while per-channel
        errors looked fine)."""
        import torch

        class ConstVAE:
            def __init__(self):
                self.device = torch.device("cpu")
                self._shape = None

            def encode(self, x):
                self._shape = (x.shape[0], x.shape[2], x.shape[3])
                return None

            def decode(self, z):
                b, h, w = self._shape
                return torch.zeros(b, 4, 1, h, w)

            def to(self, *a, **k):
                return self

            def eval(self):
                return self

        r = QwenVAERunner(vae=ConstVAE(), expected_size=None, verbose=False)
        out = r.reconstruct(np.full((64, 64), 42.0, np.float32))
        assert np.allclose(out, 127.5), \
            f"0.0 in [-1,1] must decode to 127.5, got {out[0, 0, 0]}"

        class WhiteVAE(ConstVAE):
            def decode(self, z):
                b, h, w = self._shape
                return torch.ones(b, 4, 1, h, w)

        r2 = QwenVAERunner(vae=WhiteVAE(), expected_size=None, verbose=False)
        assert np.allclose(
            r2.reconstruct(np.full((64, 64), 42.0, np.float32)), 255.0)

    def test_encode_latents_shape(self, tiny_runner):
        # The latent is the VAE's "token" analog used for rate accounting:
        # (B, z_dim, 1, H/compression, W/compression).
        lat = tiny_runner.encode_latents(_grey(64))
        assert lat.shape == (1, 64, 1, 32, 32)
        assert np.isfinite(lat).all()

    def test_value_mapping_matches_classic_arithmetic(self, tiny_vae):
        # The [0,255] -> [-1,1] mapping must be *identical in arithmetic* to
        # the classic grey->RGB tokenizer convention x/255*2-1: the runner
        # maps I/255 to [0,1] and the VAE's internal preprocess does 2x-1.
        # A scale error here would shift every latent by ~17 units (the
        # VAE's measured failure mode for preprocessing scale errors).  Spy
        # on the *encoder input* (post-preprocess, [-1,1]) to verify the
        # full chain on the real model class.
        seen = {}

        class PreprocessSpy:
            # nn.Module refuses plain-lambda child-module assignment, so
            # wrap the *whole* VAE and reproduce encode()'s first step
            # (preprocess_image) to capture the encoder's true input.
            def __init__(self, inner):
                self.inner = inner
                self.device = inner.device

            def encode(self, x):
                seen["post"] = self.inner.preprocess_image(x).detach().clone()
                return self.inner.encode(x)

            def decode(self, z):
                return self.inner.decode(z)

            def to(self, *a, **k):
                return self

            def eval(self):
                return self

        r = QwenVAERunner(vae=PreprocessSpy(tiny_vae), expected_size=None,
                          verbose=False)
        r.reconstruct(np.full((64, 64), 255.0, np.float32))
        assert float(seen["post"].min()) == pytest.approx(1.0, abs=1e-6)
        assert float(seen["post"].max()) == pytest.approx(1.0, abs=1e-6)
        r.reconstruct(np.zeros((64, 64), np.float32))
        assert float(seen["post"].min()) == pytest.approx(-1.0, abs=1e-6)
        # mid-grey 127.5 -> 0 in the RGB channels exactly like
        # 2*(127.5/255)-1 = 0, with an opaque alpha plane at +1 (the
        # rgb_opaque convention: the 4-channel mean is therefore 0.25, and
        # a whole-image mean assertion would silently pass with a broken
        # grey mapping — assert per channel).
        import torch

        r.reconstruct(np.full((64, 64), 127.5, np.float32))
        assert abs(float(seen["post"][:, :3].mean())) < 1e-6
        assert torch.allclose(seen["post"][:, 3],
                              torch.ones_like(seen["post"][:, 3]))


# ----------------------------------------------------------------------
# Real-checkpoint reconstruction (marker: qwenvae)
# ----------------------------------------------------------------------

@pytest.mark.qwenvae
class TestRealCheckpoint:
    def test_smooth_grey_reconstruction_quality(self, real_runner_256):
        """A smooth grey field through the real VAE must reconstruct far
        better than a discrete tokenizer's noise scale (intensity MAE 0.5-3
        on such images).  Calibrated: smooth sinusoids at 256x256
        reconstruct at 37-49 dB PSNR; the floor here (PSNR > 30 dB, i.e.
        mean|err| < 8.2/255) is generous against that.  Defect risk: a
        channel-mapping or scale bug in the runner would land far below
        it."""
        img = _grey(256)
        rec = real_runner_256.reconstruct(img)[0]
        err = rec - img
        mse = float(np.mean(err ** 2))
        psnr = 10.0 * np.log10(255.0 ** 2 / mse)
        assert psnr > 30.0, f"PSNR {psnr:.1f} dB"
        # rails: clamping must engage only at the true rails
        assert rec.min() >= 0.0 and rec.max() <= 255.0

    def test_both_channel_modes_work_on_real_checkpoint(
            self, real_runner_256):
        # rgb_opaque is the default; replicate4 must remain exercisable on
        # the real weights (sensitivity studies compare the two).
        from optimal_codec_qwen_vae import QwenVAERunner

        img = _grey(256)
        rec = real_runner_256.reconstruct(img)
        assert rec.shape == (1, 256, 256)
        opaque = QwenVAERunner(vae=real_runner_256._vae,
                               channel_mode="replicate4",
                               expected_size=256, verbose=False)
        rec2 = opaque.reconstruct(img)
        assert rec2.shape == (1, 256, 256)
        assert np.isfinite(rec2).all()

    def test_real_checkpoint_deterministic(self, real_runner_256):
        img = _grey(256, seed=3)
        assert np.array_equal(real_runner_256.reconstruct(img),
                              real_runner_256.reconstruct(img))

    def test_flat_fields_boundaries(self, real_runner_256):
        """Boundary intensities: exact black (0) and exact white (255).
        Flat all-zero *RGBA* is the measured OOD corner (~7.8 dB); the
        rgb_opaque runner must still return finite, in-range reconstructions
        (the pipeline's dry crops encode mostly-black images — everything
        downstream leans on this)."""
        for value in (0.0, 255.0):
            img = np.full((256, 256), value, np.float32)
            rec = real_runner_256.reconstruct(img)[0]
            assert np.isfinite(rec).all()
            assert -1e-3 <= rec.min() and rec.max() <= 255.0 + 1e-3

    def test_rgb_opaque_beats_replicate4_on_dark_content(
            self, real_runner_256):
        """The measured design decision, regression-pinned: on mostly-black
        content (a dry field's grey image), rgb_opaque must reconstruct
        dramatically better than replicate4, whose all-zero *alpha* channel
        drags the input to the VAE's transparent-black OOD corner.

        Measured with the real checkpoint on a mostly-black smooth image:
        replicate4's error is an order of magnitude worse.  The threshold
        is conservative (3x) to absorb platform variation while still
        failing loudly if anyone flips the default adaptation's semantics.
        """
        from optimal_codec_qwen_vae import QwenVAERunner

        # mostly-black smooth image: 90% exact 0 with a faint sinusoid
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        img = np.where((np.sin(xx / 9.0) * np.cos(yy / 7.0) > 0.9),
                       200.0 * (np.sin(xx / 9.0) * np.cos(yy / 7.0)), 0.0
                       ).astype(np.float32)
        opaque_err = np.abs(
            real_runner_256.reconstruct(img)[0] - img).mean()
        twin = QwenVAERunner(vae=real_runner_256._vae,
                             channel_mode="replicate4",
                             expected_size=256, verbose=False)
        twin_err = np.abs(twin.reconstruct(img)[0] - img).mean()
        assert twin_err > 3.0 * max(opaque_err, 1e-9), (
            f"replicate4 error {twin_err:.2f} should be ≫3x rgb_opaque "
            f"error {opaque_err:.2f} on mostly-black content")
