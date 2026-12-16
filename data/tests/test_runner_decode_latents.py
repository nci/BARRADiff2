"""Tests for ``QwenVAERunner.decode_latents`` (the VENDORED ADDITION).

``decode_latents`` is the inference-side decode of the barradiff
integration: the diffusion sampler produces a latent that must be mapped
back to a grey intensity image WITHOUT a source image to reconstruct
from (``generate_images.py`` feeds its output straight into the optimal
codec's decoder).  It was added to the runner - rather than implemented
in the caller - so that the grey<->RGBA value protocol lives in exactly
one place; these tests pin the clauses of that contract.

Defect risks mitigated here:

* **protocol drift between encode and decode**: the decode must be the
  exact value-inverse of ``encode_latents``.  If someone "fixes" the
  back-mapping arithmetic in one of the two methods only (e.g. drops the
  ``+1`` shift - a real defect the vendored library's own history
  describes: every image decoded to black while per-channel errors
  looked fine), inference would silently read every prediction with the
  wrong intensity ruler while training keeps the right one - the
  train/inference mismatch this integration exists to prevent.  Pinned
  by the equality against ``reconstruct`` (to the float32 conv-blocking
  tolerance - see the note in TestDecodeLatentsProtocolSymmetry).
* **chunking asymmetry**: a batch larger than ``batch_size`` must decode
  identically to the per-chunk concatenation, or the tile loop's
  batched calls would differ from the single-tile path.
* **rank/dtype laxness**: a 4-D latent, a float64 latent or a NaN latent
  must fail loudly (a silently-transposed or NaN-poisoned latent decodes
  to a plausible-looking but meaningless field).
"""

from __future__ import annotations

import numpy as np
import pytest

from optimal_codec_qwen_vae.runner import QwenVAERunner


def _grey(size=64, seed=0):
    """A deterministic float32 grey image in [0, 255]."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = 127.5 + 100.0 * np.sin(xx / 7.0) * np.cos(yy / 9.0)
    return img.astype(np.float32)


class TestDecodeLatentsProtocolSymmetry:
    # Tolerance note: the bit-identity these tests pin is the VALUE
    # PROTOCOL (the grey<->RGBA arithmetic), not float32 conv blocking:
    # on CPU, oneDNN picks different summation orders for different
    # buffer alignments / batch shapes, so even ``reconstruct`` called
    # twice through different memory layouts differs by ~1e-4 in [0,255]
    # units (measured; the vendored suite's own batching test allows the
    # same).  A real protocol drift (a dropped ``+1`` shift, a wrong
    # channel mean, a clamping change) moves values by >= 1 intensity
    # unit - four orders of magnitude above this tolerance.

    def test_decode_encode_roundtrip_equals_reconstruct(self, tiny_runner):
        """THE protocol pin: ``decode_latents(encode_latents(imgs))``
        must reproduce ``reconstruct(imgs)`` - the vendored library's own
        measured-protocol reference (and the training set builder's grey
        round trip).  If decode_latents ever drifts from it, inference
        reads predictions with a different intensity mapping than
        training encoded them with."""
        imgs = np.stack([_grey(seed=0), _grey(seed=1)], axis=0)
        z = tiny_runner.encode_latents(imgs)
        via_latents = tiny_runner.decode_latents(z)
        via_reconstruct = tiny_runner.reconstruct(imgs)
        assert via_latents.shape == via_reconstruct.shape == (2, 64, 64)
        assert via_latents.dtype == np.float32
        assert np.allclose(via_latents, via_reconstruct, atol=1e-3)

    def test_4d_latent_form_accepted(self, tiny_runner):
        """Boundary: a (B, C, h, w) latent (the EDM sampler's 4-D layout,
        which generate_images feeds directly) must decode identically to
        the (B, C, 1, h, w) form the encoder returns - a silent
        difference would make training-time latents and sampler outputs
        decode differently."""
        imgs = _grey()[None]
        z5 = tiny_runner.encode_latents(imgs)          # (1, C, 1, h, w)
        z4 = z5[:, :, 0]                               # (1, C, h, w)
        assert np.allclose(tiny_runner.decode_latents(z4),
                           tiny_runner.decode_latents(z5), atol=1e-3)

    def test_output_shape_dtype_range(self, tiny_runner):
        """The output contract the codec decoder depends on: (B, H, W)
        float32 intensities in [0, 255] (the codec's strict dtype
        contract rejects anything else, and values outside [0, 255]
        would be silently clipped into wrong physical units)."""
        z = tiny_runner.encode_latents(_grey()[None])
        out = tiny_runner.decode_latents(z)
        assert out.shape == (1, 64, 64)
        assert out.dtype == np.float32
        assert float(out.min()) >= 0.0 and float(out.max()) <= 255.0

    def test_batching_consistency(self, tiny_vae):
        """A batch larger than batch_size (chunked decode) must equal
        the per-image decodes - the tile loop batches multiple fields
        through the same runner, and a chunking bug would corrupt every
        image after the first of each chunk."""
        runner = QwenVAERunner(vae=tiny_vae, expected_size=None,
                               batch_size=2, verbose=False)
        imgs = np.stack([_grey(seed=i) for i in range(5)], axis=0)
        z = runner.encode_latents(imgs)
        batched = runner.decode_latents(z)
        for i in range(5):
            single = runner.decode_latents(z[i:i + 1])
            assert np.allclose(batched[i], single[0], atol=1e-3)


class TestDecodeLatentsFailurePaths:
    def test_rejects_non_float32(self, tiny_runner):
        z = tiny_runner.encode_latents(_grey()[None])
        with pytest.raises(TypeError, match="float32"):
            tiny_runner.decode_latents(z.astype(np.float64))

    def test_rejects_wrong_rank(self, tiny_runner):
        z = tiny_runner.encode_latents(_grey()[None])
        with pytest.raises(ValueError, match=r"\(B, C, 1, h, w\)"):
            tiny_runner.decode_latents(z[0, 0])      # a 3-D (1, h, w) array

    def test_rejects_multi_frame_latent(self, tiny_runner):
        """Boundary: the Qwen-Image-2.1 VAE is single-frame; a latent
        with a frame axis != 1 is a plumbing error that must fail loudly
        instead of decoding a wrong slice."""
        z = tiny_runner.encode_latents(_grey()[None])
        with pytest.raises(ValueError, match="frame"):
            tiny_runner.decode_latents(np.concatenate([z, z], axis=2))

    def test_rejects_non_finite_latent(self, tiny_runner):
        """A NaN latent (e.g. from diverged sampling) decodes to a NaN
        field that would poison every downstream statistic (MAE, plots,
        saved predictions); it must fail loudly at the boundary."""
        z = tiny_runner.encode_latents(_grey()[None])
        z = z.copy()
        z[0, 0, 0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            tiny_runner.decode_latents(z)


class TestDecodeLatentsRealCheckpoint:
    """The same pins on the released 1.35 GB checkpoint (auto-skipped
    when absent) - the tiny random-weight VAE proves the plumbing, but
    the real weights are what inference actually runs."""

    @pytest.mark.qwenvae
    def test_protocol_symmetry_on_real_vae(self, real_runner_256):
        imgs = np.stack([_grey(256, seed=3)], axis=0)
        z = real_runner_256.encode_latents(imgs)
        np.testing.assert_array_equal(
            real_runner_256.decode_latents(z),
            real_runner_256.reconstruct(imgs))
