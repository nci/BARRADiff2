"""Tests for the NaN-aware metrics and the end-to-end pipeline object.

Defect risks covered here:
* The metrics are the scoring contract of the whole pipeline.  A metric
  that silently NaN-drops, or one whose valid-pixel set can change between
  the two compared arrays, mis-scores exactly the masked variables (soil
  moisture: 64% NaN) the library exists to serve.
* :func:`roundtrip_field` composes codec + runner + codec; the composition
  must preserve the source-fixed-mask convention (the mask is computed from
  the SOURCE field, before any NaN filling, so no transform can change
  which pixels are scored) and the codec's strict float32 contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from optimal_codec_qwen_vae import CompanderCodec
from optimal_codec_qwen_vae.metrics import mae, masked_mae, valid_mask
from optimal_codec_qwen_vae.pipeline import roundtrip_field


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

class TestValidMask:
    def test_intersection_of_finites(self):
        a = np.array([1.0, np.nan, 3.0, np.inf])
        b = np.array([1.0, 2.0, np.nan, 4.0])
        mask = valid_mask(a, b)
        np.testing.assert_array_equal(mask, [True, False, False, False])


class TestMae:
    def test_excludes_nan_positions(self):
        # np.nanmean would also exclude NaNs — but only per-array; the
        # contract here is finite-in-BOTH, which nanmean does not implement
        # and a naive mean() does not either (returns NaN).
        a = np.array([1.0, 2.0, np.nan])
        b = np.array([1.0, 4.0, 99.0])
        assert mae(a, b) == pytest.approx(1.0)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape"):
            mae(np.zeros(3), np.zeros(4))

    def test_no_valid_positions_raises(self):
        # An all-NaN comparison must raise, not return a confident garbage
        # number (0.0 from an empty mean, or NaN which would propagate as
        # a legal-looking record).
        with pytest.raises(ValueError, match="meaningless"):
            mae(np.full(3, np.nan), np.zeros(3))

    def test_min_valid_threshold(self):
        # A 1-pixel overlap is technically computable but statistically
        # meaningless; the caller can demand more.
        a = np.array([np.nan, 2.0])
        b = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="valid positions"):
            mae(a, b, min_valid=2)
        assert mae(a, b, min_valid=1) == pytest.approx(0.0)


class TestMaskedMae:
    def test_mask_restricts_and_intersects_finites(self):
        a = np.array([1.0, 2.0, np.nan, 8.0])
        b = np.array([1.0, 5.0, 3.0, 8.0])
        mask = np.array([True, True, True, False])
        # position 2 is masked-in but NaN in a -> excluded; position 3 is
        # masked-out.  Only positions 0,1 count.
        assert masked_mae(a, b, mask) == pytest.approx(1.5)

    def test_source_fixed_mask_convention(self):
        # The whole point of the source-fixed mask: a transform that
        # *creates* a NaN where the source was finite must not silently
        # shrink the scored set (the NaN position is still counted via the
        # intersection, and would show up as excluded — never silently
        # dropped from the denominator by np.nanmean semantics).
        src = np.array([1.0, 2.0, 3.0, 4.0])
        rec = np.array([1.0, 2.0, np.nan, 4.0])
        mask = np.isfinite(src)
        with pytest.raises(ValueError, match="valid positions"):
            masked_mae(src, rec, mask, min_valid=4)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape"):
            masked_mae(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(3))


# ----------------------------------------------------------------------
# Pipeline: roundtrip_field
# ----------------------------------------------------------------------

def _temp_field(seed=0, n=64):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    xx, yy = np.meshgrid(x, x)
    return (290.0 + 8.0 * np.exp(-((xx - .4) ** 2 + (yy - .6) ** 2) / .1)
            + rng.normal(0, .05, (n, n))).astype(np.float32)


def _masked_field(seed=1, n=64):
    f = _temp_field(seed, n)
    f[: n // 4, :] = np.nan
    return f


@pytest.fixture()
def trained_codec():
    c = CompanderCodec(64, alpha=0.5, seed=0)
    c.train_bin_edges(_temp_field(0))
    c.train_bin_edges(_temp_field(2))
    return c


class TestRoundtripField:
    def test_result_structure_and_types(self, trained_codec, tiny_runner):
        # The returned object is the pipeline's contract: images in [0,255],
        # a decoded field in physical units, the mask, and two MAEs.
        field = _temp_field(3)
        r = roundtrip_field(trained_codec, tiny_runner, field)
        assert r.source_image.shape == field.shape
        assert r.source_image.dtype == np.float32
        assert r.reconstructed_image.shape == field.shape
        assert r.decoded_field.shape == field.shape
        assert r.mask.dtype == np.bool_
        assert r.mask.all()          # no NaNs in this field
        assert r.mae_physical >= 0.0
        assert r.mae_intensity >= 0.0
        # intensity MAE must equal a manual masked computation (guard
        # against the two metrics drifting from their definitions)
        manual = np.abs(r.source_image.astype(np.float64)
                        - r.reconstructed_image.astype(np.float64))[r.mask]
        assert r.mae_intensity == pytest.approx(manual.mean(), rel=1e-12)

    def test_mask_is_source_fixed(self, trained_codec, tiny_runner):
        # With a NaN region: the mask must be False exactly where the
        # SOURCE field is NaN — the VAE never sees the NaN (filled 0), and
        # the decoded field must carry NaN there (codec decode propagates
        # the source image's NaN... which was filled!  The decoded field is
        # therefore finite everywhere; the MASK is what excludes the fill
        # positions from scoring).
        field = _masked_field()
        r = roundtrip_field(trained_codec, tiny_runner, field)
        assert not r.mask[: field.shape[0] // 4, :].any()
        assert r.mask[field.shape[0] // 4:, :].all()
        assert r.mae_physical >= 0.0 and np.isfinite(r.mae_physical)

    def test_nan_fill_reaches_the_vae(self, trained_codec, tiny_runner):
        # The runner must receive an image with NO NaN; the *pipeline* owns
        # the fill (the runner's own fill parameter is a second line of
        # defense), so the fill value must appear verbatim at the
        # previously-NaN positions of the image the runner sees.
        seen = {}

        class FillSpy:
            def __init__(self, inner):
                self.inner = inner
                self.device = inner.device
                self.batch_size = 2
                self.channel_mode = "rgb_opaque"

            def reconstruct(self, imgs, *, nan_fill_value=0.0):
                seen["image"] = np.array(imgs, copy=True)
                return self.inner.reconstruct(imgs,
                                              nan_fill_value=nan_fill_value)

        field = _masked_field()
        nan_rows = field.shape[0] // 4
        r = roundtrip_field(trained_codec, FillSpy(tiny_runner),
                            field, nan_fill_value=7.5)
        assert not np.isnan(seen["image"]).any()
        # the fill value landed exactly on the source-NaN positions
        np.testing.assert_allclose(seen["image"][0, :nan_rows, :], 7.5)
        assert np.isfinite(r.mae_physical)

    def test_rejects_non_float32(self, trained_codec, tiny_runner):
        # The codec's strict dtype contract must surface through the
        # pipeline (a float64 field is a caller bug, not something to
        # silently cast — physical-unit ambiguity).
        with pytest.raises(TypeError, match="float32"):
            roundtrip_field(trained_codec, tiny_runner,
                            _temp_field().astype(np.float64))

    def test_rejects_all_nan_field(self, trained_codec, tiny_runner):
        # Scoring an entirely-missing crop is a data error, not a 0-MAE
        # success story.
        with pytest.raises(ValueError, match="no valid"):
            roundtrip_field(trained_codec, tiny_runner,
                            np.full((64, 64), np.nan, np.float32))

    def test_rejects_bad_rank(self, trained_codec, tiny_runner):
        with pytest.raises(ValueError, match="H, W"):
            roundtrip_field(trained_codec, tiny_runner,
                            np.zeros((64,), np.float32))

    def test_batch_of_fields(self, trained_codec, tiny_runner):
        # (B, H, W) inputs: one call, batched through the runner, per-image
        # results in the arrays and scalar-averaged MAEs.
        fields = np.stack([_temp_field(4), _masked_field(5)])
        r = roundtrip_field(trained_codec, tiny_runner, fields)
        assert r.source_image.shape == fields.shape
        assert r.mask.shape == fields.shape
        assert not r.mask[1, : fields.shape[1] // 4, :].any()

    def test_adapt_codec_probes_inside_pipeline(self, tiny_runner):
        # The shipped serving mode (adapt=True, λ=1) must work through the
        # pipeline unchanged: encode probes the crop, decode inverts the
        # rebuilt serving map.
        c = CompanderCodec(64, alpha=0.5, seed=0, adapt=True,
                           adapt_lambda=1.0)
        c.train_bin_edges(_temp_field(0))
        field = _temp_field(6) + 5.0
        r = roundtrip_field(c, tiny_runner, field)
        assert np.isfinite(r.mae_physical)

    def test_pipeline_matches_manual_composition(
            self, trained_codec, tiny_runner):
        # The pipeline must be *exactly* the documented composition —
        # codec.encode -> NaN fill -> runner.reconstruct -> codec.decode —
        # no hidden extra transforms.  Recompute manually and compare.
        field = _temp_field(7)
        r = roundtrip_field(trained_codec, tiny_runner, field)
        manual_img = trained_codec.encode(field)
        filled = np.nan_to_num(manual_img, nan=0.0, posinf=255.0, neginf=0.0)
        manual_rec = np.asarray(tiny_runner.reconstruct(filled))[0]
        manual_dec = trained_codec.decode(
            np.ascontiguousarray(manual_rec, dtype=np.float32))
        np.testing.assert_array_equal(r.reconstructed_image, manual_rec)
        np.testing.assert_array_equal(r.decoded_field, manual_dec)
