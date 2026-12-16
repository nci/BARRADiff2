"""End-to-end tests: synthetic sine/cosine physical fields through the
full pipeline (codec encoder → VAE encoder → VAE decoder → codec decoder).

This is the core acceptance suite for the *integration*: the fixture fields
of :mod:`generate_fixtures` (one archetype per geophysical data mode) go
through the shipped codec configuration (α=0.5, K=64, crop-adaptive λ=1
serving) and the real pretrained VAE, and the reconstructed fields must be
**close** to the sources in physical units.

"Close" is asserted two ways, both calibrated:

* absolute MAE thresholds per archetype (3-10x margins over the values
  measured with the real checkpoint on this suite — see the constants);
* a relative bound: MAE must be a small fraction of the field's own
  dynamic range (the pipeline must not reconstruct at "right order of
  magnitude" accuracy — that would indicate a scale/wiring bug, not
  tokenizer noise).

A tiny-VAE smoke test (no checkpoint) runs the same fixtures through the
same code path to pin the plumbing (shapes, masks, finiteness, atom
decoding) on machines without the 1.35 GB weights.
"""

from __future__ import annotations

import numpy as np
import pytest

import conftest
from generate_fixtures import generate_fixture_fields

from optimal_codec_qwen_vae import CompanderCodec, roundtrip_field

# Absolute physical-MAE thresholds per fixture, calibrated from values
# measured with the real checkpoint (CPU fp32, shipped codec config
# α=0.5/K=64/adapt λ=1, rgb_opaque) with 4-14x margins:
#   temperature 1.7e-2 K (range 10.1 K), wind 3.5e-2 m/s (range 19.2),
#   precip 1.0e-8 kg m-2 s-1 (range 5.3e-5; 68% of dry pixels decode to
#   *exactly* 0.0, the rest spill into the near-atom tiny-slope region),
#   cloud 0.27 % (range 89), soil 6.3e-4 over the land mask (range 0.18),
#   constant exactly 0.0.
_MAE_THRESHOLDS = {
    "temperature_like_smooth": 0.25,
    "wind_like_signed": 0.25,
    "precip_like_heavy_tail": 5e-8,
    "cloud_like_bounded_lattice": 1.5,
    "soil_moisture_like_masked": 0.01,
    "constant_field": 1e-6,
}

# Relative bound: MAE / finite-value range must stay below this fraction
# for every fixture (a wiring/scale bug reconstructs at O(range) error;
# genuine tokenizer noise sits orders of magnitude below).
_REL_RANGE_LIMIT = 0.02


@pytest.fixture(scope="module")
def fixture_fields():
    return {f.name: f for f in generate_fixture_fields()}


@pytest.fixture(params=sorted(_MAE_THRESHOLDS))
def case(request, fixture_fields):
    """(name, field, trained codec) per fixture archetype.

    The codec is the shipped serving configuration (α=0.5, K=64, guards at
    σ̂=4, crop-adaptive λ=1): at λ=1 the serving map is rebuilt from the
    crop itself at encode time, so training on the field's own analytic
    family is the deterministic, self-contained setup.
    """
    name = request.param
    field = fixture_fields[name].field
    codec = CompanderCodec(64, alpha=0.5, seed=0, adapt=True,
                           adapt_lambda=1.0)
    codec.train_bin_edges(field)
    return name, field, codec


# ----------------------------------------------------------------------
# Smoke path: tiny VAE, no checkpoint (always runs)
# ----------------------------------------------------------------------

class TestTinyVaeSmoke:
    @pytest.mark.parametrize("name", sorted(_MAE_THRESHOLDS))
    def test_plumbing_works_end_to_end(self, fixture_fields, tiny_runner,
                                       name):
        """The full plumbing on the tiny random-weight VAE: shapes, masks,
        finiteness, and the *codec-side* invariants (roundtrip closeness at
        the codec's own tolerance; exact atom decoding) must hold whatever
        the VAE weights — a failure here is a wiring bug, not model error.

        The tiny VAE's reconstruction error is meaningless (random
        weights), so no MAE threshold is asserted on the *decoded* field;
        what is asserted: the source image roundtrips through the codec
        exactly (the map is invertible), and the pipeline returns a
        well-formed result."""
        fixture = fixture_fields[name]
        codec = CompanderCodec(64, alpha=0.5, seed=0)
        codec.train_bin_edges(fixture.field)
        r = roundtrip_field(codec, tiny_runner, fixture.field)
        assert r.decoded_field.shape == fixture.field.shape
        assert r.decoded_field.dtype == np.float32
        assert np.isfinite(r.decoded_field[r.mask]).all()
        # codec-level roundtrip control: decode(encode(x)) == x within the
        # analytic tolerance (the VAE is *between* them, so this checks the
        # map, using the source image directly)
        from optimal_codec_qwen_vae.codec.codec import roundtrip_tolerance
        back = codec.decode(np.nan_to_num(
            r.source_image, nan=0.0, posinf=255.0, neginf=0.0))
        err = np.abs(back[r.mask].astype(np.float64)
                     - fixture.field[r.mask].astype(np.float64))
        assert err.max() <= roundtrip_tolerance(codec) * (1 + 1e-9), (
            f"{name}: codec roundtrip leaked {err.max():.3e}")

    def test_zero_atom_dead_zone_mechanism(self, fixture_fields):
        """The dead-zone design, end to end on the heavy-tail archetype,
        with a *controlled* tokenizer mock (source + fixed intensity
        offset, clipped to [0, 255]) so the guard semantics are exercised
        deterministically rather than depending on any VAE's behaviour:

        1. *Encode side*: dry pixels (the exact-zero atom) must encode to
           the atom's anchor intensity (the left rail, 0.0).
        2. *Decode side*: a tokenizer error smaller than the guard width
           decodes to *exactly* 0.0 — the guard's whole interval maps back
           to the atom, so sub-guard noise is swallowed whole.
        3. *Spill bound*: a tokenizer error *past* the guard still decodes
           at the adjacent segments' minuscule slopes — a tiny fraction of
           the wet scale.  An unguarded design or a mis-anchored atom would
           decode spilled dry pixels at the *full-range* slope and blow
           this bound by orders of magnitude.
        """
        fixture = fixture_fields["precip_like_heavy_tail"]
        assert fixture.zero_mass > 0.3, "fixture must have a real zero mass"
        codec = CompanderCodec(64, alpha=0.5, seed=0)
        codec.train_bin_edges(fixture.field)

        m = codec._require_map()
        guard_j = int(np.nonzero((np.diff(m.phys) == 0.0)
                                 & (m.phys[:-1] == 0.0))[0][0])
        g_lo, g_hi = float(m.intens[guard_j]), float(m.intens[guard_j + 1])
        guard_width = g_hi - g_lo

        class FixedNoiseRunner:
            # mimics a tokenizer whose error is a fixed +delta intensity
            def __init__(self, delta):
                self.delta = delta

            def reconstruct(self, images, *, nan_fill_value=0.0):
                imgs = np.asarray(images)
                if imgs.ndim == 2:
                    imgs = imgs[None]
                return np.clip(imgs + self.delta, 0.0, 255.0).astype(
                    np.float32)

        field = fixture.field
        dry_expected = field == 0.0

        # (1) anchor encode: dry pixels sit at the anchor intensity
        src_img = codec.encode(field)
        np.testing.assert_array_equal(src_img[dry_expected], g_lo)

        # (2) sub-guard noise decodes exactly to the atom
        r_small = roundtrip_field(codec, FixedNoiseRunner(0.5 * guard_width),
                                  field)
        assert np.all(r_small.decoded_field[dry_expected] == 0.0)

        # (3) super-guard spill decodes at the adjacent (tiny) slopes:
        #     at the shipped noise calibration (σ̂ = 4 intensity units, a
        #     large-but-realistic tokenizer error) the spilled dry pixels
        #     must decode at the compander's *local* slope near the atom —
        #     measured ~114x less than the min/max codec's uniform
        #     full-range slope gives for the same error.  Threshold 10x
        #     keeps a wide margin while failing loudly if the atom's
        #     anchor/gap structure breaks.
        r_big = roundtrip_field(codec, FixedNoiseRunner(4.0), field)
        wet_max = float(field[field > 0.0].max())
        dry_err = np.abs(
            r_big.decoded_field[dry_expected].astype(np.float64))
        minmax_spill = 4.0 / 255.0 * wet_max   # uniform-slope counterfactual
        assert dry_err.max() < minmax_spill / 10.0, (
            f"spilled dry pixels decoded to {dry_err.max():.3e} — the "
            f"atom/local-slope protection is not working (min/max "
            f"counterfactual {minmax_spill:.3e})")


# ----------------------------------------------------------------------
# Real-checkpoint acceptance (marker: qwenvae)
# ----------------------------------------------------------------------

@pytest.mark.qwenvae
class TestRealVaeReconstruction:
    def test_source_and_reconstruction_are_close(self, case, real_runner_256):
        """The acceptance criterion: for every fixture archetype, the field
        reconstructed through codec → real VAE → codec must be close to the
        source in physical units — absolute MAE below the calibrated
        threshold AND below 2% of the field's dynamic range.

        Threshold provenance (measured with the real checkpoint, shipped
        codec config, CPU fp32): temperature 1.7e-2 K (0.17% of range),
        wind 3.5e-2 m/s (0.18%), precip 1.0e-8 (0.02%; 68% of dry pixels
        decode exactly 0.0), cloud 0.27 % (0.31%), soil 6.3e-4 over the
        land mask (0.35%), constant exactly 0.0.  The margins are 4-14x to
        absorb platform variation while still failing loudly on
        regressions (a scale/channel/wiring bug lands orders of magnitude
        above)."""
        name, field, codec = case
        r = roundtrip_field(codec, real_runner_256, field)
        finite = field[np.isfinite(field)]
        value_range = float(finite.max() - finite.min())
        # exact-zero and constant fields have range 0: the relative bound
        # degenerates; the absolute threshold carries the assertion there.
        if value_range > 0:
            assert r.mae_physical / value_range < _REL_RANGE_LIMIT, (
                f"{name}: MAE {r.mae_physical:.3e} is not small vs range "
                f"{value_range:.3e}")
        assert r.mae_physical < _MAE_THRESHOLDS[name], (
            f"{name}: physical MAE {r.mae_physical:.3e} exceeds calibrated "
            f"threshold {_MAE_THRESHOLDS[name]:.3e}")
        # the intensity-level error must also be sane (the tokenizer leg)
        assert r.mae_intensity < 8.0, (name, r.mae_intensity)

    def test_precip_zero_atom_through_real_vae(
            self, fixture_fields, real_runner_256):
        """The design's headline property through the real weights: the
        exact-zero atom anchors dry pixels at the intensity rail and the
        guard/gap structure keeps their decoded error at a tiny fraction
        of the wet scale — the vast majority decode to *exactly* 0.0 (the
        [0,255] clip eats negative noise; the guard eats the positive
        side).  A codec without the atom machinery would smear the VAE's
        ~1-intensity-unit noise across the full physical range."""
        fixture = fixture_fields["precip_like_heavy_tail"]
        codec = CompanderCodec(64, alpha=0.5, seed=0)
        codec.train_bin_edges(fixture.field)
        r = roundtrip_field(codec, real_runner_256, fixture.field)
        dry = r.mask & (fixture.field == 0.0)
        exact_frac = float(np.mean(r.decoded_field[dry] == 0.0))
        wet_max = float(fixture.field[fixture.field > 0.0].max())
        dry_err = np.abs(r.decoded_field[dry].astype(np.float64))
        # measured exact_frac = 0.684: the rail clip eats negative noise,
        # the 0.1-wide guard eats most of the positive side, and what
        # spills lands in the near-atom tiny-slope region
        assert exact_frac > 0.3, (
            f"only {exact_frac:.1%} of dry pixels decoded exactly 0.0")
        assert dry_err.max() < 0.01 * wet_max, (
            f"dry-pixel error {dry_err.max():.3e} not ≪ wet scale "
            f"{wet_max:.3e}")

    def test_masked_field_scores_land_only(
            self, fixture_fields, real_runner_256):
        """The masked archetype: NaN positions are filled (black) before
        the VAE and excluded by the source-fixed mask; the MAE must be
        computed over land pixels only and the mask must match the source
        NaN pattern exactly."""
        fixture = fixture_fields["soil_moisture_like_masked"]
        codec = CompanderCodec(64, alpha=0.5, seed=0)
        codec.train_bin_edges(fixture.field)
        r = roundtrip_field(codec, real_runner_256, fixture.field)
        assert np.array_equal(r.mask, np.isfinite(fixture.field))
        assert r.mae_physical < _MAE_THRESHOLDS["soil_moisture_like_masked"]

    def test_constant_field_exact(self, fixture_fields, real_runner_256):
        """Degenerate boundary: a constant field encodes to mid-grey, the
        VAE reconstructs mid-grey (its best-case content), and the constant
        map decodes everything back to the constant — MAE exactly 0."""
        fixture = fixture_fields["constant_field"]
        codec = CompanderCodec(64, alpha=0.5, seed=0)
        codec.train_bin_edges(fixture.field)
        r = roundtrip_field(codec, real_runner_256, fixture.field)
        assert r.mae_physical == 0.0
        np.testing.assert_array_equal(r.decoded_field, fixture.field)

    def test_deterministic_end_to_end(self, fixture_fields, real_runner_256):
        """The full pipeline is a deterministic function of (codec state,
        field): two identical calls must agree bit-for-bit — the foundation
        for any downstream comparison or caching."""
        fixture = fixture_fields["temperature_like_smooth"]
        results = []
        for _ in range(2):
            codec = CompanderCodec(64, alpha=0.5, seed=0, adapt=True,
                                   adapt_lambda=1.0)
            codec.train_bin_edges(fixture.field)
            results.append(roundtrip_field(codec, real_runner_256,
                                           fixture.field))
        np.testing.assert_array_equal(results[0].decoded_field,
                                      results[1].decoded_field)
        assert results[0].mae_physical == results[1].mae_physical
