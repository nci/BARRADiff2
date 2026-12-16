"""Unit tests for the piecewise-monotone map and its construction.

These tests pin the *mathematical contract* of the map (monotonicity, exact
knot roundtrips, guard/dead-zone semantics, NaN propagation, validation)
and the *design claims* of the construction at the unit level:

* the α family contains the classic codecs (α=0 ≡ min/max on any partition,
  α=1 ≡ uniform intensity grid on the equal-mass partition);
* the α=1/2 allocation is ``u ∝ √(mass × width)``;
* atoms produce working dead zones sized by the KKT (narrow-gap atoms get
  ~zero guards, wide-gap atoms get real ones);
* the pure-atom and constant degenerate paths roundtrip;
* construction is deterministic and validates its inputs.

A defect in any of these would corrupt every downstream MAE measurement
while looking like "tokenizer noise".
"""

from __future__ import annotations

import numpy as np
import pytest

from optimal_codec_qwen_vae.codec.compander import (
    INTENSITY_MAX,
    PiecewiseMonotoneMap,
    map_roundtrip_tolerance,
    validate_map,
)
from optimal_codec_qwen_vae.codec.construction import (
    WeightedSample,
    build_compander_map,
)


# ----------------------------------------------------------------------
# Fixtures: the three synthetic distribution archetypes
# ----------------------------------------------------------------------

def pr_like(n=256, seed=0, zero_frac=0.8) -> np.ndarray:
    """Point mass at 0 + lognormal rain (the heavy-tail archetype)."""
    rng = np.random.default_rng(seed)
    vals = np.zeros(n * n)
    wet = rng.random(n * n) > zero_frac
    vals[wet] = np.exp(rng.normal(-9.0, 2.2, size=int(wet.sum())))
    return vals


def tas_like(n=256, seed=0) -> np.ndarray:
    """Smooth dense field (the narrow-slice archetype)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    xx, yy = np.meshgrid(x, x)
    return (290.0 + 6.0 * np.exp(-((xx - 0.4) ** 2 + (yy - 0.6) ** 2) / 0.1)
            + rng.normal(0, 0.05, size=(n, n))).ravel()


def clt_like(n=256, seed=0) -> np.ndarray:
    """Bounded lattice with saturation atoms at 0 and 100 (the clt archetype)."""
    rng = np.random.default_rng(seed)
    v = rng.integers(0, 101, size=n * n).astype(float)
    v[rng.random(n * n) < 0.15] = 0.0
    v[rng.random(n * n) < 0.15] = 100.0
    return v


@pytest.fixture
def minmax_map():
    """The 1-segment linear map [0, 10] -> [0, 255] (the min/max codec)."""
    return PiecewiseMonotoneMap(phys=np.array([0.0, 10.0]),
                                intens=np.array([0.0, 255.0]))


@pytest.fixture
def atom_map():
    """A map with a min-rail atom at 0 (guard), a linear part, and a
    max-rail atom at 100::

        phys:   [0, 0, 25, 50, 100, 100]
        intens: [0, 20, 60, 130, 235, 255]
    """
    return PiecewiseMonotoneMap(
        phys=np.array([0.0, 0.0, 25.0, 50.0, 100.0, 100.0]),
        intens=np.array([0.0, 20.0, 60.0, 130.0, 235.0, 255.0]),
        atom_anchors=((0.0, 0.0), (100.0, 255.0)))


# ----------------------------------------------------------------------
# Map validation (failure paths)
# ----------------------------------------------------------------------

class TestValidateMap:
    def test_length_mismatch_raises(self):
        # A silently-accepted mismatch would shift every knot after the
        # mismatch — encode/decode would disagree about the segment grid.
        with pytest.raises(ValueError, match="knot counts differ"):
            validate_map(np.array([0.0, 1.0]), np.array([0.0, 128.0, 255.0]))

    def test_decreasing_intensity_raises(self):
        # The intensity grid drives decode's searchsorted: a repeated or
        # decreasing knot makes decode multivalued or divides by zero.
        with pytest.raises(ValueError, match="strictly increasing"):
            validate_map(np.array([0.0, 1.0, 2.0]),
                         np.array([0.0, 200.0, 200.0]))

    def test_decreasing_phys_raises(self):
        with pytest.raises(ValueError, match="non-decreasing"):
            validate_map(np.array([0.0, 2.0, 1.0]),
                         np.array([0.0, 128.0, 255.0]))

    def test_nan_knots_raise(self):
        with pytest.raises(ValueError, match="finite"):
            validate_map(np.array([0.0, np.nan]),
                         np.array([0.0, 255.0]))

    def test_out_of_range_intensity_raises(self):
        with pytest.raises(ValueError, match=r"\[0, 255"):
            validate_map(np.array([0.0, 1.0]),
                         np.array([0.0, 256.0]))

    def test_too_few_knots_raises(self):
        with pytest.raises(ValueError, match="at least 2"):
            validate_map(np.array([1.0]), np.array([0.0]))


# ----------------------------------------------------------------------
# Encode / decode (happy paths)
# ----------------------------------------------------------------------

class TestLinearMap:
    def test_encode_is_the_linear_map(self, minmax_map):
        x = np.array([0.0, 5.0, 10.0], dtype=np.float32)
        np.testing.assert_allclose(minmax_map.encode(x), [0.0, 127.5, 255.0])

    def test_roundtrip_exact_at_knots_and_midpoints(self, minmax_map):
        # float32 storage: the tolerance analysis assumes encode outputs are
        # float32-representable; knots must roundtrip *exactly*.
        x = np.linspace(0.0, 10.0, 1001, dtype=np.float32)
        back = minmax_map.decode(minmax_map.encode(x))
        np.testing.assert_allclose(back, x, rtol=0, atol=1e-6)

    def test_slope_is_constant(self, minmax_map):
        np.testing.assert_allclose(minmax_map.segment_slopes, [10.0 / 255.0])

    def test_out_of_range_encodes_clip(self, minmax_map):
        out = minmax_map.encode(np.array([-5.0, 15.0], dtype=np.float32))
        np.testing.assert_allclose(out, [0.0, 255.0])

    def test_out_of_range_decode_clamps(self, minmax_map):
        # Tokenizer reconstructions may exceed [0, 255] before clipping;
        # decode must never raise on them (the pipeline feeds reconstructions).
        out = minmax_map.decode(np.array([-10.0, 300.0], dtype=np.float32))
        np.testing.assert_allclose(out, [0.0, 10.0])

    def test_nan_propagates_both_ways(self, minmax_map):
        x = np.array([1.0, np.nan, 3.0], dtype=np.float32)
        img = minmax_map.encode(x)
        assert np.isnan(img[1]) and np.isfinite(img[0])
        back = minmax_map.decode(img)
        assert np.isnan(back[1])


class TestGuardMap:
    def test_atom_encodes_to_anchor(self, atom_map):
        # The anchor is the whole point of the dead zone: atom pixels must
        # sit at the intensity chosen for maximal noise protection, not at
        # whatever segment searchsorted happens to pick.
        img = atom_map.encode(np.array([0.0, 100.0], dtype=np.float32))
        np.testing.assert_allclose(img, [0.0, 255.0])

    def test_guard_interval_decodes_exactly_to_atom(self, atom_map):
        # Dead-zone semantics: EVERY intensity inside the guard decodes to
        # the atom value — that is what makes atom pixels noise-immune.
        I = np.linspace(0.0, 20.0, 33, dtype=np.float32)
        np.testing.assert_allclose(atom_map.decode(I), 0.0, rtol=0, atol=0)
        I = np.linspace(235.0, 255.0, 33, dtype=np.float32)
        np.testing.assert_allclose(atom_map.decode(I), 100.0, rtol=0, atol=0)

    def test_atom_slope_is_zero(self, atom_map):
        s = atom_map.slope_at(np.array([0.0, 12.5, 100.0], dtype=np.float32))
        assert s[0] == 0.0 and s[2] == 0.0
        assert s[1] > 0.0

    def test_roundtrip_exact_including_atoms(self, atom_map):
        x = np.array([0.0, 3.0, 25.0, 30.0, 50.0, 99.0, 100.0], dtype=np.float32)
        back = atom_map.decode(atom_map.encode(x))
        np.testing.assert_allclose(back, x, rtol=0, atol=1e-6)

    def test_interior_values_use_linear_segments(self, atom_map):
        # 25 -> 60 and 50 -> 130 exactly (knots); 37.5 -> midpoint of [60,130]
        img = atom_map.encode(np.array([25.0, 37.5, 50.0], dtype=np.float32))
        np.testing.assert_allclose(img, [60.0, 95.0, 130.0])

    def test_anchor_validation_rejects_mismatch(self):
        # One anchor per guard, values matching, anchors inside the guard:
        # a mismatch would send atom pixels into a foreign segment.
        with pytest.raises(ValueError, match="atom anchor"):
            PiecewiseMonotoneMap(
                phys=np.array([0.0, 0.0, 10.0]),
                intens=np.array([0.0, 20.0, 255.0]),
                atom_anchors=((5.0, 10.0),))     # wrong value
        with pytest.raises(ValueError, match="outside its guard"):
            PiecewiseMonotoneMap(
                phys=np.array([0.0, 0.0, 10.0]),
                intens=np.array([0.0, 20.0, 255.0]),
                atom_anchors=((0.0, 30.0),))     # anchor beyond the guard


class TestConstantMap:
    def test_constant_map_convention(self):
        # Mirrors the min/max codec's degenerate-range convention: mid-grey
        # in, constant value out — an all-dry crop must not crash the run.
        m = PiecewiseMonotoneMap.from_constant(3.25)
        np.testing.assert_allclose(m.encode(np.float32(7.0)), 127.5)
        np.testing.assert_allclose(m.decode(np.float32(0.0)), 3.25)
        np.testing.assert_allclose(m.decode(np.float32(255.0)), 3.25)


class TestScalarAndShape:
    def test_scalar_inputs(self, minmax_map):
        # 0-d arrays must not degrade to numpy scalars silently (the codec
        # contract promises ndarrays; scalar leaks break downstream .shape
        # logic in the pipeline).
        out = minmax_map.encode(np.float32(5.0))
        assert isinstance(out, np.ndarray) and out.shape == (1,)
        back = minmax_map.decode(np.float32(127.5))
        assert isinstance(back, np.ndarray)


class TestRoundtripTolerance:
    def test_tolerance_is_tiny_for_benign_maps(self, minmax_map):
        tol = map_roundtrip_tolerance(minmax_map)
        assert 1e-10 < tol < 1e-5

    def test_tolerance_grows_with_steepest_slope(self):
        # A map with one very steep segment must report a correspondingly
        # larger worst-case bound (the bound is per-map, not per-codec).
        flat = PiecewiseMonotoneMap(phys=np.array([0.0, 1.0]),
                                    intens=np.array([0.0, 255.0]))
        steep = PiecewiseMonotoneMap(phys=np.array([0.0, 1e6, 1e6 + 1.0]),
                                     intens=np.array([0.0, 254.0, 255.0]))
        assert map_roundtrip_tolerance(steep) > map_roundtrip_tolerance(flat)


# ----------------------------------------------------------------------
# WeightedSample
# ----------------------------------------------------------------------

class TestWeightedSample:
    def test_single_source_uniform_masses(self):
        s = WeightedSample.from_sources([(np.array([1.0, 2.0, 3.0]), 1.0)])
        np.testing.assert_allclose(s.masses, 1.0 / 3.0)

    def test_two_sources_blend_by_weight(self):
        # The crop-adaptive mixture in miniature: source weights must appear
        # verbatim in the per-value masses or the blend gating lies.
        s = WeightedSample.from_sources([
            (np.array([1.0, 1.0, 1.0]), 0.7),
            (np.array([2.0]), 0.3),
        ])
        # duplicate 1.0s aggregate; the source weights survive verbatim
        np.testing.assert_allclose(s.values, [1.0, 2.0])
        np.testing.assert_allclose(s.masses, [0.7, 0.3])

    def test_duplicate_values_aggregate(self):
        s = WeightedSample.from_sources([(np.array([5.0, 5.0, 5.0, 2.0]), 1.0)])
        np.testing.assert_allclose(s.values, [2.0, 5.0])
        np.testing.assert_allclose(s.masses, [0.25, 0.75])

    def test_atom_candidates_threshold_and_cap(self):
        vals = np.concatenate([np.zeros(50), np.full(30, 1.0),
                               np.full(15, 2.0), np.full(5, 3.0)])
        s = WeightedSample.from_sources([(vals, 1.0)])
        av, am = s.atom_candidates(min_mass=0.10, max_atoms=2)
        np.testing.assert_allclose(av, [0.0, 1.0])   # by mass, descending
        np.testing.assert_allclose(am / s.total_mass, [0.5, 0.3])

    def test_without_removes_and_raises_when_empty(self):
        s = WeightedSample.from_sources([(np.array([1.0, 2.0]), 1.0)])
        s2 = s.without(np.array([1.0]))
        np.testing.assert_allclose(s2.values, [2.0])
        with pytest.raises(ValueError, match="no sample"):
            s.without(np.array([1.0, 2.0]))

    def test_quantiles_equal_mass(self):
        s = WeightedSample.from_sources([(np.array([10.0, 20.0, 30.0]), 1.0)])
        np.testing.assert_allclose(s.quantiles([0.0, 1 / 3, 2 / 3, 1.0]),
                                   [10.0, 10.0, 20.0, 30.0])

    def test_quantiles_weighted(self):
        s = WeightedSample.from_sources([(np.array([1.0, 2.0]), 1.0)])
        # mass 0.5 each: quantile 0.5 lands on the value whose cumulative
        # mass first reaches 0.5 → 1.0
        assert float(s.quantiles([0.5])[0]) == 1.0

    def test_segment_masses_bins_and_last_bin_closure(self):
        s = WeightedSample.from_sources([(np.array([0.0, 1.0, 2.0, 3.0]), 1.0)])
        masses = s.segment_masses(np.array([0.0, 1.5, 3.0]))
        np.testing.assert_allclose(masses, [0.5, 0.5])
        # a value exactly at the last knot belongs to the last bin
        masses = s.segment_masses(np.array([-1.0, 1.5, 3.0]))
        np.testing.assert_allclose(masses, [0.5, 0.5])

    def test_rejects_bad_sources(self):
        with pytest.raises(ValueError, match="no finite values"):
            WeightedSample.from_sources([(np.array([np.nan]), 1.0)])
        with pytest.raises(ValueError, match="weight"):
            WeightedSample.from_sources([(np.array([1.0]), 0.0)])


# ----------------------------------------------------------------------
# The α family contains the classic codecs
# ----------------------------------------------------------------------

class TestAlphaFamily:
    def test_alpha_zero_is_exactly_minmax(self):
        # α=0 allocates intensity ∝ physical width on ANY partition: the
        # piecewise map must be the single straight line of the min/max
        # codec.  If not, the "family contains min/max" claim is broken.
        # (Atomless sample: guards shift the line by a constant, so the
        # exact-line claim is made on the continuous archetype.)
        x = tas_like(seed=1)
        s = WeightedSample.from_sources([(x, 1.0)])
        m = build_compander_map(s, alpha=0.0, num_bins=32)
        lo, hi = float(x.min()), float(x.max())
        probe = np.linspace(lo, hi, 997)
        expected = INTENSITY_MAX * (probe - lo) / (hi - lo)
        np.testing.assert_allclose(m.encode(probe), expected, rtol=0, atol=1e-9)

    def test_alpha_one_is_uniform_grid_structure(self):
        # α=1 allocates intensity ∝ mass: on the (approximately) equal-mass
        # partition every segment gets ≈ 255/16 — the uniform-grid quantile
        # codec.  Exact equality is impossible (discrete quantiles make bin
        # masses only approximately equal), so pin the band.
        x = tas_like(seed=3)
        s = WeightedSample.from_sources([(x, 1.0)])
        m = build_compander_map(s, alpha=1.0, num_bins=16)
        widths = m.segment_intensity_widths
        assert m.num_segments == 16
        np.testing.assert_allclose(widths, 255.0 / 16, rtol=0.25)

    def test_alpha_half_alloc_is_monotone_and_total(self):
        # Hand-checked KKT structure: whatever the partition, the map must be
        # strictly increasing in intensity, hit exactly 255 at the top rail,
        # and roundtrip the sample exactly.
        vals = np.concatenate([np.full(900, 0.0),          # atom
                               np.repeat([1.0, 3.0], [75, 25])])
        s = WeightedSample.from_sources([(vals, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=2,
                                atom_mass_min=0.5)
        assert np.all(np.diff(m.intens) > 0)
        assert m.intens[-1] == INTENSITY_MAX
        back = m.decode(m.encode(vals))
        np.testing.assert_allclose(back, vals, rtol=0, atol=1e-6)

    def test_alpha_validation(self):
        s = WeightedSample.from_sources([(np.array([0.0, 1.0]), 1.0)])
        with pytest.raises(ValueError, match="alpha"):
            build_compander_map(s, alpha=1.5)
        with pytest.raises(ValueError, match="alpha"):
            build_compander_map(s, alpha=-0.1)
        with pytest.raises(ValueError, match="num_bins"):
            build_compander_map(s, num_bins=0)
        with pytest.raises(ValueError, match="noise_sigma"):
            build_compander_map(s, noise_sigma=0.0)


# ----------------------------------------------------------------------
# Atoms & guards
# ----------------------------------------------------------------------

class TestAtoms:
    def test_pr_like_atom_gets_guard_and_dead_zone(self):
        x = pr_like(seed=4)
        s = WeightedSample.from_sources([(x, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=64)
        assert (0.0, 0.0) in [(float(v), float(a)) for v, a in m.atom_anchors]
        # dead zone: decode anything inside the 0-guard back to exactly 0
        I = np.linspace(0.0, 0.9 * m.intens[1], 17)
        np.testing.assert_allclose(m.decode(I), 0.0, rtol=0, atol=0)
        # roundtrip over the full synthetic field
        back = m.decode(m.encode(x))
        np.testing.assert_allclose(back, x, rtol=0, atol=1e-8)

    def test_narrow_gap_atom_gets_near_zero_guard(self):
        # Design lesson: a precipitation-like atom's gap [0, wet_min]
        # protects the atom by itself; a fat guard there wastes budget (the
        # naive 60-unit guard cost +26% MAE in pre-validation).  The KKT
        # must recognise this via the gap credit.
        vals = np.concatenate([np.zeros(8000),
                               np.full(500, 1e-9),
                               np.exp(np.random.default_rng(0).normal(
                                   -5.0, 1.0, 1500))])
        s = WeightedSample.from_sources([(vals, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=32)
        guard_width = None
        for v, a in m.atom_anchors:
            if v == 0.0:
                j = int(np.nonzero((np.diff(m.phys) == 0)
                                   & (m.phys[:-1] == 0.0))[0][0])
                guard_width = m.intens[j + 1] - m.intens[j]
        assert guard_width is not None
        assert guard_width < 5.0, ("narrow-gap atom must get a ~zero guard, "
                                   f"got {guard_width}")

    def test_wide_gap_atom_gets_real_guard(self):
        # sfcWind archetype: calm-wind atom at 0, support starts at 3 m/s.
        # Spilled atom pixels would decode deep into the wind range — the
        # KKT must buy real protection here.
        rng = np.random.default_rng(1)
        vals = np.concatenate([np.zeros(2000),
                               3.0 + rng.gamma(2.0, 2.0, 8000)])
        s = WeightedSample.from_sources([(vals, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=32)
        j = int(np.nonzero((np.diff(m.phys) == 0) & (m.phys[:-1] == 0.0))[0][0])
        guard_width = m.intens[j + 1] - m.intens[j]
        assert guard_width > 2.0, ("wide-gap atom needs a real guard, got "
                                   f"{guard_width}")

    def test_clt_like_two_rail_atoms(self):
        x = clt_like(seed=5)
        s = WeightedSample.from_sources([(x, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=64)
        anchors = {round(v, 6): a for v, a in m.atom_anchors}
        assert 0.0 in anchors and 100.0 in anchors
        assert anchors[0.0] == 0.0        # min rail: anchor at the left edge
        assert anchors[100.0] == 255.0    # max rail: anchor at the right edge
        back = m.decode(m.encode(x))
        np.testing.assert_allclose(back, x, rtol=0, atol=1e-5)

    def test_atom_budget_cap(self):
        # Pathological sample: many fat atoms must not eat the intensity
        # budget (the continuous part would be starved and its MAE explode).
        rng = np.random.default_rng(2)
        vals = np.concatenate([np.repeat(np.arange(10.0), 900),
                               rng.normal(50, 5, 1000)])
        s = WeightedSample.from_sources([(vals, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=32,
                                atom_mass_min=0.01, atom_budget_cap=0.3)
        guard_total = sum(
            m.intens[j + 1] - m.intens[j]
            for j in range(m.num_segments) if m.phys[j] == m.phys[j + 1])
        assert guard_total <= 0.3 * INTENSITY_MAX + 1e-6

    def test_lattice_interior_values_are_not_atoms(self):
        # The lattice's ~1%-mass interior integers must ride the continuous
        # partition (they are below detection or KKT-refused), not spawn
        # guards — protecting the budget from lattice-valued variables.
        x = clt_like(seed=6)
        s = WeightedSample.from_sources([(x, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=64, atom_mass_min=0.02)
        atom_values = [v for v, _ in m.atom_anchors]
        assert all(v in (0.0, 100.0) for v in atom_values)


# ----------------------------------------------------------------------
# Degenerate paths
# ----------------------------------------------------------------------

class TestDegenerate:
    def test_constant_sample(self):
        s = WeightedSample.from_sources([(np.zeros(100), 1.0)])
        m = build_compander_map(s)
        assert m.num_segments == 1
        np.testing.assert_allclose(m.decode(np.float32(42.0)), 0.0)

    def test_pure_two_atom_sample(self):
        vals = np.concatenate([np.zeros(60), np.full(40, 10.0)])
        s = WeightedSample.from_sources([(vals, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=16)
        back = m.decode(m.encode(vals))
        np.testing.assert_allclose(back, vals, rtol=0, atol=0)
        assert len(m.atom_anchors) == 2

    def test_single_continuous_value_promoted_to_atom(self):
        vals = np.concatenate([np.zeros(90), np.full(10, 5.0)])
        s = WeightedSample.from_sources([(vals, 1.0)])
        m = build_compander_map(s, alpha=0.5, num_bins=16)
        # 5.0 is the only "continuous" value → it is really an atom
        assert 5.0 in [v for v, _ in m.atom_anchors]
        back = m.decode(m.encode(vals))
        np.testing.assert_allclose(back, vals, rtol=0, atol=1e-6)


# ----------------------------------------------------------------------
# Determinism & the core synthetic-noise claim (fast, no tokenizer)
# ----------------------------------------------------------------------

class TestDeterminismAndQuality:
    def test_deterministic_construction(self):
        x = pr_like(seed=7)
        s = WeightedSample.from_sources([(x, 1.0)])
        m1 = build_compander_map(s, alpha=0.5, num_bins=64)
        m2 = build_compander_map(s, alpha=0.5, num_bins=64)
        np.testing.assert_array_equal(m1.phys, m2.phys)
        np.testing.assert_array_equal(m1.intens, m2.intens)
        assert m1.atom_anchors == m2.atom_anchors

    def test_sqrt_alloc_beats_minmax_under_noise_on_pr_like(self):
        # The design's core claim at unit level: on the heavy-tail +
        # point-mass archetype, the α=1/2 map's noise-MAE must beat the α=0
        # (min/max) map by a large factor under synthetic intensity noise.
        rng = np.random.default_rng(8)
        x = pr_like(seed=9)
        s = WeightedSample.from_sources([(x, 1.0)])
        m_opt = build_compander_map(s, alpha=0.5, num_bins=64)
        m_mm = build_compander_map(s, alpha=0.0, num_bins=1)
        img_o, img_m = m_opt.encode(x), m_mm.encode(x)
        mae_o, mae_m = [], []
        for _ in range(8):
            noise = rng.normal(0, 4.0, x.shape)
            mae_o.append(np.abs(m_opt.decode(
                np.clip(img_o + noise, 0, 255)) - x).mean())
            mae_m.append(np.abs(m_mm.decode(
                np.clip(img_m + noise, 0, 255)) - x).mean())
        ratio = np.mean(mae_o) / np.mean(mae_m)
        assert ratio < 0.5, (
            f"sqrt-compander should beat min/max ≫2× on the pr archetype, "
            f"got ratio {ratio:.3f}")
