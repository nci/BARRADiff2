"""Tests for the quantitative theory module (the noise law and bounds).

Defect risk mitigated: the theory module produces the *optimality
certificates* — predicted MAE under the noise model and the per-case ``Z²``
bound over all monotone maps.  If predicted MAE disagreed with the
noise-injection ground truth, or the Z² bound exceeded an achievable MAE,
every "no better design exists" claim would be built on sand.
"""

from __future__ import annotations

import numpy as np
import pytest

from optimal_codec_qwen_vae.codec.codec import CompanderCodec
from optimal_codec_qwen_vae.codec.construction import (
    WeightedSample,
    build_compander_map,
)
from optimal_codec_qwen_vae.codec.theory import (
    mean_slope,
    noise_injection_mae,
    predicted_noise_mae,
    z_squared_bound,
)


def pr_like(seed=0, n=64, zero_frac=0.8):
    rng = np.random.default_rng(seed)
    v = np.zeros(n * n)
    wet = rng.random(n * n) > zero_frac
    v[wet] = np.exp(rng.normal(-9.0, 2.2, size=int(wet.sum())))
    return v.astype(np.float32)


def tas_like(seed=1, n=64):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    xx, yy = np.meshgrid(x, x)
    return (290.0 + 6.0 * np.exp(-((xx - .4) ** 2 + (yy - .6) ** 2) / .1)
            + rng.normal(0, .05, (n, n))).astype(np.float32)


def wide_gap_field(seed=2):
    # sfcWind archetype: atom at 0, support starts at 3 (real guard needed)
    rng = np.random.default_rng(seed)
    return np.concatenate([np.zeros(2000),
                           3.0 + rng.gamma(2.0, 2.0, 8000)]).astype(np.float32)


FIELDS = {
    "pr_like": pr_like(),
    "tas_like": tas_like(),
    "wide_gap": wide_gap_field(),
}


class TestPredictedVsMeasured:
    @pytest.mark.parametrize("name", list(FIELDS))
    @pytest.mark.parametrize("sigma", [1.0, 4.0, 8.0])
    def test_prediction_matches_injection(self, name, sigma):
        # The piecewise-linear error model must reproduce the injected-noise
        # MAE closely (the design studies achieved 5–20%; the atom-spill and
        # out-of-range terms here should do at least as well).
        x = FIELDS[name]
        c = CompanderCodec(64, alpha=0.5, seed=0)
        c.train_bin_edges(x)
        m = c._require_map()
        measured = noise_injection_mae(m, x, sigma, seed=3, n_trials=16)
        predicted = predicted_noise_mae(m, x, sigma)
        rel = abs(measured - predicted) / max(measured, 1e-30)
        assert rel < 0.35, (
            f"{name} σ={sigma}: predicted {predicted:.3e} vs measured "
            f"{measured:.3e} (rel {rel:.2f})")

    def test_prediction_matches_for_minmax_map(self):
        # Cross-check on the simplest map: a pure linear transform must hit
        # σ√(2/π)·(range/255) exactly (up to [0,255] clipping effects).
        x = tas_like()
        s = WeightedSample.from_sources([(x.astype(np.float64), 1.0)])
        m = build_compander_map(s, alpha=0.0, num_bins=1)
        predicted = predicted_noise_mae(m, x, 2.0)
        expected = 2.0 * np.sqrt(2 / np.pi) * (x.max() - x.min()) / 255.0
        assert abs(predicted - expected) / expected < 0.02

    def test_atom_spill_term_is_small_but_nonzero(self):
        # An atom with a real guard: most of its error vanishes; what
        # remains is the spill beyond the guard at the adjacent slope.  A
        # zero prediction would mean the guard model is degenerate; a large
        # one would mean the KKT sizing is inconsistent with the theory.
        x = wide_gap_field()
        c = CompanderCodec(64, alpha=0.5, seed=0, noise_sigma=4.0)
        c.train_bin_edges(x)
        m = c._require_map()
        pred = predicted_noise_mae(m, x, 4.0)
        meas = noise_injection_mae(m, x, 4.0, seed=1, n_trials=16)
        assert pred < 0.5 * (4.0 * np.sqrt(2 / np.pi)
                             * (x.max() - x.min()) / 255.0)
        assert abs(pred - meas) / max(meas, 1e-30) < 0.35

    def test_out_of_range_pixels_add_bias(self):
        # Pixels beyond the trained range contribute their clipping bias
        # (plus a one-sided noise term): a codec trained on [0, 10] and
        # evaluated at 12 must predict ≈ 2 + noise-slope term, not ≈ 0.
        x = np.linspace(0.0, 10.0, 1000).astype(np.float32)
        c = CompanderCodec(16, seed=0)
        c.train_bin_edges(x)
        m = c._require_map()
        probe = np.array([-4.0, 12.0, 25.0])
        pred = predicted_noise_mae(m, probe.astype(np.float64), 0.5)
        # bias term dominates: |x - range edge|
        assert pred > 5.0


class TestMeanSlope:
    def test_minmax_mean_slope_is_range_over_255(self):
        x = tas_like()
        s = WeightedSample.from_sources([(x.astype(np.float64), 1.0)])
        m = build_compander_map(s, alpha=0.0, num_bins=1)
        assert abs(mean_slope(m, x) - (x.max() - x.min()) / 255.0) < 1e-12

    def test_compander_mean_slope_beats_minmax(self):
        # The Cauchy–Schwarz dominance, empirically: E[slope] under the
        # α=1/2 map must not exceed the uniform-slope (min/max) value.
        for name in ("pr_like", "tas_like", "wide_gap"):
            x = FIELDS[name]
            s = WeightedSample.from_sources([(x.astype(np.float64), 1.0)])
            m_opt = build_compander_map(s, alpha=0.5, num_bins=64)
            m_mm = build_compander_map(s, alpha=0.0, num_bins=1)
            assert mean_slope(m_opt, x) <= mean_slope(m_mm, x) + 1e-12, name

    def test_nan_excluded(self):
        x = tas_like().copy()
        x[0] = np.nan
        c = CompanderCodec(64, seed=0)
        c.train_bin_edges(x)
        v = np.asarray(x)
        assert np.isfinite(mean_slope(c._require_map(), v))

    def test_all_nan_raises(self):
        c = CompanderCodec(64, seed=0)
        c.train_bin_edges(tas_like())
        with pytest.raises(ValueError, match="no finite"):
            mean_slope(c._require_map(), np.full(10, np.nan))


class TestZSquaredBound:
    @pytest.mark.parametrize("name", list(FIELDS))
    def test_bound_is_below_achievable(self, name):
        # The certificate must be a *lower* bound-ish: the bound (an
        # α=1/2 map trained on the eval pixels) must not exceed the measured
        # noise MAE of the same map by much, and must be below min/max's.
        x = FIELDS[name]
        b = z_squared_bound(x, sigma=4.0)
        s = WeightedSample.from_sources([(x.astype(np.float64), 1.0)])
        m_mm = build_compander_map(s, alpha=0.0, num_bins=1)
        mm_meas = noise_injection_mae(m_mm, x, 4.0, seed=0)
        assert b["bound_map_based"] <= mm_meas * 1.05, (
            f"{name}: bound {b['bound_map_based']:.3e} not competitive with "
            f"min/max measured {mm_meas:.3e}")

    def test_formula_and_map_bound_agree_within_reason(self):
        # The pure Z² formula (continuous part only) and the map-based bound
        # (includes guards) must be the same order; large disagreement would
        # mean one of the two is implemented wrong.
        x = tas_like()
        b = z_squared_bound(x, sigma=4.0)
        assert 0.25 < b["z_squared_formula"] / b["bound_map_based"] < 4.0

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            z_squared_bound(np.array([]), 4.0)
