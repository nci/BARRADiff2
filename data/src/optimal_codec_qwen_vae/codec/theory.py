"""The quantitative theory module: predictions, bounds, and the noise harness.

Everything here formalises the validated first-order law

    MAE_physical ≈ mean_pixels( |ΔI| × decode-slope )

under the model ``ΔI ~ N(0, σ²)`` iid per pixel (the noise probes of the
design studies verified it to 5–20% against a real discrete tokenizer, and
the law ratios stayed in [0.88, 1.15] through the Qwen-Image-2.1 VAE as
well).  For the compander this yields:

* linear segments contribute ``σ·√(2/π)·w_k/u_k`` each;
* atom pixels contribute only the *spill beyond their guard*:
  ``s_adj·E[(N⁺ − L)⁺]`` per side, with ``L`` the anchor-to-guard-edge
  protection and ``s_adj`` the adjacent continuous slope (rail sides are
  error-free: the [0, 255] image clip decodes back to the rail atom);
* out-of-range pixels contribute their clipping bias plus a one-sided noise
  term at the edge segment's slope.

Two σ̂ calibrations matter and must never be mixed (a classic reporting trap):

* ``sigma_eff`` — the rms of the measured intensity error δI;
* ``sigma_mae`` — the E|δI|-level scale (``σ̂_mae ≈ E|δI| / √(2/π)``).

Both tokenizers' δI are heavy-tailed (``E|δI|/rms ≈ 0.24–0.4`` vs 0.80 for a
Gaussian), so the two differ by ~2×; the shipped ``noise_sigma=4.0`` guard
sizing is a ``sigma_mae``-level constant.

:func:`z_squared_bound` computes the per-case *theoretical optimum over all
monotone maps* — the MAE of the α=1/2 compander built on the evaluation
pixels themselves (the variational bound ``σ√(2/π)·Z²/255`` up to
discretisation and guard effects).  Comparing a codec's measured MAE against
this bound per case is the optimality certificate.
"""

from __future__ import annotations

import math

import numpy as np

from .compander import INTENSITY_MAX, PiecewiseMonotoneMap
from .construction import WeightedSample, build_compander_map

__all__ = [
    "mean_slope",
    "noise_injection_mae",
    "predicted_noise_mae",
    "z_squared_bound",
]


_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _phi(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: float) -> float:
    from statistics import NormalDist
    return NormalDist().cdf(z)


def _spill_expectation(sigma: float, L: float) -> float:
    """``E[(N⁺ − L)⁺]`` for ``N ~ N(0, σ)``: the one-sided positive-part
    spill expectation beyond protection width ``L``.

    ``= σ·(φ(z) − z·(1 − Φ(z)))`` with ``z = L/σ``; at ``L = 0`` this is
    ``E[N⁺] = σ/√(2π)``.
    """
    if L <= 0.0:
        return sigma / math.sqrt(2.0 * math.pi)
    z = L / sigma
    return sigma * (_phi(z) - z * (1.0 - _norm_cdf(z)))


# ----------------------------------------------------------------------
# The law's ingredients
# ----------------------------------------------------------------------

def mean_slope(m: PiecewiseMonotoneMap, values: np.ndarray) -> float:
    """``E_pixel[decode-slope]`` — the noise-amplification factor of the law.

    NaNs are excluded (scoring covers only finite pixels).
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("mean_slope: no finite values")
    return float(np.mean(m.slope_at(x)))


def noise_injection_mae(m: PiecewiseMonotoneMap, values: np.ndarray,
                        sigma: float, *, seed: int = 0,
                        n_trials: int = 8) -> float:
    """Measured MAE under synthetic intensity noise: inject ``N(0, σ)``,
    clip to [0, 255], decode.

    This is the *empirical* counterpart of :func:`predicted_noise_mae`; the
    two must agree to the accuracy of the piecewise-linear error model.
    """
    x = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        raise ValueError("noise_injection_mae: no finite values")
    img = m.encode(x)
    img = img[finite]
    target = x[finite]
    rng = np.random.default_rng(seed)
    maes = []
    for _ in range(int(n_trials)):
        noisy = np.clip(img + rng.normal(0.0, sigma, img.shape), 0.0,
                        INTENSITY_MAX)
        maes.append(float(np.abs(m.decode(noisy) - target).mean()))
    return float(np.mean(maes))


# ----------------------------------------------------------------------
# Analytic prediction
# ----------------------------------------------------------------------

def predicted_noise_mae(m: PiecewiseMonotoneMap, values: np.ndarray,
                        sigma: float) -> float:
    """Analytic MAE under the uniform-noise model (see module docstring).

    Notes
    -----
    Rail clipping of the *noise* (intensities confined to [0, 255]) is not
    modelled for mid-range pixels — the design studies measured its effect at
    ≤20% on the cases near the rails and accepted that accuracy; the
    validation tests use the same tolerance.
    """
    x = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        raise ValueError("predicted_noise_mae: no finite values")
    xf = x[finite]
    lo, hi = m.phys_range

    per_pixel = np.empty(xf.shape, dtype=np.float64)

    # ---- out-of-range pixels: bias + one-sided noise at the edge segment
    below = xf < lo
    above = xf > hi
    in_range = ~(below | above)
    if below.any():
        s_edge = float(m.segment_slopes[0])
        per_pixel[below] = (lo - xf[below]) \
            + s_edge * sigma / math.sqrt(2.0 * math.pi)
    if above.any():
        s_edge = float(m.segment_slopes[-1])
        per_pixel[above] = (xf[above] - hi) \
            + s_edge * sigma / math.sqrt(2.0 * math.pi)

    xr = xf[in_range]
    contrib = np.empty(xr.shape, dtype=np.float64)

    # ---- atom pixels: spill beyond the guard, at the adjacent slope
    if m.atom_anchors:
        atom_values = np.array([v for v, _ in m.atom_anchors])
        anchors = np.array([a for _, a in m.atom_anchors])
        pos = np.searchsorted(atom_values, xr)
        pos_c = np.clip(pos, 0, atom_values.size - 1)
        match = (xr == atom_values[pos_c]) & (pos < atom_values.size)
        if match.any():
            guard_spill = np.empty(int(match.sum()), dtype=np.float64)
            for n, idx in enumerate(np.nonzero(match)[0]):
                a = float(atom_values[pos_c[idx]])
                j = int(np.nonzero((np.diff(m.phys) == 0.0)
                                   & (m.phys[:-1] == a))[0][0])
                g_lo, g_hi = float(m.intens[j]), float(m.intens[j + 1])
                anchor = float(anchors[pos_c[idx]])
                L_left = anchor - g_lo
                L_right = g_hi - anchor
                # rail sides are protected by the [0, 255] clip: a spill
                # beyond the image rail decodes back to the rail atom value
                if g_lo <= 0.0:
                    L_left = math.inf
                if g_hi >= INTENSITY_MAX:
                    L_right = math.inf
                s_up = _nearest_linear_slope(m, j, +1)
                s_down = _nearest_linear_slope(m, j, -1)
                spill = 0.0
                if L_right < math.inf and s_up is not None:
                    spill += s_up * _spill_expectation(sigma, L_right)
                if L_left < math.inf and s_down is not None:
                    spill += s_down * _spill_expectation(sigma, L_left)
                guard_spill[n] = spill
            contrib[match] = guard_spill

        rest_mask = ~match
    else:
        rest_mask = np.ones(xr.shape, dtype=bool)

    # ---- linear-segment pixels: σ·√(2/π)·slope
    if rest_mask.any():
        slopes_at = m.slope_at(xr[rest_mask])
        contrib[rest_mask] = _SQRT_2_OVER_PI * sigma * slopes_at

    per_pixel[in_range] = contrib
    return float(per_pixel.mean())


def _nearest_linear_slope(m: PiecewiseMonotoneMap, j: int,
                          direction: int) -> float | None:
    """Slope of the nearest mass-carrying linear segment from guard ``j``."""
    n = m.num_segments
    widths = m.segment_widths
    k = j + direction
    while 0 <= k < n:
        if widths[k] > 0.0:
            # a guard-adjacent gap has mass 0 by construction; the first
            # *mass-carrying* linear segment sets the post-spill rate
            if widths[k] > 0.0 and not (m.phys[k] == m.phys[k + 1]):
                # approximate "mass-carrying": gaps are the zero-mass
                # segments, which the caller cannot distinguish here — use
                # the segment slope; gap slopes are slope-matched to the
                # adjacent continuous slope anyway, so this is the right
                # rate even when the immediate neighbour is a gap.
                return float(m.segment_slopes[k])
        k += direction
    return None


# ----------------------------------------------------------------------
# The per-case theoretical optimum (optimality certificate)
# ----------------------------------------------------------------------

def z_squared_bound(values: np.ndarray, sigma: float, *,
                    num_bins: int = 256,
                    atom_mass_min: float = 0.01) -> dict:
    """The best MAE any monotone codec could achieve on *these pixels*.

    Builds the α=1/2 compander trained on the evaluation values themselves
    (K=``num_bins`` fine bins) and evaluates the analytic noise model on it.
    In the continuum limit this is the variational bound
    ``σ·√(2/π)·Z²/255`` over the continuous part plus optimal atom guards;
    the map-based evaluation is the practical, guard-aware version.

    Returns a dict with the bound, the pure ``Z²`` formula value (computed
    on a fine equal-mass partition of the continuous part) and the masses.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("z_squared_bound: no finite values")

    sample = WeightedSample.from_sources([(x, 1.0)])
    m = build_compander_map(sample, alpha=0.5, num_bins=num_bins,
                            atom_mass_min=atom_mass_min)
    bound = predicted_noise_mae(m, x, sigma)

    # pure Z² cross-check on the continuous part
    atom_vals, _ = sample.atom_candidates(atom_mass_min)
    if atom_vals.size:
        cont = sample.without(atom_vals)
    else:
        cont = sample
    m_cont = cont.total_mass / sample.total_mass
    if cont.values.size >= 2:
        K = 256
        edges = np.unique(cont.quantiles(np.linspace(0.0, 1.0, K + 1)))
        w = np.diff(edges)
        masses = cont.segment_masses(edges) / sample.total_mass
        keep = masses > 0
        S = float(np.sqrt(masses[keep] * w[keep]).sum())
        z_formula = _SQRT_2_OVER_PI * sigma * m_cont * (S ** 2) \
            / INTENSITY_MAX
    else:
        z_formula = 0.0
    return {
        "bound_map_based": bound,
        "z_squared_formula": z_formula,
        "continuous_mass": m_cont,
    }
