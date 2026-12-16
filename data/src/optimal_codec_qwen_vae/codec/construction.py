"""Construction of the compander map from a (possibly blended) weighted sample.

The design space is the family of monotone piecewise-linear maps

    u_k ∝ m_k^α · w_k^(1-α)

where segment ``k`` has pixel mass ``m_k``, physical width ``w_k`` and intensity
width ``u_k``.  ``α = 0`` is the min/max codec (uniform intensity per physical
width), ``α = 1`` is the uniform-grid quantile codec (uniform intensity grid on
a quantile partition), and the MAE-optimal member under the validated
uniform-intensity-noise model is ``α = 1/2`` (variational KKT; ``u ∝ √(m·w)``,
i.e. encode slope ``T'(x) ∝ √p(x)``).

Point masses (``atoms``: precipitation's exact zeros, cloud fraction's
saturation at 0 % / 100 %, …) are handled by *guard segments*: zero physical
width, positive intensity width, decoding exactly to the atom value.  Guard
widths are sized by the joint KKT condition

    m_a · s_a · k_a · (1 − Φ(u_a/σ̂)) = λ

where ``s_a`` is the slope spilled atom-pixels actually experience, ``k_a`` is
1 for atoms at a range rail (one-sided protection; rail clipping makes the
other direction error-free) and 2 for interior atoms, ``σ̂`` is the assumed
tokenizer noise scale and ``λ`` is the marginal MAE cost of intensity implied
by the continuous allocation (exactly ``(S/U)²`` with ``S = Σ√(m w)`` at
``α = 1/2``; the geometric mean of ``m w/u²`` otherwise).

Two refinements learned from the pre-validation probe of the design study:

* a *narrow gap* between an atom and the continuous support is itself a
  near-perfect dead zone (its decode slope ``w_gap/u_gap`` is tiny), so
  ``s_a = min(s_linear_adjacent, w_gap / u_gap_floor)`` — a precipitation-like
  atom with a 4e-9-wide gap correctly gets a ~zero guard instead of a wasteful
  one;
* gap intensity widths are *slope-matched* (``u_gap = w_gap / s_adjacent``):
  crossing the gap then costs the same per intensity unit as the adjacent
  continuous segment, so gaps never create accidental high-slope traps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .compander import (INTENSITY_MAX, GuardSide, PiecewiseMonotoneMap,
                        validate_map)

__all__ = [
    "WeightedSample",
    "build_compander_map",
    "DEFAULT_GAP_EPSILON",
    "DEFAULT_GUARD_MIN",
    "DEFAULT_GAP_CAP",
    "DEFAULT_MAX_ATOMS",
]

#: Width assigned to a gap when slope-matching would underflow (intensity units).
DEFAULT_GAP_EPSILON: float = 0.25
#: Minimum guard width (intensity units): keeps the intensity grid strictly
#: increasing and gives atom pixels an exactly-invertible anchor even when the
#: KKT sizes their protection to ~0 (the adjacent gap already protects them).
DEFAULT_GUARD_MIN: float = 0.1
#: Maximum intensity width a single gap may take (slope-matching on a very
#: wide gap, e.g. a calm-wind atom at 0 with support starting at 3 m/s, must
#: not eat the whole budget).
DEFAULT_GAP_CAP: float = 25.0
#: Maximum number of atoms (largest masses win; the rest ride the continuous
#: partition — protects against lattice-valued variables where every distinct
#: value has a percent-level mass).
DEFAULT_MAX_ATOMS: int = 8


# ----------------------------------------------------------------------
# The weighted sample
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class WeightedSample:
    """A discrete distribution: sorted unique values with per-value masses.

    Built from one or more *sources* ``(values, source_weight)`` — e.g. the
    climatology reservoir with weight ``1 − λ`` and the evaluation crop with
    weight ``λ`` (the crop-adaptive mixture).  Each source spreads its weight
    uniformly over its own values, so a reservoir of 2²⁰ uniform draws and a
    256×256 crop compose into the blended distribution exactly.
    """

    values: np.ndarray            # (n,) sorted unique, float64
    masses: np.ndarray            # (n,) per-value weight, > 0, sums to total

    def __post_init__(self) -> None:
        v = np.asarray(self.values, dtype=np.float64)
        m = np.asarray(self.masses, dtype=np.float64)
        if v.ndim != 1 or v.shape != m.shape:
            raise ValueError(
                f"WeightedSample: values/masses shape mismatch "
                f"({v.shape} vs {m.shape})")
        if v.size == 0:
            raise ValueError("WeightedSample: empty sample")
        if not np.isfinite(v).all() or not np.isfinite(m).all():
            raise ValueError("WeightedSample: values and masses must be finite")
        if np.any(m <= 0.0):
            raise ValueError("WeightedSample: masses must be strictly positive")
        if v.size > 1 and np.any(np.diff(v) <= 0.0):
            raise ValueError("WeightedSample: values must be strictly increasing")
        object.__setattr__(self, "values", v)
        object.__setattr__(self, "masses", m)

    # -- construction ---------------------------------------------------

    @classmethod
    def from_sources(cls, sources) -> "WeightedSample":
        """Merge ``(values, source_weight)`` sources into one sample.

        Defect risk mitigated: a source with zero finite values or zero
        weight would silently vanish from the blend, skewing every quantile
        computed downstream — reject loudly instead.
        """
        all_values = []
        all_masses = []
        for values, weight in sources:
            v = np.asarray(values, dtype=np.float64).ravel()
            v = v[np.isfinite(v)]
            if v.size == 0:
                raise ValueError("from_sources: a source has no finite values")
            w = float(weight)
            if not (math.isfinite(w) and w > 0.0):
                raise ValueError(
                    f"from_sources: source weight must be > 0, got {w}")
            all_values.append(v)
            all_masses.append(np.full(v.shape, w / v.size))
        if not all_values:
            raise ValueError("from_sources: no sources")
        values = np.concatenate(all_values)
        masses = np.concatenate(all_masses)
        return cls._from_raw(values, masses)

    @classmethod
    def _from_raw(cls, values: np.ndarray, masses: np.ndarray) -> "WeightedSample":
        """Aggregate raw (duplicated) values into the unique representation."""
        order = np.argsort(values, kind="stable")
        v = values[order]
        m = masses[order]
        # aggregate runs of identical values (float64 exact equality — atom
        # values in geophysical fields arrive as exact float32-representable
        # numbers)
        uniq_mask = np.empty(v.shape, dtype=bool)
        uniq_mask[0] = True
        uniq_mask[1:] = v[1:] != v[:-1]
        unique_values = v[uniq_mask]
        idx = np.nonzero(uniq_mask)[0]
        boundaries = np.append(idx, v.size)
        unique_masses = np.add.reduceat(m, boundaries[:-1])
        # clean up -0.0 vs 0.0 style duplicates
        if unique_values.size > 1:
            same = unique_values[1:] == unique_values[:-1]
            if same.any():  # pragma: no cover - defensive (sorted, so rare)
                keep = np.concatenate([[True], ~same])
                unique_values = unique_values[keep]
                unique_masses = np.add.reduceat(
                    unique_masses, np.nonzero(keep)[0])
        return cls(values=unique_values, masses=unique_masses)

    # -- queries ----------------------------------------------------------

    @property
    def total_mass(self) -> float:
        return float(self.masses.sum())

    def atom_candidates(self, min_mass: float, max_atoms: int = DEFAULT_MAX_ATOMS
                        ) -> tuple[np.ndarray, np.ndarray]:
        """Values whose mass ≥ ``min_mass`` (largest first, capped).

        ``min_mass`` is a *detection* threshold only — whether an atom gets a
        meaningful guard is decided by the KKT (small mass·slope ⟹ width 0),
        so the threshold can stay low without polluting the map.
        """
        frac = self.masses / self.total_mass
        hits = np.nonzero(frac >= float(min_mass))[0]
        if hits.size == 0:
            return np.empty(0), np.empty(0)
        order = hits[np.argsort(-self.masses[hits], kind="stable")]
        order = order[:max(int(max_atoms), 0)]
        return self.values[order], self.masses[order]

    def without(self, values_to_remove: np.ndarray) -> "WeightedSample":
        """The sample minus the given (atom) values."""
        if values_to_remove.size == 0:
            return self
        keep = ~np.isin(self.values, np.asarray(values_to_remove,
                                                 dtype=np.float64))
        if not keep.any():
            raise ValueError("without(): removing everything leaves no sample")
        return WeightedSample(values=self.values[keep],
                              masses=self.masses[keep])

    def quantiles(self, probs: np.ndarray) -> np.ndarray:
        """Weighted quantiles (linear interpolation between value masses).

        The equal-mass partition of the continuous part is built from these.
        """
        probs = np.asarray(probs, dtype=np.float64)
        if probs.size == 0:
            raise ValueError("quantiles: empty probs")
        cum = np.cumsum(self.masses)
        total = cum[-1]
        # position of quantile mass along the value axis
        targets = np.clip(probs, 0.0, 1.0) * total
        pos = np.searchsorted(cum, targets, side="left")
        pos = np.clip(pos, 0, self.values.size - 1)
        return self.values[pos]

    def segment_masses(self, knots: np.ndarray) -> np.ndarray:
        """Mass falling into each ``[knots[j], knots[j+1])`` bin (last bin
        closed).  Zero-width (guard) bins get zero mass from this call."""
        knots = np.asarray(knots, dtype=np.float64)
        n_seg = knots.size - 1
        idx = np.searchsorted(knots, self.values, side="right") - 1
        idx = np.clip(idx, 0, n_seg - 1)
        # values exactly equal to the last knot belong to the last bin
        at_end = self.values == knots[-1]
        idx = np.where(at_end, n_seg - 1, idx)
        return np.bincount(idx, weights=self.masses, minlength=n_seg)


# ----------------------------------------------------------------------
# Map construction
# ----------------------------------------------------------------------

def build_compander_map(
    sample: WeightedSample,
    *,
    alpha: float = 0.5,
    num_bins: int = 64,
    noise_sigma: float = 4.0,
    atom_mass_min: float = 0.01,
    atom_guard_scale: float = 1.0,
    atom_budget_cap: float = 0.5,
    gap_epsilon: float = DEFAULT_GAP_EPSILON,
    guard_min: float = DEFAULT_GUARD_MIN,
    gap_cap: float = DEFAULT_GAP_CAP,
    max_atoms: int = DEFAULT_MAX_ATOMS,
) -> PiecewiseMonotoneMap:
    """Build the serving map for one weighted sample.

    Parameters
    ----------
    sample:
        The distribution to serve (climatology reservoir; or the blend of
        reservoir and crop for crop-adaptive serving).
    alpha:
        Companding exponent (0 = min/max-like, 1/2 = MAE-optimal, 1 =
        uniform-grid quantile-like).
    num_bins:
        Number of equal-mass bins of the continuous part.
    noise_sigma:
        Assumed tokenizer intensity-noise scale σ̂ (only used for sizing atom
        guards; the continuous allocation does not depend on it).
    atom_mass_min:
        Minimum relative frequency for atom *detection*.
    atom_guard_scale:
        Multiplier on the KKT guard widths (ablation knob; 1.0 = theory).
    atom_budget_cap:
        Guards + gaps may consume at most this fraction of the 255 budget.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if int(num_bins) < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    if not (float(noise_sigma) > 0.0):
        raise ValueError(f"noise_sigma must be > 0, got {noise_sigma}")

    lo = float(sample.values[0])
    hi = float(sample.values[-1])

    # ---- degenerate range: constant map (mirrors the min-max convention)
    if lo == hi:
        return PiecewiseMonotoneMap.from_constant(lo)

    # ---- atoms ---------------------------------------------------------
    atom_vals, _ = sample.atom_candidates(atom_mass_min, max_atoms)
    total = sample.total_mass

    # A "continuous" part with a single distinct value is really an atom.
    cont_values = sample.values[~np.isin(sample.values, atom_vals)] \
        if atom_vals.size else sample.values
    if cont_values.size == 1 and atom_vals.size < max_atoms:
        v = float(cont_values[0])
        if not np.isin(atom_vals, v).any():
            atom_vals = np.sort(np.append(atom_vals, v))

    atom_vals = np.sort(np.asarray(atom_vals, dtype=np.float64))
    lookup_pos = np.searchsorted(sample.values, atom_vals)
    atom_masses = sample.masses[lookup_pos] / total  # absolute, sorted

    # ---- pure-atom sample: guards split the budget by mass --------------
    if float(atom_masses.sum()) >= 1.0 - 1e-12 or cont_values.size == 0:
        return _pure_atom_map(lo, hi, atom_vals, atom_masses)

    cont = sample.without(atom_vals)
    m_cont = cont.total_mass / total

    # ---- continuous partition (equal weighted mass) ----------------------
    K = max(1, min(int(num_bins), max(cont.values.size - 1, 1)))
    probs = np.linspace(0.0, 1.0, K + 1)
    edges = np.unique(cont.quantiles(probs))
    if edges.size < 2:  # pragma: no cover - defensive
        raise RuntimeError("continuous partition collapsed to < 2 edges")

    # ---- merged knot grid (atoms appear twice: guard + closing knot) -----
    base = np.unique(np.concatenate([edges, [lo, hi], atom_vals]))
    phys = np.sort(np.concatenate([base, atom_vals])) \
        if atom_vals.size else base

    n_seg = phys.size - 1
    seg_w = np.diff(phys)
    is_guard = seg_w == 0.0
    seg_m = cont.segment_masses(phys) / total
    # guards carry their atom's mass
    guard_value_of = {float(phys[j]): j for j in range(n_seg) if is_guard[j]}
    for i, a in enumerate(atom_vals):
        j = guard_value_of.get(float(a))
        if j is not None:
            seg_m[j] = atom_masses[i]

    # ---- fixed point: allocation ↔ guard sizing (converges in 2 passes) --
    u = None
    for _ in range(3):
        u = _allocate(phys, seg_w, seg_m, is_guard, atom_vals, atom_masses,
                      alpha, noise_sigma, atom_guard_scale, atom_budget_cap,
                      gap_epsilon, guard_min, gap_cap, prev_u=u)

    intens = np.concatenate([[0.0], np.cumsum(u)])
    # exact 255 normalisation (float summation may be off by an ulp; the
    # scaled endpoint can overshoot 255 by one ulp, which validate_map
    # must never see)
    intens = intens * (INTENSITY_MAX / intens[-1])
    intens[0] = 0.0
    intens[-1] = INTENSITY_MAX
    validate_map(phys, intens, "built map")

    anchors = _atom_anchors(phys, intens, atom_vals, lo, hi)
    return PiecewiseMonotoneMap(phys=phys, intens=intens,
                                atom_anchors=anchors)


# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------

def _adjacent_linear_slope(seg_w, seg_m, u, j, direction):
    """Slope of the nearest mass-carrying *linear* segment from segment ``j``.

    ``direction`` −1 = downwards, +1 = upwards.  Skips zero-mass segments
    (gaps) *and* guard segments — a guard has mass but zero physical width, so
    ``seg_w/seg_intens`` would report a meaningless 0 and (worse) the KKT
    would then treat the atom as adjacent to a flat region and oversize every
    nearby guard.  Returns ``None`` if there is none (cannot happen outside
    pure-atom maps, where this function is not called).
    """
    n = seg_w.size
    k = j + direction
    while 0 <= k < n:
        if seg_w[k] > 0.0 and seg_m[k] > 0.0 and u[k] > 0.0:
            return seg_w[k] / u[k]
        k += direction
    return None


def _allocate(phys, seg_w, seg_m, is_guard, atom_vals, atom_masses,
              alpha, noise_sigma, guard_scale, budget_cap,
              gap_epsilon, guard_min, gap_cap, prev_u):
    """One pass of the fixed point: continuous α-allocation + KKT guards.

    ``prev_u`` is the previous pass's widths (``None`` on the first pass):
    guard sizing needs the *adjacent continuous slopes*, which depend on the
    allocation, which depends on the guard budget — two passes converge
    because guards are a small share of the 255 budget.
    """
    n = seg_w.size
    linear = ~is_guard
    pos = linear & (seg_m > 0.0)          # mass-carrying linear segments
    m_pos = seg_m[pos]
    w_pos = seg_w[pos]

    # α-family shares for the mass-carrying segments (α=0 → ∝ w = min/max
    # for any partition; α=1 → ∝ m = uniform grid on the equal-mass partition).
    share = np.power(m_pos, alpha) * np.power(w_pos, 1.0 - alpha)
    share_total = float(share.sum())

    # --- widths used for slope estimates this pass -------------------------
    if prev_u is not None:
        u_ref = prev_u
    else:
        u_ref = np.zeros(n)
        if share_total > 0.0:
            u_ref[pos] = share / share_total * INTENSITY_MAX
        # (gaps stay 0 → _adjacent_linear_slope skips them, as desired)

    # --- marginal MAE cost of intensity λ under the current allocation ----
    if prev_u is not None and np.all(prev_u[pos] > 0.0):
        lam = float(np.exp(np.mean(np.log(m_pos * w_pos / prev_u[pos] ** 2))))
    else:
        u_ref_pos = u_ref[pos]
        lam = float(np.exp(np.mean(np.log(m_pos * w_pos / u_ref_pos ** 2))))

    # --- guard + slope-matched gap widths ----------------------------------
    guard_u = np.zeros(n)
    if atom_vals.size:
        for i, a in enumerate(atom_vals):
            j = int(np.searchsorted(phys, a, side="right") - 2)
            if not (0 <= j < n and is_guard[j]):
                hits = np.nonzero(is_guard & (phys[:-1] == a))[0]
                j = int(hits[0])

            lo_slope = _adjacent_linear_slope(seg_w, seg_m, u_ref, j, -1)
            hi_slope = _adjacent_linear_slope(seg_w, seg_m, u_ref, j, +1)
            slopes = [s for s in (lo_slope, hi_slope) if s is not None]
            s_lin = max(slopes) if slopes else None

            # narrow adjacent gaps already protect the atom: credit them
            gap_ref = []
            for g in (j - 1, j + 1):
                if 0 <= g < n and seg_w[g] > 0.0:
                    gap_ref.append(seg_w[g] / gap_epsilon)
            candidates = [s for s in [s_lin, *gap_ref] if s is not None]
            s_eff = min(candidates) if candidates else 1.0
            if s_eff <= 0.0:  # pragma: no cover - defensive
                s_eff = 1.0

            k_side = 1.0 if (float(a) == float(phys[0])
                             or float(a) == float(phys[-1])) else 2.0
            ratio = lam / (2.0 * k_side * float(atom_masses[i]) * s_eff)
            if ratio >= 0.5:
                u_a = guard_min
            else:
                z = -_norm_ppf(ratio)     # Φ^{-1}(1 - ratio) ≥ 0 here
                u_a = max(guard_scale * noise_sigma * z, guard_min)
            guard_u[j] = u_a

            # slope-matched gaps: crossing them costs the same per intensity
            # unit as the adjacent continuous segment
            s_match = s_lin if (s_lin is not None and s_lin > 0.0) else 1.0
            for dirn in (-1, +1):
                g = j + dirn
                if 0 <= g < n and seg_w[g] > 0.0 and seg_m[g] == 0.0:
                    guard_u[g] = float(np.clip(seg_w[g] / s_match,
                                               gap_epsilon, gap_cap))

    total_guard = float(guard_u.sum())
    max_guard = float(budget_cap) * INTENSITY_MAX
    if total_guard > max_guard > 0.0:
        guard_u *= max_guard / total_guard
        total_guard = float(guard_u.sum())

    # --- assemble: guards + gaps keep their widths; mass-carrying linear
    #     segments split the remaining budget by the α shares ---------------
    u = guard_u.copy()
    budget = INTENSITY_MAX - total_guard
    if share_total > 0.0:
        u[pos] = share / share_total * budget
    elif int(pos.sum()) > 0:  # pragma: no cover - defensive
        u[pos] = budget / int(pos.sum())
    # zero-mass linear segments not adjacent to guards cannot occur by the
    # support argument; floor everything so the intensity grid stays
    # strictly increasing whatever the floating-point path taken.
    return np.maximum(u, 1e-9)


def _norm_ppf(q: float) -> float:
    """Standard-normal quantile Φ⁻¹(q) via the stdlib.

    ``statistics.NormalDist().inv_cdf`` (Python ≥ 3.8) is a validated
    implementation — hand-rolled rational approximations are a classic source
    of silently-wrong guard widths, and scipy is not a dependency.  The KKT
    calls this a handful of times per map.
    """
    if not (0.0 < q < 1.0):
        raise ValueError(f"norm_ppf: q must be in (0, 1), got {q}")
    from statistics import NormalDist
    return float(NormalDist().inv_cdf(q))


def _pure_atom_map(lo, hi, atom_vals, atom_masses) -> PiecewiseMonotoneMap:
    """Map for a sample that is entirely atoms (e.g. an all-dry crop).

    Guards split (almost) the whole intensity budget proportionally to mass;
    the gaps between them get a small fixed share.  Every pixel is an atom, so
    tokenizer noise only matters beyond the (huge) guards — MAE ≈ 0.
    """
    atom_vals = np.asarray(atom_vals, dtype=np.float64)
    phys = np.sort(np.concatenate([atom_vals, atom_vals]))
    n_seg = phys.size - 1
    is_guard = np.diff(phys) == 0.0
    u = np.full(n_seg, 0.5)  # gaps
    total_mass = float(atom_masses.sum())
    guard_budget = INTENSITY_MAX - 0.5 * int((~is_guard).sum())
    for i, a in enumerate(atom_vals):
        j = int(np.nonzero(is_guard & (phys[:-1] == a))[0][0])
        u[j] = guard_budget * float(atom_masses[i]) / total_mass
    intens = np.concatenate([[0.0], np.cumsum(u)])
    intens = intens * (INTENSITY_MAX / intens[-1])
    intens[0] = 0.0
    intens[-1] = INTENSITY_MAX
    anchors = _atom_anchors(phys, intens, atom_vals, lo, hi)
    return PiecewiseMonotoneMap(phys=phys, intens=intens, atom_anchors=anchors)


def _atom_anchors(phys, intens, atom_vals, lo, hi) -> tuple:
    """Anchor intensities: rail atoms at the rail-adjacent guard edge,
    interior atoms at the guard centre (see the module docstring)."""
    anchors = []
    for a in atom_vals:
        j = int(np.nonzero((np.diff(phys) == 0.0) & (phys[:-1] == a))[0][0])
        if float(a) == lo:
            anchor = float(intens[j])
        elif float(a) == hi:
            anchor = float(intens[j + 1])
        else:
            anchor = 0.5 * (float(intens[j]) + float(intens[j + 1]))
        anchors.append((float(a), float(anchor)))
    return tuple(sorted(anchors))
