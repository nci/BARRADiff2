"""The piecewise-monotone map: the general transform object of the codec family.

A map is two knot sequences of equal length ``K + 1``:

* ``phys``    — non-decreasing physical values (duplicates allowed: a duplicated
  value is a *guard segment* with zero physical width);
* ``intens``  — strictly increasing intensities in ``[0, 255]``.

Segment ``k`` maps ``[phys[k], phys[k+1]]`` linearly onto
``[intens[k], intens[k+1]]``.  This single structure generalises every codec
of the design family:

=======================  ============================================
min/max codec             1 segment, both widths = full range / 255
quantile-grid codec       quantile phys knots, *uniform* intensity grid
compander (this module)   equal-mass phys partition, *free* intensity grid
                          ``u_k ∝ m_k^α · w_k^(1-α)`` (MAE-optimal α = 1/2),
                          plus zero-width guard segments for point masses
=======================  ============================================

Guards (dead zones)
-------------------
A guard segment has ``phys[k] == phys[k+1] == a`` (an *atom*: a value with a
large point mass, e.g. precipitation's exact zeros or a cloud fraction's
saturation at 0 % / 100 %).  Its intensity width ``u > 0`` decodes **every**
intensity in the segment back to exactly ``a`` — zero local slope, hence zero
tokenizer-noise amplification for the atom's pixels.  Atom pixels are encoded
at a per-atom *anchor* intensity chosen so that symmetric tokenizer noise
keeps them inside the guard with maximal probability:

* atom at the physical minimum → anchor at the guard's left edge (noise
  spilling further left clips at intensity 0, which decodes back to the atom);
* atom at the physical maximum → anchor at the guard's right edge (mirror);
* interior atom → anchor at the guard's centre.

Error model (validated by the predecessor studies' noise probes)
----------------------------------------------------------------
A visual tokenizer's (VAE or discrete codebook) reconstruction error acts
roughly like uniform *intensity* noise ``ΔI ~ N(0, σ²)``; a pixel in segment
``k`` with decode slope ``s_k = w_k / u_k`` (physical units per intensity
unit) contributes ``σ·√(2/π)·s_k`` to the physical MAE.  Guard segments
contribute only the "spill beyond the guard" expectation.
:mod:`optimal_codec_qwen_vae.codec.theory` implements the resulting
predictions and the ``Z²/255`` lower bound over all monotone maps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "PiecewiseMonotoneMap",
    "GuardSide",
    "map_roundtrip_tolerance",
    "validate_map",
]

#: Intensity range of the grey-image tokenizers (the [0, 255] contract).
INTENSITY_MAX: float = 255.0


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------

def validate_map(phys: np.ndarray, intens: np.ndarray,
                 what: str = "map") -> None:
    """Structural validation of the two knot sequences.

    Defect risk mitigated: a malformed map (length mismatch, decreasing
    intensity, NaN knots) would make encode/decode silently produce garbage on
    one side of a segment; every constructor path funnels through here so the
    defect class is caught at build time, not at serving time.
    """
    phys = np.asarray(phys, dtype=np.float64)
    intens = np.asarray(intens, dtype=np.float64)
    if phys.ndim != 1 or intens.ndim != 1:
        raise ValueError(f"{what}: knots must be 1-d, got {phys.shape}, {intens.shape}")
    if phys.size != intens.size:
        raise ValueError(
            f"{what}: phys ({phys.size}) and intens ({intens.size}) knot counts differ")
    if phys.size < 2:
        raise ValueError(f"{what}: need at least 2 knots, got {phys.size}")
    if not np.isfinite(phys).all() or not np.isfinite(intens).all():
        raise ValueError(f"{what}: knots must be finite")
    if np.any(np.diff(phys) < 0.0):
        raise ValueError(f"{what}: phys knots must be non-decreasing")
    if np.any(np.diff(intens) <= 0.0):
        raise ValueError(f"{what}: intens knots must be strictly increasing")
    if intens[0] < 0.0 or intens[-1] > INTENSITY_MAX:
        raise ValueError(
            f"{what}: intensities must lie in [0, {INTENSITY_MAX}], got "
            f"[{intens[0]}, {intens[-1]}]")


# ----------------------------------------------------------------------
# The map
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class GuardSide:
    """Which side of a guard segment the atom's anchor intensity sits on.

    ``min`` / ``max``: the atom sits at a physical extreme — anchor at the
    rail-adjacent edge so that rail clipping (image intensities are confined
    to [0, 255]) converts one noise direction into *zero* error.  ``interior``:
    anchor at the guard centre (symmetric protection).
    """
    MIN = "min"
    MAX = "max"
    INTERIOR = "interior"


@dataclass(frozen=True)
class PiecewiseMonotoneMap:
    """A monotone piecewise-linear map between physical values and [0, 255].

    Parameters
    ----------
    phys, intens:
        The knot sequences (see module docstring).  ``phys`` may contain
        duplicates (guard segments); ``intens`` must be strictly increasing.
    atom_anchors:
        ``(atom_value, anchor_intensity)`` pairs — one per guard segment, in
        ascending atom order.  ``encode`` maps pixels *exactly equal* to an
        atom value to its anchor; everything else is piecewise-linear.  When
        empty the map has no guards (e.g. min/max, uniform-grid quantile
        codecs).
    """
    phys: np.ndarray
    intens: np.ndarray
    atom_anchors: tuple = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "phys",
                           np.asarray(self.phys, dtype=np.float64))
        object.__setattr__(self, "intens",
                           np.asarray(self.intens, dtype=np.float64))
        object.__setattr__(self, "atom_anchors",
                           tuple((float(v), float(i))
                                 for v, i in self.atom_anchors))
        validate_map(self.phys, self.intens)
        self._validate_anchors()

    # -- construction helpers ------------------------------------------

    @classmethod
    def from_constant(cls, value: float) -> "PiecewiseMonotoneMap":
        """The degenerate map for a constant physical range.

        Mirrors the min/max codec's convention: every finite value encodes to
        mid-grey and every intensity decodes to ``value``.  Structurally this
        is a single guard segment at ``value`` with the anchor at mid-grey —
        the atom machinery handles it uniformly (encode clips everything to
        ``value``, which matches the atom; decode maps the whole [0, 255]
        guard back to ``value``).
        """
        return cls(phys=np.array([value, value]),
                   intens=np.array([0.0, INTENSITY_MAX]),
                   atom_anchors=((float(value), 0.5 * INTENSITY_MAX),))

    def _validate_anchors(self) -> None:
        guard_positions = [i for i in range(self.phys.size - 1)
                           if self.phys[i] == self.phys[i + 1]]
        if len(self.atom_anchors) != len(guard_positions):
            raise ValueError(
                f"map has {len(guard_positions)} guard segment(s) but "
                f"{len(self.atom_anchors)} atom anchor(s)")
        for (value, anchor), pos in zip(self.atom_anchors, guard_positions):
            if value != self.phys[pos]:
                raise ValueError(
                    f"atom anchor value {value} does not match guard segment "
                    f"at knot {pos} (phys={self.phys[pos]})")
            lo, hi = self.intens[pos], self.intens[pos + 1]
            if not (lo <= anchor <= hi):
                raise ValueError(
                    f"atom anchor {anchor} outside its guard interval "
                    f"[{lo}, {hi}]")

    # -- basic properties ----------------------------------------------

    @property
    def num_segments(self) -> int:
        return int(self.phys.size - 1)

    @property
    def phys_range(self) -> tuple[float, float]:
        return float(self.phys[0]), float(self.phys[-1])

    @property
    def segment_widths(self) -> np.ndarray:
        """Physical width per segment (zeros for guards)."""
        return np.diff(self.phys)

    @property
    def segment_intensity_widths(self) -> np.ndarray:
        """Intensity width per segment (strictly positive)."""
        return np.diff(self.intens)

    @property
    def segment_slopes(self) -> np.ndarray:
        """Decode slope per segment: physical units per intensity unit.

        Guards have zero slope (their whole intensity interval decodes to one
        physical value) — the whole point of the dead zone.
        """
        w = self.segment_widths
        u = self.segment_intensity_widths
        return np.where(w > 0.0, w / u, 0.0)

    # -- forward / inverse ----------------------------------------------

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Physical values → intensities in [0, 255] (NaN propagates).

        Values outside ``[phys[0], phys[-1]]`` clip to the range, exactly like
        the min/max contract.  Values *exactly equal* to an atom encode
        to that atom's anchor intensity; values infinitesimally above/below an
        interior atom encode via the adjacent linear segments.
        """
        x = np.asarray(x, dtype=np.float64)
        scalar = x.ndim == 0
        if scalar:
            x = x[None]
        lo, hi = self.phys_range
        clipped = np.clip(x, lo, hi)

        out = np.empty_like(clipped)
        # Atom pixels first: exact equality against the (few) atom values.
        if self.atom_anchors:
            values = np.array([v for v, _ in self.atom_anchors])
            anchors = np.array([a for _, a in self.atom_anchors])
            # np.searchsorted(side="left"): for pixel == atom j, pos == j;
            # for pixels > every atom, pos == values.size (the pos < size
            # test below then correctly refuses the match instead of letting
            # the clip wrap around to the last atom).
            pos = np.searchsorted(values, clipped)
            pos_c = np.clip(pos, 0, values.size - 1)
            match = (clipped == values[pos_c]) & (pos < values.size)
            out[match] = anchors[pos_c[match]]

            rest = ~match
            if rest.any():
                out[rest] = self._encode_linear(clipped[rest])
        else:
            out = self._encode_linear(clipped)
        out = np.clip(out, 0.0, INTENSITY_MAX)
        # NaN must survive the clip above (np.clip keeps NaN, but be explicit).
        nan = np.isnan(x)
        if nan.any():
            out = np.where(nan, np.nan, out)
        return out  # scalar inputs stay shape-(1,) ndarrays (never numpy scalars)

    def _encode_linear(self, clipped: np.ndarray) -> np.ndarray:
        k = np.clip(np.searchsorted(self.phys, clipped, side="right") - 1,
                    0, self.num_segments - 1)
        lo_p, hi_p = self.phys[k], self.phys[k + 1]
        w = self.segment_widths[k]
        safe_w = np.where(w > 0.0, w, 1.0)
        t = np.where(w > 0.0, (clipped - lo_p) / safe_w, 0.0)
        return self.intens[k] + t * self.segment_intensity_widths[k]

    def decode(self, I: np.ndarray) -> np.ndarray:
        """Intensities → physical values (NaN propagates, clamps to range).

        Accepts any shape (the codec-level single-channel contract is enforced
        by :class:`optimal_codec_qwen_vae.codec.codec.CompanderCodec`, not
        here).  Intensities outside [0, 255] are allowed and clamp to the
        physical range — reconstructions may exceed the rails and must not
        raise.
        """
        I = np.asarray(I, dtype=np.float64)
        scalar = I.ndim == 0
        if scalar:
            I = I[None]
        k = np.clip(np.searchsorted(self.intens, I, side="right") - 1,
                    0, self.num_segments - 1)
        lo_i, hi_i = self.intens[k], self.intens[k + 1]
        # intens knots are strictly increasing, so this division is safe even
        # for zero-width physical (guard) segments.
        t = (I - lo_i) / (hi_i - lo_i)
        out = self.phys[k] + t * self.segment_widths[k]
        lo, hi = self.phys_range
        out = np.clip(out, lo, hi)
        nan = np.isnan(I)
        if nan.any():
            out = np.where(nan, np.nan, out)
        return out  # scalar inputs stay shape-(1,) ndarrays (never numpy scalars)

    # -- diagnostics ------------------------------------------------------

    def slope_at(self, x: np.ndarray) -> np.ndarray:
        """Decode slope at each (clipped) physical value — the per-pixel
        tokenizer-noise amplification factor of the error law.

        Atom pixels get slope 0: they encode to a guard anchor, and the whole
        guard interval decodes back to exactly the atom value.  (The plain
        searchsorted would place them in the segment *after* the guard, i.e.
        report the adjacent continuous slope; the dead-zone design makes the 0
        exact rather than approximate.)
        """
        x = np.asarray(x, dtype=np.float64)
        lo, hi = self.phys_range
        clipped = np.clip(x, lo, hi)
        k = np.clip(np.searchsorted(self.phys, clipped, side="right") - 1,
                    0, self.num_segments - 1)
        slopes = self.segment_slopes[k]
        if self.atom_anchors:
            values = np.array([v for v, _ in self.atom_anchors])
            pos = np.searchsorted(values, clipped)
            pos_c = np.clip(pos, 0, values.size - 1)
            match = (clipped == values[pos_c]) & (pos < values.size)
            slopes = np.where(match, 0.0, slopes)
        return slopes

    def summary(self) -> dict:
        """JSON-serialisable summary (knots, atoms, slopes) for reports."""
        return {
            "num_segments": self.num_segments,
            "phys_range": list(self.phys_range),
            "atom_anchors": [[v, a] for v, a in self.atom_anchors],
            "max_segment_slope": float(np.max(self.segment_slopes)),
            "mean_segment_slope": float(np.mean(self.segment_slopes)),
        }


# ----------------------------------------------------------------------
# Analytic roundtrip tolerance
# ----------------------------------------------------------------------

def map_roundtrip_tolerance(m: PiecewiseMonotoneMap) -> float:
    """Worst-case ``|decode(encode(x)) - x|`` for in-range float32 ``x``.

    The map arithmetic is float64; the two float32 quantisation steps in the
    pipeline bound the error analytically (same structure as the min/max and
    quantile-grid analyses, generalised to per-segment slopes):

    1. *intensity storage*: the encoded intensity is float32; half an ulp
       near 255 is ``2**-17``, mapping back through the steepest segment
       slope ``s_max`` to at most ``s_max · 2**-17``;
    2. *output cast*: one float32 ulp at the largest decoded magnitude.

    Doubles as a regression threshold: any knot-assembly bug (a segment whose
    intensity width is charged twice, an off-by-one in searchsorted) produces
    errors orders of magnitude above it.
    """
    s_max = float(np.max(m.segment_slopes))
    cast_term = float(np.spacing(np.float32(max(abs(m.phys[0]),
                                                abs(m.phys[-1])))))
    return s_max * (2.0 ** -17) + cast_term + 1e-15
