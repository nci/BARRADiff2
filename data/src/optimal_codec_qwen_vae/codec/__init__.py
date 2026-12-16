"""The KKT-optimal physical-field codec (sqrt-density compander).

This subpackage implements the optimal codec between physical fields
(float32 arrays, physical units, NaN = missing data) and single-channel
grey images (float32 intensities in ``[0, 255]``):

* :mod:`.compander` — the piecewise-monotone map object (knots, guards,
  atom anchors, encode/decode, analytic round-trip tolerance);
* :mod:`.construction` — building the map from a (possibly blended)
  weighted sample: the α-family allocation ``u ∝ m^α w^(1-α)``, KKT-sized
  atom dead zones, slope-matched gaps, degenerate paths;
* :mod:`.codec` — :class:`CompanderCodec`, the streaming train / encode /
  decode / serialise codec with crop-adaptive (mixture) serving;
* :mod:`.theory` — the quantitative noise law: analytic MAE predictions,
  the synthetic-noise harness, and the per-case ``Z²`` optimality bound.

Dependencies: numpy only (no torch) — the codec is a pure value transform.
"""

from __future__ import annotations

__all__ = ["compander", "construction", "codec", "theory"]
