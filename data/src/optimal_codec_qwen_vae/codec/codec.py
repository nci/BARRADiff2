"""The CompanderCodec: streaming train / encode / decode around the map.

The codec implements the field↔image contract that the rest of this package
drives:

* strict ``np.float32`` fields in and out of :meth:`encode` / :meth:`decode`
  (a dtype error must never pass silently — physical-unit bugs then surface
  as wrong MAE magnitudes far downstream);
* NaN propagates through both directions (missing-data masks survive the
  round trip so scoring can exclude those positions);
* ``train_bin_edges`` → ``encode`` → (tokenizer) → ``decode`` lifecycle with
  a ``clearn_bin_edges`` reset;
* JSON save/load of the serving map (the per-crop *side channel* of
  crop-adaptive serving: ~2·num_bins floats).

Training is streaming: a bounded reservoir (Vitter's Algorithm R, vectorised)
keeps a uniform sample of every finite value ever seen; the outer range is
the exact running min/max.  The serving map is rebuilt from the reservoir
after every training call.

Serving modes
-------------
``adapt=False`` (climatology / single-field configurations)
    The map built from the training stream is used as-is.

``adapt=True`` (the crop-adaptive mixture mode — the shipped serving design)
    :meth:`encode` *probes the crop it is asked to encode* and rebuilds the
    serving map from the blend ``(1 − λ)·climatology + λ·crop`` (λ =
    ``adapt_lambda``, shipped at 1.0): the climatology expert contributes
    generalisation (a 2²⁰-sample density estimate, tails the crop has not
    seen), the crop expert contributes specialisation (the distribution the
    MAE is actually measured on).  λ is the continuous gating between the two
    experts; the side channel is the serving map itself (~2·num_bins floats,
    exportable with :meth:`save_bin_edges`).
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from .compander import (INTENSITY_MAX, PiecewiseMonotoneMap,
                        map_roundtrip_tolerance)
from .construction import (DEFAULT_GAP_CAP, DEFAULT_GAP_EPSILON,
                           DEFAULT_GUARD_MIN, DEFAULT_MAX_ATOMS,
                           WeightedSample, build_compander_map)

__all__ = ["CompanderCodec", "roundtrip_tolerance"]

_MAP_FORMAT = "optimal-codec/compander-map"
_MAP_VERSION = 1


def roundtrip_tolerance(codec: "CompanderCodec") -> float:
    """Worst-case ``|decode(encode(x)) − x|`` for in-range float32 ``x``.

    Delegates to the map-level analytic bound (float32 intensity storage
    through the steepest decode slope + one output-cast ulp).  Doubles as a
    regression threshold: any knot-assembly defect lands orders of magnitude
    above it.
    """
    return map_roundtrip_tolerance(codec._require_map())


class CompanderCodec:
    """Invertible sqrt-density compander between physical fields and
    ``[0, 255]`` image intensities.

    Parameters
    ----------
    num_bins:
        Number of equal-mass bins of the continuous part of the map.
        The shipped design uses 64 (finer grids pay a texture penalty on
        smooth fields that outweighs their tail gains).
    alpha:
        Companding exponent: 0 = min/max-like, 1/2 = MAE-optimal (default),
        1 = uniform-grid quantile-like.  The α family contains both classic
        codecs as endpoints.
    reservoir_size, seed:
        Streaming-sample capacity and reproducibility seed.
    noise_sigma:
        Assumed tokenizer intensity-noise scale σ̂ for sizing atom guards.
        The shipped calibration is 4.0 (an E|δI|-level constant — see
        :mod:`optimal_codec_qwen_vae.codec.theory` for the law; both the
        discrete-tokenizer and the VAE measurements of the design study
        confirmed σ̂ ∈ {2, 4, 8} moves results by only a few percent).
    atom_mass_min:
        Minimum relative frequency for atom detection.
    atom_guard_scale:
        Multiplier on the KKT guard widths (ablation knob).
    atom_budget_cap:
        Maximum fraction of the 255-unit budget guards + gaps may consume.
    adapt, adapt_lambda:
        The crop-adaptive mixture mode and its gating weight λ ∈ [0, 1]
        (0 = pure climatology expert, 1 = pure crop expert).  The shipped
        serving configuration is ``adapt=True, adapt_lambda=1.0``.
    """

    def __init__(self, num_bins: Any = 64, *, alpha: float = 0.5,
                 reservoir_size: int = 2 ** 20, seed: int | None = 0,
                 noise_sigma: float = 4.0, atom_mass_min: float = 0.01,
                 atom_guard_scale: float = 1.0, atom_budget_cap: float = 0.5,
                 adapt: bool = False, adapt_lambda: float = 1.0) -> None:
        self.num_bins = _validate_num_bins(num_bins)
        if not (0.0 <= float(alpha) <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if int(reservoir_size) < 1:
            raise ValueError(f"reservoir_size must be >= 1, got {reservoir_size}")
        if float(noise_sigma) <= 0.0:
            raise ValueError(f"noise_sigma must be > 0, got {noise_sigma}")
        if not (0.0 < float(atom_mass_min) <= 1.0):
            raise ValueError(f"atom_mass_min must be in (0, 1], got {atom_mass_min}")
        if float(atom_budget_cap) <= 0.0 or float(atom_budget_cap) >= 1.0:
            raise ValueError(f"atom_budget_cap must be in (0, 1), got {atom_budget_cap}")
        if not (0.0 <= float(adapt_lambda) <= 1.0):
            raise ValueError(f"adapt_lambda must be in [0, 1], got {adapt_lambda}")

        self.alpha = float(alpha)
        self.reservoir_size = int(reservoir_size)
        self.seed = seed
        self.noise_sigma = float(noise_sigma)
        self.atom_mass_min = float(atom_mass_min)
        self.atom_guard_scale = float(atom_guard_scale)
        self.atom_budget_cap = float(atom_budget_cap)
        self.adapt = bool(adapt)
        self.adapt_lambda = float(adapt_lambda)

        #: Physical knots of the current serving map (float64, non-decreasing).
        #: ``None`` until training — the readiness check.
        self.bin_edges: np.ndarray | None = None
        self._map: PiecewiseMonotoneMap | None = None
        #: The climatology-trained map (kept when adapt mode rebuilds the
        #: serving map from the crop blend — instrumentation compares the two
        #: experts).
        self._trained_map: PiecewiseMonotoneMap | None = None
        self._reset_training_state()

    # ------------------------------------------------------------------
    # Public API: online training
    # ------------------------------------------------------------------

    def train_bin_edges(self, field: Any) -> np.ndarray:
        """One online update from ``field`` (any numeric dtype; NaN/inf
        ignored — geophysical fill values arrive as NaN).

        Ingests every finite value into the bounded uniform reservoir and
        rebuilds the serving map from it, so ``bin_edges`` is always current
        (records seen once are never lost; outer edges are exact running
        extremes).
        """
        arr = np.asarray(field)
        if arr.dtype.kind not in "biuf":
            raise TypeError(
                f"train_bin_edges expects a numeric array, got dtype {arr.dtype!s}")
        values = arr.astype(np.float64, copy=False).ravel()
        values = values[np.isfinite(values)]
        if values.size == 0:
            if self._map is None:
                raise ValueError(
                    "train_bin_edges: input contains no finite values and "
                    "the codec has no bin edges yet")
            return self.bin_edges  # empty update: keep the current edges
        self._ingest(values)
        self._rebuild_map()
        return self.bin_edges

    def clearn_bin_edges(self) -> None:
        """Reset the codec completely (streaming state and map)."""
        self.bin_edges = None
        self._map = None
        self._trained_map = None
        self._reset_training_state()

    #: Convenience alias (both spellings of the lifecycle reset).
    clear_bin_edges = clearn_bin_edges

    # ------------------------------------------------------------------
    # Public API: bin-edge (map) serialisation — the adapt-mode side channel
    # ------------------------------------------------------------------

    def save_bin_edges(self, target: Any) -> None:
        """Serialise the current serving map to JSON.

        In adapt mode this *is* the per-crop side channel: ~2·num_bins floats
        (physical + intensity knots) plus the atom anchors.
        """
        m = self._require_map()
        payload = {
            "format": _MAP_FORMAT,
            "version": _MAP_VERSION,
            "num_bins": self.num_bins,
            "config": {
                "alpha": self.alpha, "noise_sigma": self.noise_sigma,
                "atom_mass_min": self.atom_mass_min,
                "atom_guard_scale": self.atom_guard_scale,
                "atom_budget_cap": self.atom_budget_cap,
                "adapt": self.adapt, "adapt_lambda": self.adapt_lambda,
            },
            "phys": [float(v) for v in m.phys],
            "intens": [float(v) for v in m.intens],
            "atom_anchors": [[float(v), float(a)] for v, a in m.atom_anchors],
        }
        text = json.dumps(payload, indent=2)
        if isinstance(target, (str, os.PathLike)):
            with open(os.fspath(target), "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        elif hasattr(target, "write"):
            try:
                target.write(text)
            except TypeError:      # binary-mode file-like
                target.write(text.encode("utf-8"))
        else:
            raise TypeError(
                "save_bin_edges expects a file path or file-like object, "
                f"got {type(target).__name__}")

    def load_bin_edges(self, source: Any) -> None:
        """Install a serving map written by :meth:`save_bin_edges`.

        Strictly validated; clears the streaming state (a deployment action).
        """
        if isinstance(source, (str, os.PathLike)):
            with open(os.fspath(source), "r", encoding="utf-8") as fh:
                text = fh.read()
        elif hasattr(source, "read"):
            data = source.read()
            text = data.decode("utf-8") if isinstance(data, bytes) else data
        else:
            raise TypeError(
                "load_bin_edges expects a file path or file-like object, "
                f"got {type(source).__name__}")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"load_bin_edges: not valid JSON: {exc}") from exc
        if not isinstance(payload, dict) or "phys" not in payload \
                or "intens" not in payload:
            raise ValueError("load_bin_edges: payload must carry 'phys' and 'intens'")
        fmt = payload.get("format")
        if fmt is not None and fmt != _MAP_FORMAT:
            raise ValueError(f"load_bin_edges: unsupported format {fmt!r}")
        if payload.get("version", _MAP_VERSION) != _MAP_VERSION:
            raise ValueError(
                f"load_bin_edges: unsupported version "
                f"{payload.get('version')!r} (expected {_MAP_VERSION})")
        anchors = tuple((float(v), float(a))
                        for v, a in payload.get("atom_anchors", []))
        m = PiecewiseMonotoneMap(
            phys=np.asarray(payload["phys"], dtype=np.float64),
            intens=np.asarray(payload["intens"], dtype=np.float64),
            atom_anchors=anchors)
        self._map = m
        self._trained_map = m   # a loaded map is the serving/trained state
        self.bin_edges = m.phys
        self._reset_training_state()

    # ------------------------------------------------------------------
    # Public API: forward / inverse transform
    # ------------------------------------------------------------------

    def encode(self, field: np.ndarray) -> np.ndarray:
        """Physical field → ``[0, 255]`` intensities (strict float32 in/out,
        NaN propagates, out-of-range values clip).

        In adapt mode this call *probes* the crop and rebuilds the serving
        map from the climatology/crop blend before transforming.
        """
        if not isinstance(field, np.ndarray):
            raise TypeError(
                f"field must be a numpy.ndarray, got {type(field).__name__}")
        if field.dtype != np.float32:
            raise TypeError(f"field dtype must be np.float32, got {field.dtype!s}")

        if self.adapt:
            if self._reservoir is None and self._n_seen == 0:
                raise RuntimeError(
                    "adapt mode needs a trained climatology before encode; "
                    "call train_bin_edges() first")
            self._rebuild_map(crop=field)
        m = self._require_map()
        image = m.encode(field)
        return np.asarray(image, dtype=np.float32)

    def decode(self, image: np.ndarray) -> np.ndarray:
        """Single-channel intensity image → physical field (strict float32
        in/out, NaN propagates, clamps to the map's physical range)."""
        m = self._require_map()
        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"image must be a numpy.ndarray, got {type(image).__name__}")
        if image.dtype != np.float32:
            raise TypeError(f"image dtype must be np.float32, got {image.dtype!s}")
        if image.ndim >= 3:
            if image.shape[-1] != 1:
                raise ValueError(
                    "image must be single channel: expected a trailing "
                    f"channel axis of size 1, got shape {image.shape}")
            image = image[..., 0]
        field = m.decode(image)
        return np.asarray(field, dtype=np.float32)

    # ------------------------------------------------------------------
    # Internals: streaming state (vectorised Vitter Algorithm R)
    # ------------------------------------------------------------------

    def _reset_training_state(self) -> None:
        self._reservoir: np.ndarray | None = None
        self._n_stored = 0
        self._n_seen = 0
        self._running_min: float | None = None
        self._running_max: float | None = None
        self._rng = np.random.default_rng(self.seed)

    def _ingest(self, values: np.ndarray) -> None:
        """Feed one batch of finite values into the reservoir.

        Vectorised Vitter's Algorithm R — each of the first ``t`` values seen
        is in the reservoir with probability ``capacity / t`` regardless of
        arrival order; same last-write-wins-per-slot semantics as the
        sequential algorithm (lexsort reproduces it exactly).
        """
        batch = values.size
        capacity = self.reservoir_size
        if self._reservoir is None:
            self._reservoir = np.empty(capacity, dtype=np.float64)

        stored = self._n_stored
        direct = min(batch, capacity - stored)
        if direct:
            self._reservoir[stored:stored + direct] = values[:direct]
            stored += direct
            self._n_stored = stored

        rest = batch - direct
        if rest:
            seen_before = self._n_seen + direct
            t = np.arange(seen_before + 1, seen_before + rest + 1,
                          dtype=np.float64)
            u = self._rng.random(rest)
            j = np.minimum((u * t).astype(np.int64),
                           (t - 1.0).astype(np.int64))   # floor(u * t)
            hit = j < capacity
            if hit.any():
                slots = j[hit]
                batch_pos = np.nonzero(hit)[0] + direct
                order = np.lexsort((batch_pos, slots))
                slots = slots[order]
                batch_pos = batch_pos[order]
                latest = np.empty(slots.size, dtype=bool)
                latest[-1] = True
                latest[:-1] = slots[1:] != slots[:-1]
                self._reservoir[slots[latest]] = values[batch_pos[latest]]

        self._n_seen += batch
        batch_min = float(values.min())
        batch_max = float(values.max())
        self._running_min = (batch_min if self._running_min is None
                             else min(self._running_min, batch_min))
        self._running_max = (batch_max if self._running_max is None
                             else max(self._running_max, batch_max))

    def _reservoir_sample(self) -> WeightedSample:
        """The climatology expert: the reservoir as a weighted sample."""
        if self._reservoir is None or self._n_stored == 0:
            raise RuntimeError("no training values ingested")
        return WeightedSample.from_sources(
            [(self._reservoir[:self._n_stored], 1.0)])

    def _rebuild_map(self, crop: np.ndarray | None = None) -> None:
        """Build the serving map from the (possibly blended) sample."""
        if crop is not None and self.adapt:
            arr = np.asarray(crop, dtype=np.float64)
            crop_values = arr[np.isfinite(arr)]
            lam = self.adapt_lambda
            if crop_values.size == 0:
                sample = self._reservoir_sample()
            elif lam <= 0.0:
                sample = self._reservoir_sample()
            elif lam >= 1.0:
                sample = WeightedSample.from_sources([(crop_values, 1.0)])
            else:
                sample = WeightedSample.from_sources([
                    (self._reservoir[:self._n_stored], 1.0 - lam),
                    (crop_values, lam),
                ])
        else:
            sample = self._reservoir_sample()
            self._trained_map = None  # will be set below

        m = build_compander_map(
            sample,
            alpha=self.alpha,
            num_bins=self.num_bins,
            noise_sigma=self.noise_sigma,
            atom_mass_min=self.atom_mass_min,
            atom_guard_scale=self.atom_guard_scale,
            atom_budget_cap=self.atom_budget_cap,
        )
        if crop is None:
            self._trained_map = m
        self._map = m
        self.bin_edges = m.phys

    def _require_map(self) -> PiecewiseMonotoneMap:
        if self._map is None:
            raise RuntimeError(
                "bin edges are not set: call train_bin_edges() or "
                "load_bin_edges() before using the codec")
        return self._map


def _validate_num_bins(num_bins: Any) -> int:
    if isinstance(num_bins, bool) or not isinstance(
            num_bins, (int, np.integer, float, np.floating)):
        raise TypeError(
            f"num_bins must be an integer, got {type(num_bins).__name__}")
    value = float(num_bins)
    if not value.is_integer():
        raise ValueError(f"num_bins must be an integer, got {num_bins!r}")
    n = int(value)
    if n < 1:
        raise ValueError(f"num_bins must be >= 1, got {n}")
    return n
