"""BARRA-C2 loading and cropping: the real-field data interface.

Conventions pinned here (they define the data contract of the tests and any
reuse):

* dataset root: ``$BARRA_C2_ROOT`` (or legacy ``$PFC_BARRA_ROOT``; default
  the read-only BARRA-C2 v1 1hr AUST-04 tree on ``/g/data/ob53``);
* one NetCDF file per variable per month, addressed by :func:`barra_path`;
* a *time step* is an integer index into the file's time axis (0-based);
* fields are decoded to ``np.float32`` (xarray unpacks to float64 — the
  codec's strict float32 contract would otherwise reject them far away
  from the loading site);
* the canonical evaluation crops are 256×256 (the canonical crop size),
  and the *centre* crop matches ``torchvision.CenterCrop`` semantics;
* random crops are reproducible: crop id ``"rand{i}"`` spawns its own
  ``np.random.SeedSequence`` from the global seed, so every crop is
  independently re-derivable regardless of iteration order.

This module imports xarray lazily: the core codec/VAE/pipeline do not
depend on it, so the library stays importable without the NetCDF stack.

Canonical showcase configuration (one representative variable per BARRA-C2
data mode, same time steps as the design study)::

    DEFAULT_PLOT_VARS = {pr: 624, tas: 624, clt: 480, ua850: 624, mrsos: 480}
    TRAIN_STEPS       = (0, 96, 192, 288, 384, 480)   # six hours of Jan 1979
    BARRA_MONTH       = "197901"
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

__all__ = [
    "BARRA_ROOT",
    "CROP_SIZE",
    "DEFAULT_PLOT_VARS",
    "TRAIN_STEPS",
    "BARRA_MONTH",
    "barra_path",
    "open_barra",
    "load_field",
    "timestamp_of",
    "units_of",
    "center_crop_origin",
    "crop_origin",
    "crop_field",
    "random_crop_origins",
    "BarraFieldCache",
]

BARRA_ROOT = Path(os.environ.get(
    "BARRA_C2_ROOT",
    os.environ.get(
        "PFC_BARRA_ROOT",
        "/g/data/ob53/BARRA2/output/reanalysis/AUST-04/BOM/ERA5/historical/"
        "hres/BARRA-C2/v1/1hr"),
))

#: Canonical evaluation crop size (square, %16 for the VAE).
CROP_SIZE: int = 256

# The canonical showcase configuration — one representative variable per
# BARRA-C2 data mode, at fixed time steps.
DEFAULT_PLOT_VARS: dict[str, int] = {
    "pr": 624,      # heavy-tailed precipitation with a big zero mass
    "tas": 624,     # dense, smooth near-surface temperature
    "clt": 480,     # bounded cloud fraction with saturation at 100%
    "ua850": 624,   # signed eastward wind at 850 hPa
    "mrsos": 480,   # land-only soil moisture (64% NaN ocean mask)
}

# Six training hours spread across Jan 1979 (the codec's "climatology").
TRAIN_STEPS: tuple[int, ...] = (0, 96, 192, 288, 384, 480)

BARRA_MONTH: str = "197901"


def barra_path(var: str, month: str, root: Path | str | None = None) -> Path:
    """File path of one BARRA-C2 variable-month file.

    ``month`` is ``YYYYMM``; the file naming of the archive repeats it twice.
    """
    base = Path(root) if root is not None else BARRA_ROOT
    return (base / var / "latest" /
            f"{var}_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1_"
            f"1hr_{month}-{month}.nc")


def open_barra(var: str, month: str, root: Path | str | None = None):
    """Open one variable-month file (lazy; slabs load on demand)."""
    import xarray as xr

    path = barra_path(var, month, root)
    if not path.exists():
        raise FileNotFoundError(f"BARRA-C2 file not found: {path}")
    return xr.open_dataset(path, decode_timedelta=False)


def load_field(ds, var: str, step: int) -> np.ndarray:
    """Decode one time step to the codec's float32 field contract.

    Defect risk mitigated: xarray decodes the packed int32 to float64;
    without the explicit cast the codec's strict float32 ``encode`` would
    raise ``TypeError`` far away from the loading site.
    """
    return np.asarray(ds[var].isel(time=step).values).astype(np.float32)


def timestamp_of(ds, step: int) -> str:
    """Human-readable timestamp of a time step (``YYYY-MM-DD HH:MM``)."""
    return str(ds["time"].values[step])[:16].replace("T", " ")


def units_of(ds, var: str) -> str:
    """The variable's ``units`` attribute (empty string if absent)."""
    return str(ds[var].attrs.get("units", ""))


def center_crop_origin(shape: tuple[int, int], size: int = CROP_SIZE) -> tuple[int, int]:
    """Centre-crop ``(top, left)`` for an ``(H, W)`` field.

    Matches ``torchvision.transforms.CenterCrop``: the crop is left-aligned
    at ``floor((H - size) / 2)``.  Pinning the arithmetic here means the
    field crop is bit-identical to a centre crop of a rendered full-domain
    image.
    """
    h, w = shape
    if size > h or size > w:
        raise ValueError(
            f"crop size {size} exceeds field shape {shape}")
    return (h - size) // 2, (w - size) // 2


def crop_origin(shape: tuple[int, int], crop_id: str, *, seed: int = 0,
                size: int = CROP_SIZE) -> tuple[int, int]:
    """Deterministic ``(top, left)`` for a named crop.

    ``"center"``
        :func:`center_crop_origin` (torchvision CenterCrop semantics).
    ``"rand{i}"``
        Spawns ``SeedSequence(seed, spawn_key=(i,))`` so every random crop
        is independently reproducible — iteration order can never change
        which region a crop id refers to.
    ``"at{top}x{left}"``
        A fixed, explicitly-addressed window (e.g. ``"at609x907"`` for the
        wettest Jan-1979 precipitation window) — data-derived diagnostic
        crops must be nameable in specs.
    """
    h, w = shape
    if size > h or size > w:
        raise ValueError(f"crop size {size} exceeds field shape {shape}")
    if crop_id == "center":
        return (h - size) // 2, (w - size) // 2
    if crop_id.startswith("rand"):
        index = int(crop_id[4:])
        rng = np.random.default_rng(
            np.random.SeedSequence(entropy=seed, spawn_key=(index,)))
        top = int(rng.integers(0, h - size + 1))
        left = int(rng.integers(0, w - size + 1))
        return top, left
    if crop_id.startswith("at") and "x" in crop_id:
        top_s, left_s = crop_id[2:].split("x", 1)
        top, left = int(top_s), int(left_s)
        if top < 0 or left < 0 or top + size > h or left + size > w:
            raise ValueError(
                f"crop id {crop_id!r} does not fit a {size}x{size} window "
                f"in field of shape {shape}")
        return top, left
    raise ValueError(f"unknown crop id {crop_id!r} (expected 'center', "
                     "'rand<i>' or 'at<top>x<left>')")


def crop_field(field: np.ndarray, top: int, left: int,
               size: int = CROP_SIZE) -> np.ndarray:
    """Cut a ``size × size`` window at ``(top, left)`` (a view; callers
    mutate nothing)."""
    h, w = field.shape[-2:]
    if top < 0 or left < 0 or top + size > h or left + size > w:
        raise ValueError(
            f"crop [{top}:{top + size}, {left}:{left + size}] does not fit "
            f"field of shape {field.shape}")
    return field[..., top:top + size, left:left + size]


def random_crop_origins(shape: tuple[int, int], n: int, *, seed: int = 0,
                        size: int = CROP_SIZE) -> list[tuple[int, int]]:
    """The first ``n`` random crop origins (in crop-id order)."""
    return [crop_origin(shape, f"rand{i}", seed=seed, size=size)
            for i in range(n)]


class BarraFieldCache:
    """Load-once cache of open datasets (one handle per variable-month).

    NetCDF handles are cheap to keep and expensive to reopen; the codec's
    climatology training re-reads the same variable-month files many times,
    so the cache keeps one :class:`xarray.Dataset` per key.

    ``root`` overrides :data:`BARRA_ROOT` (e.g. for tests against a fixture
    tree).
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else BARRA_ROOT
        self._datasets: dict[tuple[str, str], object] = {}

    def _dataset(self, var: str, month: str):
        key = (var, month)
        if key not in self._datasets:
            self._datasets[key] = open_barra(var, month, self.root)
        return self._datasets[key]

    def field(self, var: str, month: str, step: int) -> np.ndarray:
        """One full-domain field (float32)."""
        return load_field(self._dataset(var, month), var, step)

    def crop(self, var: str, month: str, step: int, crop_id: str, *,
             seed: int = 0, size: int = CROP_SIZE) -> np.ndarray:
        """One evaluation crop (float32, ``size × size``)."""
        f = self.field(var, month, step)
        top, left = crop_origin(f.shape, crop_id, seed=seed, size=size)
        return crop_field(f, top, left, size)

    def timestamp(self, var: str, month: str, step: int) -> str:
        return timestamp_of(self._dataset(var, month), step)

    def units(self, var: str, month: str) -> str:
        return units_of(self._dataset(var, month), var)

    def close_all(self) -> None:
        for ds in self._datasets.values():
            ds.close()
        self._datasets.clear()
