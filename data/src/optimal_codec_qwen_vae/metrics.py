"""NaN-aware error metrics.

Physical fields carry fill values as NaN (e.g. BARRA-C2 land/ocean masks:
soil moisture is 64% NaN, 850 hPa wind ~0.4%).  Any metric that ignores NaNs
silently, or (worse) lets ``np.nanmean`` swallow them and return a number
computed from the wrong pixel set, would mis-score exactly the masked
variables this pipeline serves.  These helpers make the valid-pixel contract
explicit and fail loudly when a comparison has no overlap at all.
"""

from __future__ import annotations

import numpy as np

__all__ = ["valid_mask", "mae", "masked_mae"]


def valid_mask(*arrays: np.ndarray) -> np.ndarray:
    """Boolean mask of positions finite in *all* given arrays."""
    mask = np.isfinite(np.asarray(arrays[0]))
    for a in arrays[1:]:
        mask &= np.isfinite(np.asarray(a))
    return mask


def mae(a: np.ndarray, b: np.ndarray, *, min_valid: int = 1) -> float:
    """Mean absolute error over positions finite in both arrays.

    Parameters
    ----------
    a, b:
        Arrays of the same shape (any dtype castable to float64).
    min_valid:
        Minimum number of valid (finite-in-both) positions required.
        With fewer, the MAE would be computed from a sample too small to
        mean anything — raise instead of returning a garbage number.

    Raises
    ------
    ValueError
        If shapes differ or fewer than ``min_valid`` positions are valid
        in both arrays.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    mask = valid_mask(a, b)
    n_valid = int(np.count_nonzero(mask))
    if n_valid < min_valid:
        raise ValueError(
            f"mae: only {n_valid} valid positions (need >= {min_valid}); "
            "the comparison would be meaningless")
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(diff[mask].mean())


def masked_mae(a: np.ndarray, b: np.ndarray, mask: np.ndarray,
               *, min_valid: int = 1) -> float:
    """MAE restricted to a caller-supplied boolean mask (AND-ed with
    finiteness of both arrays).

    Use this when the valid set must be *fixed* by the caller — e.g. "score
    only where the source field is finite", so that a codec which happens to
    propagate NaNs differently cannot change which pixels are scored
    (the source-fixed-mask convention of the pipeline).
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.shape != np.asarray(mask).shape:
        raise ValueError(
            f"shape mismatch: {a.shape} vs {b.shape} vs mask {np.asarray(mask).shape}")
    full = np.asarray(mask, dtype=bool) & valid_mask(a, b)
    n_valid = int(np.count_nonzero(full))
    if n_valid < min_valid:
        raise ValueError(
            f"masked_mae: only {n_valid} valid positions (need >= {min_valid})")
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(diff[full].mean())
