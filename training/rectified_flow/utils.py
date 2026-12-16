"""Shared low-level helpers: time broadcasting and tensor validation.

These helpers exist so that every module (path construction, loss, solvers)
applies *identical* broadcasting and validation semantics. Divergent
conventions between training-side and inference-side code are a classic
rectified-flow bug source (e.g. per-sample vs per-element timesteps).
"""

from __future__ import annotations

import torch

#: Floating point dtypes that may be safely used for data / time tensors.
_FLOAT_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16)


def broadcast_time(t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape a per-sample time tensor so it broadcasts over trailing dims.

    Rectified flow uses *one timestep per batch element*. ``t`` has shape
    ``[B]`` (or is a scalar / 0-dim tensor) while data ``like`` has shape
    ``[B, ...]``. This returns ``t`` reshaped to ``[B, 1, ..., 1]`` so that

        xt = (1 - t) * x0 + t * eps

    mixes each batch element with its own timestep only.

    Args:
        t: scalar tensor, python float, or tensor of shape ``[B]`` / ``[1]``.
        like: data tensor whose leading dimension is the batch size.

    Returns:
        A tensor broadcastable against ``like``.

    Raises:
        ValueError: if ``t`` is not 0-/1-dimensional or its batch size is
            incompatible with ``like``.
    """
    if not torch.is_tensor(t):
        t = torch.as_tensor(t, device=like.device, dtype=like.dtype)
    if t.ndim == 0:
        return t.to(like.dtype)
    if t.ndim > 1:
        raise ValueError(
            f"Time tensor must be 0-dim or 1-dim, got shape {tuple(t.shape)}. "
            "Rectified flow uses one timestep per batch element."
        )
    if t.shape[0] not in (like.shape[0], 1):
        raise ValueError(
            f"Time batch size {t.shape[0]} is incompatible with data batch size "
            f"{like.shape[0]}."
        )
    # (B,) -> (B, 1, ..., 1): broadcast over all non-batch dimensions.
    return t.reshape(t.shape[0], *([1] * (like.ndim - 1))).to(like.dtype)


def check_floating(x: torch.Tensor, name: str) -> None:
    """Validate that ``x`` is a floating point tensor with a batch dim.

    Raises:
        ValueError: if ``x`` is not floating point (integer data silently
            produces integer division / wrong-path arithmetic downstream) or
            has no leading batch dimension (0-dim input has no batch axis, so
            per-sample timesteps are undefined).
    """
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}.")
    if x.dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"{name} must be a floating point tensor, got dtype {x.dtype}. "
            "Data, noise and model outputs must be float32/float64/float16/bfloat16."
        )
    if x.ndim == 0:
        raise ValueError(
            f"{name} must have a leading batch dimension, got a 0-dim tensor. "
            "Wrap single samples with an explicit batch dimension of size 1."
        )


def check_time_in_unit_interval(t: torch.Tensor, name: str = "t") -> None:
    """Validate that all elements of ``t`` lie in the closed interval [0, 1].

    Raises:
        ValueError: if any element falls outside [0, 1]. Out-of-range timesteps
            silently extrapolate the probability path outside the data<->noise
            segment, which invalidates both the training target and sampling.
    """
    if t.numel() == 0:
        return
    tmin = float(t.min())
    tmax = float(t.max())
    if tmin < 0.0 or tmax > 1.0:
        raise ValueError(
            f"{name} must lie in the closed interval [0, 1], "
            f"found values in [{tmin}, {tmax}]."
        )


def batch_time(t: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Expand a scalar time to a ``[batch_size]`` tensor, or validate a 1-D one.

    Solvers evaluate the model once per (step, batch) with a shared timestep;
    this normalises both scalar and pre-batched time inputs to shape ``[B]``.
    """
    if t.ndim == 0:
        return t.reshape(1).expand(batch_size)
    if t.ndim == 1:
        if t.shape[0] not in (batch_size, 1):
            raise ValueError(
                f"Time batch size {t.shape[0]} is incompatible with data batch "
                f"size {batch_size}."
            )
        return t.expand(batch_size) if t.shape[0] == 1 else t
    raise ValueError(f"Step time must be 0-dim or 1-dim, got shape {tuple(t.shape)}.")
