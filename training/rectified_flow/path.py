"""Linear probability path for Rectified Flow.

Rectified Flow (as formulated in "Scaling Rectified Flow Transformers for
High-Resolution Image Synthesis") couples data ``x0`` and Gaussian noise
``eps`` through the *straight* interpolation

    x_t = (1 - t) * x0 + t * eps,        t in [0, 1]

with the convention

    t = 0  ->  x_t = x0   (pure data)
    t = 1  ->  x_t = eps  (pure noise)

Differentiating the path in time gives the constant conditional velocity

    v_target = eps - x0

which is the regression target of the (simulation-free) conditional flow
matching objective, and the right-hand side of the ODE integrated at
inference time. Keeping the convention *data at t=0, noise at t=1* is
essential: inverting it silently flips the direction of generation.

This module owns path construction only. It is deliberately independent of
models, losses, samplers and solvers.
"""

from __future__ import annotations

import torch

from .utils import broadcast_time, check_floating, check_time_in_unit_interval

__all__ = ["LinearPath"]


class LinearPath:
    """The straight probability path of Rectified Flow.

    The class is stateless and cheap; it exists as the single place where the
    ``(x0, eps, t) -> x_t`` and ``(x0, eps) -> v_target`` contracts live, so
    training-target construction and any external diagnostics share exactly
    one implementation of the path.
    """

    #: Inclusive bounds of the time variable (the path is only defined here).
    t_min: float = 0.0
    t_max: float = 1.0

    def interpolate(self, x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Construct points on the straight path ``x_t = (1-t) x0 + t eps``.

        Args:
            x0: data tensor of shape ``[B, ...]`` (any trailing layout:
                channels, image dims, tokens, ...).
            eps: Gaussian noise, same shape and dtype as ``x0``.
            t: per-sample timesteps of shape ``[B]``, or a scalar / 0-dim
                tensor shared by the whole batch. Must lie in ``[0, 1]``.

        Returns:
            ``x_t`` with the same shape and dtype as ``x0``.

        Raises:
            ValueError: if inputs are not floating point, ``eps`` does not
                match ``x0``, or ``t`` is outside ``[0, 1]`` or not
                batch-compatible.
        """
        check_floating(x0, "x0")
        check_floating(eps, "eps")
        if x0.shape != eps.shape:
            raise ValueError(
                f"eps shape {tuple(eps.shape)} must match x0 shape {tuple(x0.shape)}."
            )
        if x0.dtype != eps.dtype:
            raise ValueError(
                f"eps dtype {eps.dtype} must match x0 dtype {x0.dtype}."
            )
        check_time_in_unit_interval(t)
        tb = broadcast_time(t, x0)
        return (1.0 - tb) * x0 + tb * eps

    def velocity_target(self, x0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Exact conditional velocity ``v_target = eps - x0``.

        Constant along the path (independent of ``t``): the whole point of
        the rectified linear interpolation.

        Raises:
            ValueError: if inputs are not floating point or shapes/dtypes
                disagree.
        """
        check_floating(x0, "x0")
        check_floating(eps, "eps")
        if x0.shape != eps.shape:
            raise ValueError(
                f"eps shape {tuple(eps.shape)} must match x0 shape {tuple(x0.shape)}."
            )
        if x0.dtype != eps.dtype:
            raise ValueError(
                f"eps dtype {eps.dtype} must match x0 dtype {x0.dtype}."
            )
        return eps - x0
