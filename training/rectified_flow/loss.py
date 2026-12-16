"""Rectified Flow training objective: simulation-free conditional flow
matching on the linear path.

Training is *four operations, not one function*:

    1. sample timesteps        t ~ p(t)
    2. sample noise            eps ~ N(0, I)
    3. construct the path      x_t = (1 - t) x0 + t eps
    4. construct the target    v* = eps - x0
    5. regress                 L = || model(x_t, t, **c) - v* ||^2

This module owns all five and deliberately does *not* own the optimizer or
the backward pass. Two API levels are exposed:

* ``prepare_training_sample(x0)`` returns ``(x_t, t, target, eps)`` so
  callers with custom MM-DiTs, distributed setups, gradient checkpointing,
  etc. keep full control of the model call;
* ``FlowMatchingLoss.forward(model, x0, ...)`` runs the whole procedure and
  returns the scalar (or unreduced) MSE for the common case
  ``loss.backward(); optimizer.step()``.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, NamedTuple, Optional, Union

import torch
from torch import nn

from .path import LinearPath
from .time_sampling import LogitNormalTimeSampler, TimeSampler
from .utils import check_floating, check_time_in_unit_interval

__all__ = ["FlowMatchingLoss", "TrainingSample"]

_REDUCTIONS = ("mean", "sum", "none")


class TrainingSample(NamedTuple):
    """Everything a training step needs, and everything a test needs to
    verify it. ``eps`` and ``x0`` are exposed so callers can recompute the
    path, apply regularisation, or re-derive targets without re-sampling.
    """

    xt: torch.Tensor       # noisy input to the model, shape/dtype of x0
    t: torch.Tensor        # per-sample timesteps, shape [B]
    target: torch.Tensor   # exact conditional velocity, eps - x0
    eps: torch.Tensor      # the noise actually used (for reproducibility)
    x0: torch.Tensor       # the data actually used


class FlowMatchingLoss(nn.Module):
    """Velocity-matching loss on the rectified linear path.

    Args:
        time_sampler: timestep distribution. Defaults to the paper's
            preferred ``LogitNormalTimeSampler(mean=0.0, std=1.0)``; pass
            ``UniformTimeSampler()`` for the minimal/original variant.
        reduction: ``"mean"`` (default), ``"sum"`` or ``"none"`` (elementwise
            squared error, same shape as the prediction).
        path: probability path; defaults to :class:`LinearPath`. Injected so
            tests can substitute (and so the dependency is explicit) rather
            than subclassed.

    Shape contract (a model is *any* callable satisfying it)::

        v = model(x_t, t, **context)     # x_t [B, ...], t [B]
        v.shape == x_t.shape

    The loss itself is dtype-preserving: work in the dtype of ``x0``.
    """

    def __init__(
        self,
        time_sampler: Optional[TimeSampler] = None,
        reduction: str = "mean",
        path: Optional[LinearPath] = None,
    ):
        super().__init__()
        if reduction not in _REDUCTIONS:
            raise ValueError(
                f"reduction must be one of {_REDUCTIONS}, got {reduction!r}."
            )
        if time_sampler is not None and not callable(getattr(time_sampler, "sample", None)):
            raise TypeError(
                "time_sampler must provide sample(batch_size, ...) "
                f"(got {type(time_sampler).__name__})."
            )
        self.time_sampler: TimeSampler = time_sampler or LogitNormalTimeSampler()
        self.reduction = reduction
        self.path = path if path is not None else LinearPath()

    def sample_noise(self, x0: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Draw ``eps ~ N(0, I)`` matching ``x0``'s shape/dtype/device.

        Uses an explicit ``torch.randn`` (not ``randn_like``) because
        ``randn_like`` does not accept a ``generator`` and we refuse to touch
        the global RNG.
        """
        check_floating(x0, "x0")
        return torch.randn(
            x0.shape, device=x0.device, dtype=x0.dtype, generator=generator
        )

    def sample_time(
        self,
        x0: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Draw per-sample timesteps on ``x0``'s device and dtype."""
        check_floating(x0, "x0")
        return self.time_sampler.sample(
            x0.shape[0], device=x0.device, dtype=x0.dtype, generator=generator
        )

    def prepare_training_sample(
        self,
        x0: torch.Tensor,
        *,
        eps: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> TrainingSample:
        """Build one (x_t, t, target) training tuple.

        Args:
            x0: data batch ``[B, ...]`` (any trailing layout).
            eps: optional externally-provided noise (exact shape/dtype).
                When given, the same generator is *not* consumed for noise.
            t: optional externally-provided timesteps ``[B]`` in ``[0, 1]``
                (used by tests and by fixed-timestep diagnostics).
            generator: optional seeded generator for both noise and time
                draws (noise first, then time — deterministic order).

        Returns:
            :class:`TrainingSample` with ``xt``, ``t``, ``target``, ``eps``
            and ``x0``.

        Raises:
            ValueError: for non-floating ``x0``, mismatched ``eps``, or
                out-of-range/mis-batched ``t``.
        """
        check_floating(x0, "x0")
        if eps is None:
            eps = self.sample_noise(x0, generator)
        else:
            check_floating(eps, "eps")
            if eps.shape != x0.shape:
                raise ValueError(
                    f"eps shape {tuple(eps.shape)} must match x0 shape "
                    f"{tuple(x0.shape)}."
                )
            if eps.dtype != x0.dtype or eps.device != x0.device:
                raise ValueError(
                    "eps must match x0 in dtype and device "
                    f"(got {eps.dtype}/{eps.device} vs {x0.dtype}/{x0.device})."
                )
        if t is None:
            t = self.sample_time(x0, generator)
        else:
            if not torch.is_tensor(t):
                t = torch.as_tensor(t, device=x0.device, dtype=x0.dtype)
            if t.ndim != 1 or t.shape[0] not in (x0.shape[0], 1):
                raise ValueError(
                    f"t must be 1-D with batch size {x0.shape[0]} (or 1), "
                    f"got shape {tuple(t.shape)}."
                )
            check_time_in_unit_interval(t)

        xt = self.path.interpolate(x0, eps, t)
        target = self.path.velocity_target(x0, eps)
        return TrainingSample(xt=xt, t=t, target=target, eps=eps, x0=x0)

    def loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Squared error between prediction and target under ``reduction``.

        Raises:
            ValueError: if shapes or dtypes disagree — a model emitting a
                subtly wrong shape (e.g. missing a trailing dim) would
                otherwise broadcast into a *valid-looking* loss.
        """
        check_floating(pred, "pred")
        check_floating(target, "target")
        if pred.shape != target.shape:
            raise ValueError(
                f"pred shape {tuple(pred.shape)} must match target shape "
                f"{tuple(target.shape)}; a velocity model must reproduce the "
                "input layout exactly."
            )
        se = (pred - target).square()
        if self.reduction == "mean":
            return se.mean()
        if self.reduction == "sum":
            return se.sum()
        return se  # "none": elementwise squared error

    def forward(
        self,
        model: Callable[..., torch.Tensor],
        x0: torch.Tensor,
        *,
        model_kwargs: Optional[Mapping[str, Any]] = None,
        eps: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Full training-step loss: prepare sample, call model, regress.

        Args:
            model: callable ``model(x_t, t, **model_kwargs) -> v`` with
                ``v.shape == x_t.shape``.
            x0: data batch ``[B, ...]``.
            model_kwargs: arbitrary conditioning (text embeddings, class
                labels, ...) forwarded verbatim — the loss never inspects
                them.
            eps, t, generator: as in :meth:`prepare_training_sample`.

        Returns:
            The reduced (or elementwise, for ``reduction="none"``) squared
            error.
        """
        sample = self.prepare_training_sample(x0, eps=eps, t=t, generator=generator)
        pred = model(sample.xt, sample.t, **(model_kwargs or {}))
        return self.loss(pred, sample.target)

    def extra_repr(self) -> str:
        return (
            f"time_sampler={self.time_sampler!r}, reduction={self.reduction!r}"
        )
