"""Timestep distributions for Rectified Flow training.

The paper's central empirical finding on timestep sampling: uniform ``t`` is
the baseline, but weighting intermediate timesteps more heavily works
consistently better. Their preferred sampler draws

    u ~ N(mean, std^2),      t = sigmoid(u)

(the "logit-normal" distribution; their strong default is ``mean=0.0,
std=1.0``). Both samplers are first-class abstractions here rather than
being buried inside the loss, so experiments can swap them freely.
"""

from __future__ import annotations

from typing import Callable, Union

import torch

__all__ = [
    "TimeSampler",
    "UniformTimeSampler",
    "LogitNormalTimeSampler",
    "make_time_sampler",
]


class TimeSampler:
    """Base class / protocol for per-sample timestep distributions.

    Subclasses implement ``sample(batch_size) -> t`` with shape ``[B]``,
    values in ``[0, 1]`` (the closed/open details are subclass-specific and
    documented there). Implementations must be stateless w.r.t. the global
    RNG: all stochasticity flows through the caller-provided ``generator``
    when one is given, so training runs are reproducible.
    """

    def sample(
        self,
        batch_size: int,
        *,
        device: Union[str, torch.device, None] = None,
        dtype: torch.dtype = torch.float32,
        generator: Union[torch.Generator, None] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def _check_batch_size(batch_size: int) -> None:
    """Fail fast on invalid batch sizes instead of producing confusing
    downstream shape errors inside the loss."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise TypeError(f"batch_size must be an int, got {type(batch_size).__name__}.")
    if batch_size < 0:
        raise ValueError(f"batch_size must be non-negative, got {batch_size}.")


class UniformTimeSampler(TimeSampler):
    """Original rectified flow timestep sampler: ``t ~ U[0, 1)``.

    ``torch.rand`` yields the half-open interval ``[0, 1)``: ``t = 0`` (pure
    data) is reachable, ``t = 1`` (pure noise) is not. This asymmetry is
    inherited from ``torch.rand`` and documented rather than "fixed", since
    it is measure-zero and does not bias training in practice.
    """

    def sample(
        self,
        batch_size: int,
        *,
        device: Union[str, torch.device, None] = None,
        dtype: torch.dtype = torch.float32,
        generator: Union[torch.Generator, None] = None,
    ) -> torch.Tensor:
        _check_batch_size(batch_size)
        return torch.rand(batch_size, device=device, dtype=dtype, generator=generator)

    def __repr__(self) -> str:
        return "UniformTimeSampler()"


class LogitNormalTimeSampler(TimeSampler):
    """The paper's preferred timestep sampler: ``t = sigmoid(u)``,
    ``u ~ N(mean, std^2)``.

    Concentrates probability mass on intermediate timesteps (the endpoints
    are comparatively easy) while keeping full support on ``(0, 1)``. The
    paper's strong default is ``mean=0.0, std=1.0``.

    Notes:
        * ``std = 0`` is allowed and degenerates to the deterministic
          timestep ``t = sigmoid(mean)`` (useful as a boundary case and for
          debugging specific timesteps).
        * Because sigmoid is bounded, values are *strictly* inside
          ``(0, 1)``; endpoints are reached only in the limit.
    """

    def __init__(self, mean: float = 0.0, std: float = 1.0):
        if not isinstance(std, (int, float)) or isinstance(std, bool):
            raise TypeError(f"std must be a real number, got {type(std).__name__}.")
        if std < 0:
            raise ValueError(f"std must be non-negative, got {std}.")
        if not isinstance(mean, (int, float)) or isinstance(mean, bool):
            raise TypeError(f"mean must be a real number, got {type(mean).__name__}.")
        self.mean = float(mean)
        self.std = float(std)

    def sample(
        self,
        batch_size: int,
        *,
        device: Union[str, torch.device, None] = None,
        dtype: torch.dtype = torch.float32,
        generator: Union[torch.Generator, None] = None,
    ) -> torch.Tensor:
        _check_batch_size(batch_size)
        u = torch.randn(batch_size, device=device, dtype=dtype, generator=generator)
        if self.std != 1.0:  # avoid an unnecessary multiply in the common case
            u = u * self.std
        if self.mean != 0.0:
            u = u + self.mean
        return torch.sigmoid(u)

    def __repr__(self) -> str:
        return f"LogitNormalTimeSampler(mean={self.mean}, std={self.std})"


#: Registry used by :func:`make_time_sampler`.
_REGISTRY: dict[str, Callable[..., TimeSampler]] = {
    "uniform": UniformTimeSampler,
    "logit_normal": LogitNormalTimeSampler,
}


def make_time_sampler(name: str, **kwargs) -> TimeSampler:
    """Construct a time sampler by name (config-file friendly).

    Args:
        name: ``"uniform"`` or ``"logit_normal"``.
        **kwargs: forwarded to the sampler constructor (e.g. ``mean``,
            ``std`` for the logit-normal sampler).

    Raises:
        ValueError: for unknown names (typo-proofing experiment configs).
    """
    try:
        cls = _REGISTRY[name]
    except KeyError:
        valid = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown time sampler {name!r}. Valid choices: {valid}.") from None
    return cls(**kwargs)
