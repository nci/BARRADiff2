"""The :class:`RectifiedFlow` facade: one object composing the whole
algorithm.

Rectified flow, reduced to its irreducible core::

    # TRAIN                                  # INFERENCE
    t      = rf.sample_time(x0)              x = rf.sample(model, shape, num_steps=N)
    eps    = rf.sample_noise(x0)             # integrates dx/dt = v(x, t)
    xt     = rf.interpolate(x0, eps, t)      # from t = 1 (noise) to t = 0 (data)
    target = rf.velocity_target(x0, eps)
    loss   = rf.loss(model(xt, t), target)

The facade is a thin composition - every piece of mathematics lives in
exactly one focused module (path, time sampling, loss, solver) and the
facade only wires them together, so it can never drift from the pieces.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch

from .loss import FlowMatchingLoss, TrainingSample
from .path import LinearPath
from .solver import EulerSolver, HeunSolver, Solver
from .time_sampling import LogitNormalTimeSampler, TimeSampler

__all__ = ["RectifiedFlow"]

#: Name -> solver class registry for config-driven construction.
_SOLVER_REGISTRY: dict[str, type[Solver]] = {
    "euler": EulerSolver,
    "heun": HeunSolver,
}


class RectifiedFlow:
    """Model-agnostic rectified flow: path + timestep distribution +
    training loss + ODE sampler.

    The object knows nothing about *what* the tensors are (images, VAE
    latents, tokens, audio, embeddings); it only knows the velocity-model
    contract ``v = model(x_t, t, **context)`` with ``v.shape == x_t.shape``.

    Args:
        time_sampler: timestep distribution for training (default: the
            paper-preferred logit-normal(0, 1)).
        reduction: loss reduction (``"mean"``, ``"sum"``, ``"none"``).
        path: probability path (default: :class:`LinearPath`).
        solver: default sampler: a :class:`Solver` instance, or a name
            (``"euler"`` / ``"heun"``) resolved per :meth:`sample` call, or
            ``None`` to default to Euler.
    """

    def __init__(
        self,
        time_sampler: Optional[TimeSampler] = None,
        reduction: str = "mean",
        path: Optional[LinearPath] = None,
        solver: Union[Solver, str, None] = None,
    ):
        self._loss_fn = FlowMatchingLoss(
            time_sampler=time_sampler, reduction=reduction, path=path
        )
        if solver is not None and not isinstance(solver, (Solver, str)):
            raise TypeError(
                "solver must be a Solver instance, a name ('euler'/'heun') "
                f"or None, got {type(solver).__name__}."
            )
        self.solver = solver

    # -- delegated configuration ------------------------------------- #

    @property
    def time_sampler(self) -> TimeSampler:
        return self._loss_fn.time_sampler

    @property
    def reduction(self) -> str:
        return self._loss_fn.reduction

    @property
    def path(self) -> LinearPath:
        return self._loss_fn.path

    def __repr__(self) -> str:
        return (
            f"RectifiedFlow(time_sampler={self.time_sampler!r}, "
            f"reduction={self.reduction!r}, solver={self.solver!r})"
        )

    # -- training side ------------------------------------------------ #

    def interpolate(self, x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """``x_t = (1 - t) x0 + t eps`` (data at t=0, noise at t=1)."""
        return self.path.interpolate(x0, eps, t)

    def velocity_target(self, x0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Exact conditional velocity ``v_target = eps - x0``."""
        return self.path.velocity_target(x0, eps)

    def sample_noise(
        self, x0: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """``eps ~ N(0, I)`` matching ``x0`` (explicit generator)."""
        return self._loss_fn.sample_noise(x0, generator)

    def sample_time(
        self, x0: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """``t ~ p(t)`` per batch element, on ``x0``'s device/dtype."""
        return self._loss_fn.sample_time(x0, generator)

    def training_sample(
        self,
        x0: torch.Tensor,
        *,
        eps: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> TrainingSample:
        """Build ``(xt, t, target, eps, x0)`` for one training step."""
        return self._loss_fn.prepare_training_sample(x0, eps=eps, t=t, generator=generator)

    def training_loss(
        self,
        model: Callable[..., torch.Tensor],
        x0: torch.Tensor,
        *,
        model_kwargs: Optional[Mapping[str, Any]] = None,
        eps: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Full training loss: prepare sample, call model, regress.

        Equivalent to ``rf.loss(model(*rf.training_sample(...)[:2], **c),
        target)`` but sampling noise/time exactly once.
        """
        return self._loss_fn(model, x0, model_kwargs=model_kwargs, eps=eps, t=t, generator=generator)

    def loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Velocity MSE under the configured reduction."""
        return self._loss_fn.loss(pred, target)

    # -- inference side ----------------------------------------------- #

    def _resolve_solver(
        self, solver: Union[Solver, str, None], num_steps: int
    ) -> Solver:
        choice = solver if solver is not None else self.solver
        if choice is None:
            choice = "euler"
        if isinstance(choice, str):
            try:
                cls = _SOLVER_REGISTRY[choice]
            except KeyError:
                valid = ", ".join(sorted(_SOLVER_REGISTRY))
                raise ValueError(
                    f"Unknown solver {choice!r}. Valid choices: {valid}."
                ) from None
            return cls(num_steps=num_steps)
        if not isinstance(choice, Solver):
            raise TypeError(
                "solver must be a Solver instance, a name ('euler'/'heun') "
                f"or None, got {type(choice).__name__}."
            )
        return choice  # preconfigured instance; its own schedule wins

    def sample(
        self,
        model: Callable[..., torch.Tensor],
        x: Optional[torch.Tensor] = None,
        shape: Optional[Sequence[int]] = None,
        *,
        num_steps: int = 28,
        solver: Union[Solver, str, None] = None,
        model_kwargs: Optional[Mapping[str, Any]] = None,
        generator: Optional[torch.Generator] = None,
        device: Union[str, torch.device, None] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Generate by integrating ``dx/dt = v(x, t)`` from t=1 to t=0.

        Args:
            model: velocity callable ``model(x, t, **model_kwargs)``.
            x: initial state (integrate from the start of its schedule);
                mutually exclusive with ``shape``.
            shape: batch shape; initial state drawn as ``N(0, I)`` noise -
                the standard generation start at ``t = 1``.
            num_steps: solver steps when the solver is built from a name
                (ignored when a :class:`Solver` instance is used).
            solver: per-call override: a :class:`Solver` instance or a name
                (``"euler"`` / ``"heun"``); falls back to the construction
                default, then to Euler.
            model_kwargs: conditioning forwarded verbatim.
            generator: seeded generator for the initial noise draw.
            device, dtype: for noise created from ``shape``.

        Returns:
            The state at the end of the schedule (``t = 0`` side).
        """
        resolved = self._resolve_solver(solver, num_steps)
        return resolved.sample(
            model,
            x=x,
            shape=shape,
            model_kwargs=model_kwargs,
            generator=generator,
            device=device,
            dtype=dtype,
        )
