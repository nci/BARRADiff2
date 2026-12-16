"""ODE solvers for rectified flow sampling.

At inference the trained network defines the ODE

    dx/dt = v(x, t)

and generation integrates it *backwards* along the paper's convention:
``t = 1`` is pure noise, ``t = 0`` is data, so the default schedule runs
from ``t_start = 1`` down to ``t_end = 0`` (negative ``dt``).

Two discretisations are provided:

* **Euler** (1st order, one model evaluation per step) — the solver the
  paper itself uses for sampling;
* **Heun** (2nd order, two evaluations per step) — the trapezoidal
  predictor-corrector, substantially more accurate per step for curved
  velocity fields, at 2x the compute.

Design notes borrowed from production scheduler implementations (studied
for ideas, no code or imports): the timestep grid always *includes both
endpoints* (a trailing zero/noise-level entry), low-precision inputs are
integrated in float32 and cast back at the end, and an SD3-style
resolution *shift* of the interior timesteps is supported.

A model is any callable ``v = model(x, t, **context)`` with
``v.shape == x.shape``; ``t`` is passed as a ``[B]`` tensor.
"""

from __future__ import annotations

import abc
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch

from .utils import batch_time, check_floating

__all__ = ["Solver", "EulerSolver", "HeunSolver", "shift_timesteps"]

#: dtypes too imprecise to integrate in directly; upcast to float32 first.
_LOW_PRECISION = (torch.float16, torch.bfloat16)


def shift_timesteps(t: torch.Tensor, shift: float) -> torch.Tensor:
    """Apply the SD3-style timestep shift ``t' = s*t / (1 + (s-1) t)``.

    Fixes the endpoints (``0 -> 0``, ``1 -> 1``) and moves interior steps
    toward larger t (more noise) for ``shift > 1``. This re-weights where
    the solver spends its steps without changing the ODE.

    Raises:
        ValueError: if ``shift`` is not a positive real.
    """
    if not isinstance(shift, (int, float)) or isinstance(shift, bool) or shift <= 0:
        raise ValueError(f"shift must be a positive real number, got {shift!r}.")
    return shift * t / (1.0 + (shift - 1.0) * t)


class Solver(abc.ABC):
    """Base class for ODE solvers over the rectified flow time interval.

    Args:
        num_steps: number of solver updates (>= 1); the timestep grid has
            ``num_steps + 1`` points including both endpoints.
        t_start: integration start time (default ``1.0`` = noise side).
        t_end: integration end time (default ``0.0`` = data side).
        timesteps: optional explicit grid (1-D, strictly monotone, at least
            two points, in the desired integration direction). Overrides
            ``num_steps``/``t_start``/``t_end``/``shift``.
        shift: SD3-style shift applied to the interior of the default grid
            (no effect when ``timesteps`` is given). Must be positive;
            ``1.0`` is the identity.
    """

    #: Integration order of the local update rule (1 for Euler, 2 for Heun).
    order: int

    def __init__(
        self,
        num_steps: int = 28,
        t_start: float = 1.0,
        t_end: float = 0.0,
        timesteps: Optional[Union[Sequence[float], torch.Tensor]] = None,
        shift: float = 1.0,
    ):
        if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
            raise ValueError(f"num_steps must be a positive integer, got {num_steps!r}.")
        if t_start == t_end:
            raise ValueError(
                f"t_start and t_end must differ, got both = {t_start}."
            )
        if (
            not isinstance(shift, (int, float))
            or isinstance(shift, bool)
            or shift <= 0
        ):
            raise ValueError(f"shift must be a positive real number, got {shift!r}.")
        if timesteps is not None:
            if not torch.is_tensor(timesteps):
                timesteps = torch.as_tensor(timesteps, dtype=torch.float64)
            if timesteps.ndim != 1 or timesteps.numel() < 2:
                raise ValueError(
                    "timesteps must be a 1-D tensor/sequence with at least "
                    f"two points, got shape {tuple(timesteps.shape)}."
                )
            timesteps = timesteps.to(torch.float64)
            diffs = timesteps.diff()
            if not bool((diffs > 0).all() or (diffs < 0).all()):
                raise ValueError(
                    "timesteps must be strictly monotone (descending for "
                    f"noise->data generation); got {timesteps.tolist()}."
                )
        self.num_steps = num_steps
        self.t_start = float(t_start)
        self.t_end = float(t_end)
        self._custom_timesteps = timesteps
        self.shift = shift
        self._nfe = 0

    # ------------------------------------------------------------------ #
    # Schedule construction
    # ------------------------------------------------------------------ #

    def make_timesteps(
        self,
        device: Union[str, torch.device, None] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Build the timestep grid, endpoints included.

        The grid is ``num_steps + 1`` points from ``t_start`` to ``t_end``
        (descending for the default 1 -> 0 generation direction), with the
        SD3 ``shift`` applied to the interior points when a default grid is
        used (custom grids are taken verbatim).
        """
        if self._custom_timesteps is not None:
            return self._custom_timesteps.to(device=device, dtype=dtype)
        if not isinstance(self.shift, (int, float)) or isinstance(self.shift, bool) or self.shift <= 0:
            raise ValueError(f"shift must be a positive real number, got {self.shift!r}.")
        ts = torch.linspace(
            self.t_start, self.t_end, self.num_steps + 1, device=device, dtype=torch.float64
        )
        if self.shift != 1.0:
            ts = shift_timesteps(ts, float(self.shift))
        return ts.to(dtype)

    # ------------------------------------------------------------------ #
    # Model evaluation plumbing
    # ------------------------------------------------------------------ #

    @property
    def nfe(self) -> int:
        """Number of forward evaluations of the model since the last
        :meth:`sample` call (or since construction). Heun uses twice as
        many as Euler at equal step counts - the accuracy/compute knob."""
        return self._nfe

    def _evaluate(
        self,
        model: Callable[..., torch.Tensor],
        x: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: Mapping[str, Any],
    ) -> torch.Tensor:
        """Call the model once, validating the velocity contract."""
        t_batch = batch_time(t, x.shape[0])
        v = model(x, t_batch.to(x.device), **dict(model_kwargs))
        if not torch.is_tensor(v):
            raise TypeError(
                f"model must return a torch.Tensor, got {type(v).__name__}."
            )
        if v.shape != x.shape:
            raise ValueError(
                f"model returned shape {tuple(v.shape)} but the velocity "
                f"contract requires the input shape {tuple(x.shape)}."
            )
        if v.dtype != x.dtype:
            v = v.to(x.dtype)
        self._nfe += 1
        return v

    # ------------------------------------------------------------------ #
    # One-step update rules
    # ------------------------------------------------------------------ #

    @abc.abstractmethod
    def step(
        self,
        model: Callable[..., torch.Tensor],
        x: torch.Tensor,
        t: torch.Tensor,
        t_next: torch.Tensor,
        model_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> torch.Tensor:
        """Advance the state from time ``t`` to time ``t_next``.

        Low-level primitive for callers driving their own loop (custom
        logging, in-place pipelines, partially cached corrector terms).
        """

    # ------------------------------------------------------------------ #
    # High-level sampling
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def sample(
        self,
        model: Callable[..., torch.Tensor],
        x: Optional[torch.Tensor] = None,
        shape: Optional[Sequence[int]] = None,
        *,
        model_kwargs: Optional[Mapping[str, Any]] = None,
        generator: Optional[torch.Generator] = None,
        device: Union[str, torch.device, None] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Integrate the ODE over the configured schedule.

        Args:
            model: velocity callable ``model(x, t, **model_kwargs)``.
            x: initial state (e.g. a latent to denoise from ``t_start``).
                Mutually exclusive with ``shape``.
            shape: batch shape for the initial state; filled with
                ``N(0, I)`` noise (the standard generation start at
                ``t = 1``).
            model_kwargs: conditioning forwarded verbatim to the model.
            generator: seeded generator for the noise draw (reproducibility
                contract mirrors the training side).
            device: device for the created noise (with ``shape`` only).
            dtype: dtype for the created noise (with ``shape`` only).

        Returns:
            The state at ``t_end`` (or the end of the custom grid), in the
            dtype of the initial state.

        Raises:
            ValueError: if not exactly one of ``x``/``shape`` is given, or
                the model violates the velocity contract.
        """
        if (x is None) == (shape is None):
            raise ValueError(
                "Provide exactly one of x (initial state) or shape (create "
                "initial noise)."
            )
        model_kwargs = dict(model_kwargs or {})

        if x is None:
            x = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        else:
            check_floating(x, "x")
        self._nfe = 0

        original_dtype = x.dtype
        # Integrate low-precision states in float32 (mirrors the float32
        # upcast of reference schedulers) and cast back at the end.
        compute_dtype = torch.float32 if original_dtype in _LOW_PRECISION else original_dtype
        x = x.to(compute_dtype)

        ts = self.make_timesteps(device=x.device, dtype=compute_dtype)
        for i in range(ts.numel() - 1):
            x = self.step(model, x, ts[i], ts[i + 1], model_kwargs)

        return x.to(original_dtype)


class EulerSolver(Solver):
    """First-order explicit Euler: ``x_next = x + dt * v(x, t)``.

    The paper's sampling solver (they evaluate 5/10/25/50-step Euler).
    Exact for constant velocity fields regardless of step count.
    """

    order = 1

    def step(
        self,
        model: Callable[..., torch.Tensor],
        x: torch.Tensor,
        t: torch.Tensor,
        t_next: torch.Tensor,
        model_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> torch.Tensor:
        model_kwargs = dict(model_kwargs or {})
        v = self._evaluate(model, x, t, model_kwargs)
        # dt < 0 when integrating from noise (t=1) toward data (t=0).
        return x + (t_next - t).to(x.dtype) * v


class HeunSolver(Solver):
    """Second-order Heun (trapezoidal predictor-corrector).

    .. math::

        \\hat{x} = x + dt \\, v(x, t)
        x_{next} = x + \\tfrac{dt}{2} \\big(v(x, t) + v(\\hat{x}, t_{next})\\big)

    Two model evaluations per step; exact for both constant fields and
    fields linear in t. On curved fields the truncation error is
    ``O(dt^2)`` globally versus Euler's ``O(dt)``.
    """

    order = 2

    def step(
        self,
        model: Callable[..., torch.Tensor],
        x: torch.Tensor,
        t: torch.Tensor,
        t_next: torch.Tensor,
        model_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> torch.Tensor:
        model_kwargs = dict(model_kwargs or {})
        dt = (t_next - t).to(x.dtype)
        v1 = self._evaluate(model, x, t, model_kwargs)
        x_pred = x + dt * v1
        v2 = self._evaluate(model, x_pred, t_next, model_kwargs)
        return x + 0.5 * dt * (v1 + v2)
