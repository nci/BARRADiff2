"""rectified_flow: a minimal, self-contained Rectified Flow library.

Rectified Flow = linear path construction + timestep distribution +
velocity-matching training loss + ODE sampling. Everything else (models,
optimizers, data pipelines, conditioning) is a *consumer* of this library.

Conventions (fixed by the underlying formulation):

* ``t = 0`` is pure data ``x0``, ``t = 1`` is pure noise ``eps``.
* Training target: ``v_target = eps - x0``.
* Inference integrates the ODE ``dx/dt = v(x, t)`` backwards, from ``t = 1``
  (noise) to ``t = 0`` (data).
* A velocity model is any callable ``v = model(x_t, t, **context)`` mapping
  ``x_t [B, ...]`` and ``t [B]`` to a tensor of the same shape as ``x_t``.
"""

from __future__ import annotations

from .loss import FlowMatchingLoss, TrainingSample
from .path import LinearPath
from .rectified_flow import RectifiedFlow
from .solver import EulerSolver, HeunSolver, Solver, shift_timesteps
from .time_sampling import (
    LogitNormalTimeSampler,
    TimeSampler,
    UniformTimeSampler,
    make_time_sampler,
)
from .utils import broadcast_time

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # path
    "LinearPath",
    # time sampling
    "TimeSampler",
    "UniformTimeSampler",
    "LogitNormalTimeSampler",
    "make_time_sampler",
    # training
    "FlowMatchingLoss",
    "TrainingSample",
    # inference
    "Solver",
    "EulerSolver",
    "HeunSolver",
    "shift_timesteps",
    # facade
    "RectifiedFlow",
    # utils
    "broadcast_time",
]
