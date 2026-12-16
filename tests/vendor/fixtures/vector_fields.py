"""Deterministic analytic vector-field oracles for solver tests.

These fixtures mock the *mathematical contract* of a velocity model,
``v(x, t) -> dx/dt``, not the shape of a neural network. Every expected
value below is computed from a closed-form solution that is independent of
the production implementation, so a bug shared by the implementation and a
"mock" cannot silently pass the tests.

Test-matrix purpose (per fixture):

======================  ========  ========  =========================================
Fixture                 Training  Inference  Purpose
======================  ========  ========  =========================================
``ZeroField``           yes       yes       identity / no-op regression invariant
``ConstantField``       yes       yes       integration signs, dt, endpoints (exact)
``DiagonalLinearField``  no        yes       solver truncation error & convergence order
``OracleModule``        adapter   adapter    exercises the nn.Module call path
======================  ========  ========  =========================================
"""

from __future__ import annotations

import torch


class ZeroField:
    """``v(x, t) = 0``: the exact flow is ``x(t) = x(t0)`` for all ``t``.

    The single most valuable regression oracle: any bookkeeping bug in a
    solver (wrong update, dropped state, in-place aliasing) shows up as
    non-identity.
    """

    def __call__(self, x: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.zeros_like(x)

    def exact(self, x0: torch.Tensor, t0: float, t1: float) -> torch.Tensor:
        return x0.clone()


class ConstantField:
    """``v(x, t) = c``: exact flow ``x(t1) = x(t0) + (t1 - t0) * c``.

    Catches wrong integration direction, wrong ``dt`` sign, failure to reach
    the endpoint, batch/broadcast mistakes, and treating velocity as a
    displacement. Both Euler and Heun are exact here up to floating point,
    so assertions are not muddied by discretisation error.
    """

    def __init__(self, velocity: torch.Tensor):
        self.velocity = velocity

    def __call__(self, x: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.velocity.to(x.dtype).expand_as(x)

    def exact(self, x0: torch.Tensor, t0: float, t1: float) -> torch.Tensor:
        return x0 + (t1 - t0) * self.velocity.to(x0.dtype).expand_as(x0)


class DiagonalLinearField:
    """``v_i(x, t) = a_i * x_i``: exact flow ``x_i(t) = x_i(0) * exp(a_i t)``.

    A state-dependent (non-constant) field that is still cheap and exactly
    solvable, so it measures genuine *numerical* behaviour: truncation error
    must shrink as steps increase, and 2nd-order solvers must beat 1st-order
    ones at equal step counts.
    """

    def __init__(self, rates: torch.Tensor):
        self.rates = rates

    def __call__(self, x: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        return x * self.rates.to(device=x.device, dtype=x.dtype)

    def exact(self, x0: torch.Tensor, t: float) -> torch.Tensor:
        return x0 * torch.exp(self.rates.to(device=x0.device, dtype=x0.dtype) * t)


class OracleModule(torch.nn.Module):
    """Wrap any callable oracle so it is exercised through the exact same
    ``nn.Module.forward(x, t, **kwargs)`` call path a real velocity network
    uses, while keeping analytic answers."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.fn(x, t, **kwargs)
