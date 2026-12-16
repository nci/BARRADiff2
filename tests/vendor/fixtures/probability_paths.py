"""Analytic probability-path oracles for flow-matching training tests.

Every expected value is derived here from closed-form equations, written
independently of the production interpolation/target code. In particular,
``GaussianPathOracle`` implements the *general* conditional flow-matching
target for a Gaussian path ``p_t(x | z) = N(alpha_t z, beta_t^2 I)``:

    u_t(x | z) = (alpha'_t - (beta'_t / beta_t) * alpha_t) * z
                 + (beta'_t / beta_t) * x

Rectified flow is the special case ``alpha_t = 1 - t``, ``beta_t = t``, and
substituting those into the formula above collapses it to ``eps - x0``.
Cross-checking the production target against this independently derived
general formula is one of the strongest tests in the suite: it would catch a
sign error, a swapped endpoint convention, or a wrong path coefficient.

The marginal oracles (``GaussianMarginalOracle``) provide analytic *vector
fields* ``v_t(x)`` whose exact flow maps are known, enabling end-to-end
sampling tests that need no training at all.
"""

from __future__ import annotations

import torch


class StraightPathOracle:
    """Two fixed endpoints joined by a straight line:

        x_t = (1 - t) x0 + t x1,     v_t = x1 - x0   (constant)

    This is exactly the rectified-flow construction with ``x1 = eps``, but
    written here from first principles so the production
    interpolate/velocity-target pair is validated against an independent
    derivation rather than against itself.
    """

    def path(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(t, device=x0.device, dtype=x0.dtype)
        while t.ndim < x0.ndim:
            t = t.unsqueeze(-1)
        return (1 - t) * x0 + t * x1

    def velocity(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        del t  # constant along the straight path
        return x1 - x0


class GaussianPathOracle:
    """Conditional flow-matching oracle for ``p_t(x | z) = N(a_t z, b_t^2 I)``.

    Args:
        alpha: callable ``t -> a_t``.
        dalpha: callable ``t -> da_t/dt``.
        beta: callable ``t -> b_t`` (must be non-zero on the queried range).
        dbeta: callable ``t -> db_t/dt``.
    """

    def __init__(self, alpha, dalpha, beta, dbeta):
        self.alpha = alpha
        self.dalpha = dalpha
        self.beta = beta
        self.dbeta = dbeta

    @classmethod
    def rectified_flow(cls) -> "GaussianPathOracle":
        """The RF path: ``a_t = 1 - t`` (data at t=0), ``b_t = t`` (noise at t=1)."""
        return cls(
            alpha=lambda t: 1.0 - t,
            dalpha=lambda t: -1.0,
            beta=lambda t: t,
            dbeta=lambda t: 1.0,
        )

    def sample_xt(self, z: torch.Tensor, eps: torch.Tensor, t) -> torch.Tensor:
        """Draw ``x_t ~ p_t(. | z)`` deterministically: ``a_t z + b_t eps``."""
        a = self.alpha(t)
        b = self.beta(t)
        return a * z + b * eps

    def target_velocity(self, x: torch.Tensor, z: torch.Tensor, t) -> torch.Tensor:
        """Closed-form conditional target velocity ``u_t(x | z)``."""
        a = self.alpha(t)
        da = self.dalpha(t)
        b = self.beta(t)
        db = self.dbeta(t)
        return (da - (db / b) * a) * z + (db / b) * x


class GaussianMarginalOracle:
    """Analytic *marginal* velocity field for ``X_t = m(t) + s(t) Z``,
    ``Z ~ N(0, I)`` fixed per sample:

        v_t(x) = m'(t) + (s'(t) / s(t)) * (x - m(t))

    The exact flow map is ``x(t) = m(t) + s(t) z`` for the fixed ``z``
    implicit in the initial condition, which makes end-to-end sampling
    tests possible without training anything: start from ``m(1) + s(1) z``
    and check the solver reaches ``m(0) + s(0) z``.
    """

    def __init__(self, m, dm, s, ds):
        self.m = m
        self.dm = dm
        self.s = s
        self.ds = ds

    def __call__(self, x: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        tv = float(t.reshape(-1)[0]) if torch.is_tensor(t) and t.numel() else float(t)
        m = self.m(tv)
        dm = self.dm(tv)
        s = self.s(tv)
        ds = self.ds(tv)
        return dm + (ds / s) * (x - m)

    def exact(self, z: torch.Tensor, t: float) -> torch.Tensor:
        return self.m(t) + self.s(t) * z
