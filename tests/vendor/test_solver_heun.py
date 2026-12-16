"""Tests for the Heun (2nd-order) solver.

Heun must be *exactly* as correct as Euler on the easy oracles (zero and
constant fields) and measurably better on everything with genuine
time/space curvature. The tests quantify the accuracy/compute trade: two
evaluations per step bought a squared error scale.
"""

from __future__ import annotations

import pytest
import torch

from training.rectified_flow import EulerSolver, HeunSolver

from fixtures.probability_paths import GaussianMarginalOracle
from fixtures.vector_fields import ConstantField, ZeroField


def _err(x, expected):
    return float((x - expected).abs().max())


class TestHeunExactOracles:
    def test_zero_field_is_identity(self, make_generator):
        """Defect risk: identity under v==0 is the cheapest regression
        invariant; Heun's two evaluations per step double the chances of a
        bookkeeping slip (e.g. using the predicted state as the new
        state)."""
        x0 = torch.randn(2, 3, 5, generator=make_generator(0))
        out = HeunSolver(num_steps=9).sample(ZeroField(), x=x0.clone())
        torch.testing.assert_close(out, x0)

    def test_constant_field_exact_regardless_of_steps(self, make_generator):
        """Defect risk: for v=c both Heun evaluations return c, so the
        trapezoid must collapse to the exact displacement (t_end -
        t_start)*c; any weighting bug (e.g. dt instead of dt/2, or
        averaging x instead of v) breaks this."""
        c = torch.tensor([0.9, -2.2, 0.1])
        x0 = torch.randn(4, 3, generator=make_generator(1))
        for steps in (1, 3, 25):
            out = HeunSolver(num_steps=steps).sample(
                ConstantField(c), x=x0.clone()
            )
            torch.testing.assert_close(out, x0 - c)

    def test_agrees_with_euler_on_constant_field(self, make_generator):
        """Defect risk: the two solvers are independent implementations of
        the same ODE; on a field where both are exact they must agree to
        the last bit - a cross-implementation consistency check."""
        c = torch.tensor([1.5, -0.5])
        x0 = torch.randn(8, 2, generator=make_generator(2), dtype=torch.float64)
        euler = EulerSolver(num_steps=11).sample(ConstantField(c), x=x0.clone())
        heun = HeunSolver(num_steps=11).sample(ConstantField(c), x=x0.clone())
        torch.testing.assert_close(heun, euler, rtol=0, atol=0)

    def test_exact_for_time_linear_field(self):
        """Defect risk: Heun integrates RHS linear in t exactly (the
        trapezoid rule is exact for linear integrands). v(x,t) = 2t has
        flow x(t) = t^2 + const; Euler's error here is O(dt) and large,
        giving a sharp contrast. A broken corrector (e.g. evaluated at t
        instead of t_next) survives constant-field tests but fails this."""

        class _TimeLinear:
            def __call__(self, x, t, **kw):
                return torch.full_like(x, 2.0 * float(t.reshape(-1)[0]))

        x_start = torch.tensor([[1.0]])  # x(1) = 1^2
        heun = HeunSolver(num_steps=7).sample(_TimeLinear(), x=x_start.clone())
        torch.testing.assert_close(heun, torch.zeros_like(x_start), atol=1e-6, rtol=0)
        euler = EulerSolver(num_steps=7).sample(_TimeLinear(), x=x_start.clone())
        assert _err(euler, torch.zeros_like(x_start)) > 0.1


class TestHeunSecondOrderBehaviour:
    def test_quadratic_error_decay_on_linear_field(self):
        """Defect risk: Heun's contract is O(dt^2) global error; a
        mis-weighted trapezoid (e.g. dt*(v1+v2) without the 1/2) is still
        *consistent* (passes constant-field tests) but only first-order
        accurate. The measured refinement ratio (~15-25 for 5x steps,
        asymptote 25) separates the orders."""
        rates = torch.tensor([2.0, -1.0, 3.0])
        x0 = torch.ones(1, 3, dtype=torch.float64)

        class _Diag:
            def __call__(self, x, t, **kw):
                return x * rates

        exact = x0 * torch.exp(rates)

        def err(n):
            out = HeunSolver(num_steps=n, t_start=0.0, t_end=1.0).sample(
                _Diag(), x=x0.clone()
            )
            return _err(out, exact)

        e10, e50, e200 = err(10), err(50), err(200)
        assert e50 < e10 and e200 < e50
        assert 10.0 < e10 / e50 < 40.0, (e10, e50)

    def test_beats_euler_at_equal_step_count(self):
        """Defect risk: the entire reason to pay 2x compute for Heun is
        accuracy; if it were not dramatically better on curved fields the
        implementation (or its justification) is wrong."""
        rates = torch.tensor([1.0, -2.0, 0.5, 2.0])
        x0 = torch.ones(1, 4, dtype=torch.float64)

        class _Diag:
            def __call__(self, x, t, **kw):
                return x * rates

        exact = x0 * torch.exp(rates)
        # n>=10 keeps the comparison in the asymptotic regime: measured
        # heun/euler error ratios are ~14x (n=10), ~29x (n=20), ~149x
        # (n=100); at n=5 higher-order terms still dominate (~7x).
        for n in (10, 20, 100):
            heun = HeunSolver(num_steps=n, t_start=0.0, t_end=1.0).sample(
                _Diag(), x=x0.clone()
            )
            euler = EulerSolver(num_steps=n, t_start=0.0, t_end=1.0).sample(
                _Diag(), x=x0.clone()
            )
            assert _err(heun, exact) < _err(euler, exact) / 10

    def test_matches_manual_heun_recursion(self, make_generator):
        """Defect risk: an independent textbook reimplementation pins the
        exact predictor-corrector form; silent deviations (corrector at the
        wrong time, wrong averaging) fail here even if they converge."""
        gen = make_generator(3)
        x0 = torch.randn(2, 4, generator=gen)
        rates = torch.tensor([1.5, -0.5, 2.0, -2.0])

        class _Diag:
            def __call__(self, x, t, **kw):
                return x * rates

        got = HeunSolver(num_steps=8).sample(_Diag(), x=x0.clone())

        ts = torch.linspace(1.0, 0.0, 9)
        x = x0.clone()
        for i in range(8):
            dt = float(ts[i + 1] - ts[i])
            v1 = x * rates
            x_pred = x + dt * v1
            v2 = x_pred * rates
            x = x + 0.5 * dt * (v1 + v2)
        torch.testing.assert_close(got, x)


class TestHeunGaussianTransport:
    def test_end_to_end_transport_to_exact_flow_map(self, make_generator):
        """The flagship end-to-end inference test: the analytic *marginal*
        velocity v_t(x) = m' + (s'/s)(x - m) of X_t = m(t) + s(t) Z has the
        exact flow map x(t) = m(t) + s(t) z. Starting the solver at
        m(1) + s(1) z it must land on m(0) + s(0) z - a full generation
        loop against ground truth, no training involved. m and s are
        deliberately nonlinear (linear ones make even Euler exact
        on-trajectory)."""
        oracle = GaussianMarginalOracle(
            m=lambda t: 4.0 * (1.0 - t) ** 2,
            dm=lambda t: -8.0 * (1.0 - t),
            s=lambda t: 2.0 - t * t,
            ds=lambda t: -2.0 * t,
        )
        z = torch.randn(4, 3, generator=make_generator(0), dtype=torch.float64)
        x_start = oracle.exact(z, t=1.0)
        expected = oracle.exact(z, t=0.0)

        heun = HeunSolver(num_steps=50).sample(oracle, x=x_start.clone())
        assert _err(heun, expected) < 5e-3

        euler = EulerSolver(num_steps=50).sample(oracle, x=x_start.clone())
        assert _err(heun, expected) < _err(euler, expected) / 10

    def test_transport_error_decays_quadratically(self, make_generator):
        """Defect risk: same transport oracle, now watching the *rate*:
        Heun must gain ~two orders of magnitude per 5x refinement on this
        smooth field (measured ~21x), pinning 2nd-order behaviour on a
        non-autonomous, non-linear-in-x field (unlike the diagonal test)."""
        oracle = GaussianMarginalOracle(
            m=lambda t: 4.0 * (1.0 - t) ** 2,
            dm=lambda t: -8.0 * (1.0 - t),
            s=lambda t: 2.0 - t * t,
            ds=lambda t: -2.0 * t,
        )
        z = torch.randn(2, 2, generator=make_generator(1), dtype=torch.float64)
        x_start = oracle.exact(z, t=1.0)
        expected = oracle.exact(z, t=0.0)

        def err(n):
            out = HeunSolver(num_steps=n).sample(oracle, x=x_start.clone())
            return _err(out, expected)

        e10, e50 = err(10), err(50)
        assert 10.0 < e10 / e50 < 60.0, (e10, e50)


class TestHeunPlumbing:
    def test_two_evaluations_per_step(self):
        """Defect risk: Heun must cost exactly 2 NFEs per step - the
        compute contract behind every accuracy claim in this suite."""
        solver = HeunSolver(num_steps=10)
        solver.sample(ZeroField(), shape=(1, 2))
        assert solver.nfe == 20

    def test_predictor_and_corrector_visit_expected_times(self):
        """Defect risk: the corrector must evaluate at t_next (not t, and
        not the midpoint); a spy records the sequence of times per step."""
        calls = []

        class _Spy:
            def __call__(self, x, t, **kw):
                calls.append(float(t.reshape(-1)[0]))
                return torch.zeros_like(x)

        HeunSolver(num_steps=3).sample(_Spy(), shape=(1, 2))
        # Grid 1.0, 2/3, 1/3, 0.0 -> per step: (t, t_next) pairs.
        assert calls == pytest.approx([1.0, 2 / 3, 2 / 3, 1 / 3, 1 / 3, 0.0])

    def test_corrector_sees_predicted_state(self, make_generator):
        """Defect risk: the second evaluation must be at the *predicted*
        x + dt*v1, not the original x; a non-linear test field makes the
        two distinguishable (a constant field cannot)."""
        seen = []

        class _Nonlinear:
            def __call__(self, x, t, **kw):
                seen.append(x.clone())
                return x * x  # v = x^2: predictor state differs from x

        HeunSolver(num_steps=1).sample(_Nonlinear(), x=torch.tensor([[1.0]]))
        # Euler predictor from x=1, dt=-1: x_pred = 1 + (-1)*1 = 0.
        torch.testing.assert_close(seen[1], torch.tensor([[0.0]]))

    def test_model_kwargs_forwarded_to_both_evaluations(self):
        """Defect risk: conditioning must reach both the predictor and the
        corrector calls; forwarding only to the first silently halves the
        conditioning signal."""
        seen = []

        class _Spy:
            def __call__(self, x, t, **kw):
                seen.append(dict(kw))
                return torch.zeros_like(x)

        HeunSolver(num_steps=2).sample(_Spy(), shape=(1, 1), model_kwargs={"ctx": 7})
        assert all(kw == {"ctx": 7} for kw in seen) and len(seen) == 4

    def test_dtype_and_low_precision_handling(self):
        """Defect risk: same dtype contract as Euler (fp64 preserved
        exactly-ish; fp16/bf16 integrated in fp32 internally and cast
        back)."""
        c = torch.tensor([0.3, -0.7], dtype=torch.float64)
        x0 = torch.randn(2, 2, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
        out = HeunSolver(num_steps=6).sample(ConstantField(c), x=x0.clone())
        assert out.dtype == torch.float64
        torch.testing.assert_close(out, x0 - c, rtol=0, atol=1e-12)

        for low in (torch.float16, torch.bfloat16):
            gen = torch.Generator().manual_seed(0)
            out = HeunSolver(num_steps=8).sample(
                ConstantField(c), shape=(1, 2), dtype=low, generator=gen
            )
            assert out.dtype == low
            gen = torch.Generator().manual_seed(0)
            init = torch.randn(1, 2, generator=gen, dtype=low)
            expected = (init.float() - c).to(low)
            torch.testing.assert_close(out.float(), expected.float(), rtol=0.05, atol=0.05)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
    def test_cuda_matches_cpu(self, make_generator):
        """Defect risk: device plumbing bugs only appear on CUDA."""
        c = torch.tensor([0.4, -0.2, 1.0])
        x0 = torch.randn(4, 3, generator=make_generator(6))
        cpu = HeunSolver(num_steps=5).sample(ConstantField(c), x=x0.clone())
        gpu = HeunSolver(num_steps=5).sample(ConstantField(c.cuda()), x=x0.cuda())
        torch.testing.assert_close(gpu.cpu(), cpu, rtol=1e-5, atol=1e-6)
