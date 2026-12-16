"""Tests for the Euler solver.

Oracle strategy: analytic vector fields with closed-form flows. The
constant-velocity field makes Euler *exact* (so assertions have zero
discretisation noise), while the diagonal-linear field has genuine
curvature, testing the O(dt) convergence behaviour. Everything expected is
computed from closed-form expressions independent of the production loop.
"""

from __future__ import annotations

import pytest
import torch

from training.rectified_flow import EulerSolver, shift_timesteps
from training.rectified_flow.solver import HeunSolver  # noqa: F401  (presence check)

from fixtures.vector_fields import ConstantField, OracleModule, ZeroField


class _SpyModel:
    """Records (x, t) pairs; returns zeros_like(x)."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, t, **kw):
        self.calls.append((x.clone(), t.clone(), dict(kw)))
        return torch.zeros_like(x)


def _err(x, expected):
    return float((x - expected).abs().max())


class TestEulerExactOracles:
    def test_zero_field_is_identity(self, make_generator):
        """Defect risk: the invariant x(t)=x(t0) for v==0 is the single most
        effective regression test — any bookkeeping bug (dropped state,
        in-place aliasing, wrong update) breaks it. Exercised both through
        the plain callable and through an nn.Module to cover the real model
        call path."""
        x0 = torch.randn(2, 3, 8, 8, generator=make_generator(0))
        for model in (ZeroField(), OracleModule(ZeroField())):
            out = EulerSolver(num_steps=10).sample(model, x=x0.clone())
            torch.testing.assert_close(out, x0)

    def test_constant_field_is_exact_regardless_of_steps(self, make_generator):
        """Defect risk: for v=c the Euler update is x + dt*c, so the
        *accumulated* update must equal (t_end - t_start)*c for any grid —
        wrong dt sign, an off-by-one in the loop, or missing the final
        segment would all show up here, unmuddied by discretisation
        error."""
        c = torch.tensor([0.7, -1.3, 2.0])
        x0 = torch.randn(4, 3, generator=make_generator(1))
        field = ConstantField(c)
        for steps in (1, 2, 7, 50):
            out = EulerSolver(num_steps=steps).sample(field, x=x0.clone())
            torch.testing.assert_close(out, field.exact(x0, 1.0, 0.0))

    def test_integration_direction_noise_to_data(self, make_generator):
        """Defect risk: the generation contract is integrating from t=1
        (noise) DOWN to t=0 (data); a solver that silently integrates the
        other way produces a perfectly plausible tensor moving the wrong
        direction. A positive constant velocity must *decrease* x by
        exactly c over [1, 0]."""
        c = torch.tensor([1.0, 1.0])
        x0 = torch.zeros(1, 2)
        out = EulerSolver(num_steps=5).sample(ConstantField(c), x=x0.clone())
        torch.testing.assert_close(out, x0 - c)

    def test_forward_integration_also_supported(self, make_generator):
        """Boundary: the solver is direction-agnostic (t_start < t_end must
        work too, e.g. for noising/forward simulations); the default grid
        is the generation direction, the reversed grid must give the exact
        reverse displacement."""
        c = torch.tensor([0.5, -0.25])
        x0 = torch.randn(3, 2, generator=make_generator(2))
        solver = EulerSolver(num_steps=4, t_start=0.0, t_end=1.0)
        out = solver.sample(ConstantField(c), x=x0.clone())
        torch.testing.assert_close(out, x0 + c)

    def test_matches_manual_euler_recursion(self, make_generator):
        """Defect risk: an independent reimplementation of the textbook
        recursion in the test pins the exact update formula; any deviation
        (e.g. evaluating at t_next, half-dt, averaging) fails."""
        gen = make_generator(3)
        x0 = torch.randn(2, 5, generator=gen)
        rates = torch.tensor([1.5, -0.5, 2.0, 0.0, -2.0])

        class _Diag:
            def __call__(self, x, t, **kw):
                return x * rates

        solver = EulerSolver(num_steps=9)
        got = solver.sample(_Diag(), x=x0.clone())

        # Manual recursion, written from the definition.
        ts = torch.linspace(1.0, 0.0, 10)
        x = x0.clone()
        for i in range(9):
            dt = float(ts[i + 1] - ts[i])
            x = x + dt * (x * rates)
        torch.testing.assert_close(got, x)


class TestEulerConvergence:
    def test_error_shrinks_with_step_count(self, make_generator):
        """Defect risk: a solver bug can still "work" on constant fields
        (e.g. wrong-but-cancelling updates); the diagonal-linear field has
        real curvature, so the truncation error must decrease as steps
        increase — the defining property of a consistent integrator."""
        rates = torch.tensor([2.0, -1.0, 3.0])
        x0 = torch.ones(1, 3, dtype=torch.float64)

        class _Diag:
            def __call__(self, x, t, **kw):
                return x * rates

        exact = x0 * torch.exp(rates * 1.0)  # integrate 0 -> 1 analytically

        def solve(n):
            out = EulerSolver(num_steps=n, t_start=0.0, t_end=1.0).sample(
                _Diag(), x=x0.clone()
            )
            return _err(out, exact)

        err_10, err_50, err_200 = solve(10), solve(50), solve(200)
        assert err_50 < err_10
        assert err_200 < err_50
        # First-order rate: a 5x step refinement must reduce the error by
        # roughly 5x asymptotically (measured ~3.8 at these resolutions,
        # ~4.9 finer); the window rejects both zeroth-order (bug: error
        # constant) and second-order (mislabelled solver) behaviour.
        assert 2.5 < err_10 / err_50 < 6.5, (err_10, err_50)


class TestEulerScheduleHandling:
    def test_custom_timesteps_are_used_verbatim(self):
        """Defect risk: a custom grid (e.g. a shifted/densed schedule from
        a pipeline) must reach the model exactly as given — silently
        re-interpolating it would change sampling behaviour invisibly."""
        grid = [1.0, 0.9, 0.6, 0.5, 0.0]
        spy = _SpyModel()
        EulerSolver(timesteps=grid).sample(spy, shape=(1, 2))
        seen_times = [float(t) for _, t, _ in spy.calls]
        # The grid is cast to the compute dtype (float32), so compare within
        # float32 representation error rather than exact equality.
        assert len(seen_times) == len(grid) - 1
        for got, want in zip(seen_times, grid[:-1]):
            assert abs(got - want) < 1e-6, (got, want)

    def test_custom_timesteps_reach_the_endpoint(self, make_generator):
        """Defect risk: with a non-uniform grid the accumulated Euler sum
        telescopes to (t_end - t_start) * c for a constant field — proving
        every grid segment was actually integrated, including the last."""
        grid = [1.0, 0.7, 0.69, 0.2, 0.0]
        c = torch.tensor([2.0, -1.0])
        x0 = torch.zeros(1, 2)
        out = EulerSolver(timesteps=grid).sample(ConstantField(c), x=x0.clone())
        torch.testing.assert_close(out, x0 + (0.0 - 1.0) * c)

    def test_default_grid_descends_from_one_to_zero(self):
        """Defect risk: the generation contract needs the grid endpoints to
        be exactly 1.0 and 0.0 with num_steps+1 points; a linspace off-by-one
        would skip or duplicate a segment."""
        ts = EulerSolver(num_steps=7).make_timesteps()
        assert ts.numel() == 8
        assert float(ts[0]) == 1.0 and float(ts[-1]) == 0.0
        assert bool((ts.diff() < 0).all())

    def test_shift_moves_interior_timesteps_only(self):
        """Defect risk: the SD3-style shift must fix the endpoints (0->0,
        1->1) and move interior steps toward the noise side for shift>1;
        wrong endpoint handling silently changes the generated distribution
        at the boundaries of the schedule."""
        ts = EulerSolver(num_steps=8, shift=3.0).make_timesteps()
        assert float(ts[0]) == 1.0 and float(ts[-1]) == 0.0
        assert bool((ts.diff() < 0).all())
        unshifted = EulerSolver(num_steps=8).make_timesteps()
        assert float(ts[4]) > float(unshifted[4])  # interior moved toward t=1

    def test_shift_identity_at_one_and_pure_formula(self):
        """Defect risk: shift=1 must be the identity; the transform itself
        must match t' = s*t/(1+(s-1)t) computed independently."""
        t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
        torch.testing.assert_close(shift_timesteps(t, 1.0), t)
        s = 2.5
        expected = s * t / (1.0 + (s - 1.0) * t)
        torch.testing.assert_close(shift_timesteps(t, s), expected)

    def test_invalid_shift_rejected(self):
        """Failure path: non-positive shift inverts or divides by zero."""
        with pytest.raises(ValueError, match="positive"):
            EulerSolver(shift=0.0)
        with pytest.raises(ValueError, match="positive"):
            shift_timesteps(torch.tensor([0.5]), -1.0)


class TestEulerSamplingPlumbing:
    def test_shape_creates_reproducible_noise(self, make_generator):
        """Defect risk: initial-noise reproducibility is part of the
        sampling contract (mirrors training); same seed must give the same
        trajectory end-to-end, and the first model input must be exactly
        that noise."""
        solver = EulerSolver(num_steps=4)
        field = ConstantField(torch.tensor([0.1]))

        gen = make_generator(42)
        out1 = solver.sample(field, shape=(3, 4), generator=gen)
        gen = make_generator(42)
        out2 = solver.sample(field, shape=(3, 4), generator=gen)
        torch.testing.assert_close(out1, out2)

        spy = _SpyModel()
        gen = make_generator(42)
        EulerSolver(num_steps=4).sample(spy, shape=(3, 4), generator=gen)
        gen = make_generator(42)
        expected_first = torch.randn(3, 4, generator=gen)
        torch.testing.assert_close(spy.calls[0][0], expected_first)

    def test_nfe_counts_one_per_step(self):
        """Defect risk: silent double-evaluation (e.g. a debug call left in
        the loop) doubles inference cost; the counter makes the compute
        contract observable."""
        solver = EulerSolver(num_steps=13)
        solver.sample(ZeroField(), shape=(1, 2))
        assert solver.nfe == 13

    def test_model_kwargs_forwarded(self):
        """Defect risk: conditioning must reach every model call."""
        spy = _SpyModel()
        EulerSolver(num_steps=2).sample(
            spy, shape=(2, 2), model_kwargs={"ctx": 123}
        )
        assert all(kw == {"ctx": 123} for _, _, kw in spy.calls)

    def test_dtype_preserved_float64_exact(self, make_generator):
        """Defect risk: a dtype downcast inside the loop destroys the
        tight tolerances analytic tests rely on; float64 in must give
        float64 out with full precision."""
        c = torch.tensor([0.3, -0.7], dtype=torch.float64)
        x0 = torch.randn(2, 2, generator=make_generator(5), dtype=torch.float64)
        out = EulerSolver(num_steps=6).sample(ConstantField(c), x=x0.clone())
        assert out.dtype == torch.float64
        # Summed dt's telescope to -1 only up to float64 rounding of the
        # linspace grid, hence a tiny (but nonzero) tolerance.
        torch.testing.assert_close(out, x0 - c, rtol=0, atol=1e-12)

    def test_low_precision_runs_in_float32_internally(self):
        """Defect risk: fp16/bf16 integration accumulates rounding error
        per step (and some CPU kernels lack fp16 support entirely); the
        solver must upcast internally and cast back, like the reference
        schedulers do. The expected result includes the (seeded) initial
        noise draw: out = init_noise - c for a constant field over [1, 0]."""
        for low in (torch.float16, torch.bfloat16):
            c = torch.tensor([0.5, 0.25])
            gen = torch.Generator().manual_seed(0)
            out = EulerSolver(num_steps=8).sample(
                ConstantField(c), shape=(1, 2), dtype=low, generator=gen
            )
            assert out.dtype == low
            gen = torch.Generator().manual_seed(0)
            init = torch.randn(1, 2, generator=gen, dtype=low)
            expected = (init.float() + (0.0 - 1.0) * c).to(low)
            torch.testing.assert_close(
                out.float(), expected.float(), rtol=0.05, atol=0.05
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
    def test_cuda_matches_cpu(self, make_generator):
        """Defect risk: device plumbing bugs only appear on CUDA; the
        constant-field result must agree with CPU to fp tolerance."""
        c = torch.tensor([0.4, -0.2, 1.0])
        x0 = torch.randn(4, 3, generator=make_generator(6))
        cpu = EulerSolver(num_steps=5).sample(ConstantField(c), x=x0.clone())
        gpu = EulerSolver(num_steps=5).sample(
            ConstantField(c.cuda()), x=x0.cuda()
        )
        torch.testing.assert_close(gpu.cpu(), cpu, rtol=1e-5, atol=1e-6)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
    def test_shape_sampling_on_cuda(self):
        """Defect risk: noise creation with an explicit device must land on
        that device (generator/device interaction differs on CUDA)."""
        out = EulerSolver(num_steps=2).sample(
            ZeroField(), shape=(2, 2), device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(0),
        )
        assert out.is_cuda


class TestEulerFailurePaths:
    def test_num_steps_must_be_positive(self):
        """Failure path: zero/negative/float steps must be rejected at
        construction, not produce an empty or infinite loop."""
        for bad in (0, -3, 2.5, True):
            with pytest.raises(ValueError, match="num_steps"):
                EulerSolver(num_steps=bad)

    def test_degenerate_interval_rejected(self):
        """Failure path: t_start == t_end is a zero-length integration; a
        scheduler that silently returns the input hides the caller error."""
        with pytest.raises(ValueError, match="differ"):
            EulerSolver(t_start=0.5, t_end=0.5)

    def test_custom_timesteps_must_be_monotone_1d(self):
        """Failure path: non-monotone grids integrate segments back and
        forth (silently wrong); short or 2-D grids are shape errors."""
        with pytest.raises(ValueError, match="monotone"):
            EulerSolver(timesteps=[1.0, 0.5, 0.8, 0.0])
        with pytest.raises(ValueError, match="at least"):
            EulerSolver(timesteps=[1.0])
        with pytest.raises(ValueError, match="1-D"):
            EulerSolver(timesteps=torch.ones(2, 2))

    def test_exactly_one_of_x_or_shape(self, make_generator):
        """Failure path: both/neither must fail loudly instead of guessing
        precedence."""
        with pytest.raises(ValueError, match="exactly one"):
            EulerSolver().sample(ZeroField(), x=torch.zeros(1, 2), shape=(1, 2))
        with pytest.raises(ValueError, match="exactly one"):
            EulerSolver().sample(ZeroField())

    def test_integer_state_rejected(self):
        """Failure path: integer states would flow through truncating
        arithmetic in the update."""
        with pytest.raises(ValueError, match="floating point"):
            EulerSolver().sample(ZeroField(), x=torch.ones(2, 2, dtype=torch.int64))

    def test_model_shape_contract_enforced(self):
        """Failure path: a model emitting a wrong-shape velocity would
        broadcast into silently-wrong updates; must raise."""
        class _Bad:
            def __call__(self, x, t, **kw):
                return torch.zeros(x.shape[0])

        with pytest.raises(ValueError, match="velocity contract"):
            EulerSolver(num_steps=2).sample(_Bad(), shape=(2, 3))

    def test_model_must_return_tensor(self):
        """Failure path: non-tensor returns (e.g. a bare float) must fail
        with a clear message, not an obscure AttributeError downstream."""

        class _Bad:
            def __call__(self, x, t, **kw):
                return 0.5

        with pytest.raises(TypeError, match="torch.Tensor"):
            EulerSolver(num_steps=1).sample(_Bad(), shape=(2, 3))
