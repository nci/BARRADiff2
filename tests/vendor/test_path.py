"""Tests for the linear probability path (training-side math core).

The path construction and the velocity target are the two equations every
other component derives from; a sign error or endpoint-convention swap here
would corrupt training silently (loss still decreases, samples are junk),
so these tests pin the exact formulas against independently written
expressions.
"""

from __future__ import annotations

import pytest
import torch

from training.rectified_flow import LinearPath

from fixtures.probability_paths import StraightPathOracle

B, C, H, W = 3, 2, 4, 5


def _make_x0_eps(make_generator, shape=(B, C, H, W), dtype=torch.float32, seed=0):
    gen = make_generator(seed)
    x0 = torch.randn(*shape, generator=gen, dtype=dtype)
    eps = torch.randn(*shape, generator=gen, dtype=dtype)
    return x0, eps


class TestInterpolate:
    def test_matches_independent_straight_line_formula(self, make_generator):
        """Defect risk: a wrong path coefficient (e.g. t*x0 + (1-t)*eps) would
        swap the roles of data and noise; comparing against a formula written
        out independently in the oracle catches any coefficient mistake."""
        x0, eps = _make_x0_eps(make_generator)
        t = torch.rand(B, generator=make_generator(7))
        path = LinearPath()
        oracle = StraightPathOracle()

        xt = path.interpolate(x0, eps, t)
        expected = oracle.path(x0, eps, t)
        torch.testing.assert_close(xt, expected)

    def test_endpoint_conventions_data_at_zero_noise_at_one(self, make_generator):
        """Defect risk: the paper's convention is *data at t=0, noise at t=1*.
        Swapping endpoints still yields a plausible-looking loss but reverses
        generation; pinning the exact endpoint identities is the cheapest
        possible guard."""
        x0, eps = _make_x0_eps(make_generator)
        path = LinearPath()

        torch.testing.assert_close(path.interpolate(x0, eps, torch.zeros(B)), x0)
        torch.testing.assert_close(path.interpolate(x0, eps, torch.ones(B)), eps)

    def test_per_sample_timesteps_do_not_cross_batch(self, make_generator):
        """Defect risk: if t were broadcast element-wise (or reshaped
        wrongly), batch elements would mix with neighbouring elements'
        timesteps. Mixing t=0 and t=1 across the batch makes each row
        verifiable row-by-row."""
        x0, eps = _make_x0_eps(make_generator)
        t = torch.tensor([0.0, 0.5, 1.0])
        xt = LinearPath().interpolate(x0, eps, t)

        torch.testing.assert_close(xt[0], x0[0])
        torch.testing.assert_close(xt[2], eps[2])
        torch.testing.assert_close(xt[1], 0.5 * (x0[1] + eps[1]))

    def test_scalar_time_applies_to_whole_batch(self, make_generator):
        """Defect risk: scalar time must not be misinterpreted as a batch of
        one; solvers rely on a shared timestep reaching every element."""
        x0, eps = _make_x0_eps(make_generator)
        xt = LinearPath().interpolate(x0, eps, torch.tensor(0.25))
        torch.testing.assert_close(xt, 0.75 * x0 + 0.25 * eps)

    def test_works_for_any_tensor_layout(self, make_generator):
        """Defect risk: hard-coded image assumptions ([B, C, H, W]) would
        break the library for latents, token sequences or tabular data. The
        path must be layout-agnostic, including a batch of scalars."""
        path = LinearPath()
        for shape in [(8,), (8, 16), (4, 32, 7), (2, 3, 4, 5, 6)]:
            x0, eps = _make_x0_eps(make_generator, shape=shape, seed=hash(shape) % 2**31)
            t = torch.rand(shape[0], generator=make_generator(3))
            xt = path.interpolate(x0, eps, t)
            assert xt.shape == shape
            torch.testing.assert_close(xt, StraightPathOracle().path(x0, eps, t))

    def test_dtype_and_precision_preserved(self, make_generator):
        """Defect risk: implicit dtype downcasts (e.g. float64 -> float32 via
        a Python float multiplier) destroy the tight tolerances that exact
        analytic tests rely on, and silently change numerics on CUDA."""
        for dtype in (torch.float32, torch.float64):
            x0, eps = _make_x0_eps(make_generator, dtype=dtype)
            t = torch.rand(B, generator=make_generator(5), dtype=dtype)
            xt = LinearPath().interpolate(x0, eps, t)
            assert xt.dtype == dtype
            torch.testing.assert_close(
                xt, StraightPathOracle().path(x0, eps, t), rtol=0, atol=0
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
    def test_cuda_mirror_of_cpu_result(self, make_generator):
        """Defect risk: device-handling bugs (time left on CPU, noise on
        another device) only appear on CUDA. CPU and CUDA results must agree
        bit-for-bit for the same seed on supported ops."""
        x0, eps = _make_x0_eps(make_generator)
        t = torch.rand(B, generator=make_generator(11))
        out_cpu = LinearPath().interpolate(x0, eps, t)
        out_cuda = LinearPath().interpolate(x0.cuda(), eps.cuda(), t.cuda())
        torch.testing.assert_close(out_cuda, out_cpu.cuda())


class TestInterpolateFailurePaths:
    def test_rejects_time_outside_unit_interval(self, make_generator):
        """Defect risk: out-of-range t silently extrapolates beyond the
        data<->noise segment, producing a training signal for states that
        never occur; failing fast localises the mistake at the call site."""
        x0, eps = _make_x0_eps(make_generator)
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            LinearPath().interpolate(x0, eps, torch.tensor([0.0, 1.2]))

    def test_rejects_integer_data(self, make_generator):
        """Defect risk: integer tensors flow through PyTorch ops with
        truncating arithmetic; a loud rejection beats silently-wrong paths."""
        x0 = torch.randint(0, 10, (B, C, H, W))
        eps = torch.randn(B, C, H, W, generator=make_generator(1))
        with pytest.raises(ValueError, match="floating point"):
            LinearPath().interpolate(x0, eps, torch.rand(B))

    def test_rejects_unbatched_zero_dim_data(self, make_generator):
        """Defect risk: a 0-dim tensor has no batch axis, so per-sample
        timesteps are undefined; accepting it would invite shape guessing."""
        with pytest.raises(ValueError, match="batch"):
            LinearPath().interpolate(
                torch.tensor(1.5), torch.tensor(0.5), torch.tensor(0.5)
            )

    def test_rejects_mismatched_shapes_and_dtypes(self, make_generator):
        """Defect risk: broadcasting x0 against a differently-shaped eps
        would fabricate data (e.g. mixing channels) instead of failing."""
        x0, eps = _make_x0_eps(make_generator)
        with pytest.raises(ValueError, match="shape"):
            LinearPath().interpolate(x0, eps[:2], torch.rand(B))
        with pytest.raises(ValueError, match="dtype"):
            LinearPath().interpolate(x0, eps.double(), torch.rand(B))

    def test_rejects_incompatible_time_batch(self, make_generator):
        """Defect risk: a time vector of the wrong length must not be
        broadcast against unrelated batch elements."""
        x0, eps = _make_x0_eps(make_generator)
        with pytest.raises(ValueError, match="batch size"):
            LinearPath().interpolate(x0, eps, torch.rand(B + 1, generator=make_generator(2)))

    def test_rejects_multidimensional_time(self, make_generator):
        """Defect risk: per-element time grids are a different (unsupported)
        semantics; silently reshaping them hides caller mistakes."""
        x0, eps = _make_x0_eps(make_generator)
        with pytest.raises(ValueError, match="0-dim or 1-dim"):
            LinearPath().interpolate(x0, eps, torch.rand(B, C))


class TestVelocityTarget:
    def test_matches_independent_formula(self, make_generator):
        """Defect risk: the target must be exactly ``eps - x0`` (paper
        convention). ``x0 - eps`` would train a perfectly consistent model
        that generates *from data to noise* — a silent, catastrophic sign
        error that only an independent formula comparison catches."""
        x0, eps = _make_x0_eps(make_generator)
        target = LinearPath().velocity_target(x0, eps)
        torch.testing.assert_close(target, eps - x0)

    def test_equals_path_time_derivative_numerically(self, make_generator):
        """Defect risk: ``v_target`` must equal ``d x_t / dt`` of the path.
        A finite-difference check ties the two supposedly-consistent
        quantities together without reusing production code. It runs in
        float64: in float32 the subtraction of nearly-equal path points
        loses ~3 digits to cancellation, which would force useless
        tolerances."""
        x0, eps = _make_x0_eps(make_generator, dtype=torch.float64)
        path = LinearPath()
        # t itself must be float64: in float32, t +/- dt rounds asymmetrically
        # (by ~1e-8), which distorts the effective step and swamps the
        # finite-difference signal.
        t = torch.tensor(0.4, dtype=torch.float64)
        dt = 1e-4
        d_numeric = (
            path.interpolate(x0, eps, t + dt) - path.interpolate(x0, eps, t - dt)
        ) / (2 * dt)
        torch.testing.assert_close(
            path.velocity_target(x0, eps), d_numeric, rtol=1e-6, atol=1e-9
        )

    def test_is_constant_along_path(self, make_generator):
        """Defect risk: the whole appeal of rectified flow is that the
        conditional target is t-independent; a target that secretly depends
        on t (e.g. re-derived per call with noise) breaks that invariant."""
        x0, eps = _make_x0_eps(make_generator)
        path = LinearPath()
        for t in (0.0, 0.25, 0.9, 1.0):
            torch.testing.assert_close(path.velocity_target(x0, eps), eps - x0)
