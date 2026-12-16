"""Tests for the RectifiedFlow facade and full end-to-end integration.

The facade is deliberately thin (it wires path + sampler + loss + solver),
so these tests focus on (a) the wiring being exactly the wired modules'
behaviour, (b) solver resolution, and (c) the one thing no unit test can
catch: training-side and inference-side conventions being *mutually
consistent* - proven by actually training a tiny network on a 2-D target
distribution and sampling from it.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from training.rectified_flow import (
    EulerSolver,
    FlowMatchingLoss,
    HeunSolver,
    LogitNormalTimeSampler,
    RectifiedFlow,
    UniformTimeSampler,
)

from fixtures.probability_paths import StraightPathOracle
from fixtures.vector_fields import ConstantField, ZeroField


class _CountingModel:
    """Velocity model that counts calls and returns zeros."""

    def __init__(self):
        self.calls = 0

    def __call__(self, x, t, **kw):
        self.calls += 1
        return torch.zeros_like(x)


class _PerfectModel:
    """Returns the exact target for the fixed (x0, eps) it was built with."""

    def __init__(self, x0, eps):
        self.x0, self.eps = x0, eps

    def __call__(self, xt, t, **kw):
        return self.eps - self.x0


class TestFacadeWiring:
    def test_training_sample_identical_to_direct_loss_module(self, make_generator):
        """Defect risk: the facade could re-implement (and subtly diverge
        from) the loss module instead of composing it; identical seeded
        outputs prove it is the same code path."""
        x0 = torch.randn(4, 3, generator=make_generator(0))
        rf = RectifiedFlow(time_sampler=UniformTimeSampler())
        direct = FlowMatchingLoss(time_sampler=UniformTimeSampler())
        a = rf.training_sample(x0, generator=make_generator(7))
        b = direct.prepare_training_sample(x0, generator=make_generator(7))
        torch.testing.assert_close(a.xt, b.xt)
        torch.testing.assert_close(a.t, b.t)
        torch.testing.assert_close(a.target, b.target)

    def test_path_methods_exposed_and_oracle_correct(self, make_generator):
        """Defect risk: the documented one-line API (rf.interpolate /
        rf.velocity_target) must be the real path mathematics, verified
        against the independent straight-line oracle."""
        gen = make_generator(1)
        x0 = torch.randn(3, 2, generator=gen)
        eps = torch.randn(3, 2, generator=gen)
        t = torch.rand(3, generator=gen)
        rf = RectifiedFlow()
        oracle = StraightPathOracle()
        torch.testing.assert_close(rf.interpolate(x0, eps, t), oracle.path(x0, eps, t))
        torch.testing.assert_close(rf.velocity_target(x0, eps), oracle.velocity(x0, eps, t))

    def test_training_loss_zero_for_perfect_model(self, make_generator):
        """Defect risk: the convenience training_loss must feed the model
        the very (xt, t) whose target it is compared against; a perfect
        model must score exactly zero through the facade too."""
        gen = make_generator(2)
        x0 = torch.randn(4, 3, generator=gen)
        eps = torch.randn(4, 3, generator=gen)
        rf = RectifiedFlow()
        out = rf.training_loss(_PerfectModel(x0, eps), x0, eps=eps, t=torch.full((4,), 0.4))
        assert float(out) == 0.0

    def test_configuration_delegation(self):
        """Defect risk: constructor arguments must reach the composed
        modules (a silently ignored time_sampler would change every
        experiment)."""
        rf = RectifiedFlow(time_sampler=UniformTimeSampler(), reduction="sum")
        assert isinstance(rf.time_sampler, UniformTimeSampler)
        assert rf.reduction == "sum"


class TestSolverResolution:
    def test_defaults_to_euler_with_requested_steps(self):
        """Defect risk: the default sampler must be Euler (the paper's
        sampling solver) with the requested step count - observable through
        the NFE count of a counting model."""
        model = _CountingModel()
        RectifiedFlow().sample(model, shape=(1, 2), num_steps=17)
        assert model.calls == 17

    def test_solver_by_name_selects_the_right_class(self):
        """Defect risk: 'heun' must actually run Heun (2 evaluations per
        step); a registry typo would silently run the wrong solver."""
        for name, nfe_per_step in (("euler", 1), ("heun", 2)):
            model = _CountingModel()
            RectifiedFlow().sample(model, shape=(1, 2), num_steps=9, solver=name)
            assert model.calls == 9 * nfe_per_step, name

    def test_named_solver_matches_direct_solver_bitwise(self, make_generator):
        """Defect risk: the facade must not perturb the solver's numerics
        (e.g. re-seeding, extra casts); identical generators must give
        bitwise-identical results."""
        c = torch.tensor([0.7, -1.1])
        gen = make_generator(11)
        via_facade = RectifiedFlow().sample(
            ConstantField(c), shape=(4, 2), num_steps=13, generator=gen
        )
        gen = make_generator(11)
        direct = EulerSolver(num_steps=13).sample(
            ConstantField(c), shape=(4, 2), generator=gen
        )
        torch.testing.assert_close(via_facade, direct, rtol=0, atol=0)

    def test_construction_solver_default_used_by_sample(self):
        """Defect risk: the solver configured at construction must actually
        be honoured by sample() when no per-call override is given."""
        model = _CountingModel()
        RectifiedFlow(solver="heun").sample(model, shape=(1, 2), num_steps=5)
        assert model.calls == 10
        model = _CountingModel()
        RectifiedFlow(solver="heun").sample(
            model, shape=(1, 2), num_steps=5, solver="euler"
        )
        assert model.calls == 5  # per-call override wins

    def test_preconfigured_instance_schedule_wins(self):
        """Defect risk: a user-supplied Solver instance carries its own
        schedule (steps/grid/shift); sample() must not override it with
        num_steps."""
        calls = []

        class _Spy:
            def __call__(self, x, t, **kw):
                calls.append(float(t.reshape(-1)[0]))
                return torch.zeros_like(x)

        grid = [1.0, 0.5, 0.0]
        RectifiedFlow(solver=EulerSolver(timesteps=grid)).sample(
            _Spy(), shape=(1, 2), num_steps=99
        )
        assert calls == pytest.approx([1.0, 0.5])

    def test_unknown_solver_name_raises(self):
        """Failure path: typos must fail loudly with valid choices listed."""
        with pytest.raises(ValueError, match="euler, heun"):
            RectifiedFlow().sample(ZeroField(), shape=(1, 1), solver="Eu1er")

    def test_invalid_solver_type_raises(self):
        """Failure path: non-solver objects must be rejected at both
        construction and call time."""
        with pytest.raises(TypeError, match="solver"):
            RectifiedFlow(solver=42)
        with pytest.raises(TypeError, match="solver"):
            RectifiedFlow().sample(ZeroField(), shape=(1, 1), solver=42)


class _VelocityMLP(nn.Module):
    """Small real network for the end-to-end test."""

    def __init__(self, dim=2, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, t, **kw):
        tin = t.reshape(*t.shape, *([1] * (x.ndim - t.ndim)))
        return self.net(torch.cat([x, tin.to(x.dtype)], dim=-1))


def _ring(batch, gen, radius=2.0, noise=0.05):
    """Target distribution: a noisy 2-D ring of the given radius."""
    ang = torch.rand(batch, generator=gen) * 2 * torch.pi
    r = radius + noise * torch.randn(batch, generator=gen)
    return torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=-1)


def _train_ring_model(rf, steps=1000, batch=256, seed=0):
    """Deterministic training run: seeded init, seeded data, seeded loss
    sampling through one generator."""
    torch.manual_seed(seed)
    model = _VelocityMLP()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    gen = torch.Generator().manual_seed(seed)
    data = _ring(2048, gen)
    for _ in range(steps):
        idx = torch.randint(0, len(data), (batch,), generator=gen)
        opt.zero_grad()
        rf.training_loss(model, data[idx], generator=gen).backward()
        opt.step()
    return model


@pytest.fixture(scope="module")
def trained_model():
    """One shared deterministic training run for the end-to-end tests
    (module scope: training 1000 steps is the expensive part)."""
    rf = RectifiedFlow()  # paper-default logit-normal(0, 1) timesteps
    return _train_ring_model(rf)


class TestEndToEndGeneration:
    """The integration test no unit test can replace: train with the
    training API, generate with the inference API, and check the samples
    land on the target distribution. A convention mismatch between the two
    sides (e.g. training with data-at-t=1 but sampling from t=1) produces
    noise-like samples and fails here while passing every unit test."""

    def test_euler_samples_land_on_target_distribution(self, trained_model):
        """Defect risk: end-to-end consistency of the t-convention. The
        ring has radius 2: sampled radii must concentrate near it (measured
        mean 1.98, mean |r-2| 0.09 at 50 steps in the seeded run; asserted
        with generous margins for platform variation)."""
        rf = RectifiedFlow()
        s = rf.sample(
            trained_model, shape=(512, 2), num_steps=50,
            generator=torch.Generator().manual_seed(1),
        )
        r = s.norm(dim=-1)
        assert 1.75 < float(r.mean()) < 2.25
        assert float((r - 2.0).abs().mean()) < 0.2

    def test_heun_matches_euler_quality(self, trained_model):
        """Defect risk: both solvers consume the same learned field; Heun
        must produce an equally on-distribution result (its correctness is
        separately proven against analytic fields)."""
        rf = RectifiedFlow()
        s = rf.sample(
            trained_model, shape=(512, 2), num_steps=50, solver="heun",
            generator=torch.Generator().manual_seed(1),
        )
        r = s.norm(dim=-1)
        assert 1.75 < float(r.mean()) < 2.25
        assert float((r - 2.0).abs().mean()) < 0.2

    def test_few_step_sampling_degrades_gracefully(self, trained_model):
        """Defect risk: rectified flow's headline practical property is
        robustness to few sampling steps; 5-step generation must still land
        recognisably on the ring (measured mean radius 1.92)."""
        rf = RectifiedFlow()
        s = rf.sample(
            trained_model, shape=(512, 2), num_steps=5,
            generator=torch.Generator().manual_seed(1),
        )
        assert 1.5 < float(s.norm(dim=-1).mean()) < 2.5

    def test_sampling_is_reproducible(self, trained_model):
        """Defect risk: unseeded global-RNG use inside sampling would make
        generations irreproducible; identical seeds must give identical
        tensors."""
        rf = RectifiedFlow()
        a = rf.sample(trained_model, shape=(64, 2), num_steps=10,
                      generator=torch.Generator().manual_seed(3))
        b = rf.sample(trained_model, shape=(64, 2), num_steps=10,
                      generator=torch.Generator().manual_seed(3))
        assert torch.equal(a, b)

    def test_untrained_model_samples_differ_from_trained(self, trained_model):
        """Defect risk (control leg): the distribution checks above must be
        *sensitive* - an untrained model must fail them, otherwise they
        assert nothing. Verified here once so the suite's diagnostics stay
        meaningful."""
        torch.manual_seed(123)
        untrained = _VelocityMLP()
        rf = RectifiedFlow()
        s = rf.sample(
            untrained, shape=(512, 2), num_steps=50,
            generator=torch.Generator().manual_seed(1),
        )
        r = s.norm(dim=-1)
        trained_ok = 1.75 < float(r.mean()) < 2.25
        assert not trained_ok, float(r.mean())
