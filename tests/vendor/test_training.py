"""Tests for the flow matching training objective.

Strategy (per the testing-fixture design): never trust the production code
to check itself. Expected values come from (a) the straight-path oracle
written independently, (b) the *general* Gaussian conditional flow-matching
formula ``u_t(x|z) = (a' - (b'/b) a) z + (b'/b) x`` specialised to the RF
path, and (c) hand-computed reductions. Together these catch swapped
endpoints, sign errors, wrong path coefficients, batching mistakes and
reduction semantics without training any network.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from training.rectified_flow import FlowMatchingLoss, LogitNormalTimeSampler, UniformTimeSampler

from fixtures.probability_paths import GaussianPathOracle, StraightPathOracle

B, D = 4, 3


class _PerfectModel:
    """Returns the exact conditional velocity for the (x0, eps) it is fed.

    Built by *capturing* eps/x0 through the tuple the test controls, not by
    calling production target code: the test computes eps - x0 itself.
    """

    def __init__(self, x0, eps):
        self.x0, self.eps = x0, eps
        self.seen_t = []

    def __call__(self, xt, t, **kwargs):
        self.seen_t.append(t.clone())
        return self.eps - self.x0


class _SpyModel:
    """Records every (x_t, t) it receives and returns zeros of the right
    shape — for verifying plumbing (time sampler reached the model,
    conditioning forwarded, etc.)."""

    def __init__(self):
        self.calls = []

    def __call__(self, xt, t, **kwargs):
        self.calls.append((xt.clone(), t.clone(), dict(kwargs)))
        return torch.zeros_like(xt)


class _TinyVelocityNet(nn.Module):
    """Minimal real nn.Module: input (x_t, t) -> velocity MLP.

    Only used where a genuine module is required (gradient flow); analytic
    oracles carry the correctness burden everywhere else.
    """

    def __init__(self, dim=D, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, x, t, **kwargs):
        if t.ndim == 1 and x.ndim == 2:
            tin = t.unsqueeze(-1)
        else:
            tin = t.reshape(*t.shape, *([1] * (x.ndim - t.ndim)))
        return self.net(torch.cat([x, tin.to(x.dtype)], dim=-1))


def _make_x0(make_generator, shape=(B, D), dtype=torch.float32, seed=0):
    return torch.randn(*shape, generator=make_generator(seed), dtype=dtype)


class TestPrepareTrainingSample:
    def test_xt_and_target_match_independent_oracles(self, make_generator):
        """Defect risk: prepare_training_sample composes noise/time/path/target;
        comparing both outputs against oracles written from first principles
        catches any composition bug (wrong argument order, double-sampled
        noise, t applied elementwise)."""
        gen = make_generator(0)
        x0 = _make_x0(make_generator)
        loss = FlowMatchingLoss(time_sampler=UniformTimeSampler())

        # Draw eps/t the way the implementation must: noise first, then time.
        eps = torch.randn(x0.shape, generator=gen, dtype=x0.dtype)
        t = torch.rand(B, generator=gen, dtype=x0.dtype)

        sample = loss.prepare_training_sample(x0, generator=make_generator(0))
        oracle = StraightPathOracle()
        torch.testing.assert_close(sample.xt, oracle.path(x0, eps, t))
        torch.testing.assert_close(sample.target, oracle.velocity(x0, eps, t))

    def test_rf_target_collapses_from_general_gaussian_cfm_formula(self, make_generator):
        """The strongest cross-check in the suite. The *general* conditional
        flow matching target for p_t(x|z) = N(a_t z, b_t^2 I) is
        u_t = (a' - (b'/b) a) z + (b'/b) x. Substituting the RF path
        a_t = 1-t, b_t = t must collapse it to eps - x0. The oracle derives
        the target through completely different algebra than production, so
        a shared bug cannot pass this test."""
        oracle = GaussianPathOracle.rectified_flow()
        loss = FlowMatchingLoss()
        x0 = _make_x0(make_generator, seed=1)
        eps = torch.randn(B, D, generator=make_generator(2))
        for t_val in (0.1, 0.35, 0.5, 0.8):
            t = torch.full((B,), t_val)
            sample = loss.prepare_training_sample(x0, eps=eps, t=t)
            expected = oracle.target_velocity(sample.xt, z=x0, t=t_val)
            torch.testing.assert_close(
                sample.target, expected, rtol=1e-5, atol=1e-6,
                msg=lambda m: f"mismatch at t={t_val}: {m}",
            )
            # And the path point itself matches the general oracle:
            torch.testing.assert_close(sample.xt, oracle.sample_xt(x0, eps, t_val))

    def test_endpoint_conventions_hold_through_composition(self, make_generator):
        """Defect risk: composition could break the endpoint identities
        (data@t=0, noise@t=1) even if the path module alone is correct —
        e.g. t mis-batched so only some rows hit the endpoints."""
        x0 = _make_x0(make_generator)
        eps = torch.randn(B, D, generator=make_generator(3))
        loss = FlowMatchingLoss()
        s0 = loss.prepare_training_sample(x0, eps=eps, t=torch.zeros(B))
        s1 = loss.prepare_training_sample(x0, eps=eps, t=torch.ones(B))
        torch.testing.assert_close(s0.xt, x0)
        torch.testing.assert_close(s1.xt, eps)
        torch.testing.assert_close(s0.target, eps - x0)
        torch.testing.assert_close(s1.target, eps - x0)

    def test_per_sample_timesteps_reach_model_correctly(self, make_generator):
        """Defect risk: each batch element must be interpolated with its own
        t; a reshape bug would mix rows. Row-wise verification with
        t = [0, 1/3, 2/3, 1] makes every row independently checkable."""
        x0 = _make_x0(make_generator)
        eps = torch.randn(B, D, generator=make_generator(4))
        t = torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        s = FlowMatchingLoss().prepare_training_sample(x0, eps=eps, t=t)
        for i in range(B):
            torch.testing.assert_close(s.xt[i], (1 - t[i]) * x0[i] + t[i] * eps[i])

    def test_explicit_eps_and_t_skip_sampling(self, make_generator):
        """Defect risk: if explicit eps/t were re-sampled (ignored), tests
        seeded through the generator would silently pass while real callers
        lose determinism. A generator that would produce different values
        proves no re-sampling happened."""
        x0 = _make_x0(make_generator)
        eps = torch.randn(B, D, generator=make_generator(100))
        t = torch.full((B,), 0.25)
        s = FlowMatchingLoss().prepare_training_sample(x0, eps=eps, t=t)
        torch.testing.assert_close(s.eps, eps)
        torch.testing.assert_close(s.t, t)

    def test_generator_reproducibility_and_order(self, make_generator):
        """Defect risk: the noise-then-time draw order is part of the
        reproducibility contract (tests above depend on it); two identical
        seeds must produce identical (xt, t)."""
        loss = FlowMatchingLoss(time_sampler=UniformTimeSampler())
        x0 = _make_x0(make_generator)
        a = loss.prepare_training_sample(x0, generator=make_generator(7))
        b = loss.prepare_training_sample(x0, generator=make_generator(7))
        torch.testing.assert_close(a.xt, b.xt)
        torch.testing.assert_close(a.t, b.t)
        torch.testing.assert_close(a.eps, b.eps)

    def test_default_time_sampler_is_paper_preferred_logit_normal(self):
        """Defect risk: the paper's finding is that logit-normal(0, 1)
        beats uniform; silently defaulting to uniform would change every
        experiment that relies on the documented default."""
        loss = FlowMatchingLoss()
        assert isinstance(loss.time_sampler, LogitNormalTimeSampler)
        assert loss.time_sampler.mean == 0.0 and loss.time_sampler.std == 1.0

    def test_dtype_and_layout_agility(self, make_generator):
        """Defect risk: hard-coded shapes or dtype downcasts would break
        latents/tokens/float64; exercise [B] (batch of scalars) and
        [B, C, H, W] in both precisions."""
        for shape in [(8,), (2, 3, 4, 5)]:
            for dtype in (torch.float32, torch.float64):
                x0 = _make_x0(make_generator, shape=shape, dtype=dtype, seed=9)
                s = FlowMatchingLoss().prepare_training_sample(
                    x0, generator=make_generator(9)
                )
                assert s.xt.shape == shape and s.xt.dtype == dtype
                assert s.t.dtype == dtype and s.t.shape == (shape[0],)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
    def test_cuda_pipeline(self, make_generator):
        """Defect risk: device mismatches (noise on CPU, t on CPU) only
        appear under CUDA; the whole prepare path must stay on-device."""
        x0 = _make_x0(make_generator).cuda()
        s = FlowMatchingLoss().prepare_training_sample(
            x0, generator=torch.Generator(device="cuda").manual_seed(0)
        )
        assert s.xt.is_cuda and s.t.is_cuda and s.target.is_cuda


class TestPrepareTrainingSampleFailurePaths:
    def test_rejects_integer_data(self, make_generator):
        """Defect risk: integer x0 flows into truncating arithmetic."""
        with pytest.raises(ValueError, match="floating point"):
            FlowMatchingLoss().prepare_training_sample(torch.ones(B, D, dtype=torch.int64))

    def test_rejects_zero_dim_data(self):
        """Defect risk: 0-dim input has no batch axis for per-sample t."""
        with pytest.raises(ValueError, match="batch"):
            FlowMatchingLoss().prepare_training_sample(torch.tensor(3.14))

    def test_rejects_mismatched_eps(self, make_generator):
        """Defect risk: externally supplied eps of the wrong shape/dtype
        would broadcast-fabricate data instead of failing."""
        x0 = _make_x0(make_generator)
        loss = FlowMatchingLoss()
        with pytest.raises(ValueError, match="shape"):
            loss.prepare_training_sample(x0, eps=torch.randn(B, D + 1))
        with pytest.raises(ValueError, match="dtype"):
            loss.prepare_training_sample(x0, eps=torch.randn(B, D, dtype=torch.float64))

    def test_rejects_out_of_range_or_misbatched_t(self, make_generator):
        """Defect risk: out-of-range t extrapolates the path; a mis-batched
        t silently mixes batch elements. Both must fail loudly."""
        x0 = _make_x0(make_generator)
        loss = FlowMatchingLoss()
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            loss.prepare_training_sample(x0, t=torch.full((B,), 1.5))
        with pytest.raises(ValueError, match="batch size"):
            loss.prepare_training_sample(x0, t=torch.rand(B + 2))
        with pytest.raises(ValueError, match="1-D"):
            loss.prepare_training_sample(x0, t=torch.rand(B, 1))


class TestLossReduction:
    def test_known_values_for_each_reduction(self):
        """Defect risk: mean/sum/none have different denominators; a wrong
        reduction silently rescales the learning rate. Hand-computed values
        on a 2-element example pin all three semantics exactly."""
        pred = torch.tensor([1.0, 2.0])
        target = torch.tensor([0.0, 0.0])
        assert torch.isclose(
            FlowMatchingLoss(reduction="mean").loss(pred, target),
            torch.tensor((1.0 + 4.0) / 2.0),
        )
        assert torch.isclose(
            FlowMatchingLoss(reduction="sum").loss(pred, target),
            torch.tensor(5.0),
        )
        none = FlowMatchingLoss(reduction="none").loss(pred, target)
        torch.testing.assert_close(none, torch.tensor([1.0, 4.0]))

    def test_perfect_model_yields_zero_loss(self, make_generator):
        """Defect risk: the loss must be *exactly* zero for the exact
        conditional velocity — any positive floor indicates the target was
        built from different (x0, eps) than the model was evaluated
        against."""
        x0 = _make_x0(make_generator)
        eps = torch.randn(B, D, generator=make_generator(11))
        loss = FlowMatchingLoss()
        out = loss(_PerfectModel(x0, eps), x0, eps=eps, t=torch.full((B,), 0.3))
        assert float(out) == 0.0
        out_none = FlowMatchingLoss(reduction="none")(
            _PerfectModel(x0, eps), x0, eps=eps, t=torch.full((B,), 0.3)
        )
        assert float(out_none.abs().max()) == 0.0

    def test_invalid_reduction_rejected(self):
        """Failure path: typo'd reductions must not fall back to a default."""
        with pytest.raises(ValueError, match="reduction"):
            FlowMatchingLoss(reduction="aviary")

    def test_pred_target_shape_mismatch_rejected(self):
        """Defect risk: shape-mismatched pred would sometimes *broadcast*
        into a valid-looking loss (e.g. [B,1] vs [B,D]), hiding a broken
        model head; exact shape equality is required."""
        loss = FlowMatchingLoss()
        with pytest.raises(ValueError, match="shape"):
            loss.loss(torch.zeros(2, 1), torch.zeros(2, 3))


class TestForwardPlumbing:
    def test_time_sampler_output_reaches_model(self, make_generator):
        """Defect risk: the loss could sample t but fail to pass the same t
        to the model (or pass a stale one). A stub sampler returning a
        distinctive constant makes any deviation visible."""
        class _ConstantSampler:
            def __init__(self, value):
                self.value = value

            def sample(self, batch_size, *, device=None, dtype=torch.float32, generator=None):
                return torch.full((batch_size,), self.value, device=device, dtype=dtype)

        x0 = _make_x0(make_generator)
        spy = _SpyModel()
        FlowMatchingLoss(time_sampler=_ConstantSampler(0.37))(spy, x0)
        seen_xt, seen_t, _ = spy.calls[0]
        assert torch.allclose(seen_t, torch.full((B,), 0.37))
        assert seen_xt.shape == x0.shape

    def test_model_kwargs_forwarded_verbatim(self, make_generator):
        """Defect risk: conditioning (text embeddings, class labels) is a
        core consumer feature; kwargs must reach the model untouched."""
        x0 = _make_x0(make_generator)
        spy = _SpyModel()
        ctx = {"context": torch.randn(B, 7), "flag": True}
        FlowMatchingLoss()(spy, x0, model_kwargs=ctx)
        _, _, seen_kwargs = spy.calls[0]
        assert set(seen_kwargs) == {"context", "flag"}
        torch.testing.assert_close(seen_kwargs["context"], ctx["context"])
        assert seen_kwargs["flag"] is True

    def test_gradient_flows_to_model_parameters(self, make_generator):
        """Defect risk: a detached x_t or target (a plausible no_grad slip
        during sampling) silently trains nothing. Gradients must appear on
        every parameter after backward."""
        torch.manual_seed(0)
        model = _TinyVelocityNet()
        x0 = _make_x0(make_generator)
        loss = FlowMatchingLoss()
        value = loss(model, x0)
        value.backward()
        assert value.requires_grad
        grads = [p.grad for p in model.parameters()]
        assert all(g is not None for g in grads)
        assert all(float(g.abs().sum()) > 0 for g in grads)

    def test_full_train_step_reduces_loss_on_fixed_batch(self, make_generator):
        """Defect risk: end-to-end trainability (loss -> backward -> step)
        can break even when every piece is individually correct (a detached
        x_t, a no-op optimizer, stale targets). Fix the coupling (eps and t
        supplied explicitly) so every step regresses the *same* tuple:
        the task becomes pure memorisation, so the loss must collapse;
        any break in the chain shows up as a flat loss. Empirically the
        seeded run reaches ~4% of the initial loss; we assert <10% for
        margin. (With fresh noise each step the target eps - x0 is only
        identifiable up to posterior variance, so the loss *cannot* reach
        zero — that floor is a property of the objective, not a bug.)"""
        torch.manual_seed(0)
        model = _TinyVelocityNet()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        loss_fn = FlowMatchingLoss()
        gen = make_generator(0)
        x0 = _make_x0(make_generator, shape=(32, D))
        eps = torch.randn(32, D, generator=gen)
        t = torch.rand(32, generator=gen)
        values = []
        for _ in range(300):
            opt.zero_grad()
            v = loss_fn(model, x0, eps=eps, t=t)
            v.backward()
            opt.step()
            values.append(float(v))
        assert values[-1] < values[0] * 0.10, values[-5:]

    def test_model_output_shape_validated(self, make_generator):
        """Failure path: a model emitting a wrong-shape velocity must raise
        (broadcasting could otherwise fake a valid loss)."""
        x0 = _make_x0(make_generator)

        class _BadModel:
            def __call__(self, xt, t, **kw):
                return torch.zeros(xt.shape[0], 1)

        with pytest.raises(ValueError, match="shape"):
            FlowMatchingLoss()(_BadModel(), x0)

    def test_non_callable_time_sampler_rejected(self):
        """Failure path: construction-time validation beats a confusing
        AttributeError on the first training step."""
        with pytest.raises(TypeError, match="time_sampler"):
            FlowMatchingLoss(time_sampler=object())
