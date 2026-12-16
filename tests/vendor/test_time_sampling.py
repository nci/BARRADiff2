"""Tests for timestep distributions (uniform and logit-normal).

The timestep distribution is the paper's one "easily overlooked but
practically important" training-side knob: it must stay inside [0, 1], be
reproducible through explicit generators, and reproduce the logit-normal
shape (mass concentrated on intermediate timesteps) rather than merely
"some bounded distribution".
"""

from __future__ import annotations

import pytest
import torch

from training.rectified_flow import (
    LogitNormalTimeSampler,
    UniformTimeSampler,
    make_time_sampler,
)

N = 200_000  # large enough for ~1e-3-level moment assertions with fixed seeds


class TestUniformTimeSampler:
    def test_support_is_unit_interval(self):
        """Defect risk: timesteps outside [0, 1] silently extrapolate the
        probability path; support must be verified on a large draw, not
        trusted from the implementation."""
        t = UniformTimeSampler().sample(N, generator=torch.Generator().manual_seed(0))
        assert float(t.min()) >= 0.0
        assert float(t.max()) < 1.0

    def test_moments_match_uniform_distribution(self):
        """Defect risk: a sampler that is uniform in *appearance* but biased
        (e.g. rounded, or scaled wrongly) would skew training emphasis.
        Mean 1/2 and std 1/sqrt(12) pin the distribution shape."""
        t = UniformTimeSampler().sample(N, generator=torch.Generator().manual_seed(1))
        assert abs(float(t.mean()) - 0.5) < 5e-3
        assert abs(float(t.std()) - (1.0 / 12.0) ** 0.5) < 5e-3

    def test_generator_reproducibility(self):
        """Defect risk: samplers that touch the global RNG make training
        runs irreproducible and tests order-dependent; identical seeds must
        give identical draws, different seeds different ones."""
        s = UniformTimeSampler()
        a = s.sample(64, generator=torch.Generator().manual_seed(123))
        b = s.sample(64, generator=torch.Generator().manual_seed(123))
        c = s.sample(64, generator=torch.Generator().manual_seed(124))
        torch.testing.assert_close(a, b)
        assert not torch.allclose(a, c)

    def test_dtype_device_and_empty_batch(self):
        """Defect risk: dtype/device leaks surface later as mixed-dtype
        arithmetic in the loss; batch_size=0 must produce a valid empty
        tensor (boundary), not a crash."""
        t32 = UniformTimeSampler().sample(4, dtype=torch.float32)
        t64 = UniformTimeSampler().sample(4, dtype=torch.float64)
        assert t32.dtype == torch.float32 and t64.dtype == torch.float64
        empty = UniformTimeSampler().sample(0)
        assert empty.shape == (0,)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
    def test_cuda_sample(self):
        """Defect risk: generator/device interaction differs on CUDA."""
        t = UniformTimeSampler().sample(8, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
        assert t.device.type == "cuda"


class TestLogitNormalTimeSampler:
    def test_support_strictly_inside_unit_interval(self):
        """Defect risk: sigmoid outputs must be strictly inside (0, 1);
        returning raw normals (a plausible slip) would break the path
        construction immediately."""
        t = LogitNormalTimeSampler().sample(N, generator=torch.Generator().manual_seed(0))
        assert float(t.min()) > 0.0
        assert float(t.max()) < 1.0

    def test_symmetric_parameters_give_symmetric_distribution(self):
        """Defect risk: the transform is t = sigmoid(u): with mean=0 the
        distribution must be symmetric about 0.5. Mean ~= median ~= 0.5
        catches an inverted logit, a wrong activation, or mean/std swapped
        into the wrong argument."""
        t = LogitNormalTimeSampler(mean=0.0, std=1.0).sample(
            N, generator=torch.Generator().manual_seed(2)
        )
        assert abs(float(t.mean()) - 0.5) < 5e-3
        assert abs(float(t.median()) - 0.5) < 5e-3

    def test_concentrates_mass_on_intermediate_timesteps(self):
        """Defect risk: the entire point of the logit-normal sampler (per
        the paper) is emphasising intermediate timesteps over the easy
        endpoints. For mean=0, std=1 the mass in [0.1, 0.9] must exceed the
        uniform baseline of 0.8 by a wide margin (theory: ~0.972)."""
        t = LogitNormalTimeSampler().sample(N, generator=torch.Generator().manual_seed(3))
        frac_middle = float(((t >= 0.1) & (t <= 0.9)).float().mean())
        assert frac_middle > 0.95, frac_middle

    def test_mean_shift_moves_distribution(self):
        """Defect risk: `mean` must act in logit space (pre-sigmoid); a
        sampler that ignored or double-applied it would keep mass near 0.5.
        With mean=2 the vast majority of mass must sit above 0.5."""
        t = LogitNormalTimeSampler(mean=2.0, std=1.0).sample(
            N, generator=torch.Generator().manual_seed(4)
        )
        assert float((t > 0.5).float().mean()) > 0.9
        assert float(t.mean()) > 0.75

    def test_matches_manual_sigmoid_of_normal(self):
        """Defect risk: the sampler must be literally t = sigmoid(randn*std
        + mean) as specified; comparing against the manual expression with
        the same generator pins the exact transform."""
        gen = torch.Generator().manual_seed(5)
        sampler = LogitNormalTimeSampler(mean=0.3, std=1.7)
        got = sampler.sample(1024, generator=gen)
        gen.manual_seed(5)
        expected = torch.sigmoid(torch.randn(1024, generator=gen) * 1.7 + 0.3)
        torch.testing.assert_close(got, expected)

    def test_zero_std_is_deterministic_boundary(self):
        """Boundary: std=0 degenerates to the constant timestep
        sigmoid(mean) for every draw — handy for debugging a single
        timestep, and it must not raise (only negative std is invalid)."""
        t = LogitNormalTimeSampler(mean=-0.5, std=0.0).sample(
            16, generator=torch.Generator().manual_seed(6)
        )
        torch.testing.assert_close(t, torch.full((16,), torch.sigmoid(torch.tensor(-0.5))))

    def test_generator_reproducibility(self):
        """Defect risk: as for the uniform sampler — reproducibility
        contract must hold for both distributions."""
        s = LogitNormalTimeSampler()
        a = s.sample(64, generator=torch.Generator().manual_seed(7))
        b = s.sample(64, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(a, b)

    def test_negative_std_raises(self):
        """Failure path: a negative std is a silent sign flip on half the
        batch in torch (randn * -1); it must be rejected at construction."""
        with pytest.raises(ValueError, match="non-negative"):
            LogitNormalTimeSampler(std=-0.5)

    def test_invalid_mean_type_raises(self):
        """Failure path: guard against non-numeric config values (e.g.
        strings from a config file) failing deep inside torch ops."""
        with pytest.raises(TypeError, match="mean"):
            LogitNormalTimeSampler(mean="0")


class TestMakeTimeSampler:
    def test_factory_builds_each_sampler_with_kwargs(self):
        """Defect risk: the factory is the config-facing surface; a wrong
        registry entry would build the wrong distribution and silently
        change an experiment."""
        assert isinstance(make_time_sampler("uniform"), UniformTimeSampler)
        s = make_time_sampler("logit_normal", mean=1.0, std=2.0)
        assert isinstance(s, LogitNormalTimeSampler)
        assert s.mean == 1.0 and s.std == 2.0

    def test_unknown_name_raises(self):
        """Failure path: typos in sampler names must fail loudly with the
        list of valid choices, not fall back to a default."""
        with pytest.raises(ValueError, match="logit_normal, uniform"):
            make_time_sampler("lognormal")  # common typo, must not match

    def test_batch_size_validation(self):
        """Failure path: negative sizes and non-int types must be rejected
        up front (they otherwise produce confusing deep errors)."""
        with pytest.raises(ValueError, match="non-negative"):
            UniformTimeSampler().sample(-1)
        with pytest.raises(TypeError, match="int"):
            UniformTimeSampler().sample(4.0)
        with pytest.raises(TypeError, match="int"):
            LogitNormalTimeSampler().sample(True)
