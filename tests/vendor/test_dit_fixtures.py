"""Tests for the synthetic image-field fixture generators.

Every test's docstring names the defect risk it mitigates. The generators
exist to inject *specific statistical behaviours* into the training set;
a generator that silently loses its signature (wrong spectrum, no tails,
no sparsity) would keep every downstream training test green while
testing a much easier task than intended. So each family is checked
against its intended signature - measured over several seeds with
thresholds set from measurements with margin - and the families with
analytic ground truth (advection, diffusion, spherical harmonics) are
checked against independently derived closed forms.
"""

from __future__ import annotations

import math

import pytest
import torch

from fixtures.synthetic_images import (
    CHANNELS,
    FAMILY_NAMES,
    HEIGHT,
    WIDTH,
    _assoc_legendre,
    generate_dataset,
    generate_field,
    generate_sample,
    lowres_cond,
    sample_family,
)


def _fields(family: str, seeds=10, **params):
    out = []
    for i in range(seeds):
        rng = torch.Generator().manual_seed(100 + i)
        out.append(generate_field(family, rng, **params))
    return out


def _hf_fraction(field: torch.Tensor, k_cut: float = 3.0) -> float:
    """Fraction of spectral energy above |k| = k_cut (2-D rfft)."""
    power = torch.fft.rfft2(field).abs().square()
    h, w = field.shape
    ky = torch.fft.fftfreq(h, d=1 / h).abs()
    kx = torch.fft.rfftfreq(w, d=1 / w).abs()
    kmag = (ky[:, None] ** 2 + kx[None, :] ** 2).sqrt()
    total = power.sum()
    return float(power[kmag > k_cut].sum() / total)


def _skew(field: torch.Tensor) -> float:
    f = field - field.mean()
    return float((f**3).mean() / f.std() ** 3)


def _kurtosis(field: torch.Tensor) -> float:
    f = field - field.mean()
    return float((f**4).mean() / f.std() ** 4)


class TestDeterminismAndComposition:
    def test_same_seed_is_bitwise_identical(self):
        """Defect risk: the training set must be a deterministic function
        of the seed - if any family drew from the global RNG (or from
        hash-order-dependent iteration), runs would differ and every
        loss/convergence number in the training tests would be
        unreproducible."""
        a = generate_dataset(num_samples=40, seed=7)
        b = generate_dataset(num_samples=40, seed=7)
        assert torch.equal(a, b)

    def test_different_seeds_differ(self):
        a = generate_dataset(num_samples=40, seed=7)
        b = generate_dataset(num_samples=40, seed=8)
        assert not torch.equal(a, b)

    def test_builder_matches_per_sample_construction(self):
        """Oracle: the dataset builder must be exactly the documented
        per-sample loop (family cycling + one generator stream + per-
        channel standardisation). A builder that re-seeded per sample,
        reordered families or standardised across channels would still
        'look fine' statistically - this pins the construction itself."""
        ds = generate_dataset(num_samples=7, seed=123, channels=2, height=8, width=8)
        rng = torch.Generator().manual_seed(123)
        expected = torch.stack([
            generate_sample(sample_family(i), rng, channels=2, height=8, width=8)
            for i in range(7)
        ])
        assert torch.equal(ds, expected)

    def test_default_geometry_and_finiteness(self):
        """Defect risk: the training task is defined on (C=4, H=16, W=16)
        images with a factor-4 condition; a silent geometry change would
        desynchronise the fixtures from the training/model config."""
        ds = generate_dataset()
        assert ds.shape == (1000, CHANNELS, HEIGHT, WIDTH)
        assert ds.dtype == torch.float32
        assert torch.isfinite(ds).all()

    def test_family_cycling_covers_all_families_equally(self):
        """Defect risk: the 1000-sample set must be 100 per family (the
        diversity contract); a cycling bug would over-represent some
        families and the set would lose its statistical breadth."""
        assert [sample_family(i) for i in range(10)] == list(FAMILY_NAMES)
        assert sample_family(1000) == FAMILY_NAMES[0]
        assert sample_family(1013) == FAMILY_NAMES[3]

    def test_channels_are_standardised(self):
        """Defect risk: unstandardised channels (e.g. lognormal values of
        order exp(3) or Pareto extremes of order 1e4) would blow up the
        velocity-target scale and destabilise training for exactly the
        families that are supposed to be *hard*, not unstable. Every
        channel of every sample must be zero-mean unit-variance."""
        ds = generate_dataset(num_samples=50, seed=5)
        means = ds.mean(dim=(2, 3))
        stds = ds.std(dim=(2, 3))
        assert torch.all(mees_abs := means.abs() < 1e-4), means.abs().max()
        assert torch.all((stds - 1.0).abs() < 1e-3), stds

    def test_samples_are_distinct(self):
        """Defect risk: a generator bug (e.g. a family ignoring its rng)
        could produce duplicated samples - the model would then memorise
        fewer unique patterns and convergence claims would overstate."""
        ds = generate_dataset(num_samples=100, seed=3)
        flat = ds.reshape(100, -1)
        assert len({tuple(row.tolist()) for row in flat}) == 100

    def test_unknown_family_and_bad_rng_fail_loudly(self):
        """Failure paths: a typo'd family name must not silently fall back
        to some default; a global-RNG call path must be rejected."""
        with pytest.raises(ValueError, match="unknown family"):
            generate_field("fourier_sum", torch.Generator().manual_seed(0))
        with pytest.raises(TypeError, match="torch.Generator"):
            generate_field("fourier", None)

    def test_bad_sample_count_fails_loudly(self):
        with pytest.raises(ValueError, match="positive integer"):
            generate_dataset(num_samples=0)


class TestFamilySignatures:
    def test_fourier_is_smooth_and_dense(self):
        """Signature: the dense-smooth family must put (almost) no energy
        above |k| = 3 - measured 0.000 across seeds. If the wavenumber
        range crept up, this family would silently become the rough one
        and the smooth corner of the behaviour matrix would be empty."""
        for f in _fields("fourier", seeds=10):
            assert _hf_fraction(f) < 1e-3
            assert float(f.std()) > 0.1  # dense: no near-flat draws

    def test_gaussian_spikes_are_sparse(self):
        """Signature: sparsity/intermittency - most of the field must be
        background. Measured >= 0.78 of pixels below 15% of the max over
        seeds; threshold set with margin. If spike widths grew, the
        family would become a smooth Gaussian mixture and the sparse
        corner of the matrix would be empty."""
        for f in _fields("gaussian_spikes", seeds=10):
            magnitude = f.abs()
            background = float((magnitude < 0.15 * magnitude.max()).float().mean())
            assert background > 0.7

    def test_lognormal_is_positive_and_skewed(self):
        """Signature: positivity + strong right skew. Measured skew in
        [1.4, 11.5]. A base field with too few waves has an arcsine
        (bimodal) marginal and exp of it is *not* skewed - the exact
        silent failure this family must not have."""
        for f in _fields("lognormal", seeds=10):
            assert float(f.min()) > 0
            assert _skew(f) > 1.0

    def test_pareto_has_heavy_tails(self):
        """Signature: kurtosis clearly above the Gaussian's 3 (measured
        >= 3.8 over seeds, median ~9) - extremes dominate the moments.
        A too-gentle logistic would clip the tail and the family would
        degrade to a mild unimodal map."""
        kurts = sorted(_kurtosis(f) for f in _fields("pareto", seeds=30))
        assert kurts[0] > 3.5, kurts[0]
        assert kurts[15] > 5.0  # median-ish across seeds

    def test_saturated_is_bounded_and_saturates(self):
        """Signature: outputs bounded in [-1, 1] for every draw, and the
        nonlinearity actually saturates for a strong draw (k = 6): a
        k=0 draw would be a plain linear pass-through of the base field
        - not the saturation behaviour this family exists to inject."""
        for f in _fields("saturated", seeds=10):
            assert float(f.max()) <= 1.0 + 1e-6
            assert float(f.min()) >= -1.0 - 1e-6
        strong = _fields("saturated", seeds=5, k=6.0)
        for f in strong:
            assert float((f.abs() > 0.9).float().mean()) > 0.1

    def test_fronts_are_bounded_with_narrow_transitions(self):
        """Signature: step-like fields in [0, 1] whose transition band is
        narrow (measured <= 0.16 of pixels in (0.1, 0.9); a wide epsilon
        would make this a soft gradient field, not a front)."""
        for f in _fields("fronts", seeds=10):
            assert float(f.min()) >= -1e-6 and float(f.max()) <= 1.0 + 1e-6
            transition = float(((f > 0.1) & (f < 0.9)).float().mean())
            assert transition < 0.4

    def test_power_law_has_a_rough_decaying_spectrum(self):
        """Signature: a genuine broadband (turbulence-like) spectrum -
        energy above |k|=3 (measured 0.04-0.30; the smooth families have
        ~0), decaying with |k| (the |k|=4 ring holds at most ~10% of the
        |k|=1 ring's energy). A spectrum bug that sampled (k, phi) and
        (-k, -phi) as separate modes would make paired random phases
        interfere frequency-by-frequency and the measured spectrum would
        go erratic - this test is what caught exactly that."""
        for f in _fields("power_law", seeds=10):
            hf = _hf_fraction(f)
            assert 0.01 < hf < 0.6
        f = _fields("power_law", seeds=1, beta=5.0 / 6.0)[0]
        power = torch.fft.rfft2(f).abs().square()
        ky = torch.fft.fftfreq(16, d=1 / 16).abs()
        kx = torch.fft.rfftfreq(16, d=1 / 16).abs()
        kmag = (ky[:, None] ** 2 + kx[None, :] ** 2).sqrt()
        ring = lambda k: float(power[(kmag - k).abs() < 0.1].mean())
        assert ring(4.0) < 0.3 * ring(1.0)

    def test_spherical_harmonics_match_textbook_legendre(self):
        """Oracle: the associated-Legendre recurrence against textbook
        polynomials (independent closed forms). A recurrence typo (wrong
        factor, wrong phase) still produces smooth plausible fields - only
        closed forms can catch it."""
        x = torch.linspace(-0.99, 0.99, 101, dtype=torch.float64)
        checks = [
            ((2, 0), (3 * x**2 - 1) / 2),
            ((3, 0), (5 * x**3 - 3 * x) / 2),
            ((1, 1), -torch.sqrt(1 - x**2)),
            ((2, 1), -3 * x * torch.sqrt(1 - x**2)),
            ((2, 2), 3 * (1 - x**2)),
            ((3, 3), -15 * (1 - x**2) ** 1.5),
        ]
        for (l, m), expected in checks:
            assert torch.allclose(_assoc_legendre(l, m, x), expected, atol=1e-12), (l, m)
        with pytest.raises(ValueError):
            _assoc_legendre(1, 2, x)

    def test_spherical_harmonics_are_band_limited(self):
        """Signature: with lmax = 2 the field must live at low frequencies:
        P_l^m(cos theta) contains cos(k theta) for k in {l, l-2, ...}, and
        theta spans half a period per row, so row frequencies are k/2
        (<= 1 here) while columns carry m <= 2 - nominal |k| <= ~2.3.
        The odd-l components sit at half-integer row frequencies and leak
        across DFT bins by construction (measured <= 0.0023 above |k|=3);
        a wrong grid mapping (doubled theta range or phi period) pushes
        genuine energy above the band, an order of magnitude more."""
        for f in _fields("spherical_harmonics", seeds=5, lmax=2):
            assert _hf_fraction(f, k_cut=3.0) < 0.01

    def test_advection_translation_damping_oracle(self):
        """Oracle: with the direction pinned to the row axis, the exact
        advection solution is a circular row shift times the damping
        factor: f(t=1) == e^{-lambda} * roll(f(t=0), speed*height rows).
        The analytic future state is the whole point of this family; a
        sign error in the traveling coordinate fails this immediately
        (measured error ~1e-7)."""
        kwargs = dict(speed=0.25, damping=0.3, angle=0.0, num_harmonics=3)
        f0 = generate_field("advection", torch.Generator().manual_seed(7), t=0.0, **kwargs)
        f1 = generate_field("advection", torch.Generator().manual_seed(7), t=1.0, **kwargs)
        expected = math.exp(-0.3) * torch.roll(f0, shifts=4, dims=0)
        assert torch.allclose(f1, expected, atol=1e-5)

    def test_diffusion_decay_oracle(self):
        """Oracle: the heat-equation solution's DFT coefficients must decay
        exactly as e^{-nu |k|^2 dt} between two snapshots with identical
        modes (same override set -> same draws). A wrong decay (e.g.
        |k| instead of |k|^2, or t applied after the draw) shows up as an
        O(1) coefficient error; measured ~1e-5."""
        f0 = generate_field("diffusion", torch.Generator().manual_seed(11), t=0.0, nu=2.0)
        f1 = generate_field("diffusion", torch.Generator().manual_seed(11), t=0.25, nu=2.0)
        s0 = torch.fft.rfft2(f0).abs()
        s1 = torch.fft.rfft2(f1).abs()
        ky = torch.arange(16, dtype=torch.float64)
        ky = torch.where(ky > 8, 16 - ky, ky)
        kx = torch.arange(9, dtype=torch.float64)
        kmag2 = (ky[:, None] ** 2 + kx[None, :] ** 2)
        expected = torch.exp(-2.0 * kmag2 * 0.25) * s0
        assert (s1 - expected).abs().max() < 0.05

    def test_diffusion_smooths_with_time(self):
        """Signature (behavioural): with identical modes, a later snapshot
        must hold less high-frequency energy - the family's scale-
        dependent smoothing direction. An inverted decay (growing high
        modes) would train the model on anti-diffusive fields."""
        f0 = generate_field("diffusion", torch.Generator().manual_seed(13), t=0.0)
        f1 = generate_field("diffusion", torch.Generator().manual_seed(13), t=0.45)
        assert _hf_fraction(f1) < _hf_fraction(f0)


class TestLowresCond:
    def test_matches_hand_derived_nearest_then_bilinear(self):
        """Oracle: the condition is nearest downsampling (rows/cols
        0, 4, 8, 12 - asserted by the slicing) followed by bilinar
        upsampling whose weights are derived by hand from the documented
        align_corners=False pixel-centre mapping with border clamping.
        A wrong mode (bicubic leak, align_corners flip) or a wrong index
        map fails against these hand weights."""
        x = torch.arange(16 * 16, dtype=torch.float32).reshape(1, 1, 16, 16)
        cond = lowres_cond(x, factor=4)
        coarse = x[0, 0, ::4, ::4]                       # nearest: 0,4,8,12
        # 1-D bilinear weights: src = (r + 0.5)/4 - 0.5, clamped to [0, 3]
        w = torch.zeros(16, 4)
        for r in range(16):
            src = (r + 0.5) / 4.0 - 0.5
            src = min(max(src, 0.0), 3.0)
            c = int(src)
            if c == 3:
                w[r, 3] = 1.0
            else:
                w[r, c] = 1.0 - (src - c)
                w[r, c + 1] = src - c
        expected = w @ coarse @ w.T
        assert torch.allclose(cond[0, 0], expected, atol=1e-4)

    def test_batched_matches_single(self):
        """Defect risk: the batched and single-image paths must agree - a
        reshaping slip would corrupt a whole training batch while single-
        image spot checks still pass."""
        g = torch.Generator().manual_seed(0)
        images = torch.randn(3, 4, 16, 16, generator=g)
        batched = lowres_cond(images)
        for i in range(3):
            assert torch.equal(batched[i], lowres_cond(images[i]))

    def test_condition_degrades_but_informs(self):
        """The task-definition invariant: the condition must differ from
        the image (degraded - otherwise the task is trivial) while still
        correlating with it (informative - otherwise the task is
        impossible). Measured MSE ~0.92, mean per-sample correlation
        ~0.43 on the default set."""
        images = generate_dataset(num_samples=100, seed=2)
        conds = lowres_cond(images)
        mse = float((conds - images).square().mean())
        assert 0.05 < mse < 2.0
        x = images.reshape(100, -1)
        c = conds.reshape(100, -1)
        x = x - x.mean(-1, keepdim=True)
        c = c - c.mean(-1, keepdim=True)
        corr = (x * c).sum(-1) / (x.norm(dim=-1) * c.norm(dim=-1))
        assert float(corr.mean()) > 0.2

    def test_failure_paths(self):
        """Failure paths: non-divisible sizes, integer images and wrong
        ranks must fail loudly - silent nearest rounding or dtype
        promotion would change the task definition under the caller."""
        with pytest.raises(ValueError, match="divisible"):
            lowres_cond(torch.randn(1, 4, 10, 16), factor=4)
        with pytest.raises(ValueError, match="floating point"):
            lowres_cond(torch.ones(4, 16, 16, dtype=torch.int64))
        with pytest.raises(ValueError, match=r"\[C, H, W\]"):
            lowres_cond(torch.randn(16, 16))
        with pytest.raises(ValueError, match="positive integer"):
            lowres_cond(torch.randn(4, 16, 16), factor=0)
