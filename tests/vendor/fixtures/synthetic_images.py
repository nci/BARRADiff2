"""Synthetic image-field fixture generators for DiT training data.

A deterministic generator of small multi-channel "images" whose channels
are drawn from ten analytic field families. The families form the
statistical-behaviour matrix the training fixtures are meant to cover -
each family targets a different structural property, so a model trained
on the mixture must handle all of them:

=====================  =====================================================
Family                Behaviour it injects
=====================  =====================================================
``fourier``           dense, smooth, multi-scale wave superposition
``gaussian_spikes``   sparsity / intermittency (few localized events)
``lognormal``         positive-only, strongly skewed fields
``pareto``            heavy tails / extremes (GPD-quantile mapping)
``saturated``         bounded, saturating nonlinearity (tanh / logistic)
``fronts``            sharp curved fronts (smoothed steps)
``power_law``         scale-invariant turbulence-like spectra (k^-beta)
``spherical_harmonics`` global smooth structure on a lat-lon grid
``advection``         damped traveling waves (nonstationary snapshots)
``diffusion``         heat-equation solutions (scale-dependent decay)
=====================  =====================================================

All families are closed-form functions of the pixel grid plus parameters
drawn from an explicit ``torch.Generator`` (never the global RNG), so the
whole training set is exactly reproducible from a seed. Every family
accepts parameter overrides (``generate_field("diffusion", rng, t=0.4)``)
which makes their analytic ground truth testable - overrides skip draws,
so two runs with the *same* override set share all other parameters.

Channels are affinely standardised per channel (zero mean, unit variance)
when samples are built: standardisation controls the *scale* for training
while preserving each family's distribution *shape* (heavy tails stay
heavy, sparse fields stay sparse).

The low-resolution conditioning companion of an image is
:func:`lowres_cond`: nearest-neighbour downsampling by ``factor`` then
bilinear upsampling back - a super-resolution task's degraded observation.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "FAMILY_NAMES",
    "generate_field",
    "generate_sample",
    "generate_dataset",
    "sample_family",
    "lowres_cond",
]

#: Family order fixes the composition of generated datasets: sample ``i``
#: uses family ``i % 10``.
FAMILY_NAMES = (
    "fourier",
    "gaussian_spikes",
    "lognormal",
    "pareto",
    "saturated",
    "fronts",
    "power_law",
    "spherical_harmonics",
    "advection",
    "diffusion",
)

#: Default fixture geometry (channels, height, width) of the training set.
CHANNELS = 4
HEIGHT = 16
WIDTH = 16
DOWNSAMPLE_FACTOR = 4


# ---------------------------------------------------------------------- #
# parameter drawing (explicit generator; overrides skip draws)
# ---------------------------------------------------------------------- #

def _draw_int(rng: torch.Generator, value: Optional[int], low: int, high: int) -> int:
    """Draw an int in [low, high); an explicit value skips the draw."""
    if value is not None:
        return int(value)
    return int(torch.randint(low, high, (1,), generator=rng))


def _draw_float(rng: torch.Generator, value: Optional[float], low: float, high: float) -> float:
    if value is not None:
        return float(value)
    return float(low + (high - low) * torch.rand(1, generator=rng))


def _draw_choice(rng: torch.Generator, value, choices: Sequence) -> object:
    if value is not None:
        return value
    return choices[int(torch.randint(len(choices), (1,), generator=rng))]


def _draw_normal(rng: torch.Generator) -> float:
    return float(torch.randn(1, generator=rng))


def _grid(height: int, width: int) -> tuple[Tensor, Tensor]:
    """Pixel-centre coordinates (row, col) in [0, 1): analytic fields are
    functions on the unit square, evaluated at pixel centres."""
    y = (torch.arange(height, dtype=torch.float64) + 0.5) / height
    x = (torch.arange(width, dtype=torch.float64) + 0.5) / width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return yy, xx


def _two_pi() -> float:
    return 2.0 * math.pi


# ---------------------------------------------------------------------- #
# analytic field families (raw fields, float64 math)
# ---------------------------------------------------------------------- #

def fourier(rng: torch.Generator, height: int, width: int,
            num_waves: Optional[int] = None, gamma: Optional[float] = None) -> Tensor:
    """Dense smooth multi-scale field: sum of A_i sin(2 pi (k_y y + k_x x) + phi)
    with integer wavenumbers |k| <= 2 (smooth by construction; rougher
    spectra are the power_law family's job) and amplitudes
    A_i = |k|^{-gamma} (gamma in [0, 1] controls the scale interaction,
    from flat to red spectra)."""
    yy, xx = _grid(height, width)
    num_waves = _draw_int(rng, num_waves, 3, 9)
    gamma = _draw_float(rng, gamma, 0.0, 1.0)
    field = torch.zeros_like(yy)
    for _ in range(num_waves):
        ky = _draw_int(rng, None, -2, 3)
        kx = _draw_int(rng, None, -2, 3)
        if ky == 0 and kx == 0:
            kx = 1
        amp = max(1.0, math.hypot(ky, kx)) ** (-gamma)
        phase = _draw_float(rng, None, 0.0, _two_pi())
        field = field + amp * torch.sin(_two_pi() * (ky * yy + kx * xx) + phase)
    return field


def gaussian_spikes(rng: torch.Generator, height: int, width: int,
                    num_spikes: Optional[int] = None) -> Tensor:
    """Sparse intermittent field: K << N anisotropic Gaussian bumps with
    sign-varying amplitudes over a zero background."""
    yy, xx = _grid(height, width)
    num_spikes = _draw_int(rng, num_spikes, 2, 7)
    field = torch.zeros_like(yy)
    for _ in range(num_spikes):
        cy = _draw_float(rng, None, 0.05, 0.95)
        cx = _draw_float(rng, None, 0.05, 0.95)
        sy = _draw_float(rng, None, 0.03, 0.10)
        sx = _draw_float(rng, None, 0.03, 0.10)
        amp = _draw_normal(rng)
        gauss = torch.exp(-((yy - cy) ** 2 / (2 * sy ** 2) + (xx - cx) ** 2 / (2 * sx ** 2)))
        field = field + amp * gauss
    return field


def lognormal(rng: torch.Generator, height: int, width: int,
              sigma: Optional[float] = None) -> Tensor:
    """exp of a smooth Gaussian field: positive-only, strongly skewed -
    the canonical shape of concentration-like variables. The base uses
    many equal-amplitude random-phase waves so its *marginal* is
    approximately Gaussian (a one- or two-wave base is arcsine-distributed
    and exp of it is not skewed at all - the shape this family exists
    to inject)."""
    base = fourier(rng, height, width, num_waves=_draw_int(rng, None, 6, 13), gamma=0.0)
    sigma = _draw_float(rng, sigma, 0.7, 1.8)
    return torch.exp(sigma * base)


def pareto(rng: torch.Generator, height: int, width: int,
           xi: Optional[float] = None, sigma: Optional[float] = None) -> Tensor:
    """Heavy-tail field with spatially organised extremes: a smooth field
    is mapped through the logistic into (0, 1) and through the
    generalised-Pareto quantile F^{-1}(u) = sigma/xi * ((1-u)^{-xi} - 1).
    The steep logistic (scale 3) pushes the smooth field's tails deep
    enough into (0, 1) for the Pareto tail to actually appear; extremes
    cluster where the smooth field is high - intermittent extremes
    rather than white noise."""
    base = fourier(rng, height, width, num_waves=_draw_int(rng, None, 6, 13), gamma=0.0)
    u = torch.sigmoid(3.0 * base).clamp(1e-4, 1.0 - 1e-4)
    xi = _draw_float(rng, xi, 0.4, 1.0)
    sigma = _draw_float(rng, sigma, 0.5, 2.0)
    return sigma / xi * ((1.0 - u) ** (-xi) - 1.0)


def saturated(rng: torch.Generator, height: int, width: int,
              kind: Optional[str] = None, k: Optional[float] = None) -> Tensor:
    """Bounded saturating field: tanh(k g) or a centred logistic, over a
    smooth base - the shape of variables that clip or saturate."""
    base = fourier(rng, height, width, num_waves=_draw_int(rng, None, 2, 5), gamma=0.5)
    kind = _draw_choice(rng, kind, ("tanh", "logistic"))
    k = _draw_float(rng, k, 1.0, 6.0)
    if kind == "tanh":
        return torch.tanh(k * base)
    return 2.0 * torch.sigmoid(2.0 * k * base) - 1.0


def fronts(rng: torch.Generator, height: int, width: int,
           epsilon: Optional[float] = None, level: Optional[float] = None) -> Tensor:
    """Sharp curved fronts: a smoothed step 0.5 (1 + tanh((g - level)/eps))
    along the level set of a smooth deflection field g - fronts whose
    width eps shrinks toward discontinuities."""
    base = fourier(rng, height, width, num_waves=_draw_int(rng, None, 2, 5), gamma=1.0)
    level = _draw_float(rng, level, -0.5, 0.5)
    epsilon = _draw_float(rng, epsilon, 0.02, 0.15)
    return 0.5 * (1.0 + torch.tanh((base - level) / epsilon))


def power_law(rng: torch.Generator, height: int, width: int,
              beta: Optional[float] = None) -> Tensor:
    """Scale-invariant field: f = sum_k A_k cos(2 pi k.x + phi_k) over a
    wavenumber lattice with A_k = |k|^{-beta}, beta in {5/6, 1, 3/2}
    (energy spectra k^{-5/3}, k^{-2}, k^{-3}). The lattice enumerates the
    frequency half-plane (kx > 0, plus kx = 0 with ky > 0) so every
    physical frequency appears exactly once - for a real cosine, (k, phi)
    and (-k, -phi) are the same mode, and sampling both makes their
    random phases interfere frequency by frequency. The |k| = 1 ring is
    always kept (it anchors the spectrum); higher rings are randomly
    subsampled for anisotropy. The turbulence-like benchmark spectrum."""
    yy, xx = _grid(height, width)
    beta = float(_draw_choice(rng, beta, (5.0 / 6.0, 1.0, 1.5)))
    field = torch.zeros_like(yy)
    for ky in range(-4, 5):
        for kx in range(0, 5):
            if ky == 0 and kx == 0:
                continue
            if kx == 0 and ky < 0:
                continue
            knorm = math.hypot(ky, kx)
            if knorm > 1.0 and torch.rand(1, generator=rng) < 0.5:
                continue
            phase = _draw_float(rng, None, 0.0, _two_pi())
            field = field + knorm ** (-beta) * torch.cos(_two_pi() * (ky * yy + kx * xx) + phase)
    return field


def _assoc_legendre(l: int, m: int, x: Tensor) -> Tensor:
    """Associated Legendre P_l^m(x) with the Condon-Shortley phase, by the
    standard stable recurrence (no derivatives, no factorials beyond the
    P_m^m seed). x in [-1, 1]."""
    if m < 0 or m > l:
        raise ValueError(f"requires 0 <= m <= l, got l={l}, m={m}.")
    pmm = torch.ones_like(x)
    if m > 0:
        somx2 = torch.sqrt(torch.clamp(1.0 - x * x, min=0.0))
        fact = 1.0
        for _ in range(m):
            pmm = -fact * somx2 * pmm
            fact += 2.0
    if l == m:
        return pmm
    pmmp1 = x * (2 * m + 1) * pmm
    if l == m + 1:
        return pmmp1
    pll = pmmp1
    for ll in range(m + 2, l + 1):
        pll = (x * (2 * ll - 1) * pmmp1 - (ll + m - 1) * pmm) / (ll - m)
        pmm, pmmp1 = pmmp1, pll
    return pll


def spherical_harmonics(rng: torch.Generator, height: int, width: int,
                        lmax: Optional[int] = None) -> Tensor:
    """Global smooth field on a lat-lon grid:
    f = sum_lm a_lm P_l^m(cos theta) cos(m phi) + b_lm P_l^m(cos theta) sin(m phi)
    with random coefficients damped by 1/(l+1) - planetary-scale structure
    with a known spectrum."""
    rows = (torch.arange(height, dtype=torch.float64) + 0.5) / height
    cols = (torch.arange(width, dtype=torch.float64) + 0.5) / width
    theta = math.pi * rows[:, None].expand(height, width)
    phi = _two_pi() * cols[None, :].expand(height, width)
    ct = torch.cos(theta)
    lmax = _draw_int(rng, lmax, 2, 5)
    field = torch.zeros_like(ct)
    for l in range(lmax + 1):
        for m in range(l + 1):
            plm = _assoc_legendre(l, m, ct)
            a = _draw_normal(rng) / (l + 1)
            field = field + a * plm * torch.cos(m * phi)
            if m > 0:
                b = _draw_normal(rng) / (l + 1)
                field = field + b * plm * torch.sin(m * phi)
    return field


def advection(rng: torch.Generator, height: int, width: int,
              t: Optional[float] = None, speed: Optional[float] = None,
              damping: Optional[float] = None, angle: Optional[float] = None,
              num_harmonics: Optional[int] = None) -> Tensor:
    """Damped traveling wave: u(y, x, t) = e^{-lambda t} profile(d - c t)
    where d = y cos(a) + x sin(a) is the coordinate along a random
    direction and profile is a periodic harmonic train. Snapshots at
    random t are exact advection solutions with exponential memory decay -
    the exact future state is a translate times a damping factor."""
    yy, xx = _grid(height, width)
    angle = _draw_float(rng, angle, 0.0, math.pi)
    speed = _draw_float(rng, speed, 0.1, 0.6)
    damping = _draw_float(rng, damping, 0.1, 0.8)
    t = _draw_float(rng, t, 0.0, 2.0)
    num_harmonics = _draw_int(rng, num_harmonics, 2, 5)
    d = yy * math.cos(angle) + xx * math.sin(angle)
    s = torch.remainder(d - speed * t, 1.0)
    profile = torch.zeros_like(s)
    for h in range(1, num_harmonics + 1):
        phase = _draw_float(rng, None, 0.0, _two_pi())
        profile = profile + (1.0 / h) * torch.sin(_two_pi() * h * s + phase)
    return math.exp(-damping * t) * profile


def diffusion(rng: torch.Generator, height: int, width: int,
              t: Optional[float] = None, nu: Optional[float] = None) -> Tensor:
    """Heat-equation solution u = sum_k a_k e^{-nu |k|^2 t}
    sin(2 pi k.x + phi_k) on the periodic unit square: high wavenumbers
    decay faster, so the snapshot sharpness is set by the elapsed time -
    the analytic ground truth of scale-dependent smoothing."""
    yy, xx = _grid(height, width)
    t = _draw_float(rng, t, 0.0, 0.5)
    nu = _draw_float(rng, nu, 0.5, 3.0)
    field = torch.zeros_like(yy)
    for ky in range(0, 4):
        for kx in range(0, 4):
            if ky == 0 and kx == 0:
                continue
            if torch.rand(1, generator=rng) < 0.4:
                continue
            a = _draw_normal(rng)
            phase = _draw_float(rng, None, 0.0, _two_pi())
            decay = math.exp(-nu * (ky * ky + kx * kx) * t)
            field = field + a * decay * torch.sin(_two_pi() * (ky * yy + kx * xx) + phase)
    return field


_FAMILIES: dict[str, Callable[..., Tensor]] = {
    "fourier": fourier,
    "gaussian_spikes": gaussian_spikes,
    "lognormal": lognormal,
    "pareto": pareto,
    "saturated": saturated,
    "fronts": fronts,
    "power_law": power_law,
    "spherical_harmonics": spherical_harmonics,
    "advection": advection,
    "diffusion": diffusion,
}


# ---------------------------------------------------------------------- #
# sample / dataset construction
# ---------------------------------------------------------------------- #

def sample_family(index: int) -> str:
    """The family of dataset sample ``index`` (fixed cycling order)."""
    return FAMILY_NAMES[index % len(FAMILY_NAMES)]


def _standardize(field: Tensor) -> Tensor:
    """Affine per-channel standardisation: zero mean, unit variance.

    Controls the scale for training while preserving the distribution
    *shape* (the property each family exists to inject). Degenerate flat
    fields are left flat rather than amplifying rounding noise."""
    field = field - field.mean()
    std = field.std()
    if float(std) < 1e-8:
        return field
    return field / std


def generate_field(family: Union[str, Callable[..., Tensor]], rng: torch.Generator,
                   height: int = HEIGHT, width: int = WIDTH, **params) -> Tensor:
    """One raw (unstandardised) field of shape ``[height, width]``.

    Args:
        family: a name from :data:`FAMILY_NAMES` (or the family callable).
        rng: the explicit random generator (never the global RNG).
        height, width: field size.
        **params: parameter overrides for the family (see the family
            docstrings); overrides skip draws, keeping runs with the same
            override set comparable.

    Raises:
        ValueError: for an unknown family name.
    """
    if isinstance(family, str):
        if family not in _FAMILIES:
            raise ValueError(
                f"unknown family {family!r}; valid families: {FAMILY_NAMES}."
            )
        family = _FAMILIES[family]
    if not isinstance(rng, torch.Generator):
        raise TypeError(f"rng must be a torch.Generator, got {type(rng).__name__}.")
    return family(rng, height, width, **params).float()


def generate_sample(family: Union[str, Callable[..., Tensor]], rng: torch.Generator,
                    channels: int = CHANNELS, height: int = HEIGHT,
                    width: int = WIDTH, **params) -> Tensor:
    """One training image ``[channels, height, width]``: independent
    parameter draws of the same family per channel, each standardised."""
    sample = torch.stack([
        _standardize(
            torch.as_tensor(generate_field(family, rng, height, width, **params))
        )
        for _ in range(channels)
    ])
    return sample.float()


def generate_dataset(num_samples: int = 1000, seed: int = 0, channels: int = CHANNELS,
                     height: int = HEIGHT, width: int = WIDTH) -> Tensor:
    """The synthetic training set ``[num_samples, channels, height, width]``.

    Sample ``i`` uses family ``i % 10`` (see :func:`sample_family`), with
    per-channel parameter draws from a generator seeded by ``seed`` - the
    entire set is a deterministic function of ``(num_samples, seed)``.
    """
    if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples <= 0:
        raise ValueError(f"num_samples must be a positive integer, got {num_samples!r}.")
    rng = torch.Generator().manual_seed(seed)
    return torch.stack([
        generate_sample(sample_family(i), rng, channels, height, width)
        for i in range(num_samples)
    ])


# ---------------------------------------------------------------------- #
# super-resolution conditioning
# ---------------------------------------------------------------------- #

def lowres_cond(image: Tensor, factor: int = DOWNSAMPLE_FACTOR) -> Tensor:
    """The low-resolution observation of ``image``: nearest-neighbour
    downsampling by ``factor`` then bilinear upsampling back to the
    original size - a super-resolution task's degraded condition.

    Accepts ``[C, H, W]`` or ``[N, C, H, W]``; returns the same layout.
    """
    if not isinstance(factor, int) or isinstance(factor, bool) or factor <= 0:
        raise ValueError(f"factor must be a positive integer, got {factor!r}.")
    if not torch.is_tensor(image) or not image.is_floating_point():
        raise ValueError("image must be a floating point tensor.")
    single = image.ndim == 3
    if not (single or image.ndim == 4):
        raise ValueError(f"image must be [C, H, W] or [N, C, H, W], got shape {tuple(image.shape)}.")
    x = image.unsqueeze(0) if single else image
    if x.shape[-2] % factor or x.shape[-1] % factor:
        raise ValueError(
            f"spatial size {tuple(x.shape[-2:])} must be divisible by factor={factor}."
        )
    low = F.interpolate(x, scale_factor=1.0 / factor, mode="nearest")
    high = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return high[0] if single else high
