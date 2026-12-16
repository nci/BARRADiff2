"""Generate a set of 2-D synthetic *physical fields* from sine/cosine functions.

Every fixture field is built purely from analytic 2-D sinusoid combinations
of the form ``sin(2*pi*fx*x + px) * cos(2*pi*fy*y + py)`` (optionally summed,
raised to powers, rectified or quantized), which makes the fixtures:

* fully deterministic (no RNG in the default set, so numerical results are
  reproducible across machines and library versions),
* physically archetypal: each fixture reproduces one *data mode* of real
  geophysical fields — dense smooth scalars (temperature-like), signed
  smooth fields (wind-like), heavy-tailed non-negative fields with a big
  point mass at zero (precipitation-like), bounded quantized fields with
  saturation atoms at both rails (cloud-fraction-like), and masked fields
  with a NaN "ocean" (soil-moisture-like) — so the codec's atom/dead-zone
  machinery and the pipeline's NaN handling are exercised on every class of
  content the library is designed for,
* float32, ``(H, W)``, with ``H = W = 256`` (the canonical crop size,
  divisible by the VAE's 16x spatial compression).

Usage from tests:
    from generate_fixtures import generate_fixture_fields, get_fixture_field

Command line (manual inspection / artifact dumping):
    uv run tests/generate_fixtures.py --list
    uv run tests/generate_fixtures.py --save-dir /tmp/fixtures
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "FixtureField",
    "generate_fixture_fields",
    "get_fixture_field",
    "sinusoid_field",
    "main",
]


@dataclass(frozen=True)
class FixtureField:
    """A named synthetic physical field.

    Attributes:
        name: Stable identifier (also used as filename stem when saving).
        field: ``(H, W)`` float32 physical values (NaN = missing data).
        description: The physical archetype this field simulates.
        zero_mass: Fraction of pixels at the field's minimum (the atom) —
            used by tests to assert the codec's dead-zone machinery engages.
    """

    name: str
    field: np.ndarray
    description: str
    zero_mass: float = 0.0


def sinusoid_field(
    height: int,
    width: int,
    freq_x: float,
    freq_y: float,
    phase_x: float = 0.0,
    phase_y: float = 0.0,
) -> np.ndarray:
    """A single 2-D sinusoid field: ``sin(2*pi*fx*x + px) * cos(2*pi*fy*y + py)``.

    The returned field has values in ``[-1, 1]`` and shape ``(H, W)``
    (float32).
    """
    xs = np.arange(width, dtype=np.float64) / width
    ys = np.arange(height, dtype=np.float64) / height
    x, y = np.meshgrid(xs, ys)
    return (np.sin(2 * math.pi * freq_x * x + phase_x)
            * np.cos(2 * math.pi * freq_y * y + phase_y)).astype(np.float32)


def _sum_of_sinusoids(
    height: int,
    width: int,
    components: list[tuple[float, float, float, float, float]],
) -> np.ndarray:
    """Weighted sum of 2-D sinusoid fields, normalized back to ``[-1, 1]``.

    ``components`` holds ``(weight, freq_x, freq_y, phase_x, phase_y)``.
    """
    field = np.zeros((height, width), dtype=np.float64)
    total = 0.0
    for weight, fx, fy, px, py in components:
        field += weight * sinusoid_field(height, width, fx, fy, px, py)
        total += weight
    return (field / total).astype(np.float32)


def generate_fixture_fields(size: int = 256) -> list[FixtureField]:
    """Build the standard fixture set (deterministic, no RNG).

    Returns:
        List of :class:`FixtureField`, each ``float32`` ``(H, H)`` with
        ``H == size`` (default 256, the canonical crop size).
    """
    n = size
    fixtures: list[FixtureField] = []

    def add(name, field, description, zero_mass=0.0):
        field = np.asarray(field, dtype=np.float32)
        assert field.shape == (n, n), (name, field.shape)
        assert np.isfinite(field).all() or "masked" in name, name
        fixtures.append(FixtureField(name, field, description, zero_mass))

    # ---- dense smooth scalar: near-surface temperature archetype --------- #
    # ~285-295 K, gentle gradients everywhere (the codec's easy case).
    add(
        "temperature_like_smooth",
        290.0
        + 4.0 * sinusoid_field(n, n, 1.0, 1.0)
        + 1.5 * _sum_of_sinusoids(n, n, [(1.0, 2.0, 1.0, 1.3, -0.7),
                                         (0.5, 1.0, 3.0, -0.9, 0.4)]),
        "Dense smooth scalar in a narrow band (temperature archetype): the "
        "min/max baseline wastes dynamic range, the compander must not.",
    )

    # ---- signed smooth field: horizontal wind archetype ------------------- #
    # +/- ~15 m/s around zero, smooth (negative values are the point).
    add(
        "wind_like_signed",
        12.0 * _sum_of_sinusoids(n, n, [(1.0, 2.0, 1.0, 0.4, 0.1),
                                        (0.6, 1.0, 2.0, -1.1, 2.0),
                                        (0.3, 4.0, 3.0, 0.7, -0.5)]),
        "Signed smooth field straddling zero (wind archetype): the map's "
        "physical range must cover both signs.",
    )

    # ---- heavy-tailed non-negative with a zero atom: precipitation -------- #
    # Rectified 8th-power sinusoid: ~60% exact zeros + a heavy wet tail.
    envelope = (_sum_of_sinusoids(n, n, [(1.0, 1.0, 1.0, 0.0, 0.0),
                                         (0.6, 2.0, 1.0, 1.2, -0.5)])
                + _sum_of_sinusoids(n, n, [(1.0, 1.0, 2.0, -0.8, 0.9)])) / 2.0
    rain = np.where(envelope > 0.0,
                    (np.clip(envelope, 0.0, 1.0) ** 8) * 5e-4, 0.0)
    zero_mass = float(np.mean(rain == 0.0))
    add(
        "precip_like_heavy_tail",
        rain,
        "Heavy-tailed non-negative field with a large exact-zero point mass "
        "(precipitation archetype): the atom must get a KKT-sized dead zone "
        "so zero pixels decode to exactly zero.",
        zero_mass=zero_mass,
    )

    # ---- bounded quantized with saturation atoms: cloud fraction ---------- #
    # Integer lattice 0..100 with ~15% at each rail: atoms at BOTH rails.
    lattice = np.clip(
        np.rint(50.0 + 50.0 * _sum_of_sinusoids(
            n, n, [(1.0, 1.0, 1.0, 0.2, 0.0),
                   (0.7, 3.0, 2.0, 0.6, -0.3),
                   (0.4, 2.0, 5.0, -0.4, 1.1)])),
        0.0, 100.0)
    add(
        "cloud_like_bounded_lattice",
        lattice,
        "Bounded integer-lattice field with saturation atoms at 0 and 100 "
        "(cloud-fraction archetype): two rail atoms plus a lattice of small "
        "point masses that must ride the continuous partition.",
    )

    # ---- masked field: land-only soil moisture archetype ------------------- #
    # Smooth field + a deterministic NaN "ocean" mask (the sine/cosine
    # iso-lines play the coastline).  Exercises the NaN-fill-before-model +
    # source-fixed-mask scoring path end to end.
    base = 0.25 + 0.1 * _sum_of_sinusoids(n, n, [(1.0, 2.0, 1.0, 0.0, 0.3),
                                                 (0.5, 1.0, 4.0, 1.5, -0.8)])
    mask = (sinusoid_field(n, n, 1.0, 1.0, 0.8, 0.2)
            + sinusoid_field(n, n, 2.0, 1.0, -0.4, 1.0)) < -0.15
    masked = np.where(mask, base, np.nan)
    add(
        "soil_moisture_like_masked",
        masked,
        "Smooth field over land with a NaN ocean mask (soil-moisture "
        "archetype): NaN pixels are filled before the VAE and excluded from "
        "scoring by the source-fixed mask.",
    )

    # ---- degenerate boundary: constant field ------------------------------- #
    add(
        "constant_field",
        np.full((n, n), 3.25, dtype=np.float32),
        "Constant field (degenerate range): every codec path must handle it "
        "without division by zero (mid-grey in, constant out).",
    )

    return fixtures


def get_fixture_field(name: str) -> FixtureField:
    """Return a fixture by name (raises ``KeyError`` for unknown names)."""
    for fixture in generate_fixture_fields():
        if fixture.name == name:
            return fixture
    raise KeyError(
        f"Unknown fixture {name!r}; available: "
        f"{[f.name for f in generate_fixture_fields()]}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="Directory to dump .npz files and a manifest.json")
    parser.add_argument("--list", action="store_true",
                        help="Print the fixture manifest")
    parser.add_argument("--size", type=int, default=256,
                        help="Spatial size of the generated fields")
    args = parser.parse_args()

    fixtures = generate_fixture_fields(args.size)

    if args.list or not args.save_dir:
        for f in fixtures:
            finite = f.field[np.isfinite(f.field)]
            print(f"{f.name:32s} shape={f.field.shape} "
                  f"range=[{finite.min():.4g}, {finite.max():.4g}] "
                  f"zero_mass={f.zero_mass:.2f}  {f.description}")

    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for f in fixtures:
            path = args.save_dir / f"{f.name}.npz"
            np.savez_compressed(path, field=f.field)
            manifest.append({
                "name": f.name,
                "file": path.name,
                "description": f.description,
                "zero_mass": f.zero_mass,
            })
        (args.save_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"Saved {len(fixtures)} fixtures to {args.save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
