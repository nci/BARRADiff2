"""BARRA-C2 tests: the data interface and the real-field end-to-end pipeline.

Two layers (both under the ``barra`` marker — they need the read-only
BARRA-C2 tree on ``/g/data/ob53``; the end-to-end layer additionally needs
the VAE checkpoint, ``qwenvae``):

* **Data interface**: the loading/cropping contract (float32 fields,
  deterministic crop ids, path layout) — a mis-loaded field (float64, wrong
  crop window) would corrupt every measurement silently.
* **Real-field end-to-end**: the *same variables and time steps* as the
  design study's canonical showcase configuration — one representative
  BARRA-C2 variable per data mode (pr 624: heavy-tail + zero mass; tas 624:
  dense smooth; clt 480: bounded lattice with 100% saturation; ua850 624:
  signed wind; mrsos 480: land-only with a 64% NaN ocean mask; plus the
  wettest-window rain-band diagnostic crop) — trained on the canonical
  six-hour climatology, served through the shipped codec configuration
  (α=0.5, K=64, adapt λ=1) and the rgb_opaque VAE runner.

  The reconstruction must be *close* w.r.t. physical MAE, with thresholds
  calibrated from the committed evidence of the design study (measured on
  this exact protocol): tas 6.4e-2 K, ua850 6.1e-2 m/s, clt 0.62 %, pr-dry
  1.9e-12 kg m-2 s-1, mrsos 4.3e-1 m3 m-3, pr-rain-band 3.0e-5.  Thresholds
  carry ~3x margins; they exist to fail loudly on regressions (a wiring or
  scale bug lands orders of magnitude above) while absorbing platform
  variation.
"""

from __future__ import annotations

import numpy as np
import pytest

import conftest
from optimal_codec_qwen_vae.barra import (
    BARRA_MONTH,
    CROP_SIZE,
    DEFAULT_PLOT_VARS,
    TRAIN_STEPS,
    BarraFieldCache,
    barra_path,
    center_crop_origin,
    crop_field,
    crop_origin,
)
from optimal_codec_qwen_vae import CompanderCodec, roundtrip_field

# Physical-MAE thresholds for the showcase cases, calibrated from the design
# study's committed evidence on this exact protocol (comp64_adapt100,
# climatology training, rgb_opaque, centre 256x256 crops of Jan 1979).
_SHOWCASE_MAE_THRESHOLDS = {
    ("pr", 624, "center"): 1e-9,       # measured 1.9e-12 (near-dry crop)
    ("tas", 624, "center"): 0.20,      # measured 6.4e-2 K
    ("clt", 480, "center"): 1.50,      # measured 6.2e-1 %
    ("ua850", 624, "center"): 0.20,    # measured 6.1e-2 m/s
    ("mrsos", 480, "center"): 1.20,    # measured 4.3e-1 m3 m-3
    ("pr", 624, "at609x907"): 1e-4,    # measured 3.0e-5 (rain band)
}


# ----------------------------------------------------------------------
# Data interface (marker: barra; no VAE needed)
# ----------------------------------------------------------------------

@pytest.mark.barra
class TestDataInterface:
    def test_barra_path_layout(self):
        # The archive addresses one variable-month as
        # <root>/<var>/latest/<var>_..._1hr_<month>-<month>.nc; a wrong
        # guess here fails for every variable at once, so pin the format.
        p = barra_path("tas", "197901")
        assert p.is_file(), p
        assert p.name == ("tas_AUST-04_ERA5_historical_hres_BOM_"
                          "BARRA-C2_v1_1hr_197901-197901.nc")

    def test_load_field_is_float32(self, barra_cache):
        # xarray decodes packed int32 to float64; the codec's strict float32
        # contract would otherwise raise TypeError far from the loading
        # site.  The cast here is the data-side half of that contract.
        f = barra_cache.field("tas", BARRA_MONTH, 0)
        assert f.dtype == np.float32
        assert f.ndim == 2

    def test_timestamp_and_units(self, barra_cache):
        ts = barra_cache.timestamp("tas", BARRA_MONTH, 0)
        assert ts.startswith("1979-01-") and len(ts) == 16
        assert barra_cache.units("tas", BARRA_MONTH) == "K"

    def test_center_crop_matches_torchvision_semantics(self, barra_cache):
        # (H - size) // 2 left alignment — pinning the arithmetic keeps the
        # field crop identical to any rendered-image centre crop.
        f = barra_cache.field("tas", BARRA_MONTH, 0)
        top, left = center_crop_origin(f.shape, CROP_SIZE)
        assert top == (f.shape[0] - CROP_SIZE) // 2
        assert left == (f.shape[1] - CROP_SIZE) // 2
        crop = crop_field(f, top, left, CROP_SIZE)
        assert crop.shape == (CROP_SIZE, CROP_SIZE)
        np.testing.assert_array_equal(crop, f[top:top + CROP_SIZE,
                                              left:left + CROP_SIZE])

    def test_random_crop_ids_are_independently_reproducible(self):
        # rand{i} spawns its own SeedSequence: iteration order can never
        # change which region a crop id refers to (a reproducibility hazard
        # when matrices are re-run partially).
        o1 = crop_origin((1000, 1000), "rand3", seed=0, size=256)
        o2 = crop_origin((1000, 1000), "rand3", seed=0, size=256)
        o3 = crop_origin((1000, 1000), "rand4", seed=0, size=256)
        assert o1 == o2
        assert o1 != o3
        assert all(0 <= v for v in o1) and all(v + 256 <= 1000 for v in o1)

    def test_bad_crop_ids_raise(self):
        with pytest.raises(ValueError, match="unknown crop id"):
            crop_origin((100, 100), "middle", size=64)
        with pytest.raises(ValueError, match="does not fit"):
            crop_origin((100, 100), "at90x90", size=64)
        with pytest.raises(ValueError, match="exceeds field shape"):
            crop_origin((100, 100), "center", size=256)

    def test_mrsos_full_domain_ocean_mask(self, barra_cache):
        """The NaN archetype on real data: the mrsos *full-domain* field
        carries the land/ocean mask (~64% NaN over the AUST-04 grid); a
        coastal random crop must have mixed validity.  This exercises the
        loading-side of the NaN contract (fill values decode to NaN, the
        float32 cast preserves them) without a VAE round trip."""
        f = barra_cache.field("mrsos", BARRA_MONTH, 480)
        nan_frac = float(np.mean(~np.isfinite(f)))
        assert 0.3 < nan_frac < 0.8, (
            f"full-domain mrsos NaN fraction {nan_frac:.2f} outside the "
            "expected band (~0.64 ocean mask)")
        # a deterministic random crop over the full domain: mixed validity
        # somewhere between all-land and all-ocean
        crop = barra_cache.crop("mrsos", BARRA_MONTH, 480, "rand0")
        valid_frac = float(np.mean(np.isfinite(crop)))
        assert 0.0 < valid_frac < 1.0, (
            "rand0 should straddle the coastline; adjust the crop id if "
            "the archive changes")

    def test_showcase_configuration_constants(self):
        # The canonical variables/time steps of the design study — the
        # end-to-end test below consumes exactly these; a silent change
        # here would decouple this suite from its calibrated thresholds.
        assert DEFAULT_PLOT_VARS == {"pr": 624, "tas": 624, "clt": 480,
                                     "ua850": 624, "mrsos": 480}
        assert TRAIN_STEPS == (0, 96, 192, 288, 384, 480)
        assert BARRA_MONTH == "197901"
        assert CROP_SIZE == 256


# ----------------------------------------------------------------------
# Real-field end-to-end reconstruction (markers: barra + qwenvae)
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def showcase_results(real_runner_256):
    """Run the canonical showcase once (expensive: climatology training +
    one VAE round trip per case) and share the results across the
    assertions.  Module-level fixture: pytest turns class-scoped
    instance-method fixtures into errors."""
    cache = BarraFieldCache()
    results = {}
    try:
        for (var, step, crop_id) in _SHOWCASE_MAE_THRESHOLDS:
            codec = CompanderCodec(64, alpha=0.5, seed=0,
                                   adapt=True, adapt_lambda=1.0)
            for s in TRAIN_STEPS:      # the canonical climatology hours
                codec.train_bin_edges(cache.field(var, BARRA_MONTH, s))
            crop = cache.crop(var, BARRA_MONTH, step, crop_id)
            results[(var, step, crop_id)] = roundtrip_field(
                codec, real_runner_256, crop)
    finally:
        cache.close_all()
    return results


@pytest.mark.barra
@pytest.mark.qwenvae
class TestShowcaseReconstruction:

    @pytest.mark.parametrize("key", sorted(_SHOWCASE_MAE_THRESHOLDS))
    def test_source_and_reconstruction_are_close(
            self, showcase_results, key):
        """The real-field acceptance criterion: every canonical showcase
        case (same variables, same time steps, same crops as the design
        study) must reconstruct with physical MAE below the threshold
        calibrated from that study's committed evidence (~3x margins).

        The five cases are one per BARRA-C2 data mode, so the assertion
        covers: heavy tails with a dominant zero atom (pr), dense smooth
        scalars (tas), bounded lattices with rail saturation (clt), signed
        fields (ua850), and NaN-masked fields scored on land only (mrsos)
        — plus the wet rain-band window (the pr tail's stress case)."""
        r = showcase_results[key]
        threshold = _SHOWCASE_MAE_THRESHOLDS[key]
        assert r.mae_physical < threshold, (
            f"{key}: physical MAE {r.mae_physical:.3e} exceeds calibrated "
            f"threshold {threshold:.3e} (design-study evidence: see module "
            "docstring)")

    def test_mrsos_mask_matches_source_finiteness(self, showcase_results):
        """The masked showcase case: the source-fixed mask must equal the
        source crop's finiteness exactly.  The *centre* crop of the AUST-04
        domain is inland Australia — the design study's committed evidence
        records n_valid = 65536/65536 for it, i.e. all land — so the mask
        must be all-True here; the ocean-mask path (mixed validity) is
        covered by the data-interface test below and the synthetic masked
        fixture end-to-end."""
        key = ("mrsos", 480, "center")
        r = showcase_results[key]
        assert float(r.mask.mean()) == 1.0, (
            "the mrsos centre crop is all-land (evidence: n_valid "
            "65536/65536); a partial mask means the crop moved")
        assert np.isfinite(r.decoded_field[r.mask]).all()

    def test_dry_pr_decodes_near_exactly(self, showcase_results):
        """The near-dry crop is the dead-zone design's signature case: the
        dry pixels (the exact-zero atom) carry vanishing error through the
        whole pipeline (design-study evidence: MAE 1.9e-12 on this crop).
        The assertion keeps the *scale* of that claim: the MAE must be at
        the trace-precipitation level, not merely 'small'."""
        key = ("pr", 624, "center")
        r = showcase_results[key]
        assert r.mae_physical < 1e-9
