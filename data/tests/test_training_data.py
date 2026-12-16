"""Tests for training_data: root overrides, impute_nan, get_training_sample.

Happy / failure / boundary paths are all driven by *analytic oracles*:
the synthetic dataset trees (``generate_synthetic_datasets.py``) fill
every netCDF with closed-form functions of (lon, lat, time), so the
expected value of every target/fx pixel is known exactly, and the
expected imputed values are hand-computable from the imputation
algorithm's own definition (patch nan-median).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from helpers import (apply_synth_env, find_template, sample_query_time)
from generate_synthetic_datasets import (
    BARRA_H, BARRA_W, barra_grid, synth_orog, synth_sftlf, synth_temperature,
)

from training_data_builder import training_data
from training_data_builder.training_data import (
    get_barra2_1hr_root, get_barra2_fx_root, get_c2_training_pair_templates,
    get_era5_pressure_levels_root, get_era5_single_levels_root,
    get_orog_fx_path, get_sftlf_fx_path, get_target_shape,
    get_training_sample, impute_nan,
)


class TestRootOverrides:
    """The dataset roots must default to the /g/data locations and be
    redirectable by environment variables (the mechanism behind the
    hermetic synthetic-data tests)."""

    def test_default_roots_point_at_gdata(self, monkeypatch):
        """Boundary path: with no overrides the loaders must point at the
        documented NCI locations (a silent default change would read
        wrong data on every production run)."""
        for var in ("TDB_BARRA2_1HR_ROOT", "TDB_BARRA2_FX_ROOT",
                    "TDB_ERA5_SINGLE_LEVELS_ROOT",
                    "TDB_ERA5_PRESSURE_LEVELS_ROOT"):
            monkeypatch.delenv(var, raising=False)
        assert get_barra2_1hr_root().startswith("/g/data/ob53/BARRA2/")
        assert get_barra2_1hr_root().endswith("/1hr")
        assert get_barra2_fx_root() == get_barra2_1hr_root()[:-len("/1hr")] + "/fx"
        assert get_orog_fx_path().endswith(
            "orog/latest/orog_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1.nc")
        assert get_sftlf_fx_path().endswith(
            "sftlf/latest/sftlf_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1.nc")
        assert training_data.get_era5_single_levels_root() == (
            "/g/data/rt52/era5/single-levels/reanalysis")
        assert training_data.get_era5_pressure_levels_root() == (
            "/g/data/rt52/era5/pressure-levels/reanalysis")

    def test_env_overrides_are_honoured(self, monkeypatch):
        """Happy path: the TDB_* overrides redirect every root (used by
        the synthetic-tree tests); the fx root has a derived default and
        an explicit override."""
        monkeypatch.setenv("TDB_BARRA2_1HR_ROOT", "/synth/barra2/1hr")
        monkeypatch.setenv("TDB_ERA5_SINGLE_LEVELS_ROOT", "/synth/era5/sfc")
        monkeypatch.setenv("TDB_ERA5_PRESSURE_LEVELS_ROOT", "/synth/era5/pl")
        assert get_barra2_1hr_root() == "/synth/barra2/1hr"
        assert get_barra2_fx_root() == "/synth/barra2/fx"  # derived default
        assert get_orog_fx_path().startswith("/synth/barra2/fx/orog/latest/")
        assert get_era5_single_levels_root() == "/synth/era5/sfc"
        assert get_era5_pressure_levels_root() == "/synth/era5/pl"
        monkeypatch.setenv("TDB_BARRA2_FX_ROOT", "/explicit/fx")
        assert get_barra2_fx_root() == "/explicit/fx"


class TestImputeNan:
    """impute_nan: 16x16 patch-median NaN imputation (kept verbatim from
    the template - including its documented quirks).

    Oracles are hand-computed: with no NaN the image must be untouched
    bit-for-bit; with NaN in a patch, each NaN pixel must become the
    nan-median of the patch window that finally covers it."""

    def test_no_nan_is_identity(self):
        """Boundary path: the clean-image fast path must not even write
        (the routine mutates in place; a stray write would corrupt
        values)."""
        rng = np.random.default_rng(0)
        image = rng.random((64, 64)).astype(np.float32)
        before = image.copy()
        out = impute_nan(image)
        assert out is image
        assert np.array_equal(image, before)

    def test_single_nan_pixel_gets_patch_median(self):
        """Happy path with a hand-computed oracle: one NaN inside the
        first 16x16 patch becomes that patch's nan-median (median of the
        255 valid values); every other pixel stays bit-for-bit."""
        image = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
        image[3, 4] = np.nan
        untouched = ~np.isnan(image)          # valid set fixed BEFORE impute
        expected = np.median(np.delete(np.arange(256.0), 3 * 16 + 4))
        impute_nan(image)
        assert image[3, 4] == pytest.approx(expected, rel=1e-6)
        assert np.isnan(image).sum() == 0
        # untouched pixels stay bit-for-bit
        image2 = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
        assert np.array_equal(image[untouched], image2[untouched])

    def test_all_nan_patch_expands_window(self):
        """Happy path: a fully-NaN 16x16 patch forces the expanding-window
        search; the imputed value comes from the *enlarged* patch's
        nan-median (the algorithm grows by 4 pixels per side until it
        finds valid data or covers the image)."""
        image = np.zeros((32, 32), dtype=np.float32)
        image[:16, :16] = np.nan          # first patch entirely NaN
        # after one expansion the window is (-0..20, -0..20) clipped to
        # (0..20, 0..20): the valid ring inside rows/cols 16..19
        ring = image[16:20, :20][np.isfinite(image[16:20, :20])]
        expected = float(np.median(ring))
        impute_nan(image)
        assert not np.any(np.isnan(image[:16, :16]))
        # every imputed pixel in the dead patch takes the expanded-window
        # median (they were all covered by the same final window)
        assert np.allclose(image[:16, :16], expected)

    def test_fully_nan_image_stays_nan(self):
        """Boundary path: an entirely-NaN image cannot be imputed - the
        algorithm must terminate (not loop forever) and leave NaN for the
        caller's 0-fill to handle (nanmedian of the all-NaN window warns
        'All-NaN slice encountered' - part of the pinned contract)."""
        image = np.full((32, 32), np.nan, dtype=np.float32)
        with pytest.warns(RuntimeWarning, match="All-NaN slice"):
            impute_nan(image)
        assert np.all(np.isnan(image))

    def test_non_multiple_of_16_shifts_last_patch_inward(self):
        """Boundary path: H/W not divisible by 16 must not read out of
        bounds - the last patch window is shifted inward (this is also
        where the template's historical H/W mix-up lives; it is benign
        for square images, which is the only shape this pipeline feeds
        it)."""
        image = np.ones((20, 20), dtype=np.float32)
        image[18, 18] = np.nan            # in the shifted-in last patch
        impute_nan(image)
        assert np.isfinite(image).all()
        assert image[18, 18] == pytest.approx(1.0)


class TestGetTrainingSampleSynthetic:
    """get_training_sample against the analytic synthetic trees."""

    def test_full_domain_sample_matches_analytic_oracle(self, synth_tree,
                                                        monkeypatch):
        """Happy path: full-domain load returns the exact analytic fields
        (target/orog/sftlf undergo no interpolation, so equality is
        bit-exact after the float32 cast); the ERA5 input is the same
        analytic function sampled coarse and bicubic-resized, so it is
        checked with a tolerance that covers the resize + the template's
        one-grid-step window offset."""
        apply_synth_env(monkeypatch, synth_tree)
        templates = get_c2_training_pair_templates()
        tpl = find_template(templates, "tas")
        qt = sample_query_time()

        s = get_training_sample(qt, 0, 0, BARRA_W, BARRA_H, [tpl])

        lat, lon = barra_grid()
        lon2d, lat2d = np.meshgrid(lon, lat)
        hour = qt.hour
        target = synth_temperature(lon2d, lat2d, hour).astype(np.float32)

        assert s["input"].shape == (1, BARRA_H, BARRA_W)
        assert s["input_orog"].shape == (1, BARRA_H, BARRA_W)
        assert s["input_sftlf"].shape == (1, BARRA_H, BARRA_W)
        assert s["target"].shape == (1, BARRA_H, BARRA_W)
        for key in ("input", "input_orog", "input_sftlf", "target"):
            assert s[key].dtype == np.float32
            assert np.isfinite(s[key]).all()

        assert np.array_equal(s["target"][0], target)
        assert np.array_equal(
            s["input_orog"][0],
            synth_orog(lon2d, lat2d).astype(np.float32))
        assert np.array_equal(
            s["input_sftlf"][0],
            synth_sftlf(lon2d, lat2d).astype(np.float32))

        # input: same continuous field, coarse grid, cv2.INTER_CUBIC
        # resize; max error ~1.15 K measured (window one grid step inside
        # the target bounds in latitude + bicubic ringing) on a 16 K range
        input_err = np.abs(s["input"][0] - target)
        assert input_err.max() < 1.5
        assert np.median(input_err) < 0.5

        assert s["inp_vars"] == ["t2m"]
        assert s["tgt_vars"] == ["tas"]
        assert s["unit_conversion"] == [1.0]
        assert np.allclose(s["tgt_lonlat"][0], lon2d.astype(np.float32))
        assert np.allclose(s["tgt_lonlat"][1], lat2d.astype(np.float32))

    def test_crop_matches_analytic_oracle(self, synth_tree, monkeypatch):
        """Happy path: an interior crop must equal the analytic field on
        the sub-grid - this pins the (crop_x_start, crop_y_start) index
        conventions (x=lon, y=lat) end-to-end for target AND orog/sftlf
        (the new fx loading must use the same window as the target)."""
        apply_synth_env(monkeypatch, synth_tree)
        tpl = find_template(get_c2_training_pair_templates(), "tas")
        qt = sample_query_time()
        y0, x0, h, w = 16, 32, 64, 96

        s = get_training_sample(qt, x0, y0, w, h, [tpl])

        lat, lon = barra_grid()
        sub_lon, sub_lat = lon[x0:x0 + w], lat[y0:y0 + h]
        lon2d, lat2d = np.meshgrid(sub_lon, sub_lat)
        target = synth_temperature(lon2d, lat2d, qt.hour).astype(np.float32)

        assert np.array_equal(s["target"][0], target)
        assert np.array_equal(s["input_orog"][0],
                              synth_orog(lon2d, lat2d).astype(np.float32))
        assert np.array_equal(s["input_sftlf"][0],
                              synth_sftlf(lon2d, lat2d).astype(np.float32))
        assert np.allclose(s["tgt_lonlat"][0], lon2d.astype(np.float32))

    def test_time_step_selection_via_diurnal_term(self, synth_tree,
                                                  monkeypatch):
        """Happy path: the query hour must select the right time slice -
        the analytic diurnal term differs per hour, so a wrong time index
        shows up as a 2-4 K error, far above the exact-match tolerance."""
        apply_synth_env(monkeypatch, synth_tree)
        tpl = find_template(get_c2_training_pair_templates(), "tas")
        lat, lon = barra_grid()
        lon2d, lat2d = np.meshgrid(lon, lat)

        for hour in (0, 1, 2):
            qt = datetime(2022, 1, 1, hour, 0, 0)
            s = get_training_sample(qt, 0, 0, BARRA_W, BARRA_H, [tpl])
            target = synth_temperature(lon2d, lat2d, hour).astype(np.float32)
            assert np.array_equal(s["target"][0], target), \
                f"wrong time slice selected for hour {hour}"

    def test_minutes_are_floored_to_the_hour(self, synth_tree, monkeypatch):
        """Boundary path: the loader formats query times as
        %Y-%m-%dT%H:00:00 (minutes discarded) and picks the nearest file
        time - a 01:30 query must therefore load the 01:00 field."""
        apply_synth_env(monkeypatch, synth_tree)
        tpl = find_template(get_c2_training_pair_templates(), "tas")
        lat, lon = barra_grid()
        lon2d, lat2d = np.meshgrid(lon, lat)

        qt = datetime(2022, 1, 1, 1, 30, 0)
        s = get_training_sample(qt, 0, 0, BARRA_W, BARRA_H, [tpl])
        assert np.array_equal(
            s["target"][0],
            synth_temperature(lon2d, lat2d, 1).astype(np.float32))

    def test_pressure_level_template_selects_850(self, synth_tree,
                                                 monkeypatch):
        """Happy path: the pl template must load the ERA5 file's 850 hPa
        slice (the synthetic file stores 500 and 850 to prove level
        selection, with the same analytic field on both)."""
        apply_synth_env(monkeypatch, synth_tree)
        tpl = find_template(get_c2_training_pair_templates(), "ta850")
        qt = sample_query_time()
        s = get_training_sample(qt, 0, 0, BARRA_W, BARRA_H, [tpl])

        assert s["inp_vars"] == ["t850"]
        assert s["tgt_vars"] == ["ta850"]
        assert s["unit_conversion"] == [1.0]
        lat, lon = barra_grid()
        lon2d, lat2d = np.meshgrid(lon, lat)
        target = synth_temperature(lon2d, lat2d, qt.hour).astype(np.float32)
        assert np.array_equal(s["target"][0], target)
        assert np.abs(s["input"][0] - target).max() < 1.5

    def test_nan_block_is_imputed_not_propagated(self, synth_tree_nan,
                                                 monkeypatch):
        """Happy path on the NaN-bearing tree: no NaN may reach the
        returned arrays (they would poison the codec/VAE leg); pixels
        outside the block stay exact; imputed pixels are finite and
        inside the field's global analytic range."""
        apply_synth_env(monkeypatch, synth_tree_nan)
        tpl = find_template(get_c2_training_pair_templates(), "tas")
        qt = sample_query_time()
        s = get_training_sample(qt, 0, 0, BARRA_W, BARRA_H, [tpl])

        lat, lon = barra_grid()
        lon2d, lat2d = np.meshgrid(lon, lat)
        target = synth_temperature(lon2d, lat2d, qt.hour).astype(np.float32)

        for key in ("input", "input_orog", "input_sftlf", "target"):
            assert np.isfinite(s[key]).all(), f"{key} leaked NaN"

        block = np.zeros((BARRA_H, BARRA_W), dtype=bool)
        block[64:72, 96:104] = True
        assert np.array_equal(s["target"][0][~block], target[~block])
        imputed = s["target"][0][block]
        assert np.isfinite(imputed).all()
        assert target.min() - 1e-3 <= imputed.min()
        assert imputed.max() <= target.max() + 1e-3

    def test_get_target_shape(self, synth_tree, monkeypatch):
        apply_synth_env(monkeypatch, synth_tree)
        tpl = find_template(get_c2_training_pair_templates(), "tas")
        shapes = get_target_shape(sample_query_time(), [tpl])
        assert shapes == [(3, BARRA_H, BARRA_W)]


class TestGetTrainingSampleFailurePaths:
    """Failure paths must be loud and early."""

    def test_unmapped_variable_fails_before_io(self, synth_tree, monkeypatch,
                                               tmp_path):
        """A template whose BARRA2 variable is unmapped raises KeyError
        from the mapping (before any file is opened) - mis-scaled or
        meaningless pairs must never load."""
        apply_synth_env(monkeypatch, synth_tree)
        bogus = ("/does/not/matter/{era5_year}/lsrr_era5_oper_sfc_{era5_ts}.nc",
                 None,
                 "/does/not/matter/prra/latest/"
                 "prra_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1_1hr_{barra_ts}.nc")
        with pytest.raises(KeyError):
            get_training_sample(sample_query_time(), 0, 0, 8, 8, [bogus])

    def test_missing_target_file_raises(self, synth_tree, monkeypatch):
        """A missing netCDF must raise the underlying OSError - never
        return an empty/garbage sample."""
        apply_synth_env(monkeypatch, synth_tree)
        tpl = find_template(get_c2_training_pair_templates(), "ta850")
        # ta850 exists only for 2022-01 in the synthetic tree: query a
        # month whose file was never written
        qt = datetime(2021, 6, 15, 1, 0, 0)
        with pytest.raises(OSError):
            get_training_sample(qt, 0, 0, 8, 8, [tpl])

    def test_oversized_fx_crop_raises(self, synth_tree, monkeypatch):
        """Boundary path: a crop window larger than the fx grid must
        raise (a short read would silently mis-shape the channel)."""
        apply_synth_env(monkeypatch, synth_tree)
        tpl = find_template(get_c2_training_pair_templates(), "tas")
        with pytest.raises(ValueError, match="fx grid"):
            get_training_sample(sample_query_time(), 0, 0,
                                BARRA_W + 2, BARRA_H + 2, [tpl])


@pytest.mark.barra
class TestGetTrainingSampleRealData:
    """Smoke tests against the real /g/data datasets (skip when absent).

    These pin the integration with the real files: grid sizes, value
    ranges, and the fx alignment (orog/sftlf on the same AUST-04 grid as
    the 1hr fields)."""

    def test_real_tas_crop(self):
        tpl = find_template(get_c2_training_pair_templates(), "tas")
        qt = datetime(2022, 1, 1, 1, 0, 0)
        s = get_training_sample(qt, 100, 200, 256, 256, [tpl])
        assert s["input"].shape == s["target"].shape == (1, 256, 256)
        assert s["input_orog"].shape == (1, 256, 256)
        # January over tropical Australia: physically plausible bounds
        assert 270 < s["target"].min() < 320
        assert 270 < s["input"].min() < 320
        assert -100 < s["input_orog"].min() < 4000     # metres
        assert 0 <= s["input_sftlf"].min() <= 100      # percent
        assert s["input_sftlf"].max() <= 100
        for key in ("input", "input_orog", "input_sftlf", "target"):
            assert np.isfinite(s[key]).all()

    def test_real_fx_grid_matches_1hr_grid(self):
        """Grid alignment oracle: the fx files must sit on the same
        (lat, lon) axes as the 1hr reanalysis - otherwise the orog/sftlf
        crops would be geographically offset from the target crop."""
        import xarray as xr

        fx = xr.open_dataset(get_orog_fx_path())
        tgt = xr.open_dataset(
            find_template(get_c2_training_pair_templates(), "tas")[-1]
            .format(barra_ts="202201-202201"))
        assert fx["lat"].shape == tgt["lat"].shape
        assert fx["lon"].shape == tgt["lon"].shape
        assert np.allclose(fx["lat"].values, tgt["lat"].values)
        assert np.allclose(fx["lon"].values, tgt["lon"].values)
        fx.close()
        tgt.close()
