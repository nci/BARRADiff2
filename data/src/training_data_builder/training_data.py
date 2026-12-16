"""ERA5 -> BARRA-C2 (AUST-04, 1-hourly) training-pair loading.

A *training sample* is the tuple

    (training_input, training_target)

where ``training_input`` is an ERA5 variable crop plus the BARRA-C2
time-invariant orography (``orog``) and land-sea fraction (``sftlf``)
crops, and ``training_target`` is the BARRA-C2 variable that is the
equivalent of the ERA5 input variable (see
:mod:`training_data_builder.variable_mapping` for the equivalence table
and the ERA5 -> BARRA2 unit-conversion coefficients).

The variable mapping and unit-conversion logic lives entirely in
:mod:`training_data_builder.variable_mapping` (single source of truth):
:func:`get_c2_training_pair_templates` builds one
``(era5_path_template, pressure_level, barra2_path_template)`` tuple for
every mapped BARRA2 variable, and :func:`get_training_sample` resolves
the unit-conversion coefficient of each template through
``variable_mapping.get_unit_conversion_coefficient``.

Dataset roots default to the NCI /g/data locations and can be overridden
with environment variables (used by the hermetic synthetic-data tests):

    TDB_BARRA2_1HR_ROOT        BARRA-C2 1hr tree        (default /g/data/ob53/BARRA2/.../v1/1hr)
    TDB_BARRA2_FX_ROOT         BARRA-C2 fx tree         (default <1hr root>/../fx)
    TDB_ERA5_SINGLE_LEVELS_ROOT  ERA5 single-levels tree (default /g/data/rt52/era5/single-levels/reanalysis)
    TDB_ERA5_PRESSURE_LEVELS_ROOT  ERA5 pressure levels  (default /g/data/rt52/era5/pressure-levels/reanalysis)
"""

from __future__ import annotations

import math
import os
from datetime import datetime

import cv2
import numpy as np
import xarray as xr
from dateutil.relativedelta import relativedelta

from . import variable_mapping
from .variable_mapping import (  # re-exported for callers of this module
    get_unit_conversion_coefficient,
)

__all__ = [
    "get_c2_training_pair_templates",
    "get_target_shape",
    "get_training_sample",
    "impute_nan",
    "get_unit_conversion_coefficient",
    "get_barra2_1hr_root",
    "get_barra2_fx_root",
    "get_orog_fx_path",
    "get_sftlf_fx_path",
    "get_era5_single_levels_root",
    "get_era5_pressure_levels_root",
]

# ---------------------------------------------------------------------------
# Dataset locations (NCI /g/data paths; environment-overridable, see module
# docstring).  The *defaults* come from variable_mapping.py so the mapping
# module stays the single source of truth for the dataset locations too.
# ---------------------------------------------------------------------------


def get_barra2_1hr_root() -> str:
    """Root of the BARRA-C2 1-hourly AUST-04 reanalysis tree."""
    return os.environ.get("TDB_BARRA2_1HR_ROOT",
                          variable_mapping.BARRA2_1HR_ROOT)


def get_barra2_fx_root() -> str:
    """Root of the BARRA-C2 fixed (time-invariant) AUST-04 fields."""
    default = os.path.join(os.path.dirname(get_barra2_1hr_root()), "fx")
    return os.environ.get("TDB_BARRA2_FX_ROOT", default)


def get_orog_fx_path() -> str:
    """Path of the BARRA-C2 orography (surface altitude, m) fx file."""
    return os.path.join(
        get_barra2_fx_root(), "orog", "latest",
        "orog_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1.nc")


def get_sftlf_fx_path() -> str:
    """Path of the BARRA-C2 land-sea fraction (%, 0-100) fx file."""
    return os.path.join(
        get_barra2_fx_root(), "sftlf", "latest",
        "sftlf_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1.nc")


def get_era5_single_levels_root() -> str:
    """Root of the ERA5 single-levels reanalysis tree."""
    return os.environ.get("TDB_ERA5_SINGLE_LEVELS_ROOT",
                          variable_mapping.ERA5_SINGLE_LEVELS_ROOT)


def get_era5_pressure_levels_root() -> str:
    """Root of the ERA5 pressure-levels reanalysis tree."""
    return os.environ.get("TDB_ERA5_PRESSURE_LEVELS_ROOT",
                          variable_mapping.ERA5_PRESSURE_LEVELS_ROOT)


def get_c2_training_pair_templates():
    """One ``(era5_path_template, pressure_level, barra2_path_template)``
    tuple for *every* BARRA2 variable that maps to an ERA5 equivalent.

    The variable list is derived from
    ``variable_mapping.iter_mappings()`` (the verified ERA5 <-> BARRA2
    equivalence table) - adding a mapping to ``variable_mapping.py``
    automatically adds a training-pair template here, and BARRA2
    variables with no ERA5 counterpart (see
    ``variable_mapping.UNMAPPED_BARRA2_VARIABLES``, e.g. ``prra`` whose
    hourly maximum cannot be related to ERA5's hourly mean by any unit
    conversion) are excluded by construction.

    Path template placeholders (formatted by :func:`get_training_sample`):
      ``{era5_year}``/``{era5_ts}`` - ERA5 year and monthly
      ``YYYYMMDD-YYYYMMDD`` span; ``{barra_ts}`` - BARRA2 monthly
      ``YYYYMM-YYYYMM`` span.  ``pressure_level`` is ``None`` for surface
      fields and the hPa level for pressure-level fields.
    """
    sfc_root = get_era5_single_levels_root()
    pl_root = get_era5_pressure_levels_root()
    barra_root = get_barra2_1hr_root()

    templates = []
    for era5_var, level, barra2_var in variable_mapping.iter_mappings():
        if level is None:
            inp_tpl = (f"{sfc_root}/{era5_var}/{{era5_year}}/"
                       f"{era5_var}_era5_oper_sfc_{{era5_ts}}.nc")
        else:
            inp_tpl = (f"{pl_root}/{era5_var}/{{era5_year}}/"
                       f"{era5_var}_era5_oper_pl_{{era5_ts}}.nc")
        tgt_tpl = (f"{barra_root}/{barra2_var}/latest/"
                   f"{barra2_var}_AUST-04_ERA5_historical_hres_BOM_"
                   f"BARRA-C2_v1_1hr_{{barra_ts}}.nc")
        templates.append((inp_tpl, level, tgt_tpl))
    return templates


def _var_names_from_pair_template(tpl):
    """Extract the (era5_var_name, barra2_var_name) pair from a
    training-pair template, e.g.

        ('.../tp/{era5_year}/tp_era5_oper_sfc_{era5_ts}.nc', None,
         '.../pr/latest/pr_AUST-04_..._1hr_{barra_ts}.nc')  ->  ('tp', 'pr')
    """
    inp_tpl, pl, tgt_tpl = tpl
    era5_var_name = inp_tpl.split("/")[-1].split("_")[0]
    barra2_var_name = tgt_tpl.split("/")[-1].split("_")[0]
    return era5_var_name, barra2_var_name


def _validate_unit_conversion_lookup():
    """Guard: every c2 mapping tuple must resolve a unit-conversion
    coefficient.

    Runs once at import time (no I/O - `get_c2_training_pair_templates()`
    only builds path templates) so that a mapping/template inconsistency
    fails loudly at import instead of silently producing mis-scaled
    training data.
    """
    for tpl in get_c2_training_pair_templates():
        era5_var_name, barra2_var_name = _var_names_from_pair_template(tpl)
        # variable_mapping raises a KeyError with a full diagnostic for
        # unknown / unmapped pairs.
        get_unit_conversion_coefficient(barra2_var_name)


_validate_unit_conversion_lookup()


def get_target_shape(query_time, templates):
    year = query_time.year
    month = query_time.month
    hour = query_time.hour

    start_date = datetime(year, month, 1)
    end_date = start_date + relativedelta(months=1) - relativedelta(days=1)

    start_ts = start_date.strftime("%Y%m%d")
    end_ts = end_date.strftime("%Y%m%d")
    era5_ts = f"{start_ts}-{end_ts}"

    barra_ts = start_date.strftime("%Y%m")
    barra_ts = f"{barra_ts}-{barra_ts}"

    tgt_vars = []

    for t in templates:
        assert t[-1] is not None

    q_time = query_time.strftime("%Y-%m-%dT%H:00:00")
    for _, tpl in enumerate(templates):
        inp_tpl, pl, tgt_tpl = tpl

        tgt_file = tgt_tpl.format(barra_ts=barra_ts)
        with xr.open_dataset(tgt_file) as ds:
            var_name = list(ds.keys())[0]
            tgt_vars.append(ds[var_name].shape)

    return tgt_vars


def impute_nan(image):
    H, W = image.shape[-2:]

    patch_size = 16

    num_h_patches = math.ceil((H - patch_size) / patch_size + 1)
    num_w_patches = math.ceil((W - patch_size) / patch_size + 1)

    for ih in range(num_h_patches):
        hh_start = ih * patch_size
        hh_end = hh_start + patch_size
        if hh_end > H:
            diff = hh_end - H
            hh_start -= diff
            hh_end -= diff

        for iw in range(num_w_patches):
            ww_start = iw * patch_size
            ww_end = ww_start + patch_size
            if ww_end > W:
                diff = ww_end - H
                ww_start -= diff
                ww_end -= diff

            patch = image[..., hh_start:hh_end, ww_start:ww_end]
            nan_mask = np.isnan(patch)

            while np.all(nan_mask):
                hh_start -= 4
                hh_end += 4

                if hh_start < 0:
                    hh_start = 0

                if hh_end > H:
                    diff = hh_end - H
                    hh_start -= diff
                    hh_end -= diff

                ww_start -= 4
                ww_end += 4

                if ww_start < 0:
                    ww_start = 0

                if ww_end > W:
                    diff = ww_end - H
                    ww_start -= diff
                    ww_end -= diff

                patch = image[..., hh_start:hh_end, ww_start:ww_end]
                nan_mask = np.isnan(patch)

                if hh_start == 0 and hh_end >= H:
                    break

                if ww_start == 0 and ww_end >= W:
                    break

            if np.any(nan_mask):
                means = np.nanmedian(patch, axis=(-2, -1), keepdims=True)
                patch[nan_mask] = means.squeeze()
                image[..., hh_start:hh_end, ww_start:ww_end] = patch

    return image


def _load_static_field_crop(fx_path, var_name,
                            crop_y_start, crop_x_start,
                            crop_y_size, crop_x_size):
    """Load a crop of a time-invariant BARRA-C2 fx field (orog / sftlf).

    The fx fields live on the same AUST-04 curvilinear-regular
    (lat, lon) grid as the 1-hourly BARRA-C2 fields, so the crop is taken
    with the *same* index window as the target crop.  NaN handling is the
    same as for the target/input fields (patch-median imputation via
    :func:`impute_nan`, then exact-0 fill for anything left); xarray's
    float64 decoding is cast back to float32 at the loading site so the
    strict float32 contract of the downstream codec is never violated.

    Raises
    ------
    ValueError
        If the fx grid is smaller than the requested crop window (a
        mis-sized crop must fail loudly, not silently return a short
        array).
    """
    with xr.open_dataset(fx_path) as ds:
        val = ds[var_name].isel(
            lat=slice(crop_y_start, crop_y_start + crop_y_size),
            lon=slice(crop_x_start, crop_x_start + crop_x_size),
        ).values
        if val.shape != (crop_y_size, crop_x_size):
            raise ValueError(
                f"{var_name} crop from {fx_path} has shape {val.shape}, "
                f"expected {(crop_y_size, crop_x_size)} - the fx grid does "
                f"not cover the requested crop window")
        val = np.asarray(val, dtype=np.float32)
        if np.any(np.isnan(val)):
            val = impute_nan(val)
        val[np.isnan(val)] = 0
        return val


def get_training_sample(query_time, crop_x_start, crop_y_start,
                        crop_x_size, crop_y_size, templates):
    """Load an ERA5 (input) / BARRA2 (target) training patch pair.

    Returns a dict with:
        'input':  (num_inp_vars, crop_y_size, crop_x_size) float32 array of raw ERA5 values
        'input_orog':  (1, crop_y_size, crop_x_size) float32 array of the BARRA-C2
            orography (m) crop on the target grid
        'input_sftlf': (1, crop_y_size, crop_x_size) float32 array of the BARRA-C2
            land-sea fraction (%, 0-100) crop on the target grid
        'target': (num_tgt_vars, crop_y_size, crop_x_size) float32 array of raw BARRA2 values
        'inp_vars': list of ERA5 variable names (one per input channel)
        'tgt_vars': list of BARRA2 variable names (one per target channel)
        'tgt_lonlat': (2, crop_y_size, crop_x_size) meshgrid of target lon/lat, or None
        'unit_conversion': list with one entry per template, aligned with the order of
            `templates` (and hence with `inp_vars`/`tgt_vars` for the c2 pair
            templates).  Entry i is
            `variable_mapping.get_unit_conversion_coefficient(barra2_var)` for
            template i, or None if that template does not form an (ERA5, BARRA2)
            pair (missing input or target side).  For a single-template call it
            is a 1-element list.

    NOTE: the conversion coefficients are *not* applied to the returned arrays - the
    raw values of both datasets are returned unchanged, so that callers can decide
    whether/when to rescale.
    """
    year = query_time.year
    month = query_time.month
    hour = query_time.hour

    start_date = datetime(year, month, 1)
    end_date = start_date + relativedelta(months=1) - relativedelta(days=1)

    start_ts = start_date.strftime("%Y%m%d")
    end_ts = end_date.strftime("%Y%m%d")
    era5_ts = f"{start_ts}-{end_ts}"

    barra_ts = start_date.strftime("%Y%m")
    barra_ts = f"{barra_ts}-{barra_ts}"

    # Unit conversion coefficients for every template, resolved up-front (before any
    # file I/O) so that an unknown variable pair fails fast with a clear error.
    unit_conversion_coefficient = []
    for tpl in templates:
        inp_tpl, pl, tgt_tpl = tpl
        if inp_tpl is None or tgt_tpl is None:
            unit_conversion_coefficient.append(None)
            continue
        era5_var_name, barra2_var_name = _var_names_from_pair_template(tpl)
        unit_conversion_coefficient.append(
            get_unit_conversion_coefficient(barra2_var_name))

    inp_vars = []
    tgt_vars = []

    num_inp_vars = len([t for t in templates if t[0] is not None])
    num_tgt_vars = len([t for t in templates if t[-1] is not None])

    inp_arr = np.empty((num_inp_vars, crop_y_size, crop_x_size), dtype=np.float32)
    orog_arr = np.empty((1, crop_y_size, crop_x_size), dtype=np.float32)
    sftlf_arr = np.empty((1, crop_y_size, crop_x_size), dtype=np.float32)
    tgt_arr = np.empty((num_tgt_vars, crop_y_size, crop_x_size), dtype=np.float32)

    # Time-invariant input fields: crops of the BARRA-C2 fx files on the
    # same (lat, lon) grid as the target crop.
    orog_arr[0] = _load_static_field_crop(
        get_orog_fx_path(), "orog",
        crop_y_start, crop_x_start, crop_y_size, crop_x_size)
    sftlf_arr[0] = _load_static_field_crop(
        get_sftlf_fx_path(), "sftlf",
        crop_y_start, crop_x_start, crop_y_size, crop_x_size)

    inp_idx = 0
    tgt_idx = 0

    tgt_lonlat = None
    q_time = query_time.strftime("%Y-%m-%dT%H:00:00")
    for _, tpl in enumerate(templates):
        inp_tpl, pl, tgt_tpl = tpl

        if tgt_tpl is not None:
            tgt_file = tgt_tpl.format(barra_ts=barra_ts)
            with xr.open_dataset(tgt_file) as ds:
                var_name = list(ds.keys())[0]
                tgt_vars.append(var_name)

                tgt_lon_start = ds["lon"].values[crop_x_start]
                tgt_lon_end = ds["lon"].values[crop_x_start + crop_x_size - 1]

                tgt_lat_start = ds["lat"].values[crop_y_start]
                tgt_lat_end = ds["lat"].values[crop_y_start + crop_y_size - 1]

                t_idx = np.argmin(np.abs(ds["time"].values - np.datetime64(q_time)))

                indexer = {
                    "time": ds["time"].values[t_idx],
                    "lon": slice(tgt_lon_start, tgt_lon_end),
                    "lat": slice(tgt_lat_start, tgt_lat_end),
                }
                ds = ds.sel(indexer)
                val = ds[var_name].values
                if np.any(np.isnan(val)):
                    val = impute_nan(val)
                val[np.isnan(val)] = 0
                tgt_arr[tgt_idx] = val
                tgt_idx += 1

            if tgt_lonlat is None:
                tgt_lon = ds["lon"].values.astype(np.float32)
                tgt_lat = ds["lat"].values.astype(np.float32)
                tgt_lonlat = np.meshgrid(tgt_lon, tgt_lat, indexing="xy")
                tgt_lonlat = np.stack(tgt_lonlat)

        if inp_tpl is not None:
            inp_file = inp_tpl.format(era5_year=year, era5_ts=era5_ts)
            with xr.open_dataset(inp_file) as ds:
                var_name = list(ds.keys())[0]
                var_name_repr = var_name
                if pl is not None:
                    var_name_repr = f"{var_name}{pl}"
                inp_vars.append(var_name_repr)

                inp_lon_start = ds["longitude"][ds["longitude"] < tgt_lon_start].values[-1]
                inp_lon_end = ds["longitude"][ds["longitude"] > tgt_lon_end].values[0]

                ## ERA 5 has latitude flipped compared to BARRA
                lat = -ds["latitude"]
                inp_lat_start = lat[lat < tgt_lat_end].values[-1]
                inp_lat_end = lat[lat > tgt_lat_start].values[0]

                t_idx = np.argmin(np.abs(ds["time"].values - np.datetime64(q_time)))

                indexer = {
                    "time": ds["time"].values[t_idx],
                    "longitude": slice(inp_lon_start, inp_lon_end),
                    "latitude": slice(inp_lat_start, inp_lat_end),
                }
                if pl is not None:
                    indexer["level"] = pl

                ds = ds.sel(indexer)

                inp = ds[var_name].values[::-1]
                if np.any(np.isnan(inp)):
                    inp = impute_nan(inp)
                inp[np.isnan(inp)] = 0
                inp_arr[inp_idx] = cv2.resize(inp, (crop_x_size, crop_y_size),
                                              interpolation=cv2.INTER_CUBIC)
                inp_idx += 1

    return {
        "input": inp_arr,
        "input_orog": orog_arr,
        "input_sftlf": sftlf_arr,
        "target": tgt_arr,
        "inp_vars": inp_vars,
        "tgt_vars": tgt_vars,
        "tgt_lonlat": tgt_lonlat,
        "unit_conversion": unit_conversion_coefficient,
    }
