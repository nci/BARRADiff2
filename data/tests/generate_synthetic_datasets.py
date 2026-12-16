"""Generate synthetic ERA5 + BARRA-C2 dataset trees with ANALYTIC fields.

The generator is the testing oracle factory for this repository: it writes
a miniature but structurally faithful copy of the real NCI dataset layout
(monthly file naming, netCDF variable names, grid orders, pressure levels,
fx files) in which every field value is a *known closed-form function* of
(lon, lat, time):

    T(lon, lat, hour) = 280
                       + 8 * sin(2*pi*(lon - 115)/16) * cos(2*pi*(lat + 40)/8)
                       + 2 * sin(pi * hour / 12)            [K]   (tas / ta850)
    orog(lon, lat)    = 500 + 400 * sin(2*pi*(lon - 115)/20)
                              * cos(2*pi*(lat + 40)/10)     [m]
    sftlf(lon, lat)   = 50 + 50 * sin(2*pi*(lon - 115)/10)
                              * sin(2*pi*(lat + 40)/5)      [%]

so tests can assert exact target/fx crop values (no interpolation happens
on the BARRA side) and tight-tolerance input values (the ERA5 field is the
same continuous function sampled on the coarse grid and bicubic-resized).

Why the ERA5 grid looks "too big": ``get_training_sample`` finds the ERA5
latitude window through the negation trick ``lat = -ds['latitude']`` (ERA5
stores latitude descending, BARRA ascending), which requires the ERA5
latitude axis to contain points *north of* |target southern bound| (on the
real 90..-90 global axis this always holds).  The synthetic axis therefore
spans +45 .. -45 degrees.

Command line (manual inspection):

    uv run --no-sync python tests/generate_synthetic_datasets.py --root /tmp/synth --list
    uv run --no-sync python tests/generate_synthetic_datasets.py --root /tmp/synth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

__all__ = [
    "SYNTH_VARIABLES",
    "BARRA_LAT0",
    "BARRA_LON0",
    "BARRA_DLON",
    "BARRA_DLAT",
    "BARRA_H",
    "BARRA_W",
    "ERA5_LAT_TOP",
    "ERA5_LAT_BOTTOM",
    "ERA5_LON_MIN",
    "ERA5_LON_MAX",
    "ERA5_STEP",
    "synth_temperature",
    "synth_orog",
    "synth_sftlf",
    "barra_grid",
    "era5_grid",
    "write_synthetic_tree",
    "main",
]

# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

# BARRA-C2 AUST-04-like grid: lat ascending (south -> north), lon ascending.
# Sized >= 256 in both directions (the builder's default crop size) and
# divisible by 16 (the VAE's spatial compression), but small enough that a
# monthly file is ~2 MB.
BARRA_LAT0 = -40.0
BARRA_LON0 = 115.0
BARRA_DLAT = 0.05
BARRA_DLON = 0.05
BARRA_H = 288
BARRA_W = 320

# ERA5-like grid: lat DESCENDING (north -> south) like the real reanalysis,
# lon ascending, 0.25 deg.  The latitude axis must extend north of
# |BARRA_LAT0| (see module docstring) and beyond the domain on all sides.
ERA5_LAT_TOP = 45.0
ERA5_LAT_BOTTOM = -45.0
ERA5_LON_MIN = 114.5
ERA5_LON_MAX = 131.5
ERA5_STEP = 0.25


def barra_grid():
    """The synthetic BARRA (lat, lon) coordinate vectors."""
    lat = BARRA_LAT0 + BARRA_DLAT * np.arange(BARRA_H)
    lon = BARRA_LON0 + BARRA_DLON * np.arange(BARRA_W)
    return lat, lon


def era5_grid():
    """The synthetic ERA5 (latitude, longitude) coordinate vectors
    (latitude descending, as stored in the real files)."""
    n_lat = int(round((ERA5_LAT_TOP - ERA5_LAT_BOTTOM) / ERA5_STEP)) + 1
    n_lon = int(round((ERA5_LON_MAX - ERA5_LON_MIN) / ERA5_STEP)) + 1
    lat = ERA5_LAT_TOP - ERA5_STEP * np.arange(n_lat)
    lon = ERA5_LON_MIN + ERA5_STEP * np.arange(n_lon)
    return lat, lon


# ---------------------------------------------------------------------------
# Analytic fields (the oracles)
# ---------------------------------------------------------------------------


def synth_temperature(lon, lat, hour):
    """Smooth temperature-like field T(lon, lat, hour) in K.

    ``lon``/``lat`` broadcast to the output shape; ``hour`` is the integer
    hour of day (the diurnal term makes time-step selection observable).
    Range: [270, 290] K.
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    spatial = 8.0 * np.sin(2 * np.pi * (lon - 115.0) / 16.0) \
        * np.cos(2 * np.pi * (lat + 40.0) / 8.0)
    diurnal = 2.0 * np.sin(np.pi * np.asarray(hour, dtype=np.float64) / 12.0)
    return 280.0 + spatial + diurnal


def synth_wind(lon, lat, hour):
    """Smooth eastward-wind-like field U(lon, lat, hour) in m/s.

    Same broadcast/diurnal conventions as :func:`synth_temperature`
    (the downscaling pipeline must work for wind-type variables like
    ``uas`` exactly as for temperatures).  Range: [-12, 12] m/s.
    """
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    spatial = 10.0 * np.sin(2 * np.pi * (lon - 115.0) / 24.0) \
        * np.cos(2 * np.pi * (lat + 40.0) / 12.0)
    diurnal = 2.0 * np.sin(np.pi * np.asarray(hour, dtype=np.float64) / 6.0)
    return spatial + diurnal


def synth_orog(lon, lat):
    """Analytic orography in metres; range [100, 900] m."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    return 500.0 + 400.0 * np.sin(2 * np.pi * (lon - 115.0) / 20.0) \
        * np.cos(2 * np.pi * (lat + 40.0) / 10.0)


def synth_sftlf(lon, lat):
    """Analytic land-sea fraction in percent; range [0, 100] %."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    return 50.0 + 50.0 * np.sin(2 * np.pi * (lon - 115.0) / 10.0) \
        * np.sin(2 * np.pi * (lat + 40.0) / 5.0)


# ---------------------------------------------------------------------------
# The synthetic variable manifest
# ---------------------------------------------------------------------------

#: BARRA2 variable name -> how to synthesise its (ERA5, BARRA2) pair.
#: ``era5_dir``      directory name under the ERA5 root (rt52 short name)
#: ``era5_file_var`` netCDF data-variable name inside the ERA5 file
#:                    (the real files alias e.g. 2t -> t2m, 10u -> u10)
#: ``kind``          'sfc' or 'pl'
#: ``levels``        pressure levels to store in the ERA5 file (pl only;
#:                    the template selects one, so store >1 to prove
#:                    selection)
#: ``field``         the analytic field function (lon, lat, hour)
SYNTH_VARIABLES = {
    "tas": {"era5_dir": "2t", "era5_file_var": "t2m", "kind": "sfc",
            "field": synth_temperature},
    "ta850": {"era5_dir": "t", "era5_file_var": "t", "kind": "pl",
              "levels": [500, 850], "field": synth_temperature},
    "uas": {"era5_dir": "10u", "era5_file_var": "u10", "kind": "sfc",
            "field": synth_wind},
}

#: Hours of 2022-01-01 written into every file (kept tiny on purpose).
SYNTH_TIMES = [f"2022-01-01T{h:02d}:00:00" for h in (0, 1, 2)]


def _barra_file_path(root, var, year, month):
    span = f"{year}{month:02d}-{year}{month:02d}"
    return (Path(root) / "barra2" / "1hr" / var / "latest" /
            f"{var}_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1_1hr_{span}.nc")


def _era5_file_path(root, var, year, month, kind):
    start = f"{year}{month:02d}01"
    end_day = 31 if month in (1, 3, 5, 7, 8, 10, 12) else \
        (30 if month in (4, 6, 9, 11) else 28)
    span = f"{start}-{year}{month:02d}{end_day:02d}"
    sub = "sfc" if kind == "sfc" else "pl"
    oper = "sfc" if kind == "sfc" else "pl"
    return (Path(root) / "era5" / sub / var / str(year) /
            f"{var}_era5_oper_{oper}_{span}.nc")


def _write_ds(path, data_vars, coords):
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(data_vars=data_vars, coords=coords)
    ds.to_netcdf(path, engine="netcdf4")
    ds.close()


def _hours(times):
    return [int(t.split("T")[1].split(":")[0]) for t in times]


def write_synthetic_tree(root, variables=("tas", "ta850"),
                         times=SYNTH_TIMES, nan_block=None):
    """Write a complete synthetic ERA5 + BARRA-C2 dataset tree.

    Parameters
    ----------
    root:
        Target directory (created; any previous tree under it is reused
        via mkdir parents=True - the caller controls cleanliness).
    variables:
        BARRA2 variable names to generate (subset of ``SYNTH_VARIABLES``).
    times:
        ISO time stamps (hourly); all must fall in one month.
    nan_block:
        Optional ``(y0, x0, dy, dx)`` rectangle of NaN injected into the
        *first* BARRA variable's field at every time step, to exercise the
        NaN imputation path of ``get_training_sample`` (the block must be
        small enough that the expanding-window median imputation finds
        valid neighbours).

    Returns
    -------
    dict
        ``{"root": Path, "env": {...TDB_* overrides...}}`` - ``env`` maps
        the ``TDB_*`` environment variables that point
        ``training_data_builder.training_data`` at this tree.
    """
    root = Path(root)
    year = int(times[0].split("-")[0])
    month = int(times[0].split("-")[1])

    b_lat, b_lon = barra_grid()
    e_lat, e_lon = era5_grid()
    hours = _hours(times)

    # ---- BARRA fx files (time-invariant) --------------------------------
    blon2d, blat2d = np.meshgrid(b_lon, b_lat)          # (H, W) 'xy' order
    _write_ds(root / "barra2" / "fx" / "orog" / "latest" /
              "orog_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1.nc",
              {"orog": (("lat", "lon"),
                        synth_orog(blon2d, blat2d).astype(np.float64))},
              {"lat": b_lat, "lon": b_lon})
    _write_ds(root / "barra2" / "fx" / "sftlf" / "latest" /
              "sftlf_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1.nc",
              {"sftlf": (("lat", "lon"),
                         synth_sftlf(blon2d, blat2d).astype(np.float64))},
              {"lat": b_lat, "lon": b_lon})

    # ---- BARRA 1hr variable files ----------------------------------------
    time_coord = np.array([np.datetime64(t) for t in times],
                          dtype="datetime64[ns]")
    for name in variables:
        spec = SYNTH_VARIABLES[name]
        field = np.stack(
            [spec["field"](blon2d, blat2d, h) for h in hours]
        ).astype(np.float64)                            # (T, H, W)
        if nan_block is not None and name == variables[0]:
            y0, x0, dy, dx = nan_block
            field[:, y0:y0 + dy, x0:x0 + dx] = np.nan
        _write_ds(
            _barra_file_path(root, name, year, month),
            {name: (("time", "lat", "lon"), field)},
            {"time": time_coord, "lat": b_lat, "lon": b_lon})

    # ---- ERA5 files (same analytic field on the coarse grid) -------------
    elon2d, elat2d = np.meshgrid(e_lon, e_lat)          # (n_lat, n_lon)
    for name in variables:
        spec = SYNTH_VARIABLES[name]
        era5_dir = spec["era5_dir"]
        hours_field = np.stack(
            [spec["field"](elon2d, elat2d, h) for h in hours]
        ).astype(np.float64)                            # (T, n_lat, n_lon)
        if spec["kind"] == "sfc":
            _write_ds(
                _era5_file_path(root, era5_dir, year, month, "sfc"),
                {spec["era5_file_var"]: (("time", "latitude", "longitude"),
                                         hours_field)},
                {"time": time_coord,
                 "latitude": e_lat, "longitude": e_lon})
        else:
            levels = spec["levels"]
            field = np.repeat(hours_field[None], len(levels),
                              axis=0)                    # (L, T, n_lat, n_lon)
            _write_ds(
                _era5_file_path(root, era5_dir, year, month, "pl"),
                {spec["era5_file_var"]:
                    (("level", "time", "latitude", "longitude"), field)},
                {"time": time_coord,
                 "level": np.array(levels, dtype=np.int32),
                 "latitude": e_lat, "longitude": e_lon})

    return {
        "root": root,
        "env": {
            "TDB_BARRA2_1HR_ROOT": str(root / "barra2" / "1hr"),
            "TDB_BARRA2_FX_ROOT": str(root / "barra2" / "fx"),
            "TDB_ERA5_SINGLE_LEVELS_ROOT": str(root / "era5" / "sfc"),
            "TDB_ERA5_PRESSURE_LEVELS_ROOT": str(root / "era5" / "pl"),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True,
                        help="target directory for the synthetic tree")
    parser.add_argument("--variables", nargs="+", default=list(SYNTH_VARIABLES),
                        choices=list(SYNTH_VARIABLES))
    parser.add_argument("--nan-block", default=None,
                        help="y0,x0,dy,dpx NaN block for the first variable")
    parser.add_argument("--list", action="store_true",
                        help="print the TDB_* environment overrides and exit")
    args = parser.parse_args(argv)

    nan_block = None
    if args.nan_block:
        nan_block = tuple(int(v) for v in args.nan_block.split(","))

    info = write_synthetic_tree(args.root, variables=args.variables,
                                nan_block=nan_block)
    print(f"synthetic tree written to {info['root']}")
    for key, value in info["env"].items():
        print(f"export {key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
